# Switch reference

Every `LARP_*` name the program reads: 1105 names, 462 not described yet. The default is the code's own, with nothing set; a description written before 21 Dec may still name the old one. Key: `Shader`, part of a translation's key; `Manifest`, part of the warm pipeline book's identity; `Runtime`, neither; `-`, read by tests alone. Control: the word the control port changes it by. See also [settings for players](settings-for-players.md) and [commands and launchers](environment-variables.md).

<!-- Generated from crates/larp-gpu/src/pipeline/manifest/switches.tsv by write_switch_reference. -->

## Audio

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_AUDIO_ASYNC` | - | - | - | Manifest | not described yet | - |
| `LARP_AUDIO_LOCK` | off | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | - | Manifest | Locks APU heap pages (XMA input and rings) in the process's working set, up to 1 GiB, so a long session that has paged most of larp's committed memory out does not make a burst of new voices wait on those pages and miss the mixer's deadline. | - |
| `LARP_DSP_REVERB` | `1` | on or off word (`1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no`); empty or another value keeps the default, the latter with a warning | - | Runtime | Set `0` to bypass the CPU convolution reverb. Convolution streams pass their dry input through with the DSP command's gain ramp; useful for comparing audio stutter, but changes the sound. | - |
| `LARP_DSP_SIMD` | 0 | - | - | Manifest | not described yet | - |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_XMA_PRIORITY` | `1` (above normal) | `-2` to `2` (Windows thread priority offset; clamped) | - | Manifest | Priority of the XMA audio decoder thread. Unset, it runs above normal. `0` keeps it at normal priority, for a CPU with enough cores that the decoder should stay out of the way of everything else. If the thread does not start, `play.log` says so and there is nothing to wake. | - |
| `LARP_XMA_WORKERS` | 0 | - | - | Manifest | Decode independent XMA audio slots on worker threads. | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_XMA_SIMD` | - | - | - | Manifest | not described yet | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_VOICE_LOG` | - | - | - | Manifest | not described yet | - |
| `LARP_XMA_DUMP` | - | - | - | Manifest | not described yet | - |

### Test only

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_XMA_REFERENCE` | - | - | - | - | not described yet | - |
| `LARP_XMA_STREAMS` | - | - | - | - | not described yet | - |

## Display and reconstruction

### Player setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_DISPLAY_MODE` | `windowed` | `windowed`, `borderless` (`fullscreen`/`exclusive`/`borderless-fullscreen` also accepted, all as borderless) | - | Runtime | Enters borderless — a frameless window covering its monitor — at startup. `fullscreen` is not a separate exclusive mode: it posts the same borderless switch as `borderless`. | - |
| `LARP_FRAME_GENERATION` | `off` | `off`, `2x`..`6x` (or `0`..`6`) | - | Manifest | Pictures generated between the title's frames: the numbers map `0` off, `1`/`2` → 2x, `3` → 3x, `4` → 4x, `5` → 5x, `6` → 6x. Needs DLSS, FSR or DittoSR upscaling (and see `LARP_FRAME_GENERATOR` for what generates them). | - |
| `LARP_FRAME_GENERATOR` | unset: DLSS where it can generate, else FSR | `dlss`, `fsr`, `mvfg`, `ditto` (or `1`..`4`, in that order) | - | Manifest | What generates the frames between the title's (also the `F10` **Frame generator** row; the variable wins over it): NVIDIA DLSS frame generation, AMD FSR's, MVFG (the layer's own, any card) or DittoSR's. A generator named here is not replaced when it fails: frame generation then stays off for the run. | - |
| `LARP_HDR` | `0` | `0`, `1` (or `off`, `on`, `true`, `yes`) | - | Manifest | Enables native HDR10 (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`) when Windows HDR is on; the title is told the display's luminance and makes its own HDR picture. Also the `F10` **HDR10 output** row (`hdr` in `settings.ini`); takes effect at the next start. | - |
| `LARP_HDR_MAX_NITS` | EDID | `200..10000` | - | Manifest | Overrides display peak luminance reported to the title in HDR10 mode, which its HDR tone mapping aims at. Also the `F10` **HDR peak brightness (nits)** row (`hdr_peak_nits`); takes effect at the next start. | - |
| `LARP_HDR_PAPER_WHITE` | `150` | `80..500` | - | Manifest | SDR HUD / UI brightness in nits when HDR10 is on. Also the `F10` **HDR paper white (nits)** row (`hdr_paper_white`), which changes it while playing. | - |
| `LARP_RESOLUTION` | title default | `<WxH>`, `4k`/`2160p`, `1440p`, `1080p`, `936p`, `720p` | - | Manifest | Selects the output size at startup (`3840x2160`, `2560x1440`, `1920x1080`, `1664x936`, `1280x720`; lowers Series X VRAM usage below 4K while auto-patching the UI pool). On retail build 1.0.2.1, `3440x1440`, `3840x1200`, and `5120x1440` enable native ultrawide output. On Series X a chosen `3840x2160` is not quite the default of the same size: the title then presents its HUD and menus as a plane of their own, so frame generation gets the scene alone, and its UI pool is patched for that (64 MiB more). Unset, the title keeps its own pool and single plane. These sizes are also available under F10 → Picture → Resolution and as `resolution` in `settings.ini`. `LARP_NATIVE_OUTPUT` and `LARP_NATIVE_SIZE` take precedence, in that order. | - |
| `LARP_UPSCALER` | unset: DLSS where ready, else FSR where ready, else the title's own | `off`, `dlss`, `fsr`, `dittosr` (or `0`..`3`, in that order) | - | Manifest | What answers the title's upscaler (wins over `settings.ini`). `off`/`0` leaves the title's own upscaler unhooked. | - |
| `LARP_UPSCALER_SCALE` | `performance` (`0.5`) | `native`, `ultra quality`, `quality`, `balanced`, `performance`, `ultra performance`, or `0.33` .. `1.0` | - | Manifest | Render size while DLSS, FSR or DittoSR upscales, each side as a part of the output's: `native` 1, `ultra quality` 0.77, `quality` 0.667, `balanced` 0.58, `performance` 0.5, `ultra performance` 0.333 (any case). Neither side is rendered at more than 4096 pixels, the most the title's lighting reaches: `native` at 5120x1440 renders 4096x1152. Wins over `upscaler_mode` in `settings.ini` (the `F10` row is then fixed). A value it cannot read is warned about in the log and not used. | - |

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_DLSS_JITTER` | 0 | - | - | Manifest | not described yet | - |
| `LARP_DLSS_LOG` | unset (off) | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | - | Manifest | When on, include NVIDIA NGX library log messages in `play.log` at info level (also works in ordinary release builds). | - |
| `LARP_DLSS_PATH` | unset (`dlss\` beside `larp.exe` if present; the launchers set `bin\dlss`) | `<folder>` | - | Manifest | The model folder: where NGX looks for DLSS's models (`nvngx_dlss.dll`, and `nvngx_dlssg.dll` for DLSS frame generation) after `larp.exe`'s own folder. Also one of the folders Streamline is looked for in (`LARP_STREAMLINE_DIR`). When Streamline is used, this folder is also passed to Streamline as a plugin/NGX search path, so `nvngx_dlss.dll` can stay here rather than being copied into the Streamline folder (#1080, #1250). | - |
| `LARP_DLSS_PRESET` | `M` | `A`..`O` (or `0`..`15`; `0` is NGX's default) | - | Manifest | The DLSS model preset asked of NGX (its render-preset hint), e.g. `K`, `L` or `M` for the transformer models (with a recent `nvngx_dlss.dll`). NVIDIA's SDK header marks `A`..`I`, `N` and `O` as removed, deprecated or reverting to the DLL's default, so `J`..`M` are the useful ones. Applies to every quality mode (DLAA to Ultra Performance). Read once at startup, so a change needs a restart. Unset or blank asks `M`; any other value (an unknown letter, a negative number, a number above `15`) also asks `M`, with one warning in the log naming the value. | - |
| `LARP_FSR_AUTO_EXPOSURE` | title / FSR default | `0`, `off`, `false`, `no` to disable | - | Manifest | Experimental AMD FSR-only override: clears `FFX_UPSCALE_ENABLE_AUTO_EXPOSURE` when creating the FSR context. Unset preserves the title's flags. Ignored by DLSS and DittoSR. | - |
| `LARP_FSR_PATH` | unset (`fsr\` beside `larp.exe`) | `<folder>` | - | Manifest | Folder holding FSR's `amd_fidelityfx_loader_dx12.dll` for AMD FSR upscaling/frame generation. Unset with no `fsr\` folder beside `larp.exe`, FSR is unavailable. | - |
| `LARP_FSR_PRE_EXPOSURE` | title default | positive finite float (e.g. `0.25`) | - | Manifest | Experimental AMD FSR-only override for `DispatchUpscale::pre_exposure`. Invalid, zero, negative, NaN and infinite values are ignored. Ignored by DLSS and DittoSR. | - |
| `LARP_REFLEX` | `on` | `off`, `on`, `boost` | - | Manifest | NVIDIA Reflex low-latency mode: the driver starts each frame's game tick as late as the card can take the frame; `boost` also holds the card at its highest clock. (Distinct from `LARP_REFLEX_SLEEP` below.) | - |
| `LARP_RR_PROBE_DIR` | - | - | - | Manifest | not described yet | - |
| `LARP_RR_SOURCES` | `1,glass` | `1` / `camera` / `hit` / `glass`, or several between commas (`1,glass`) | - | Runtime | RT-SHIMMER-3: DLSS Ray Reconstruction is given the camera's matrices from the constants of the reflections' resolve 71883e40 and the hit distance from an input of their spatial filter 63381c32. With `LARP_TITLE_DENOISERS=auto` the title's reflection filters are patched out and the camera is then never noted. On, where the first source has not been seen for 4 frames, the camera is taken from the same constants as the screen probes' resolve 34fb51b8 binds them (`camera`), and the hit distance from the image the trace 6d7fe774 writes (`hit`); `1` is both. Where the first sources run, nothing changes. `glass` (not part of `1`; it brings `hit` with it): where a pixel holds a pane of glass, the distance is that of the pane's own ray, which the trace writes to an image of its own, in place of that of the surface behind the pane; 0 where the pane's ray met nothing. The depth and normals given beside it stay those of the surface behind. On or off, the log says what the evaluation is given each time that changes (at most 12 lines). | Less leaf flutter and sharper textures in the n115 bundle |

### Picture option

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_FG_BACKEND` | `ngx` | `ngx`, `streamline` (`sl`) | - | Manifest | Backend of DLSS frame generation. `ngx` is larp's own path (Windows and Wine alike). `streamline` is opt-in: NVIDIA Streamline (`sl.interposer.dll` + `sl.dlss_g`/`sl.reflex`/`sl.pcl`/`sl.common`, `nvngx_dlssg.dll`) is loaded before the device, the direct queue and swap chain are made through its proxies, and DLSS-G generates and paces frames at each present; Reflex then goes through Streamline. Without it, nothing of Streamline is loaded (except when it is picked for `LARP_MFG_UNLOCKER`, see there; setting this variable, to `ngx` too, always wins over that pick). Anything missing: a warning and the plain present. | - |
| `LARP_RR_CAMERA` | - | - | - | Manifest | not described yet | - |
| `LARP_RR_CAMERA_FIND` | off | `1` / `on` | - | Runtime | RR-INPUTS diagnostic: at calls 1800, 1801, 4800 and 4801 of DLSS Ray Reconstruction the log names the programs translated before the call whose constants held this frame's camera. Searches every constant view of those frames once, so they hitch; no picture is changed. Runtime only. | - |
| `LARP_RR_CAMERA_NOW` | off | `1` / `on` | - | Runtime | RR-INPUTS: the camera DLSS Ray Reconstruction is given. It is read as the title's reflection resolve is translated, which is mostly after the call of the same frame, so without the switch the camera is the one of the frame before. On, it is also taken from the constants of 15 compute programs that bind the same camera and are translated earlier in the frame, and the call takes the one that holds its own jitter and has its field of view, planes and way of the depth; where none does it stays as it was. A program whose camera was not the resolve's three times or more, and in over one of 50 cases, is not asked again. Every 600 calls the log says how often each happened, and how often the camera taken was the one the resolve then read ("WERE NOT" must be 0). Runtime only. | - |
| `LARP_RR_GBUFFER` | built-in | `<spec>` / `none` | - | Manifest | Override G-buffer MRT layout (`pass:...`) or set `LARP_RR_PROBE=&lt;frames&gt;` to dump MRT bindings. | - |
| `LARP_RR_HIT` | `1` | `0`, `1` | - | Runtime | Enables `SpecularHitDistance` input for Ray Reconstruction (`0` disables it). | - |
| `LARP_RR_HIT_FAR` | off | `1` / `on` | - | Runtime | RR-INPUTS: the hit distance DLSS Ray Reconstruction is given where there is none. The title stores -1 both where a reflection ray met nothing and where no ray was sent, and we hand over 0 for both, which says that the reflected thing touches the surface. NVIDIA's guide (3.4.9) asks for 65504 on sky pixels. On, 65504 stands where the trace 6d7fe774 sent a ray that met nothing (bit 31 of the ray's word set and bit 29 not, the trace's own test), for panes too with `LARP_RR_SOURCES=glass`, and where the G-buffer holds no surface; 0 stays where no ray was sent. Needs a hit distance of `LARP_RR_SOURCES`. One line in the log says CHANGED or NOTHING CHANGED. Changes no shader of the title's and is not part of the warm manifest's identity. | - |
| `LARP_RR_HIT_RAY` | off | `1` / `on` | - | Runtime | RR-INPUTS: which image DLSS Ray Reconstruction is given as the hit distance while the title's reflection filters run (`LARP_TITLE_DENOISERS=1`). Off, it is the one their spatial filter 63381c32 reads at +0xe0, which by the filter's own arithmetic is the depth of the surface and no hit distance. On, it is the one it reads at +0x40, which the trace 6d7fe774 writes: how far each reflection ray went. Without the filters the trace's image is given either way (`LARP_RR_SOURCES=hit`). `LARP_RR_HIT_FAR` reaches the opaque surfaces only with the trace's image. One line in the log says CHANGED. Changes no shader and is not part of the warm manifest's identity. | - |
| `LARP_RR_JITTER_PHASES` | `0` | `<n>` (`1`..`1024`), `0` / `off` | - | Runtime | The least number of jitter positions the title is told a cycle has while DLSS Ray Reconstruction evaluates. Off, the count is FidelityFX's (8 times the ratio of pixel areas: 8 at native size, 18 at quality, 23 at balanced, 32 at performance); NVIDIA's Ray Reconstruction guide asks for 32 or more, so `32` lengthens the cycle of the modes above performance and leaves the others as they are. DLSS Super Resolution and FSR keep FidelityFX's count. Read once at startup; one line in the log says when a cycle was lengthened. Changes no shader and is not part of the warm manifest's identity. | - |
| `LARP_RR_PRESET` | `f` | `default`, `d`, `e`, `f` | - | Runtime | DLSS Ray Reconstruction render preset (`Preset F` second-gen transformer by default). | - |
| `LARP_RR_PROJECTION` | off | `title` / `1` | - | Runtime | RR-INPUTS: the view-to-clip matrix DLSS Ray Reconstruction is given. Off, it is made from the field of view and planes of the title's upscaler dispatch and the aspect of the render size, which at 2288 x 960 for 3440 x 1440 makes its horizontal scale 0.23 % too large. On, it is the title's own, from the constants the camera is read from (`LARP_RR_SOURCES=camera` or the title's own denoisers), without the frame's jitter; ours stays where there is no camera, and, with the title's aspect, while its field of view is not the dispatch's (a zoom). Every 600 dispatches a line says how many frames old the camera was, by the jitter it holds. The log line (CHANGED or NOTHING CHANGED) names both matrices' planes. Changes no shader and is not part of the warm manifest's identity. | - |
| `LARP_RR_REACTIVE` | `1` | `0`, `1`, `alternate` | - | Runtime | Generates a synthetic HDR emissive reactive mask (`R8_UNORM`) for `DLSS.Input.Bias.Current.Color.Mask` (`0` disables it). Diagnostic: `alternate` has 128 presents with the mask and 128 without in turn (each turn is logged). With `LARP_RR_HIT` and `LARP_RR_PRESET` not part of the warm manifest's identity. | 2026-12-20, r127 +0.01 ±0.03 ms |
| `LARP_RR_TRANSLATION` | `1` | `0`, `1` | - | Manifest | Includes camera translation in `WorldToViewMatrix` for Ray Reconstruction (`0` uses rotation only). | - |
| `LARP_SLFG_NO_CAMERA` | `0` | `0`, `1` | - | Manifest | Streamline backend only. `1` gives DLSS-G identity clip-to-clip transforms and a camera at the origin instead of the title's camera, as v1.2.5 to v1.3.0-rc.1 did (#590). For comparing only: with it, a driven car's bumper and wheels can flicker in generated frames (#3838). The log's `Streamline: the first frame with depth and motion vectors tagged` line says `camera=true` when the title's camera is used. | - |
| `LARP_SL_BUFFERS` | `4` | `2..8` | - | Manifest | Back buffers of the swap chain while Streamline owns it (Streamline backend only). | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_FG_COMPUTE` | off | `1` to enable | - | Runtime | DLSS's frame generation (NGX's evaluations, `LARP_FG_BACKEND=ngx`) is recorded into a compute list and run on the host's compute queue beside the next frame's graphics work, instead of on the graphics queue behind it. Needs `LARP_ASYNC_COMPUTE=1` (the host's second queue as a compute queue) and `LARP_PRESENT_QUEUE=1` (the generated pictures shown on the present queue); where one is missing, with `LARP_PRESENT_QUEUE=fallback`, with Streamline's backend, or while FSR, MVFG or DittoSR generates, the generation stays on the graphics queue and one log line says `LARP_FG_COMPUTE=1 could not act:` with the reason. The copies of the title's picture stay on the graphics queue; that list also copies the frame's depth and motion vectors for the compute queue, and the graphics queue's work after the next present waits for the generation. The frame that makes NGX's feature generates on the graphics queue. Three generations in a row that fail on the compute queue give it up for the run (one error line), back to the graphics queue. With this variable or `LARP_PRESENT_QUEUE` set to any value (also `0`) a line `frame generation, last 10.0 s:` is logged every ten seconds while frame generation is on: how many of the title's frames were generated to on which queue, the card's time in a generation there (two timestamps in the list), the real and generated pictures shown, and how long after the title's present the first generated picture was made; `LARP_FG_COMPUTE=0` gives a run on the graphics queue the same line to compare. Unset: nothing of it is made, counted or logged. Ported from vfrcp's fork (`c3f5316`); here the compute list reads copies of depth and motion vectors of its own and a held colour without the interface, where the original reads the title's. | - |
| `LARP_FG_PACE_MADE` | on | `0`, `off`, `false`, `no` to disable | - | Manifest | Frame generation paces the shown frames from when the GPU has made the first generated one, not from the title's present. Before, the generated frame reached the screen a generation's GPU time late while the title's own frame kept its slot, so the gaps alternated short and long (judder at an even frame count). `0` restores the old timing. | - |
| `LARP_REFLEX_SLEEP` | 1 | `0`, `off`, `false`, `no` to disable | - | Manifest | Controls whether `reflex::tick_begin()` calls the driver's pre-tick Reflex CPU sleep. Setting `0` skips only the pre-tick sleep while keeping Streamline Reflex and PCL frame markers active for DLSS Frame Generation. Not a free throughput switch: skipping the pre-tick sleep can keep ~1 additional frame queued on the host, trading input-to-photon latency for copy/graphics queue overlap (observed under Linux Proton / vkd3d-proton; native Windows untested). | Disabling cost 1 to 4 ms on the measured PC |
| `LARP_RR_FINITE` | `0` | `0`, `1` | - | Runtime | RT-WAVE: DLSS Ray Reconstruction is given a copy of the title's colour in which a texel whose red, green or blue is NaN or infinite is 0, and a negative channel is 0 (-0 too); every other value is the same to the bit. A value that is no number would otherwise stay in its history and spread. The log says `CHANGED` once, then every 10 s (every second with `LARP_FINITE_COUNT`) how many texels were put to 0, as `rr colour guard (put to 0)`; `NOTHING CHANGED` and why where the colour's format does not fit the copy (RGBA16F, R11G11B10F do). Costs one full-size pass and an RGBA16F image of the colour's size. Off, the title's own image is handed over. Runtime only. | - |
| `LARP_RR_LEAN` | off | `1` / `pass` / `bind` / `alternate` | - | Runtime | UPSCALER-TIME-2: our own preparation for DLSS Ray Reconstruction without the work nobody reads; what its evaluation is given stays the same, bit for bit. `pass`: the conversion pass does not clear and move a hit distance texture in a frame without a hit distance (nor the bias mask's in one without the mask), fetches the normals' texel once and not twice, and uses its descriptor heap again once its list has run. `bind`: at every change of render targets, targets that cannot be the G-buffer by their count or formats are left at once (processor only). `1` is both. `alternate` measures: `bind` always, `pass` in turns of 128 presents with and without, which `LARP_CARD_TIMES_UPSCALER=1` sums apart. Changes no shader of the title's and is not part of the warm manifest's identity. | 2026-12-20, r126 −0.01 ±0.05 ms |
| `LARP_RR_QUEUE` | `graphics` | `graphics`, `compute`, `alt` | rr_queue | Runtime | Needs `LARP_ASYNC_COMPUTE=1`. `compute`: Ray Reconstruction's evaluation is recorded into a compute list and run on the host's compute queue; the graphics queue waits for it, so the picture is the same and nothing runs beside it. Frame generation, a feature just made, `LARP_CAPTURE` and the frame graph keep it on the graphics queue; the `RR queue` line counts each reason. `alt`: both in turn, for measuring (`LARP_SWITCH_PHASES`). Live: the control port's `set_switch rr_queue`. | - |
| `LARP_SL_HUDLESS` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Upstream #136 (1498da69). Streamline backend only (`LARP_FG_BACKEND=streamline`). The title's picture before its interface is drawn a second time, as the window's picture is, and tagged for DLSS-G as the HUD-less colour, so the minimap, prompts and text are not moved along with the scene in generated frames. Costs one more full-screen draw a present and a ring of `LARP_SL_BUFFERS` + 1 window-sized textures. `LARP_FG_HUDLESS=0` switches it off too. Log: `Streamline: HUD-less source kind bare=Copy&#124;Scene&#124;Whole`, `Streamline: the frame without the interface tagged`. | - |
| `LARP_SL_UI` | on, with `LARP_SL_HUDLESS=1` alone | `0`/`off`/`false`/`no` to disable | - | Runtime | Upstream #136. Where the interface is a plane of its own it is drawn alone too and tagged as DLSS-G's UI colour and alpha; after 8 presents in a row with it DLSS-G is asked to lay it over the frames it generates. Not while the layer's panel shows. Log: `Streamline: the interface alone tagged`, `the interface laid over the generated frames again recompose=true`. | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_FG_COMPUTE_PROBE` | off | `1` to enable | - | Runtime | Larp-perf, needs `LARP_ASYNC_COMPUTE=1`: once, at the 600th generated frame, NGX's frame generation is recorded a second time into a compute list (a texture of its own) and run on the compute queue; the log says whether NGX records into such a list, whether it closes and whether the card runs it. Ported from vfrcp `423e81a`. | - |
| `LARP_FG_HUDLESS` | on | `0`, `off`, `false`, `no` to disable | - | Manifest | Frame generation excludes the title's interface (DLSS-G `HUDLess` / FSR `HUDLessColor`) by capturing the frame before the UI composite. Set to `0` only if that capture misbehaves; frame generation then works as before it existed. | - |
| `LARP_RR_PROBE` | - | - | - | Manifest | not described yet | - |

## Graphics and submission

### Player setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_NO_TEARING` | unset (off) | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | - | Manifest | Disables `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` and `DXGI_PRESENT_ALLOW_TEARING` even when the OS/driver supports them. Use when focused borderless/direct-flip presentation shows a tear band; leave unset when relying on VRR. Does not change the frame-rate cap. | - |

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_AFTERMATH_PATH` | - | - | - | Manifest | not described yet | - |
| `LARP_ASYNC_COMPUTE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Run compute work on a separate queue where supported. Decides only with `LARP_NATIVE_COMPUTE_QUEUE=0`, which is on by default. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_BORDERLESS_COMPOSED` | 0 | - | - | Manifest | not described yet | - |
| `LARP_BORDERLESS_EXACT` | 0 | - | - | Manifest | not described yet | - |
| `LARP_BUILD` | - | - | - | Manifest | not described yet | - |
| `LARP_COMPUTE_LIST_REUSE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Reuse command lists for compute work. | - |
| `LARP_DEEP_BARRIERS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Three narrowings on top of Loom (DropItLikeItsHot 1.4.1 b01eee1d2, on by default there). (1) With `LARP_BARRIER_COALESCE` or `LARP_SYNC_AFTER_COMPUTE`: a buffered global entry that another buffered one covers is left out. (2) With `LARP_SYNC_AFTER_COMPUTE`: a texture entry into GENERIC_READ right before a dispatch, whose SyncAfter names shading stages and the copy stage the host adds, waits for compute and copy only; its graphics read is owed before the next work that is not a dispatch. (3) Alone: a title texture entry from a read-only access to a read-only access in the same host layout is left out, and SyncBefore of an entry leaving a render target or depth write is narrowed to the render-target or depth stage. Restart required. Counted on the 30-s line `barriers: Loom per frame`. | - |
| `LARP_DEFER_LISTS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | `1`: list calls only write their arguments down and threads of larp's own translate them (the title's render workers stop waiting inside translation; needs idle cores). `auto`: tries threads of larp's own and the title's in turn while the title runs (1 s each, 6 pairs, every 60 s) and keeps the one with shorter, more even frames, without hitches. **Experimental** (larpcity/larp#3863): `auto` becomes the default only once testers' A/Bs confirm it never loses, DRED-on soaks show no device removal on an NVIDIA and an AMD card, and the writes to tables 32 and 33 outside a rewrite are locked or shown harmless; if not promoted within two releases, the deferral is removed. | 2026-12-13 review, saved 1.7 to 2.05 ms at 6,500 to 7,500 draws. |
| `LARP_DESC_SLOTS` | 0 | - | - | Manifest | Manage descriptor slots for pending requests. | - |
| `LARP_DESC_SLOTS_WAIT_MS` | - | - | - | Manifest | not described yet | - |
| `LARP_DIRTY_SPANS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Track ranges of bytes that have changed. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_DITTOSR_PATH` | `dittosr\` beside `larp.exe` | `<folder>` | - | Manifest | Folder holding DittoSR's `amd_fidelityfx_dx12.dll` (and its `dittosr.ini`): the upscaler `dittosr` and the frame generator `ditto` in the `F10` menu. DittoSR's frame generation is given the frame without the interface and the interface is put back over its frames unmoved (off with `LARP_FG_HUDLESS=0`). | - |
| `LARP_DRAW_LEAN` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Borrow draw arguments and signatures during recording. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_DXCACHE_WARM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Map the NVIDIA driver shader cache at startup on native Windows. | 2026-12-19, r68w moved the driver cache open to startup after a 3.6 s freeze in play. |
| `LARP_EXPERIMENTAL_VIRTUAL_HUD` | - | - | - | Manifest | not described yet | - |
| `LARP_FILL_BATCH` | 0 | - | - | Manifest | Group fill operations at list close. | - |
| `LARP_FRAME_GRAPH_DIR` | - | - | - | Runtime | not described yet | - |
| `LARP_FRAME_GRAPH_EVERY` | - | - | - | Runtime | not described yet | - |
| `LARP_FRAME_GRAPH_FRAMES` | - | - | - | Runtime | not described yet | - |
| `LARP_GRAPH_DEFER_PICKS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Resolve sampled shader accesses on the frame graph writer thread. | - |
| `LARP_HOST_NVIDIA` | unset (`false`) | `1`/`on`/`true`, `0`/unset | - | Manifest | Manual CLI-only override for offline `larp translate` (e.g. testing `LARP_HOST_MAX_WAVE=32` with `LARP_HOST_FLOAT=1` without a live GPU). Not a runtime GPU-detection substitute; `larp-gpu` always checks DXGI `VendorId == 0x10de`. | - |
| `LARP_JITTER_CYCLE` | off | `<n>` (`1`..`1024`) / `watch` | - | Runtime | RT-SHIMMER-2: the count of jitter places the title is told a cycle has, where DLSS answers its FidelityFX queries (an FSR context is answered by FSR). FidelityFX's count is 18 at quality, which shares only 2 with the title's own sampling orders of 8, 16 and 32 frames; `8` or `16` come back together with them every 8 or 16 frames. Overrides `LARP_RR_JITTER_PHASES`. The title asks the count once, at its start, and makes each frame's place itself, so the count holds for a whole run and there are no turns within one. The proof is the jitter in the upscaler's dispatch: after 64, 512 and 2304 dispatches (then again from the start) the log says after how many dispatches it repeats, `CHANGED` when that is the count told, `NOTHING CHANGED` when it is the count without the switch, with the last jitter, its present and which of Halton's places it is, and once the cycle's places in order. If the series broke (a load), the repeat is that since the break, said with the dispatch it begins at. Acts at true native too (the count without the switch is 8 there). `watch` tells the title what it is told without the switch and only logs. Off, every answer is as it was. Changes no shader and is not part of the warm manifest's identity. | - |
| `LARP_KEEP_WORLD_LOAD` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Keep pipelines through the world loading phase. | - |
| `LARP_LANGUAGE` | `auto` (OS UI) | `auto`, `en`, `de`, `fr`, `es`, `it`, `pl`, `pt-BR`, `ru`, `tr`, `zh-CN`, `zh-TW` | - | Manifest | UI/overlay/CLI language (also switchable live in the `F10` menu or via `--lang`). | - |
| `LARP_LEAVE_OUT` | unset | `<hash1>,<hash2>` (optional `0x` prefix) | - | Manifest | Comma-separated 16-hex-char shader hashes whose pipelines should be skipped. Invalid non-empty entries are ignored and logged. | - |
| `LARP_LIST7_DIRECT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Use the command list's enhanced barrier interface directly. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_LIST_STAMP_WARM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Prepare command list timestamp storage before Tracy attaches. | - |
| `LARP_MFG_UNLOCKER_DLL` | unset | `<path>` | - | Manifest | Explicit path to an external MFG Unlocker DLL (`winmm.dll` or `MFGUnlocker.dll`). Setting this alone enables loading even without `LARP_MFG_UNLOCKER=1` and warns if the path is missing. | - |
| `LARP_NARROW_BARRIERS` | `all` | `0`, `groups`, `place`, `groups,place` (`,` or `+`; `1`/`all` = both) | - | Runtime | Narrower waits where the title's own records say less is meant (restart required; the values are the sub-modes of VIctory's `VICTORY_NARROW_BARRIERS` that Larp does not already have). `groups`: a buffer entry of the title's `Barrier` call that sits between two reads (no write, no any-access, no no-access) is not passed to the host. `place`: the waits before and after a title copy on the card (`copy_owned`) are buffer barriers on the copy's two buffers instead of global barriers on all earlier work; a copy within one buffer, or of a buffer other resources alias (alias pool, fed heap), keeps its global waits. Port from VIctory/Mangrove (GPL-3.0), after Darner's `DARNER_NARROW_BARRIERS` and trustno1 #799. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_NATIVE_COMPUTE_RT` | `1` | unset or `1`: on; `0` turns it off | - | Runtime | With `LARP_NATIVE_COMPUTE_QUEUE` on (inert at `0`): the compute list larp records its ray-tracing builds into stays on the compute queue, beside the graphics queue's draws. On: default since 21 Dec, measured -0.59 ms native RR off, with `LARP_NATIVE_COMPUTE_QUEUE`'s set. Restart required. | 2026-12-21, as one set (22.12 to 21.53 ms, native, RR off) |
| `LARP_OFFLINE_DIR` | - | - | - | Manifest | not described yet | - |
| `LARP_OFFLINE_OUT` | - | - | - | Manifest | not described yet | - |
| `LARP_OPT_COPY_BATCH` | on | `0`/`off` to disable (takes effect on restart) | - | Runtime | Unifies disjoint `pieces_send` + `small_send` + `heapfeed` copies into one `copy_send`, sorts/coalesces contiguous copies, and orders overlapping runs on one `ID3D12GraphicsCommandList7` with a `COPY_DEST` global enhanced barrier. | - |
| `LARP_PAGER_BACKOFF` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Wait before retrying refused memory requests. | - |
| `LARP_PC_HEAP_KEEP` | 0 | - | - | Runtime | Limit the number of empty heaps retained for each host memory type. | - |
| `LARP_PLACE_MOVE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Move eligible buffers between memory pools as card usage changes. | - |
| `LARP_PROBE_FRAME_WORD` | `cycle8` | `cycle4` / `cycle8` / `cycle16` / `long` / `scramble` / `freeze` / `alternate` / `alternate-cycle8` | - | Runtime | RT-CYCLE: the title's screen-probe programs ActivateProbes, ActivateRays and EvaluateRayRequests hash a frame word (+0x28 of a constant view, 0 to 31 in turn) into each probe's place and rays. With this on, these three programs alone read a copy of the view, taken on the card, with the word changed there: `cycleN` counts 0 to N-1, an order the probes' history of 16 frames holds whole (see `LARP_PROBE_HISTORY`); `long` puts a count of frames and `scramble` a hash of it in its bytes 1 and 2 (the low byte stays the title's). Diagnostics: `freeze` makes the word 0 in every frame; `alternate` is the positive control, 128 frames of `freeze` and 128 of a random word in turn; `alternate-cycle8` has 128 frames of the title's word and 128 of `cycle8` in turn (each turn is logged). The log says once, from a read back, that a probe program was given a changed word (`CHANGED`), or that none was within 600 presents (`NOTHING CHANGED`). Title memory and every other program's constants stay as they are; changes no shader and is not part of the warm manifest's identity. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_PROBE_HISTORY` | `full` | `full` / `floor` / `floor:<1-16>` / `alternate` / `turns` | - | Runtime | RT-CYCLE: the screen probes' temporal resolve 34fb51b8 weighs its history of up to 16 frames by three terms of the bent cones' visibility: the fourth power of a confidence kept per tile of 8 x 8 pixels (has the visibility changed since the last frame; made by 117143a2, spread by 3811b073), the same test for the pixel alone, and a slope that leaves sheltered pixels fewer frames whether anything changed or not. `full` gives the resolve alone a copy of its constants, changed on the card, in which the float at +0xdc is 0, its own way to leave the three out. `floor:&lt;n&gt;` (`floor` is 8) changes two floats instead, the slope (+0x208) in the resolve's copy and the weight of the last spreading step (+0x20c) in the tile pass's, so that the tile confidence and the slope together never leave less than `n` of 16 frames; the pixel's own test stays whole. In every mode the probes' responsiveness (their test of changed light) and the tests of depth, normal, material and motion stay. Diagnostics, 256 frames a turn, each turn logged: `alternate`, the title's history and `full` (with `LARP_PROBE_FRAME_WORD=alternate-cycle8` the four pairs come in turn, 128 frames each); `turns`, the title's, `floor` and `full`. `CHANGED` and `NOTHING CHANGED` lines as `LARP_PROBE_FRAME_WORD`, for each of the two programs. Changes no shader and is not part of the warm manifest's identity. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_QUEUE_FENCE_PACK` | 0 | - | - | Runtime | not described yet | - |
| `LARP_RQ_5475` | `1` | `0`, `1`, `counts` | - | Manifest | Use ray query replacements compiled with 16-bit types when available. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_RUN_NAME` | - | - | - | Runtime | not described yet | - |
| `LARP_SKIP_EMPTY_WORK` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | `1`: a title call with no work returns before its pipeline, tables, views and barriers are set: a dispatch with a zero count in a dimension, a mesh dispatch of no groups, a draw of no vertices, indices or instances, and an indirect execution whose maximum command count is 0. An indirect execution with a maximum above 0 is always recorded (its record and count buffer are in card memory). The hooks that hang on such a call's program (amortize, micromap bake, observers, census, a direct draw's occlusion-query count) do not run for it (DropItLikeItsHot 1.4.1 b01eee1d2, off by default in that fork). Restart required. Line every 30 s: `LARP_SKIP_EMPTY_WORK per frame`. | - |
| `LARP_SRV_BATCH` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STALL_S` | `20` | Whole seconds (`0`, `1`, `2`, ...; surrounding spaces ignored) | - | Runtime | Seconds without a new frame before the stall watcher logs every thread that is waiting, on what, and the state of larp's locks; logged again, with every thread's stack, at three times that. `0` turns the watcher off. A negative number or anything that is not a whole number means `20`. In every build; it does not start a new warm manifest. | - |
| `LARP_SUBMIT_AHEAD` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Run queued title submissions in order on a worker thread. | 2026-12-19, 1% low rose from 23.8 to 26.7 fps, average fell from 54.5 to 50.3 |
| `LARP_SYNC_AFTER_COMPUTE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Loom: a title barrier right before a dispatch has its shading-only SyncAfter narrowed to compute; the graphics side's wait (naming the barrier's own stages) is recorded before the next work that is not a dispatch, never on a compute list. On unless set; set, read as `LARP_COMPUTE_CHAIN`. It buffers each title barrier call until the list's next command, each still its own host call (joined only with `LARP_BARRIER_COALESCE=1`; until BARRIER-ORDER-1 it joined back-to-back calls with coalesce off too); a SyncAfter that a later buffered call links to with a SyncBefore naming no compute is not narrowed, and the owed wait goes as a call of its own ahead of a buffered call that links to the stages it stands for (per-30-s line: `kept for a link`, `ahead of a linked call`); at `0` (with coalesce off) every call is recorded at once again. With it on, `LARP_DEEP_BARRIERS=1` also brings its items (1) and (2). Restart required. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_TARGETED_UAV` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Scope synchronization to specific buffers when aliasing can be ruled out. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_WINDOW_CLAMP` | 0 | - | - | Manifest | Limit the window of buffer data copied. | - |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_ALIAS_SHARE` | auto (`1` when DXGI local budget &lt; 10 GiB, else `0`) | `0`, `off`, `false`, `no` / `1`, `on`, `true`, `yes` | - | Runtime | Controls whether host copies of the title's render-target alias pool share heap memory. Sharing saves ~1–1.5 GiB of VRAM on 8–10 GiB cards, but could cause green/red fringes where water meets objects (#5320) or green/yellow blocks in Focus on Series S (#4307). Targets discarded for shaders to read are now given zeros. Set `0` to give each alias-pool target its own memory if such artifacts still appear. | - |
| `LARP_ALIAS_SHARE_NEED` | off | `1`, `on`, `true`, `yes` | - | Runtime | On a discrete NVIDIA card with a budget from 10 GiB to under 16 GiB on native Windows, the render-target alias pool shares heap memory (as `LARP_ALIAS_SHARE=1`) when its targets would take over 25 % of the budget with memory of their own. Upstream measured about 2.5 GB saved at native 4K on a 12 GB card; not measured here. `LARP_ALIAS_SHARE` set either way decides instead. The line `alias pool: &lt;n&gt; members` says what the targets come to and whether they share. | - |
| `LARP_ALLOW_NO_RT` | off | any switch word | - | Manifest | On a GPU with no DirectX ray tracing (DXR tier 0.0), larp stops when it makes its GPU device, with `host device: unsupported GPU` (exit code 78). On starts the title anyway with host ray tracing off; expect stalls or a crash in 3D scenes. Tier 1.0 GPUs run without it, with a warning (host ray tracing needs 1.1). It does not get past the earlier stop for a GPU with no `SV_Barycentrics` or no mesh shaders, which has the same exit code and no override. | - |
| `LARP_AMD_GLASS_PREPASS` | `0` | `0`, `1` | - | Manifest | Keeps breakable-glass shader `cad3ecfdcdcf2a7d` on AMD GPUs when `1` (skipped by default on AMD to prevent `amdxc64` crash). | - |
| `LARP_D3D12_BACKGROUND` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Allow the graphics driver to perform background work where supported. | 2026-12-19, GPU waits for CPU fell from 1.27 to 0.51 ms per frame |
| `LARP_DIRECT_CBV_RING` | 0 | - | - | Runtime | Use a ring for directly bound constant buffers. | - |
| `LARP_DIRECT_PAD_TAIL` | 0 | - | - | Runtime | Pad the end of directly bound buffers. | - |
| `LARP_HOST_RAM_FLOOR_MB` | `768` | `<MiB>`, `0` | - | Manifest | Least free physical RAM (MiB) for making a new card-side shadow copy; below it copies stay on the host instead. `0` = off. Uploads that return host memory are never gated. | - |
| `LARP_KEPT_MIPS_MB` | one twenty-fourth of the card's target, bounded between 128 and 512 MiB | `<MiB>` | - | Runtime | Overrides the ceiling for unused mip textures. `0` disables the cache. The card's budget can still cause earlier eviction. A smaller cache may reread textures when an area is revisited. | - |
| `LARP_OFFLINE_THREADS` | - | - | - | Manifest | not described yet | - |
| `LARP_OPT_RECORD_PRIORITY` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Windows only, ported from upstream larp #6004. `1`/`on` raises the threads that reset the title's command lists (with `LARP_DEFER_LISTS`, the title's threads that write the lists down, never our replaying threads) to `THREAD_PRIORITY_HIGHEST` (normally `NORMAL`; the title's job threads run at `HIGHEST`) and restores each thread's previous priority when the setting no longer asks. Threads already at `HIGHEST` or above are never touched, nothing is lowered, never `TIME_CRITICAL`. `ab` switches at every frame-rate log line for a one-run A/B (the line says which way its frames ran); a thread follows at its next list reset, so `ab` segments are not perfectly clean. With `LARP_CORES=fast` (default) every title thread shares the better cores, which is where recording threads queue behind job threads. Log: `perf: title recording threads at HIGHEST priority` when set, then one `recording threads: a thread that records the title's lists raised to HIGHEST` per thread. Runtime-only. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_PACK_COPIES` | `1` on an AMD card whose memory budget is under 10 GB on Windows, `0` elsewhere (also under Wine/Proton, where it was not measured) | `0`, `1` | - | Manifest | Host copies of up to 192 KiB are placed four to a heap of 256 KiB of the card's memory, made new (zeroed) for them, instead of each in a committed buffer: buffer objects' copies, and copies of memory the GPU owns that the shared owned-copy heaps do not take. The AMD driver gives each committed buffer at least 256 KiB, so a copy of 64 KiB took four times its size (measured on an 8 GB RX 6600 XT: about 430 MB less of the card's memory in use). If a heap cannot be made the copy is a committed buffer as before. `0` makes every copy a committed buffer; `1` packs them on any card. | - |
| `LARP_ROOT_CONSTANTS_FIRST` | - | - | - | Manifest | not described yet | - |
| `LARP_ROOT_DENY_UNUSED` | - | - | - | Manifest | not described yet | - |
| `LARP_SCRATCH_KEEP_MB` | 0 | MiB | - | Runtime | Set the limit in MiB for scratch space kept by a command list. | - |
| `LARP_WINE_NO_SPARSE` | `1` under Wine, `0` elsewhere | `0`, `1` | - | Manifest | No reserved (tiled) buffers: ray tracing structure memory, the positions pool and streamed geometry buffers are made whole. Works around an NVIDIA driver GPU VA mapping failure under Proton + vkd3d-proton (`intermapRegisterDmaMapping: Failed to insert new mapping node`) that took the whole PC down. `0` = keep reserved buffers. | - |
| `LARP_WORKER_STACK_MB` | `64` under Wine, Rust default elsewhere | `0`, `<1..1024>` | - | Runtime | Stack size of the pipeline worker threads. Under Wine, vkd3d-proton's DXIL to SPIR-V translation can recurse past the 2 MiB default. Reserved, not committed. `0` = Rust default (2 MiB). | - |

### Picture option

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_AMORTIZE` | empty | `fog`, `gi`, `world`, `cloudshadow` joined by `;`, or groups `N:<hash16>+<hash16>` | - | Runtime | Listed compute programs of the title run on every second frame only (`cloudshadow`: every third), the frames between keep the last result: fog gathers (`fog`), global light (`gi`), only the part of it kept in the world (`world`), the clouds' shadow map (`cloudshadow`). Changes the picture slightly (light lags a frame). A program whose results are read back or not fully seen always runs; the log counts every case. Restart required. | - |
| `LARP_AMORTIZE_PHASES` | empty | seconds | - | Runtime | Measuring: `LARP_AMORTIZE` alternates off and on every so many seconds, off first. Restart required. | - |
| `LARP_AO_LAYER` | off | as `LARP_GATHER_LAYER` | - | Runtime | RT-SHIMMER-2: the same for the bent-cone ambient occlusion 117143a2, which takes its blue-noise layer from +0x28 of its own constant view. Its alternation has turns of 256 frames, so with both switches alternating the four pairs come in turn, 128 frames each. | - |
| `LARP_ASYNC_PIPELINES` | `off` | `off`/`0`, `once`, `1`/`repeat` | - | Runtime | Opt-in (port of upstream #2673). After the render phases are built and 120 gameplay frames (&gt;=500 draws/window) have rendered, pending non-lasting graphics pipelines build on the background workers instead of stalling the asking thread. `once` skips only the first pending use per pipeline then waits (bounded); `1`/`repeat` allows repeated skips while pending. lasting pipelines (compute, skin-bake, lighting/LUT caches) and the first world load always wait. A menu/loading screen (3 consecutive &lt;500-draw windows) resets the gate. Off = today's synchronous wait. | - |
| `LARP_COMPOSITE_NOISE` | `0` (off) | `0`, `freeze`, `freeze-alt`, `+<n>-alt`, `stamp` | - | Manifest | RT-CYCLE diagnostic, launch: the final composite (`7c649c422f6208e4`, `PS_Composite`) dithers the picture from a 64 x 64 x 32 texture array at the pixel's x & 63, y & 63 and layer frame & 31 (the frame the dword at 0x5f0 of its raw view). `freeze` runs its `dither-freeze/` build (layer 0 always), `+&lt;n&gt;-alt` its `dither-plus&lt;n&gt;-alt/` build (the layer of frame + n while bit 7 of the frame word is set; built for 4 and 16), `freeze-alt` likewise layer 0 in every second 128 frames. `stamp` runs its `dither-stamp/` build: the dither as today, and the frame word written into the picture as a clock: the top row of 8 x 8 cells at the top left, 24 across, cell i white where bit i is set. Built only with `LARP_NOISE_DIAG_BUILDS=1` at build time; never a default. | - |
| `LARP_CVV` | `0` (`off`) | `0`, `1`, `off`, `on` | - | Manifest | Opt-in NVIDIA NVAPI CPU-Visible VRAM (CVV) for NVIDIA GPUs with Resizable BAR / expanded BAR1 (&gt; 256 MiB) when D3D12 `GPU_UPLOAD` is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50; also toggleable in `F10` -&gt; `nvapi_cvv`, applies on next start). | - |
| `LARP_DIRECT_NO_PAD` | 0 | - | - | Runtime | Skip padding of direct buffer views. Unsafe on the tested device. | 2026-12-20, device removal during drive, unsafe |
| `LARP_GATHER_LAYER` | off | `freeze` / `cycle2` .. `cycle8` / `alternate` / `alternate-cycle2` .. `-cycle8` | - | Runtime | RT-SHIMMER-2: the title's final gather (2dc364df, 940c2635) takes the layer of its 128x128x8 blue-noise volume from the three low bits of the screen probes' frame word (+0x28) and moves each pixel's place in the probe grid by it. With the upscaler's jitter of 18 places the pair of layer and place comes back only every 72 frames, which is seen as slow shimmer on edges and seams. With this on, these two programs alone read a copy of the view, changed on the card: `freeze` has layer 0 in every frame, `cycleN` the count of frames modulo N (`cycle6` comes back with 18 jitter places every 18 frames; `cycle8` is the title's own order). Diagnostics: `alternate` has 128 frames of the title's layer and 128 of `freeze` in turn, `alternate-cycleN` the same with `cycleN` (each turn is logged). `CHANGED` and `NOTHING CHANGED` lines as `LARP_PROBE_FRAME_WORD`. Changes no shader and is not part of the warm manifest's identity. | - |
| `LARP_LEVEL_BIAS` | off | `1` / `on` | - | Runtime | The console samplers' secondary level bias counts too. The title's upscaler path writes log2(render width / output width) - 1 there for every sampler, so textures get sharper. Off: only the first bias is taken. | - |
| `LARP_MVFG_OFF` | - | - | - | Manifest | not described yet | - |
| `LARP_RR` | `0` | `0`, `1` | - | Manifest | Enables DLSS Ray Reconstruction (`NGX_FEATURE_SUPER_SAMPLING_DENOISING`) in place of DLSS SR (requires HDR & `nvngx_dlssd.dll`), replacing title spatial reflection/shadow denoisers while keeping temporal history. | - |
| `LARP_SAMPLER_POINT` | off | `1` / `on` | - | Runtime | The samplers the title describes as point are point on the host. The title writes them with the console's filter 2 (anisotropic point) and a limit of 1. Off: they are filtered linearly, between texels and between levels. | - |
| `LARP_STORE_LEAVE_FIRST` | `0` | `0`, `1`, `alt` | - | Runtime | Leave the uploaded buffer copy before the first writable shader view. | 2026-12-20, −0.01 ±0.03 ms, fault not reproduced in game |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_ALLOCATOR_TRIM` | - | - | - | Runtime | not described yet | - |
| `LARP_BARRIER_COALESCE` | `0` | `0`, `1` | - | Runtime | Loom: back-to-back title barrier calls go to the host as one `Barrier` call (split on a second entry for one texture or buffer, and before a call whose SyncBefore meets a SyncAfter of the call before it: barriers of one call are taken as unordered among themselves, so joined that link would be lost; BARRIER-ORDER-1). Per-30-s line: `coalesced_calls`, `apart_calls (linked ...)`. Restart required. | - |
| `LARP_BIND_COLD_TRIM` | 0 | - | - | Manifest | Cap the amount of unused binding scratch space kept for reuse. | - |
| `LARP_BLOB_VERIFY` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Runtime | The pipeline warm-up reads and checks each kept pipeline it has not checked before and makes a damaged one again before its first draw. Off, it only looks at the file's length and the damage is found at the draw. The first start with it reads every kept pipeline; what was checked is listed in `verified-blobs-v1.bin` beside them. | - |
| `LARP_BYTEVIEW_PLAIN` | - | - | - | Runtime | not described yet | - |
| `LARP_BYTE_VIEWS` | unset (on where supported) | `0` | - | Manifest | `0` makes every buffer view by element instead of `ID3D12Device15::TryCreateShaderResourceView` byte-offset views. For bisecting `0x887A0005`. | - |
| `LARP_CARD_CONSTANTS_GROW` | 0 | - | - | Runtime | not described yet | - |
| `LARP_CARD_COPY_JOIN` | 0 | - | card_copy_join | Runtime | not described yet | 2026-12-20, r126 did not isolate an effect |
| `LARP_CARD_TIMES_EVENTS` | 0 | - | - | Runtime | not described yet | - |
| `LARP_CARD_TIMES_TRACY` | - | - | - | Runtime | not described yet | - |
| `LARP_CHUNK_COMPACT` | 0 | - | - | Runtime | Compact heaps that hold streamed geometry chunks. | - |
| `LARP_COMPILER_GUARD` | off | `1` | - | Manifest | (Ours: off unless set; upstream has it on, for AMD.) A crash of the driver's shader compiler on a pipeline worker (an access of the first pages, `amdxc64.dll`, #208) is caught: the worker is replaced, the pipeline is left out and listed in `warm-bad.txt` beside the pipeline blobs, and the next runs pass over it until the translator, the build or the driver changes. If no pipeline is made for 120 s after such a crash the run ends with a message instead of freezing. Unset or `0` = not caught. | - |
| `LARP_COMPUTE_CHAIN` | 1 | `0`, `1` | - | Runtime | Loom (Atlas Package, via DropItLikeItsHot): a title barrier inside a compute chain (since a barrier ordering all work or all shading, only compute dispatches) waits for compute work only. On unless set; set, `1`, `on`, `true`, `yes` are on and anything else (`0`) off. `LARP_COMPUTE_CHAIN_TEX` brings the chain too: with it on, `LARP_COMPUTE_CHAIN=0` alone changes nothing; set both to `0` for no chain. Restart required. Per-30-s line `barriers: Loom per frame`. | - |
| `LARP_COMPUTE_CHAIN_TEX` | 1 | `0`, `1` | - | Runtime | Loom: the chain's narrowing on texture entries in a layout compute uses too (and the chain itself). On unless set; set, read as `LARP_COMPUTE_CHAIN`. At `0` with `LARP_COMPUTE_CHAIN` on: the chain narrows global and buffer entries only and ends at any texture entry. Restart required. | - |
| `LARP_COMPUTE_ON_GRAPHICS` | off | `1`, or 16-digit program hashes joined by `,` | - | Runtime | With `LARP_NATIVE_COMPUTE_QUEUE=1`: a compute list of the title with one of these programs runs on the graphics queue, which would stand still for it anyway (`1`: the two lists every capture shows). Turns `LARP_QUEUE_TRIP_FOLD` on too. Restart required. | - |
| `LARP_DEFER_CHUNK` | - | - | - | Manifest | not described yet | - |
| `LARP_DESCRIPTION_CODE` | - | - | - | Manifest | not described yet | - |
| `LARP_DESCRIPTOR_BATCH` | 0 | - | - | Manifest | not described yet | - |
| `LARP_DESCRIPTOR_HASH` | 0 | - | - | Manifest | not described yet | - |
| `LARP_DESCRIPTOR_STRIPES` | `0` | `0`, `1`, `2` (restart required) | - | Runtime | Controls the locks that serialize writes to descriptor slots. Mode `0` and unrecognized values keep 64 locks selected by the low slot bits. Both experimental modes hash the slot and scale the lock count with heap size, starting at 64. Mode `1` caps it at 1,024 locks (64 KiB per heap). Mode `2` caps it at 16,384 (1 MiB). These modes may help when different slots contend for the same lock. Access to the same slot still serializes. See the [contention benchmark](../tools/descriptor_locks.rs). | - |
| `LARP_DIAG_CHECKS` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Runtime | With diagnostics, enable buffer hash checks, descriptor comparisons, UAV and barrier tracking (including pairs and resources), allocation counts, copy and comparison ranges, shadow snapshot and lock wait timing, buffer stack chains and missed ranges, and per-call command list timing. Read once per process. Remove the switch and enable these checks by default when profiling shows their cost is negligible. When disabled, gated check counters read zero and buffer creation chains stay empty. | - |
| `LARP_DIRECT_BUFFERS_HOST` | - | - | - | Manifest | not described yet | - |
| `LARP_DIRECT_SRV_ALIGN` | 0 | - | - | Manifest | not described yet | - |
| `LARP_EMPTY_FLIGHT_SKIP` | - | - | - | Runtime | not described yet | - |
| `LARP_ENTRY_BUSY_DIRECT` | 0 | - | - | Manifest | not described yet | - |
| `LARP_FAST_HEAP_TABLES` | on | `0`/`off` to disable (takes effect on restart) | - | Runtime | Fast-path `(list.id(), heaps)` cache check in `draw::State::heap_buffers` and `view_shifts`. | - |
| `LARP_FEED_DIRECT` | `0` | `0`, `1`, `2` | - | Runtime | The fed graphics heap in card memory the CPU maps; announced bytes written straight into it. `1`: only where no unfinished host submission may read the old bytes and no heap copy over those pages is queued; `2`: unless a heap copy over those pages is queued (relies on the title's own ordering). `0`: copies through the copy queue, as before. Read once. | - |
| `LARP_FINITE_COUNT` | off | `1` / `rr`, `<program>:<table>:<byte>`, separated by `;` | - | Runtime | RT-WAVE, diagnostic: counts on the card, over the whole image, the texels that are not finite (NaN or infinite), negative and zero. `1`: what the upscaler's evaluation is given and returns: `rr colour`, `rr depth`, `rr motion`, `rr albedo`, `rr specular`, `rr normals`, `rr hit`, `rr output` with Ray Reconstruction, `sr colour`, `sr depth`, `sr motion`, `sr output` with DLSS Super Resolution. A view is named as for `LARP_READ_PIXELS`, without a part, and is counted behind each dispatch of its program, at the level and in all slices or depths it names (the upscaler's images too). Images of whole numbers and typed depth images are refused (`NOT COUNTED`, with why). One line a second, `finite: [<LARP_ABLATE phase>] <s> s: <image> <size>, <n> passes: not finite <sum> (worst <pass>, NaN <sum>, fourth channel alone <sum>), negative <sum> (worst <pass>), zero <n> a pass, FIRST NOT FINITE at present <n>`, images separated by ` / `, a line for each phase in that second. Normals, motion and the hit distance where no ray was sent may rightly be negative. Changes no picture; costs card time, so take no speed from such a run. Runtime only. | - |
| `LARP_GUARD_HOT` | `20` under Wine, `0` elsewhere | `<ms>`, `0` | - | Manifest | A guarded memory block the title writes again within this time of its guarding stays unguarded that long and is re-copied at each refresh instead. Fewer write faults and protection changes, which are far more costly under Wine. `&lt;ms&gt;` is capped at 10 s; `0` = off; an empty value keeps the default, and so does any other text (negative, infinite, not a number), with a warning. | - |
| `LARP_HELD_TWO_WAY` | 0 | - | - | Manifest | not described yet | - |
| `LARP_INDIRECT_PLACED` | 0 | - | - | Manifest | not described yet | - |
| `LARP_INDIRECT_SPLIT` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Runtime | `1`: of the four parts an indirect dispatch of a screen-tile program is executed in (decals, reflection resolves, transmission, the final gather of indirect light), only those the title's output size can fill are executed; the others are empty indirect executions. At 3440x1440 2 of 4 (3 for the final gather), at 3840x2160 2 of 4 (4). All four where the size is not known (the title's own upscaler) and for the two programs whose size follows the scene. Off: all four, as before. Restart required. | - |
| `LARP_JOIN_SENDS` | unset (off) | `1` to enable, `0` to only count | - | Runtime | Combine compatible submissions. | - |
| `LARP_KEEP_DRAWN_PIPELINES` | `1` (on) | `0`, `off`, `false`, `no` to disable | - | Runtime | Keeps only the graphics pipelines that actual draws asked for in earlier runs (`drawn-pipelines.txt`) resident in RAM at startup to eliminate first-use hitches without requiring 64 GB RAM. Automatically pauses retention if Windows commit headroom falls below 4 GiB, and is disabled during `LARP_PRELOAD=1` runs. | - |
| `LARP_KEEP_SLOW` | off (unset) | `0`/`off`, `1`/`on` (512), or a number up to 8000 | - | Runtime | Opt-in (PIPELINE-SPEED-1). The listed graphics pipelines no draw of an earlier run asked for whose creation by the driver took longest are made right after the first set and kept resident, under the drawn pipelines' commit guard; without it each is made only for its blob (or passed over), and its first draw in play waits for the driver to load it on the drawing thread. With the switch on, the driver's time of every graphics pipeline our threads create is recorded when it is 20 ms or more (the longest per key, `slow-pipelines.txt` beside the blobs), so a first run with it only records and the next keeps the slowest. Each resident pipeline holds about 0.28 MB of the process's memory (one run's hold), 512 about 140 MB. Lines: `pipelines (LARP_KEEP_SLOW): the slowest listed pipelines ...` with `recorded`, `kept_list`, `slowest_ms`, and `... the driver's creation times are written` with `kept_resident`. Runtime-only: no pipeline or cache key changes. | - |
| `LARP_LANE_BALLAST_ALT` | off | `1` to enable | - | Runtime | With `LARP_LANE_BALLAST`: its loads off and on in turn (`LARP_SWITCH_PHASES` seconds each, with every other switch set to `alt`). Runtime only. | - |
| `LARP_LATE_MOST` | - | - | late_most | Manifest | not described yet | 2026-12-20, r126 unproven |
| `LARP_LAYER_WAIT_EXACT` | 0 | - | layer_wait_exact | Runtime | Limit queue waits to resources that may overlap earlier work. | 2026-12-20, r126 did not isolate an effect |
| `LARP_LAYER_WAIT_FRESH` | 0 | - | layer_wait_fresh | Runtime | Skip eligible queue waits for copies into textures that have never been shown. | 2026-12-20, r126 +0.13 ±0.10 ms, inconclusive |
| `LARP_LAZY_SPARE` | 0 | - | - | Manifest | not described yet | - |
| `LARP_LIST_LEAN` | off | `1` to enable | - | Runtime | Larp-perf: the empty at a list's end skips root slots no bind of the list used, a bind takes whether a view is a texture's from what its making found, and finished small lists give their allocators back with the pool's lock let go. Log at start: `lean lists (LARP_LIST_LEAN=1)`. Runtime only. vfrcp/Larp-vfrcp `acf8bd5`'s unswitched part (larpcity #3072, part of #3570). | - |
| `LARP_LOCK_RANGES` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Upstream #529 (cf6a63f2): when the title closes a write or no-overwrite lock on a buffer whose card copy the CPU fills (the write-combined heap's taken buffers, and the buffer objects `LARP_DIRTY_SPANS` leaves), only the bytes the lock covered go up, not all of the buffer. Closes of one buffer in a row share one piece of upload memory and go up as up to 16 ranges. All of it still goes up at the first upload, after a discard lock, where two locks were open, after a read of title memory that failed, or where the range is no whole dwords. What the title writes outside its locks no longer comes along. Log at 1, then 1024, 2048... closes: `LARP_LOCK_RANGES: write locks' closes sent by their range (running total) closes=N sent=B not_sent=B`. | - |
| `LARP_MEMORY_ORPHANS` | `0` | `0`, `1` | - | Manifest | Experimental (#468): releases the host copies of buffers the game has freed that only the address table of memory-reading shaders still holds, once idle for 8 frames, instead of keeping them until all 1,023 numbers are in use. Not yet checked in play; the `memory:` lines in the log (once a minute) show what it lets go. | - |
| `LARP_NOTE_BUFFERS` | 0 | - | - | Manifest | not described yet | - |
| `LARP_NVIDIA_SHADOW_REPLACE` | `auto` | `auto`, `1`/`o3`, `od`, `0` | - | Manifest | Controls `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) on Windows NVIDIA. `auto` uses `-O3` on Ada/Ampere/Turing (`#1201`) and selects the `nvidia-od` `-Od` sidecar on Blackwell `616.00..620.99` to avoid `ptxas` OOM (`#249`/`#1215`); `1`/`o3` forces `-O3`, `od` forces `-Od`, `0` skips the replacement. | - |
| `LARP_ONE_QUEUE` | - | - | - | Manifest | not described yet | - |
| `LARP_OPT_FENCE_WAIT` | on | `0`/`off` to disable (takes effect on restart) | - | Runtime | Detours the title's busy-wait fence wait (`+0x4FB0AD0`, build 1.0.2.1 BLAKE3 `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`) to a 64-iteration spin followed by `WaitOnAddress` (1 ms timeout), woken by `WakeByAddressAll` in `fence::set`. Falls back to the original wait on null `obj`/`desc`, non-zero descriptor `context`, custom comparator, null or unaligned fence address, or `u64::MAX`; skipped on other builds. | - |
| `LARP_OPT_LIST_REUSE` | on | `0`/`off` to disable (takes effect on restart) | - | Runtime | Skips redundant `HostList::clear()` in `HostList::reset()` on already-released lists, guards empty `own_back()`, and batches `SPARE_STATES`/`IDLE` locks in `list::recycle()`. | - |
| `LARP_OPT_RELEASE_HELD` | on | `0`/`off` to disable (takes effect on restart) | - | Runtime | Skips contending on `RELEASING` during speculative `queue::release_held` calls (`try_lock` + `RECHECK` handoff), and drops completed release-only COM uploads/shadows on a bounded low-priority `larp-reaper` thread. | - |
| `LARP_OPT_SKIP_UNTOUCHED_LISTS` | - | - | - | Runtime | not described yet | - |
| `LARP_OPT_VIEW_MIRROR` | on | `0`/`off` to disable (takes effect on restart) | - | Runtime | Skips redundant `null_for` D3D12 calls via per-slot `null_kind`, shadows `strides` to avoid no-op WC GPU memory flushes, and uses a lock-free `is_buffer` bitset in `HostHeap::note_buffer` (on top of the striped `HostHeap::made`). | - |
| `LARP_OVERLAP_PICKS` | unset | a file | - | Runtime | For `LARP_OVERLAP_PROBE`: lines of a program's hash and `none`, `draw` or `lane`: whether its picks from the view heap are one for a whole draw or differ by lane. Without it, or for a program not in it, a program that picks counts as `lane`. | - |
| `LARP_OWNERLESS_VIEWS` | `1048576` | `<n>`, `0` | - | Manifest | How many view-table entries with no resource to free them are kept. A placed view that no longer fits a shape record becomes one, and nothing else frees it: about 15,000 a second once the shapes are full, 16.7 GB after 70 minutes, and the frame time doubles. `0` keeps them all, as before. The oldest past the cap are dropped. A slot still naming a dropped entry reads as no view until the title writes that slot again. Every five minutes the log has a `views' table:` line with the shapes used, these entries kept, and how many placed views found the shapes full since the last line; a warning marks when the shapes first fill and when the cap is first reached. | - |
| `LARP_P9_6D7FE774` | 0 | - | - | Manifest | Use the P9 implementation of shader 6d7fe7745ab9c6d8. | - |
| `LARP_PIECES_PENDING` | 0 | - | - | Manifest | not described yet | - |
| `LARP_PLACE_GATE` | four fifths | - | - | Manifest | Select the memory threshold for moving buffers onto the card. | - |
| `LARP_PRESENT_QUEUE` | off | `1` to enable, `fallback` | - | Runtime | The swap chain is made on a queue of its own (not with `LARP_FG_BACKEND=streamline`: the log says so and presents stay on the graphics queue). On the graphics queue, a frame generation picture is copied and presented behind the title's next frame's work wherever the GPU is the bottleneck, so the generated picture and the title's own reach the screen almost together and a long gap follows: the counters say 2x but motion looks like the base frame rate. On its own queue each picture waits only for the list that made it, and frame generation shows a frame's pictures at even steps of the title's frame time from when the first generated one is made (`LARP_FG_PACE_MADE` does not apply there). The title's own picture, drawn on the graphics queue, goes into a texture of the queue's own and is copied into the swap chain's buffer there (native Windows lets only the swap chain's queue write its buffers). `fallback` keeps the swap chain on its own queue but runs frame generation's lists on the graphics queue (into that texture), with the old timing, as when frame generation's fence for the present queue cannot be made (to test that path). Unset or `0`: the graphics queue and the timing as before, and nothing of it is made. Ported from vfrcp's fork (`e859086`, upstream #4297 by nikitronick-crypto after larpcity/larp#1232 by janvitos), where it is on by default with an NVIDIA card; here it is off until a game run has shown it. | - |
| `LARP_QUERY_POOL` | 0 | - | - | Manifest | not described yet | - |
| `LARP_QUEUE_TRIP_FOLD` | off | `1` to enable | - | Runtime | With `LARP_NATIVE_COMPUTE_QUEUE=1`: the graphics queue does not wait for a signal of the compute queue with no work of that queue behind it. Restart required. | - |
| `LARP_RAW_LIST_PIN` | 0 | - | - | Manifest | not described yet | - |
| `LARP_REFUSAL_PARK` | unset (off) | `1`, `on`, `true`, `yes` | - | Runtime | With `LARP_PAGER_BACKOFF=1`: once the streamed pool is full, a thread refused a streamed load more than 16 times in a row yields its core before asking again. `1` makes it park instead, for up to 1 ms or until memory is given back (the behaviour from #5963). A park lasts a whole OS timer tick (about 15.6 ms on Windows), so on the title's frame thread it can freeze play for seconds while the pool stays full. Runtime-only; does not change any cache. | - |
| `LARP_REKEEP_DRAWN` | off (unset) | `0`/`off`, `1`/`on` | - | Runtime | Opt-in (PIPELINE-SPEED-1). A pipeline a draw of an earlier run asked for (or the quad mask variant of one) that is made during the menu's hold while memory reads low (the drawn pipelines' commit guard, or `LARP_CPU_HELP_MEM`'s low mark) is not kept, and its first draw in play then waits for it to be made again. With the switch, when the hold is about to end and memory no longer reads low, those pipelines are queued again and the hold goes on until they are made, now kept under the same commit guard; at most twice, and not while memory still reads low. Lines: `pipelines (LARP_REKEEP_DRAWN): drawn pipelines let go while memory read low are queued again` with `queued`, and at the hold's end `the pipelines draws of earlier runs asked for, at the hold's end` with `not_resident`. Off, one line says how many were let go (`unkept_for_low_memory`) when any was, and the hold ends as before. Runtime-only: no pipeline or cache key changes. | - |
| `LARP_RETIRE_BUCKETS` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Runtime | `1`: host objects let go while a submission may still use them wait in one bucket per submission number instead of one list that every finished submission takes whole and splits under its lock; a drain takes only the finished buckets. Objects then leave in submission order (the list: arrival order). Processor side only (DropItLikeItsHot 1.4.1 b01eee1d2, off by default there too). Restart required. Line every 30 s: `host retirement buckets`. | - |
| `LARP_REWRITE_DIR` | unset (off) | `<folder>`; unset, empty or `0` off | - | Manifest | Load replacement shader programs from this folder. | - |
| `LARP_SAFECOPY_TAIL` | 0 | - | - | Manifest | not described yet | - |
| `LARP_SCHED_CENSUS` | - | - | - | Manifest | not described yet | - |
| `LARP_SCRATCH_TAKE` | 0 | - | - | Runtime | not described yet | - |
| `LARP_SEAM_SEAL` | 0 | - | - | Runtime | Close eligible layer command lists so they can be submitted together. | Gaps shorter by 1.2 ms with signal folding, pacing neutral |
| `LARP_SENDPREP` | `0` (off) | `0`, `1` | - | Runtime | Split preparation of heavy submissions into independent groups. | - |
| `LARP_SENDS_SIGNAL_FOLD` | 0 | - | - | Runtime | Use the graphics submission signal for eligible preceding sends. | Gaps shorter by 1.2 ms with seam sealing, pacing neutral |
| `LARP_SEND_AS_PREPARED_MAX_INFLIGHT` | - | - | - | Manifest | not described yet | - |
| `LARP_SEND_EARLY` | off | `1` to enable | - | Runtime | CARD-GAPS, acts only with `LARP_DEFER_LISTS=1` (or `auto`): a graphics submission normally waits until ALL its lists are translated. With the switch, when the next list is not translated yet and the card has at most one unfinished submission left on the graphics queue, the lists before it are submitted at once, then the rest (at most three parts ahead, each of at least three 3 KiB chunks of calls; later ones only when the card has nothing left). Order kept; each part is a submission of its own, as two calls of the title's would be. While the card has work, nothing is split. Not for compute queues, a submission naming a list twice, or `LARP_GPU_TIMING`. Log at start (first graphics submission): `a graphics submission's finished lists go to a card running dry`; with the frame report: `sent early (LARP_SEND_EARLY) per frame: ...`. Runtime only. Source: `crates/larp-gpu/src/sendearly.rs`. | - |
| `LARP_SENT_MASK` | 0 | - | - | Manifest | not described yet | - |
| `LARP_SKIP_SUPERSEDED` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Upstream #528 (94f0f1fb): in the send of the title's texture updates ahead of a submission, a copy into a mip level that a later copy of the same send writes again is not recorded. Each such copy is of the whole level, so the texture ends with the same bytes. Does nothing while `LARP_CPU_HELP_CARD` is on, which leaves out copies by another rule. Log when some were left out (the first time, then each doubling from 1024): `LARP_SKIP_SUPERSEDED: texture copies a later one of the same send writes again, left out (running total) copies=N`. | - |
| `LARP_SMALL_PRESCREEN` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Upstream #527 (46c28d2d): a small texture is asked of the device on 4 KiB placement only where its largest level takes at most 16 tiles of 4 KiB by D3D12's rule; today every texture up to 128 KiB is asked and the answer looked at. Saves a driver call for each texture that is refused; a format the rule's table does not list stays on 64 KiB. Log at 1, then 256, 512...: `LARP_SMALL_PRESCREEN: small textures not asked on 4 KiB (running total) textures=N`. | - |
| `LARP_SPEC` | unset (off) | `hash+hash...`, `0` | - | Manifest | DC-SPEC-1: a variant of each listed program (8 to 16 digits of its hash) with the root constants folded in that 64 draws of a pipeline all had alike; every draw checks them, and the first that differs goes back to the program for good. The log says every 100 frames what became of the draws. | - |
| `LARP_SRV_UNCHANGED` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STAGED_MEMO` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STATE_DEDUP` | `0` | `0`, `1`, `alt` | - | Runtime | A set of what the host list has already is left out, for the kinds that are not filtered by value anyway: render targets, vertex and index buffers. `alt`: off and on in turn, for measuring (`LARP_SWITCH_PHASES`). Restart required. | - |
| `LARP_TABLE_RAW_SRV` | 0 | - | - | Manifest | not described yet | - |
| `LARP_TAKEN_GAP` | 0 | - | - | Manifest | not described yet | - |
| `LARP_TEXTURE_AT_CACHE` | `0` (off) | `1`, `on`, `true`, `yes` to enable | - | Manifest | Caches up to 16,384 canonicalized `(address, desc)` lookups per thread in `resource::texture_at`. Repeated hits avoid the `PLACED_TEXTURES` mutex at a cost of up to ~1 MiB per recording thread. Tested on RTX 5090 under Linux (Proton / vkd3d-proton) and native Windows D3D12. The Windows run showed no consistent 1% low improvement in a GPU-bound scene. [Windows measurements](https://github.com/gamingwithhomie/larp/pull/1279#issuecomment-7464163000) | - |
| `LARP_THIN_EMPTY` | 0 | - | - | Manifest | not described yet | - |
| `LARP_TRANSIENT_TABLE_CACHE` | 0 | - | - | Manifest | not described yet | - |
| `LARP_TRIM_FETCH` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Upstream #419 (67e46a35): the PC memory the pieces of card copies are fetched to is let go once it stood unused for 5 s (2 s with under 2 GiB of PC memory free) and nothing is outstanding. Without the switch it stays as large as the run's largest fetch. Log: `card fetch memory: LARP_TRIM_FETCH=1 let the idle buffer go bytes=N`. | - |
| `LARP_TWIN_COPY_SKIP` | off | `1` to enable | - | Runtime | Skip redundant depth twin transfers for matching ranges until intervening work or discard. Runtime only. | - |
| `LARP_TWIN_SKIP` | 0 | - | - | Runtime | not described yet | - |
| `LARP_VARIANT_NO_WAIT` | on (default since 2026-12-13, user decision) | `1`, `0` | - | Runtime | On unless set; set, only `1` is on and `0` (or any other value) is off. A draw never waits for an optional variant of its pipeline (the 64/64 mesh form of `LARP_MESH_REPACK_K1`, the mesh split, `LARP_SPEC`): the variant's shader is translated on a thread of its own (`larp-variants`), its pipeline made by the workers, and the draw uses the program's own pipeline until both are done (one `optional variant: bound` line each, with the time it took). The mesh record checks run with their caches unlocked, so draws of other buffers do not wait behind one, and an answer read while the buffer changed is not kept. Off (`0`, the default before 2026-12-13): the variant is translated and compiled on the draw thread like a required pipeline (44 s in one run), with its map locked. | - |
| `LARP_WRITERS` | 0 | - | - | Manifest | not described yet | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_ABLATE` | unset | `<file>` | - | Runtime | Measuring, wrong picture: groups of the title's programs (`&lt;name&gt;: &lt;hash&gt; &lt;hash&gt; ...`, one group a line) are left out of the frame in turn, with everything in between, so one parked run tells what each is worth. A group whose name begins with `clip ` is drawn without pixels, with `one ` without pixels and with one mesh group or triangle a draw and one thread group a dispatch, with `issue ` with all of its state set and no work at all in its draws and dispatches (what is left is the cost of issuing them); direct and indirect ones alike. One whose name begins with `rest ` stays out behind its phase too, to the next `rest ` group or the end of the round. Programs that write lists, counts or arguments may only be cut or left out together with all that read them. The log says each change. Restart required. | - |
| `LARP_ABLATE_PHASES` | `12` | seconds | - | Runtime | Length of a phase of `LARP_ABLATE`. Restart required. | - |
| `LARP_AFTERMATH` | - | - | - | Manifest | not described yet | - |
| `LARP_ALIAS_POOL_DUMP` | 0 | - | - | Manifest | not described yet | - |
| `LARP_ASK_WHY` | - | - | - | Manifest | not described yet | - |
| `LARP_BARRIER_PROBE` | - | - | barrier_probe | Runtime | not described yet | - |
| `LARP_BURST_LOGS` | 0 | - | - | Manifest | Group repeated log messages. | - |
| `LARP_CAPTURE_FRAMES` | - | - | - | Runtime | not described yet | - |
| `LARP_CAPTURE_MEM_MB` | `768` | `<n>` | - | Runtime | The most memory the pictures taken and not yet written may hold, with every `LARP_CAPTURE_SIZE` but `half`; a frame past it is dropped, said in the log (`FRAME DROPPED`) and in `frames.txt`. | - |
| `LARP_CAPTURE_SIZE` | `half` | `half`, `average`, `full`, `<x>,<y>,<w>,<h>[;<x>,<y>,<w>,<h>]` | - | Runtime | With `LARP_CAPTURE=&lt;folder&gt;`: what is saved of a frame. `half`: every other pixel of every other row, as always; fine detail that moves over that grid blinks in these pictures and not on the screen, so judge shimmer under a moving camera from the other sizes. `average`: half size, the mean of 2 x 2. `full`: every pixel. Parts in pixels of the frame: every pixel of each, saved as `frame-&lt;n&gt;-c1.png`, `-c2`, ... All but `half` also write `frames.txt`: present, milliseconds, the jitter of the upscaler's last dispatch (x, y), `saved` or `dropped`. | - |
| `LARP_CAPTURE_WORLD_EVERY` | - | - | - | Manifest | not described yet | - |
| `LARP_CARD_CLOCK` | off | `1` to enable | - | Runtime | CARD-GAPS, a log line only, no timestamps and no work on the card: with each frame report, `card clock (LARP_CARD_CLOCK) per frame: graphics queue empty ...`: how long the graphics queue had nothing to run, how much of that in stretches of 0.5 ms or more, and what the submitting thread did meanwhile (waited for lists being translated; prepared or sent; nothing given by the title), the time both host queues were empty or both ran, and each queue's time at a wait for the other. Runtime only. Source: `crates/larp-gpu/src/dryclock.rs`. | - |
| `LARP_CARD_TIMES` | unset (off) | `0`, `1`, `live` | card_times | Runtime | `1` records GPU timestamps and logs time by kind of work in `play.log`; `live` starts off and follows the control port's `set_switch card_times`. The timestamps can increase frame time. Leave this unset when measuring normal FPS. See the [frame-report guide](../tools/frame-report/README.md) for comparing captures. | - |
| `LARP_CARD_TIMES_ALL` | - | - | - | Runtime | not described yet | - |
| `LARP_CARD_TIMES_CLASSES` | 0 | - | - | Runtime | not described yet | - |
| `LARP_CARD_TIMES_GAP_FRAMES` | 0 | - | - | Runtime | not described yet | - |
| `LARP_CARD_TIMES_TOP` | - | - | - | Runtime | not described yet | - |
| `LARP_CARD_TIMES_UPSCALER` | off | `1` to enable | - | Runtime | UPSCALER-TIME-1: GPU timestamps around each part of the answer to the title's upscaler dispatch, and one log line every ten seconds with the mean and the longest of each: ours (the inputs made readable, the guides for Ray Reconstruction, the sharpening, frame generation's copies) and NVIDIA's (a feature made, Ray Reconstruction or Super Resolution evaluated). Needs no `LARP_CARD_TIMES` and costs about seven timestamps a frame; with both set the parts are names in that report too, where the guides otherwise count to the title's dispatch before them. | - |
| `LARP_D3D12_DRED` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Manifest | Device-removed data: on a device removal the log names the command each list stopped at and the faulting GPU address. Small CPU cost. | - |
| `LARP_D3D12_GBV` | 0 | - | - | Manifest | Enable GPU-based validation. | - |
| `LARP_DRAW_COUNTS` | off | hash prefixes (8 hex digits or more), joined by `+`; or a file of groups as `LARP_ABLATE` takes | - | Runtime | DRAW-TIME-1: counts what each mesh draw of the named programs ran on the card, indirect draws included: its mesh groups and its pixels (those behind the early depth test), in a statistics query of its own. One line per pipeline (`draw counts`) and one for all of them about every five seconds; with a file one line per group instead: draws, those without a group, those without a pixel, groups. At most 8,192 draws a command list. One present in `LARP_DRAW_COUNTS_EVERY` (default 20) is counted. No draw changes; the query costs a little time, so leave it unset when measuring speed. | - |
| `LARP_DRAW_COUNTS_EVERY` | - | - | - | Runtime | not described yet | - |
| `LARP_DUMP_DRAW_BYTES` | - | - | - | Manifest | not described yet | - |
| `LARP_DUMP_TARGETS` | unset | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Runtime | With diagnostics and `LARP_CAPTURE=&lt;folder&gt;`, dump targets on demand (F7 or a file named `now`) and log operations for listed frames. Set `1` to dump targets for all listed frames. Set `0` to keep screenshots and skip target, cell, byte and operation dumps even on demand. | - |
| `LARP_FORM_ALT` | unset (off) | a plan file | form_alt | Manifest | FORM-ALT-1, for measuring: a second form of listed shader programs, made by a child process of this executable with one translator switch changed, changed over in play by the control port's `set_switch form_alt` (`prepare`, then `own`, a set's name, `spec` or `off`; `state` says how far it is). The plan's lines are `@list = hash+hash` and `name &#124; LARP_SWITCH=value &#124; @list+hash+compute` (a stage: every program of it the scene binds). Costs memory for the second pipelines (said in the log), and some minutes of half the cores for `prepare`. No kept translation or key changes. | - |
| `LARP_FORM_ALT_MAX` | `600` | a number | - | Manifest | The most second pipelines `LARP_FORM_ALT` makes, dealt out to its sets in turn. | - |
| `LARP_FRAME_GRAPH` | 0 | - | - | Runtime | Record dependencies between frame operations. | - |
| `LARP_FRAME_GRAPH_MIN_SEGMENTS` | - | - | - | Runtime | not described yet | - |
| `LARP_FRAME_GRAPH_PICKS_ASYNC` | 0 | - | - | Runtime | not described yet | - |
| `LARP_GPU_TIMING` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Manifest | `1` turns late submission off, in every build: each submission is sent to the card, waited for and copied back before the next one is prepared, which is slower but keeps the title and the card in step (for telling whether a fault needs late submission). In a diagnostics build each list is also run and timed on its own, and slow ones are logged with their commands. `0` and the other off words leave late submission on. | - |
| `LARP_HITCH_LINE_MS` | `50` | `<ms>`, `0` to disable | - | Runtime | One `hitch:` line for a frame whose time between presents passes this (at most 50): the texture drain, texture making, mip levels, pipeline, read, remap, lock and copy-queue waits, tile-mapping calls, the submit worker's lateness, the wait at present, pictures read back (a frame of `LARP_CAPTURE`), and the PC's and the card's memory. With `LARP_SUBMIT_AHEAD=1` the line ends with `the submit thread's time by the clock`: what that thread did with the frame by cause (they add up to the frame), what the lateness of all calls behind it was made of, and how long the card had unfinished work; the same as a mean every 5 s: `submit thread, a frame over N frames, ms`. `0` also stops that account. At most 4 lines a second; the ones left out are counted in the next. | - |
| `LARP_HOSTMEM_INFO` | 0 | - | - | Runtime | Include host memory accounting in the normal information log. | - |
| `LARP_JOIN_SENDS_CLOCK` | unset (off) | `1` to enable | - | Runtime | DRAW-TIME, only with `LARP_JOIN_SENDS=1`, which alone joins nothing: the card clock's own signal behind every send of ours sends what is held. With this the clock's signal is owed while lists are held and given right behind the call that takes them; its value rises with the signal, so no thread waits for one whose lists are held. Buffers go back to the common state only at the end of a call, not between the lists of one, so a list is followed by another in its call only if every texture it wrote is left by a barrier of its own (texture uploads, mip handles' copies, uploads into texture objects that were all taken to the copy layout and back); behind any other list the call ends, as before. Log at start: `the card's clock signals behind joined sends`; positive control: `host queue calls per frame` then shows fewer calls than sends. Not yet run in the game. | - |
| `LARP_KEPT_CHECK` | 0 | - | - | Manifest | not described yet | - |
| `LARP_KERNEL_READS` | 0 | - | - | Manifest | not described yet | - |
| `LARP_LAZY_CARD_CLOCK` | 0 | - | - | Runtime | Start the GPU clock only when the overlay requests it. | - |
| `LARP_LOG_MEMORY_MAP` | `0` (off) | `0`, `1` (any switch word) | - | Runtime | Opt-in diagnostic switch. At `1`, the once-a-minute background `larp-memory-line` thread walks the process address space with `VirtualQuery` and `K32QueryWorkingSetEx` (in 512-page / 2 MiB batches, never on the presenting or a title thread) and logs committed and resident MB per owner bucket (streamed arena, write-combined heap, title reservations, images, mapped files, stacks, other private) plus the walk duration. A walk that stops before the end of the address space says so and gives its figures as the part walked, not as totals. The other minute lines after the memory line (`disk and paging`, `system paging`, `commit by owner`, `heaps and arena`) are always written and are not switched by this. Not measured: whether the walk delays page faults on other threads while it runs, so leave it off when measuring frame times. Excluded from the warm pipeline manifest via the `LARP_LOG_` runtime-only prefix (`Cache: NONE`). Kept opt-in while investigating process commit attribution; remove or fold into a general memory-diagnostics mode once process commit attribution is settled. | - |
| `LARP_LOG_VIEWS` | off | `<program>[,<program>...]` (prefixes of hashes, 4 to 16 hex digits) | - | Runtime | RT-SHIMMER-2, diagnostic: for each named compute program, at its first 3 compute binds, one log line for every texture among the table entries it reads: root parameter and byte offset in the table (`+800` is entry 25), shader or unordered view, the title's texture and view as it describes them (format, dimension, component mapping), and the host texture (size, levels, format) and the host view made of it with its format's name and how a program reads it (`UINT`: a word's bits are kept; `FLOAT`: a gather returns zero for a denormal pattern and another NaN for a NaN pattern, measured by `card_probe_of_replacement_forms`). After those binds only an entry whose line changed is said (64 a program). A named program with no compute bind in the first 20,000 compute binds is said once as `NOTHING logged yet`. Runtime only (`crate::logviews`, `descriptor::host::texture_facts`): no shader, pipeline, bind or slot changes; the lines follow the slot maker's own format rule, whose counters count these looks too while the switch is on. | - |
| `LARP_NAME_OBJECTS` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Manifest | Names the host's D3D12 objects, for a report taken outside larp such as NVIDIA Nsight's crash-dump monitor (under vkd3d-proton the names reach the driver only with `debug_utils` in `VKD3D_CONFIG`). `LARP_D3D12_DRED` names them too. | - |
| `LARP_OFFLINE_COUNT` | - | - | - | Manifest | not described yet | - |
| `LARP_OFFLINE_DUMP` | - | - | - | Manifest | not described yet | - |
| `LARP_OFFLINE_DUMP_EACH` | - | - | - | Manifest | not described yet | - |
| `LARP_OVERLAP_PROBE` | off | `1` to enable | - | Runtime | Larp-perf, needs `LARP_CARD_TIMES=1` (or `live`, then while the control port has `card_times` on): every three seconds, for 150 ms, one `overlap list:` line per host list with what it touches, the earlier lists it meets (and why) and the card's time for its runs of work; to work out how much of the title's compute could run beside graphics. Ported from vfrcp `64477df`. When the card has run a window, one `overlap forward:` line says how many ms of a frame's lighting block could run beside the next frame's first lists: as it is, with second copies of textures (how many, and their MB), and then as if the picks from the view heap were named (a list that picks counts as reading all the other writes), with what is in the way by cause; and how far those lists may pass the rest of the frame. One `overlap forward list:` line for each list of the block, then one for each thing carried over (`carries`: memory or a texture the next frame's first lists read by name, with the list that wrote it and the list that reads it; the first 24). | - |
| `LARP_PACE_COUNT` | `0` | `0`, `1` | - | Runtime | Measuring: every 5 s the log says, per frame, the signals given to the card and why they remain, the time of the copy fence's poll under the submission lock, the timed sleeps while a list's translation is waited for (the title's threads told apart), and the waits at the heap pass gate. Runtime only. | - |
| `LARP_PICK_SEEN_DIR` | `pickseen` in the capture or data folder | a folder | - | Runtime | Where the rows of `LARP_PICK_SEEN` go: `pickseen-NN.tsv`, the last 8 intervals, and `pickseen-all.tsv`, the whole run so far. Runtime only. | - |
| `LARP_PICK_SEEN_EVERY` | `120` | presents | - | Runtime | How often the map is read and cleared: an interval of `LARP_PICK_SEEN`. Runtime only. | - |
| `LARP_PIX` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Manifest | Loads Microsoft PIX's capture libraries (`WinPixGpuCapturer.dll` and `WinPixTimingCapturer.dll` of the newest version under `%ProgramFiles%\Microsoft PIX`) before the device is made, so PIX can attach to the running process. Compiled pipelines kept on disk are kept apart from those of runs without it. | - |
| `LARP_PIX_MARKERS` | auto (forwards when PIX is attached via `LARP_PIX` or PIX launch, off otherwise) | `0`, `off`, `false`, `no`, `1`, `on`, `true`, `yes`, `log`, `all` (case and surrounding whitespace ignored; unknown values warn and fall back to default) | - | Manifest | Controls decoding and forwarding of Xbox `SetMarker`/`BeginEvent`/`EndEvent`/`InsertGpuMarker` calls to the host D3D12 list/queue. When unset or empty, `LARP_PIX` (or launching under PIX with `WinPixGpuCapturer.dll` / `WinPixTimingCapturer.dll` attached) forwards markers by default. `1`/`on`/`true`/`yes` forces forwarding without PIX attached (useful for RenderDoc/Nsight or manual profiling), `log` logs marker names via `tracing` without forwarding, `all` both forwards and logs, and `0`/`off`/`false`/`no` disables decoding and forwarding even when PIX is attached. Single-atomic check in release builds when off. | - |
| `LARP_PREP_TIMES` | off | `1` to enable | - | Runtime | Larp-perf: a log line beside the frame line with the CPU time of each stage of the layer's submissions, per frame; the copies stage (`small and heap copies`) is split into `of the copies: heap merge` and `of the copies: recording` (vfrcp 5b6e709). Log at start: `a submission's time by stage (LARP_PREP_TIMES=1)`. Runtime only. | - |
| `LARP_PROBE_WORDS` | off | `1` / `on` | - | Runtime | RT-CYCLE diagnostic: reads back from the card, and logs beside what title memory holds there, the constant words of the title's screen-probe and irradiance-cache programs: ActivateProbes, ActivateRays, EvaluateRayRequests and the final gather 2dc364df (+0x28, the frame word, and +0x144), the irradiance cache GatherVBuffer b58eb3ca (+0xc0, three floats), the screen probes' temporal resolve 34fb51b8 (+0x10, +0x14, the render size; +0x28; +0x84, +0x88, the history caps). One `probe words:` line per program per present, in presents 0-63 of every 256, and lines for the copies and shaders that write the screen probes' block. Adds a small copy on the card before those dispatches; changes nothing a shader reads; not part of the warm manifest's identity. | - |
| `LARP_READ_PIXELS` | unset | `<program>:<table>:<byte>@x,y,w,h`, `...@@x,y,w,h`, `<program>:<table>:<byte>=<b>,<b>`, `<program>:<table>:<byte>#<first>,<count>`, `...##<first>,<count>`, separated by `;` | - | Runtime | Diagnostic, with `LARP_CAPTURE=&lt;folder&gt;`, while a run of frames asked for with the capture key or a file named `now` is recorded: copies a part (at most 512 x 512) of an image a compute program writes, as the program left it (`@@`: as it found it too), or of one it only reads (said in its line; no depth image), constant words it reads, and dwords of a buffer view it reads or writes (`#0,0`: the whole view, at most 262,144; `##`: before the dispatch too). `program`: the first 8 digits of its hash or more; `table`: the console user-data dword that names the table (`5` for `{s5, 0}`); `byte`: the view's place in the table. Writes `frame-&lt;n&gt;-&lt;item&gt;-&lt;program&gt;-&lt;byte&gt;-after-&lt;k&gt;.bin` (rows of raw texels, no gaps, or raw dwords) and `pixels.txt`: size, format, level and slice of each, the words, `NOT DISPATCHED` for a program that did not run, and why a view could not be read. `n` is the recorded frame the card finished it for; the first frame of a run is left out. An indirect dispatch without groups counts as dispatched; `@@` then shows that nothing changed. Changes no shader, constant or picture; the recorded frames wait for the card, so take no speed from such a run. Runtime only. `rr-hit:0:0@x,y,w,h` is the hit distance DLSS Ray Reconstruction is given, in pixels of the render size. | - |
| `LARP_RECORD` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_BACKLOG_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_CHUNK_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_CONSTANTS` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RECORD_COPIES` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_CROP` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_DEPTH` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_FIRST` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_FLASH` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RECORD_POOL_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_RECORD_RING_MB` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RECORD_SIDE` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RECORD_TOGGLE_GB` | - | - | - | Manifest | not described yet | - |
| `LARP_SAMPLER_LOG` | off | `1` / `on` | - | Runtime | Diagnostic: the log names every slot of the title's shader-visible sampler heap with its filters, address modes, levels, biases, anisotropy and comparison, again when one changes. Runtime only. | - |
| `LARP_SCHED_SMS` | - | - | - | Manifest | not described yet | - |
| `LARP_SCRATCH_COUNT` | `0` | `0`, `1` | - | Runtime | Measuring: the log says how many bytes a frame each part of the layer writes into the lists' scratch memory, which crosses the bus. Restart required. | - |
| `LARP_SESSION_WATCH` | on | `0`, `off`, `false`, `no` to disable | - | Runtime | Writes a `session watch` line to `play.log` once a minute: the world's frame rate and GPU wait beside the run's best minute, and the layer's memory by pool with the change since the last line; a warning when the GPU wait steps to several times the best minute's, with what changed since the last good minute; and a summary across each scene break (a load, menu or cut to black). | - |
| `LARP_SKIP_PIPELINES` | - | - | - | Manifest | not described yet | - |
| `LARP_SLOWDOWN_WATCH` | - | - | - | Manifest | not described yet | - |
| `LARP_SPEC_CENSUS` | - | - | - | Manifest | not described yet | - |
| `LARP_STALL_WATCH` | 0 | - | - | Manifest | Collect thread diagnostics when presentation stalls. | - |
| `LARP_STALL_WATCH_DUMPS` | - | - | - | Runtime | Limit how many diagnostic dumps a stall produces. | - |
| `LARP_STALL_WATCH_PLANT` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STALL_WATCH_PLANT_LOCK` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STALL_WATCH_PLANT_MEMORY` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STALL_WATCH_PLANT_PIPELINE` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STALL_WATCH_PRESENT_MS` | - | - | - | Runtime | Set how long a present can take before triggering a stall report. | - |
| `LARP_STATE_COUNT` | `0` | `0`, `1` | - | Runtime | Measuring: the log says how many sets of each kind of state (pipeline, root signature, root arguments, vertex and index buffers, targets, ...) a frame records for draws and for dispatches, and in brackets how many of them the list had already, how many only bring back what it had before a loss, how many root arguments follow another root signature, how many pipelines have the code and state of the one before under another host object, and how many `LARP_STATE_DEDUP` left out; then the indirect draws by kind. With `LARP_ABLATE` one report for each phase. Restart required. | - |
| `LARP_SUBMIT_INDEX_QPC` | 0 | - | - | Runtime | not described yet | - |
| `LARP_SWITCH_PHASES` | `12` | seconds | - | Runtime | Measuring: the barrier switches set to `alt` go off and on in turn every so many seconds, all together, off first; the log says each change. Restart required. | - |
| `LARP_WATCH_PICKS` | - | - | - | Manifest | not described yet | - |
| `LARP_WCHEAP_FINAL_CHECK` | - | - | - | Manifest | not described yet | - |

### Test only

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_AMORTIZE_DIR` | - | - | - | - | not described yet | - |
| `LARP_CAPTURE_WORLD` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | - | With `LARP_CAPTURE=&lt;folder&gt;` (presented frames saved as PNG files): also saves every 16th frame until the first frame of 500 draws or more, then the 2nd, 6th, 30th and 80th frame after it and every 8th (`LARP_CAPTURE_WORLD_EVERY=&lt;n&gt;`: every nth). | - |
| `LARP_CULLCOUNT_CARD` | - | - | - | - | not described yet | - |
| `LARP_DEFER_WAKE` | 0 | - | - | - | not described yet | - |
| `LARP_LIST_BENCH_DIR` | - | - | - | - | not described yet | - |
| `LARP_LIST_BENCH_MODE` | - | - | - | - | not described yet | - |
| `LARP_LOWS_CACHE` | - | - | - | - | not described yet | - |
| `LARP_METER_TEST_UNCREATED_CHILD` | - | - | - | - | not described yet | - |
| `LARP_OFFLINE_ARM` | - | - | - | - | not described yet | - |
| `LARP_OFFLINE_ARMS` | - | - | - | - | not described yet | - |
| `LARP_OFFLINE_HALF` | - | - | - | - | not described yet | - |
| `LARP_OFFLINE_LABEL` | - | - | - | - | not described yet | - |
| `LARP_OFFLINE_START_AT` | - | - | - | - | not described yet | - |
| `LARP_SCHED_NARROW` | - | - | - | - | not described yet | - |
| `LARP_SWITCH_TEST_EXPECT` | - | - | - | - | not described yet | - |
| `LARP_SWITCH_TEST_EXPECT_DRED` | - | - | - | - | not described yet | - |
| `LARP_SWITCH_TEST_EXPECT_NAMES` | - | - | - | - | not described yet | - |
| `LARP_SWITCH_TEST_WARN_CASE` | - | - | - | - | not described yet | - |
| `LARP_TEST_DEBUG_LAYER_CHILD` | - | - | - | - | not described yet | - |
| `LARP_TEST_FORK_PORT` | - | - | - | - | not described yet | - |
| `LARP_TEST_HEAP_WATCH_CHILD` | - | - | - | - | not described yet | - |
| `LARP_TEST_LISTING_OUT` | - | - | - | - | not described yet | - |
| `LARP_TEST_LOWS` | 0 | - | - | - | not described yet | - |
| `LARP_TEST_NO_HOST` | 0 | - | - | - | Prevent unit tests from creating a graphics host. | - |
| `LARP_TEST_PIECE_BUFFER_CHILD` | - | - | - | - | not described yet | - |
| `LARP_TEST_SEND_EARLY_CASE` | - | - | - | - | not described yet | - |
| `LARP_USED_OUT` | - | - | - | - | not described yet | - |
| `LARP_WATCH_TEST_ALONE` | - | - | - | - | not described yet | - |

## Input

### Player setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CONTROLS` | `auto` | `auto`, `mnk`, `pad` | - | Runtime | `mnk` forces PC Mouse & Keyboard mode; `pad` disables Raw Input mouse capture; `auto` uses KB+M until a gamepad is used. | - |
| `LARP_DS_LIGHTBAR` | dynamic (title-controlled) | `#RRGGBB`, `off`, `blue`, `red`, `amber`, `magenta`, `white` | - | Runtime | Overrides the DualSense LED lightbar with a fixed color (or `off` to disable the LED); leave unset to follow the title's live PS5 light bar (police lights, character colors). Also adjustable live in `F10 → Controls`. | - |
| `LARP_DS_TRIGGERS` | auto (active while a PS pad is connected, including late-connected pads) | `0`/`off`, `1`/`on`, `2`, `3` | - | Runtime | `1` forces the title's native PS5 adaptive triggers (`ps5_trigger`), dynamic light bar, R2 vehicle throttle notch, and PS5 rumble curve (build 1.0.2.1); `0` disables all hooks; `2` fixed strong test; `3` PS5 preset demo. Triggers are automatically released (`0x05`) and motors stopped on exit. | - |
| `LARP_DS_TRIGGER_STRENGTH` | `strong` | `strong`, `medium`, `weak`, `off` | - | Runtime | Live adaptive-trigger force intensity scaling, matching the console trigger effect intensity setting. Also adjustable live in `F10 → Controls`. | - |
| `LARP_DUALSENSE` | `auto` | `0`, `1`, `auto` | - | Manifest | Read PlayStation controllers when no XInput pad is present. Use `1` to read both or `0` to disable PlayStation input. | - |
| `LARP_MAP_DRAG_INVERT` | `0` | `0`, `1` | - | Manifest | Reverse the direction the map moves when you drag it. | - |
| `LARP_MAP_DRAG_SENS` | `2.5` | 0.05 to 50 | - | Manifest | Adjust how far the map moves for each mouse movement while dragging. | - |
| `LARP_MAP_MOUSE` | on (mouse & keyboard) | `0` to disable, `wheel` for the wheel only | - | Manifest | Mouse on the world map: click = waypoint, drag = pan, wheel = zoom, right click = back. `wheel`: the mouse stays captured on the map (no cursor; moving it does nothing there), the map is moved with the keys, each wheel notch zooms as a trigger press does, and the buttons keep their usual pad buttons (LMB / RMB are the triggers, which zoom too). | - |
| `LARP_MAP_WHEEL_INVERT` | `0` | `0`, `1` | - | Manifest | Reverse the mouse wheel direction for map zoom. | - |
| `LARP_MOUSE_CAMERA` | `direct` (when MnK is on) | `direct`, `1`, `native` / `stick`, `0`, `off` | - | Runtime | Direct 1:1 mouse camera (no stick deadzone/smoothing, automatic fallback in menus/wheels/non-1.0.2.1 builds), ported from Darner. Set to `stick` or `0` to restore right-stick mouse emulation; `LARP_MOUSE_CAMERA_SENS` sets radians per mouse count (default `0.0015`). | - |
| `LARP_MOUSE_INVERT_Y` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Manifest | Inverts vertical mouse look when on. Also `invert_y` in `controls.ini` accepts the same switch words. | - |
| `LARP_MOUSE_SENS` | `1.0` | float (e.g. `1.0`, `1.5`) | - | Manifest | Mouse look sensitivity multiplier (can also be set in `controls.ini`). | - |
| `LARP_PROMPTS` | `auto` | `auto`, `playstation`, `keys`, `xbox` (or `pad`) | - | Runtime | In-game button icon style. `auto` with `LARP_CONTROLS=auto` follows the last device used (key caps for keyboard/mouse, PlayStation symbols for a DualSense/DS4, otherwise Xbox), switching prompts already on screen; with `LARP_CONTROLS=mnk`/`pad` it is chosen once at start (key caps with `mnk` or when no controller is connected, PlayStation symbols if a DualSense/DS4 is connected, otherwise Xbox); `keys` = PC keyboard key caps. | - |
| `LARP_STICK_DRAG_RANGE` | `400` | `50`-`5000` | - | Manifest | Mouse counts from center to a full stick for the puzzle drag keys (`stick_drag_range`; keys `left_stick_drag` / `right_stick_drag`). | - |
| `LARP_WHEEL_SCROLL_INVERT` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Manifest | Inverts scroll-wheel weapon/radio cycling direction when on. Also `wheel_invert` in `controls.ini` accepts the same switch words. | - |

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CONTROLS_INI` | unset (searched) | `<path>` | - | Manifest | Explicit `controls.ini` to load (surrounding spaces and quotes are dropped). Unset, it is searched at the Larp root and in `data\7952987A\`, beside `larp.exe`, in the working directory, then in the folder of the title's `settings.ini`. | - |
| `LARP_DS_HAPTICS` | auto (starts when a PS pad is connected, including late-connected pads) | `0`/`off`, `1`/`on` | - | Runtime | Routes the title's `PadHaptics` mixer submix to channels 3–4 (the actuators) of the 4-channel USB DualSense audio endpoint via WASAPI (build 1.0.2.1). Channels 1–2 are zeroed, so the DualSense built-in speaker stays silent. Also toggleable in `F10 → Controls`. | - |
| `LARP_DS_TOUCHPAD` | `auto` (map pan/pinch + gameplay D-pad swipes) | `0`/`off`, `map`, `1`/`on`/`auto`, `split` | - | Manifest | PlayStation capacitive touchpad features over native HID (DualSense USB `0x01`/BT `0x31` and DualShock 4 USB `0x01`/BT `0x11`). `auto`/`on`: world-map 1-finger pan and 2-finger pinch-zoom (build 1.0.2.1) plus gameplay 4-direction D-pad swipes; `map`: map pan/pinch only; `split`: also maps right-half touchpad clicks to `Menu` while left-half clicks stay `View`; `0`/`off`: disables capacitive gestures (physical click stays `View`). | - |
| `LARP_DS_TRIGGER_RUMBLE` | dynamic vibration (`0x26`) | `wall` | - | Manifest | Scalar trigger rumble fallback style: default uses dynamic 28–80 Hz vibration (`0x26`); set `wall` for rigid feedback (`0x21`). | - |
| `LARP_MOUSE_CAMERA_SENS` | - | - | - | Manifest | not described yet | - |

## Memory

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_ARENA_KEEP` | 0 | MiB | - | Manifest | Keep this many MiB of returned arena pages committed for reuse. | - |
| `LARP_CARD_HEAP_32` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Use 32 MiB heaps for card allocations. | - |
| `LARP_ELASTIC_PRESSURE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Allow the budget to shrink under card memory pressure even after refused allocations. | - |
| `LARP_HEAP_SEND_BATCH` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Batch heap updates for a submission. | submission preparation 10.8 -> 7.8 ms (pc5-rv43) |
| `LARP_MEM_TEX_COMPACT` | 0 | - | - | Manifest | Lower the threshold for compacting texture heaps. | - |
| `LARP_MI_COLLECT` | 0 | seconds | mi_collect | Runtime | Set the interval in seconds for collecting freed memory on idle workers. | - |
| `LARP_MI_PURGE` | `1000` | milliseconds | mi_purge_ms | Runtime | Set the delay in milliseconds before mimalloc returns unused pages. | 2026-12-19, Page faults fell from 183k to 67k per second |
| `LARP_MI_SOFT` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_ALLOC_IDLE` | 0 | - | alloc_idle | Runtime | Release command allocators unused in a thread pool for this many frames. | - |
| `LARP_RAM_ALLOC_RENEW` | 0 | - | - | Runtime | Replace command allocators after this many frames at their next reset. | - |
| `LARP_RAM_CARD_ONLY_AGE_S` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_CARD_ONLY_SLICE_KB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_COLD_AGE_S` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_COLD_BLOCK_KB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_COLD_SLICE_KB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_DXIL_COLD_S` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_KEEP_CAP` | 0 | - | - | Runtime | Limit how many graphics pipelines can be retained without a special retention rule. | - |
| `LARP_RAM_KEEP_CAP_QUAD` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Apply the retained pipeline limit to quad variants. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_RAM_PIPELINE_IDLE` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_PLAY_HEAP_KEEP` | unset | - | - | Runtime | Limit empty heaps retained after the world is in play. | - |
| `LARP_RAM_SHADER_CONTAINERS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Share shader containers and release unused copies. | 2026-12-19, 145 MB freed and 16 MB shared with zero reloads |
| `LARP_RAM_STREAM_AHEAD` | 32 | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_BEHIND` | 8 | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_CORE` | 1024 | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_GRACE_S` | 20 | - | - | Runtime | Delay pipeline reclamation for this many seconds after entering the world. | - |
| `LARP_RAM_STREAM_LEAD_S` | 45 | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_PER_S` | 400 | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_PREFETCH_S` | 30 | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_ROUTE_S` | 20 | - | - | Runtime | not described yet | - |
| `LARP_RAM_UPLOAD_CARD` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Allocate upload buffers in card memory mapped by the CPU. | - |
| `LARP_RAM_VRAM_KEPT_AGE_S` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_VRAM_THROUGH_IDLE_S` | - | - | - | Runtime | not described yet | - |
| `LARP_SPARSE_OFFLOCK` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Prepare sparse buffer mappings outside the buffer lock. | - |
| `LARP_SPARSE_PRESSURE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Release idle sparse mappings sooner when usage exceeds the card budget. | - |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CARD_HEAP_MB` | unset (`128`, as before) | `16` to `128` (MiB) | - | Runtime | Larp-perf: the size of the card's buffer heaps (`Kind::Card`, `crates/larp-gpu/src/heaps.rs`), the largest buffer placed in one then `min(32 MiB, heap / 2)`; larger buffers are committed, as before. The upload, read-back and shared heaps keep theirs (`LARP_RAM_PC_HEAP_MB`). Out of range: clamped, with a warning; not a whole number above 0: a warning and 128. Log at start when set: `placed buffers: the card's heaps 32 MiB each, the largest piece 16 MiB (LARP_CARD_HEAP_MB; default 128 and 32 MiB)`. Runtime only. Ported from vfrcp's fork, `68f8ea3` (larpcity/larp#5100). | - |
| `LARP_ELASTIC_BUDGET` | 0 | - | - | Runtime | Adjust the title memory budget as available graphics memory changes. | - |
| `LARP_HEAP_SHARDS` | 1 | - | - | Manifest | Split heap updates across independently locked shards. | - |
| `LARP_RAM_CARD_ONLY_FUSE_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_CARD_ONLY_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_COLD_FUSE_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_COLD_LOW_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_COLD_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_INFLATE_KEEP_MB` | 0 | - | - | Runtime | not described yet | - |
| `LARP_RAM_INFLATE_POOL_MB` | `64` | MiB | inflate_pool_mb | Runtime | Cap the memory retained for decompression scratch buffers in MiB. | 2026-12-19, Private memory −154 ±67 MB over two drives |
| `LARP_RAM_PC_HEAP_MB` | unset | MiB | - | Runtime | Set the size of upload, readback and shared host heaps in MiB. | - |
| `LARP_RAM_PIPELINE_IDLE_LOW_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_PLAY_UPLOAD_BOUND_MB` | 0 | MiB | - | Runtime | Limit retained upload memory during play in MiB. | - |
| `LARP_RAM_STAGING_SHARE_MB` | - | - | staging_share_mb | Runtime | not described yet | - |
| `LARP_RAM_STREAM_CLEAR_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_FREE_MB` | 5120 | - | - | Runtime | not described yet | - |
| `LARP_RAM_TRIM_MB` | 1024 | MiB | - | Runtime | Limit the amount of memory trimmed per scan in MiB. | - |
| `LARP_RAM_UPLOAD_BOUND_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_UPLOAD_CARD_KEEP_MB` | 0 | - | - | Runtime | Limit how much card upload memory is retained for reuse in MiB. | - |
| `LARP_RESIDENCY_ALIAS_POOL` | on | `0`, `off`, `false`, `no` to disable (takes effect on restart) | - | Runtime | On cards with a budget under 10 GiB, also gives the shared alias pool's heap (the title's render targets and depth buffers placed in one heap) the `HIGH` residency priority that committed render targets get. Without it that heap is at the default priority and is what Windows moves off the card under pressure, after which the game can drop to a few fps until restart (#3789). On an 8 GB card (#4650) a drive fell from 25.9 to 7.7 fps with the wait for the GPU at 98 ms without it, and only to 18-20 fps with the wait at 3-15 ms with it. Has no effect on cards of 10 GiB or more (no shared alias pool there). Needs `LARP_RESIDENCY_PRIORITY` on. `0` restores the earlier behavior for A/B runs. | - |
| `LARP_RESIDENCY_PRIORITY` | on | `0`, `off`, `false`, `no` to disable (takes effect on restart) | - | Runtime | Sets tiered WDDM residency priorities (`ID3D12Device1::SetResidencyPriority`): `HIGH` for committed render targets, depth-stencil buffers, frame-generation/sharpening surfaces, and card buffer heaps; elevated (`NORMAL`–`HIGH` midpoint) for committed UAV textures, shader-writable card buffers, and CPU-visible VRAM (`GPU_UPLOAD` / NVAPI CVV); untouched `NORMAL` for read-only streamed textures; `LOW` for system-memory upload/read-back/shared heaps so WDDM evicts cold textures and staging memory before hot frame targets on 6–12 GiB GPUs. | - |

### Picture option

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_RAM_GEOMETRY_TILED` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_PREPASS_IDLE` | - | - | prepass_idle | Runtime | not described yet | - |
| `LARP_RAM_TILES_ON_COPY` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_TWIN_LAZY` | 0 | - | twin_lazy | Runtime | not described yet | - |
| `LARP_RAM_VRAM_CONSTANTS_KB` | - | - | - | Runtime | not described yet | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_HEAP_COALESCE_SMALL` | 1 | - | - | Runtime | Combine small adjacent uploads. | - |
| `LARP_HEAP_GAP` | - | - | - | Manifest | not described yet | - |
| `LARP_HEAP_MERGE` | off | `1` to enable | - | Runtime | Larp-perf, acts only with `LARP_HEAP_SHARDS` at 2 or more (alone it does nothing): the shards' small fed-heap writes (at most 1 MiB a shard between submissions) are kept in each shard's memory and merged at each submission across gaps of up to 2 KiB (1 MiB of gap bytes a submission, never across the card's own ranges or a larger copy), in their numbered order. Log at start: `the fed graphics heap: the shards' small writes merged at each submission`. Runtime only. Ported from vfrcp/Larp-vfrcp `3f3bad3` (after skuza-oss/vodka's sharded coalescer). | - |
| `LARP_HEAP_PACK` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Extend pending upload spans to pack nearby writes. | - |
| `LARP_HEAP_PASS_CLAIM` | 0 | - | - | Manifest | Allow sibling recorders to return before the heap pass finishes. This can cause wall artifacts. | Enabling allowed early recorders and caused wall artifacts |
| `LARP_HEAP_PASS_DEFER_WAIT` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RAM` | off | `off`, `count`, `trim` | - | Runtime | Enable memory accounting or trimming. | - |
| `LARP_RAM_CARD_ONLY` | 0 | `0`, `1`, `2` | - | Runtime | Measure or reclaim host memory for resources kept on the card. | - |
| `LARP_RAM_COLD` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_DXIL_EVICT_ROUNDED` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_GIVE_SPREAD` | `0` (off) | `0`, `1` | ram_give_spread | Runtime | With `LARP_RAM=count` or `trim`: what the count's thread gives back to the system at a walk (`LARP_RAM_CARD_ONLY`, `LARP_RAM_TRIM_HOLDERS`, `LARP_RAM_COLD`) goes out behind the walk, in runs of about 0.25 ms with sleeps of 1 to 25 ms between, all of it before the next walk. Off = in one burst (256 MB: 20 to 40 ms) during which a thread that reserves, frees or maps memory, or asks the arena's write watch, waits. On, the count's thread has the highest priority (time critical) within a run, and its own in the sleeps: a title's thread that took its core in the middle of a slice held the lock up with it (one slice of 1.12 ms in r132). Live: `ram_give_spread` (the next walk). Line at each walk that gives back, on or off: `RAM give-back of this walk`, with `longest_run_us` by the clock and `longest_run_on_core_us`, the part of that run the thread worked; the rest it waited for another thread's hold of the same locks. | - |
| `LARP_RAM_PC_SPARE` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_PIECES_LET_GO` | 0 | - | pieces_let_go | Runtime | not described yet | - |
| `LARP_RAM_PIECE_UPLOAD_INVENTORY` | 0 | - | - | Runtime | not described yet | - |
| `LARP_RAM_PIPELINE_IDLE_COMPUTE` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_IN_PLAY` | 0 | `0`, `1`, `2`, `3` | - | Runtime | Control reclamation of unused graphics pipelines while playing. | - |
| `LARP_RAM_TEX_HEAP_COMPACT` | - | - | tex_heap_compact | Runtime | not described yet | - |
| `LARP_RAM_TEX_HEAP_IDLE` | - | - | tex_heap_idle | Runtime | not described yet | - |
| `LARP_RAM_TEX_HEAP_PACK` | - | - | tex_heap_pack | Runtime | not described yet | - |
| `LARP_RAM_TRIM_ALSO` | unset | - | - | Runtime | Include additional named memory owners when trimming pages. | - |
| `LARP_RAM_TRIM_HOLDERS` | unset | - | - | Runtime | Choose the memory owners whose pages can be trimmed. | - |
| `LARP_RAM_VRAM_CONSTANTS_SHELF` | - | - | card_constants_shelf | Runtime | not described yet | - |
| `LARP_RESIDENCY_OWNEDSLAB` | 0 | - | - | Manifest | not described yet | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_HEAP_CHECK` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RAM_HEAP_SAMPLE` | - | - | - | Runtime | not described yet | - |
| `LARP_RAM_STREAM_TIMES` | 1 | - | - | Runtime | not described yet | - |
| `LARP_RAM_VRAM_HOLDERS` | - | - | - | Runtime | not described yet | - |

## Overlay and measurement

### Player setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_PANEL_COLOR` | `black` | black, plum, graphite, navy, petrol, forest, wine, violet, brown, midnight | - | Runtime | Choose the overlay background color. | - |
| `LARP_PANEL_CORNER` | `top-left` | top-left, top-right, bottom-left, bottom-right | - | Runtime | Choose which corner holds the overlay. | - |
| `LARP_PANEL_OPACITY` | `50` | 0 to 100 | - | Runtime | Set overlay background opacity as a percentage. | - |
| `LARP_PANEL_SCALE` | `100` | 50 to 200 | - | Runtime | Set the overlay size as a percentage. | - |
| `LARP_PANEL_SMALL_DETAIL` | `1` | `0`, `1` | - | Runtime | Show extra details on the compact overlay. | - |
| `LARP_PANEL_STYLE` | `new` | `new`, `classic` | - | Runtime | Choose the overlay style. | - |
| `LARP_PERF_OVERLAY` | off | `mini` or `small` (small panel); `full`, `details` or `2` (details); `1`, `medium` or any other value (medium panel); `0`, `off` or blank (no panel) | - | Runtime | Shows the performance panel (frame rate/time and the layer's counters) from the start; `F9` goes through small, medium, details and off in game (the classic style has no details: small, medium, off). Case and surrounding spaces are ignored. Set and not blank, it fixes the `F10` menu's start panel row; blank, the row's saved choice is used. | - |

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CONTROL_DIR` | `vir-control` in the temp folder | `<path>` | - | Manifest | Where the control port writes its pictures and read-backs. | - |
| `LARP_CONTROL_PORT` | `47810` | 1024 to 65535 | - | Runtime | The control port's number. A bad one, or one in use, opens nothing (`NOTHING CHANGED` in the log). | - |
| `LARP_PANEL_BACKDROP` | - | - | - | Runtime | not described yet | - |
| `LARP_PANEL_CARD` | `panel`; `off` while `LARP_CAPTURE` is set | `panel`, `always` (or `1`), `off` (or `0`) | - | Runtime | The slowdown card at the top of the screen (also the `F10` "Slowdown card" row, applied at once): says why the game is slow or hitching while it is (pipelines being built, waits for pipelines, card memory full, RAM or commit low, shaders being translated, draws skipped), with a bar where a whole is known; nothing when nothing is wrong. `panel`: only while one of F9's panels shows (any size, new or classic style), and it goes with the panel at once; `always`: whether a panel shows or not; `off`: never. `1` and `0`, the values of its first form, mean `always` and `off`. `Shift+F9` dismisses it until another cause comes. Captured frames (`LARP_CAPTURE`) are read before the overlay is drawn, so they never show it. Display only. | - |
| `LARP_PANEL_PICTURES` | - | - | - | Runtime | not described yet | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_BENCH_CAM` | `0` | `0`, `1` | - | Runtime | For measuring: **`F3`** begins and ends a free flight of the camera, **`F2`** opens a menu for it, the clock, the weather, the time scale, the teleport and the live switches; with `LARP_CONTROL=1` the control port holds or flies the camera anywhere in the world, keeps the idle camera away, sets and freezes the in-game clock and weather, sets the title's time scale, moves the player and reads the title's memory (`docs/control-port.md`, The bench camera). Unset, nothing is hooked, neither key is read, nothing is drawn and nothing of the title is written. Each place patched is compared first, and left alone where it differs. The title may save the clock, the weather and the player's place: use a copy of a save. Build 1.0.2.1 only. Runtime only. | - |
| `LARP_BENCH_CLOCK` | `0` | `0`, `HH:MM`, `hold`, `live` | - | Runtime | For measuring: in play the in-game clock stands at `HH:MM`, or at the time the save comes with (`hold`), by the title's own pause of its clock; `live` holds nothing until the control port's `set_switch bench_clock`. The title saves its clock: use a copy of a save. Build 1.0.2.1 only. Runtime only. | - |
| `LARP_BENCH_FOLLOW` | unset | `<path>` | - | Manifest | DRIVE-BENCH. Drives pad slot 0 along a `LARP_BENCH_PATH_RECORD` file: left stick toward a point ahead on the path (pure pursuit, the point further ahead the faster), the recorded speed held with the right trigger (throttle) and left trigger (brake). Starts at `w` + 12 s, logs `bench follow: mark 1` when the car moves, the cross-track error once a second, `bench follow: mark 2` and the largest and mean error at the path's end, then brakes to a stop and lets go. Gives up with `bench follow: VOID: &lt;why&gt;` and lets go of the pad at once when the car is more than `LARP_BENCH_FOLLOW_LIMIT` m off the path, stands 5 s once moved, has not moved 30 s after the start, the player is not in a vehicle, or no position is read for 2 s; a void run has no `mark 2`. Stops in the recording are not held. Runs over `LARP_INPUT_SCRIPT` (menus before the world); while it drives its stick and triggers replace the script's and the host's. A bad file is refused, logged, and nothing is driven. Runtime only. | - |
| `LARP_BENCH_FOLLOW_LIMIT` | `8` | metres, 1 to 100 | - | Runtime | DRIVE-BENCH. How far off its path `LARP_BENCH_FOLLOW` may get before the run is void. A bad value drives nothing. Runtime only. | - |
| `LARP_BENCH_FOLLOW_STEER` | 0 | - | - | Manifest | Set the steering gain per meter per second during a follow benchmark. | - |
| `LARP_BENCH_NO_HOST_INPUT` | `0` | `0`, `1` | - | Runtime | DRIVE-BENCH. With `LARP_INPUT_SCRIPT` or `LARP_BENCH_FOLLOW` set, keeps the host's keyboard, mouse and pads from the title for the whole run: no host pad or key is polled (so the settings overlay, the performance panel and the F7/F8 capture keys are dead too), the mouse and keyboard mapping is off as with `LARP_CONTROLS=pad`, and keyboard and mouse window messages are swallowed. System keys still reach Windows: Alt+F4 and the close button end the run, Alt+Enter switches the window. Without a script or follower it does nothing (logged). Runtime only. | - |
| `LARP_BENCH_NO_TRAFFIC` | `0` | `0`, `1` (`cars`: ambient vehicles and random cops), `2` (`cars+peds`), `3` (`cars+peds+parked`), or words joined by `+` (`density` and `cops` are the two parts of `cars`) | - | Runtime | For repeatable benchmarks: the title's population getters (ambient vehicle density, the random-cop flags `SET_CREATE_RANDOM_COPS` sets, pedestrian densities, parked vehicle density) answer 0 in this process, so no such traffic spawns; saves and settings are not touched. Logs each getter it placed and, every 60 s, how often each was asked. Leaves the warm manifest as it is. Game build 1.0.2.1 only. | - |
| `LARP_BENCH_PATH_RECORD` | unset | `<path>` | - | Manifest | DRIVE-BENCH. Writes where the player is (or the vehicle the player sits in) 20 times a second from the world's first frame on, one line a sample: `w&lt;seconds&gt;s x y z heading speed v&#124;f` (seconds since the world's first frame; metres; degrees, 0 north, counter-clockwise; m/s over the last quarter second; in a vehicle or on foot). Run it beside `LARP_INPUT_RECORD` while somebody drives a route once; `LARP_BENCH_FOLLOW` drives the file. A file that cannot be made is logged and nothing is written. Runtime only. | - |
| `LARP_BENCH_POSE` | `0` | `0`, `1`, `<ms>` (50 to 60000) | - | Runtime | Logs `bench pose:` lines, once a second (`1`) or every `&lt;ms&gt;`, while in play, and once a second a `bench world:` line (in-game clock, weather, how many vehicles, pedestrians and objects): the local player's (or its vehicle's) world position in metres, heading, speed since the last line, and the time since the world (the input script's `w` clock), to compare where two benchmark drives went. An input script's `mark` line also gives the position. Leaves the warm manifest as it is. Game build 1.0.2.1 only. | - |
| `LARP_BENCH_SPAWN_CENSUS` | 0 | - | - | Runtime | not described yet | - |
| `LARP_BENCH_WEATHER` | `off` | `off`, a type's name or number, `hold`, `live` | - | Runtime | For measuring: one weather type is forced in play, as the title's scripts force one (`hold`: the type of that moment; `0` is a type's number). The log lists the types. Puddles, clouds and wind still move. The title may save it: use a copy of a save. Build 1.0.2.1 only. Runtime only. | - |
| `LARP_BENCH_WRITE_ALLOW` | unset | `<path>` | - | Runtime | With `LARP_BENCH_CAM=1`: a text file of the only places the control port's `write_memory` may write, a line each, `image+0x1234:4` or `0x7ff6...:8` (address, bytes; `#` begins a comment). Read again at each write. Unset, nothing can be written. Runtime only. | - |
| `LARP_PROGRAM_CAPTURE` | off | hash prefixes (4 to 16 hex digits) joined by commas or `+`; with `LARP_PROGRAM_CAPTURE_DIR=<folder>` | - | Manifest | AUTOREWRITE-1 (diagnostic): whole draws of the listed console programs captured for the offline sameness check (`tools/same/same.sh --inputs <draw>`), in the format of `LARP_SHADER_PROFILE`'s captures and with its rules for the folder (absolute, never inside a git work tree: they hold game data; keep them under `builds\`). `LARP_PROGRAM_CAPTURE_DRAWS` (default 4, at most 16) draws a program, a second apart, and `LARP_PROGRAM_CAPTURE_MB` (default 256, at most 4096) megabytes of draws in all; no value profile and no values files: a listed program's other draws are only counted. What a capture lacks: texels (a texture is its identity), memory the card owns or wrote (a visible-meshlet list a pass before made), the start of unordered-access views, per-lane inputs. With `LARP_SHADER_PROFILE` on, that one wins and this one says so. Log: `LARP_PROGRAM_CAPTURE: on (...)`. Processor side only, no shader and no picture changes; costs the follow of the captured draws alone. Restart required. | - |
| `LARP_PROGRAM_CAPTURE_CARD` | off | 0, 1 | - | Manifest | AUTOREWRITE (diagnostic): with `LARP_PROGRAM_CAPTURE`, ranges refused as card-written are copied from the bound host buffer after the draw into a read-back buffer, so the captured draw holds what the card wrote; off = processor side only | - |
| `LARP_PROGRAM_CAPTURE_DIR` | - | - | - | Manifest | not described yet | - |
| `LARP_PROGRAM_CAPTURE_DRAWS` | - | - | - | Manifest | not described yet | - |
| `LARP_PROGRAM_CAPTURE_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_TRACY_FINE` | 0 | - | - | Runtime | not described yet | - |
| `LARP_TRACY_WAIT` | - | - | - | Runtime | not described yet | - |

## Pipelines and caches

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CACHE_BESIDE_GAME` | off | `1`, `on` | - | Manifest | Without `LARP_CACHE_DIR`, on Windows: the cache is `&lt;game folder&gt;.larp-cache` beside `LARP_GAME_DIR`, or the user folder where that cannot be written. The old cache is not moved. | - |
| `LARP_CACHE_DIR` | unset (`%LOCALAPPDATA%\larp\cache`) | `<folder>` | - | Manifest | Root for all derived data (translated shaders, pipeline cache, images). An empty value is as unset; the launchers set it next to `larp.exe`. | - |
| `LARP_CACHE_KEY_RV` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Limit translation key changes for root view settings to affected programs. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_PIPELINE_ADMIT_KB` | - | - | - | Runtime | not described yet | - |
| `LARP_PIPELINE_CACHE_DIR` | unset (`pipelines\` under `LARP_CACHE_DIR`) | `<folder>` | - | Manifest | Folder for the compiled pipeline cache only (`blobs-windows-v1-*`, `created-pipelines.bin`, `created-shaders.bin`, `quad-pipelines.txt`), e.g. on another drive; everything else stays under `LARP_CACHE_DIR`. Created if missing. Also `pipeline_cache_dir = &lt;folder&gt;` in `data\&lt;title id&gt;\settings.ini`; the variable wins over the file. A folder that cannot be created (or is inside the larp source tree) is reported with one warning and the default is used. Moving the folder does not move existing files: copy them, or the pipelines are compiled again. | - |
| `LARP_PIPELINE_FASTPATHS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Avoid taking the wait lock when a pipeline is already ready. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_PIPELINE_PACE_RESERVE` | - | - | - | Manifest | not described yet | - |
| `LARP_PIPELINE_PREBIND` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | When the menu's hold ends (`pipelines: every queued one is made, the title gets its input`), a below-normal thread of larp's binds every resident host pipeline (graphics and compute) once with `SetPipelineState` on a direct command list that is closed and never executed, in lists of 1024 binds (each closed and its allocator reset before the next), for at most 20 s. Valid D3D12 use; whether the driver does lasting first-bind work while recording (so that this saves time at a first draw) is not documented and is to be measured. Log: `pipelines (LARP_PIPELINE_PREBIND): resident pipelines bound once on a list never executed bound=.. resident=.. lists=.. ms=..`. Runtime-only. Any other value warns and is off. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_PIPELINE_WAIT_MS` | `0` (off) | `<ms>` (e.g. `8`) | - | Runtime | Opt-in per-frame wait budget (ms) for non-lasting graphics pipelines to eliminate shader-compilation hitches while driving. | - |
| `LARP_PRELOAD_FLUSH_S` | - | - | - | Runtime | not described yet | - |
| `LARP_PREWARM_EFFECT_QUADS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | The graphics pipelines an in-world effect draws with (explosions, debris, smoke, sparks, glass), chosen by their state alone: triangles, blending into the first render target, depth test on, depth write off (no program name or hash). Those the title creates or an earlier run listed before its render phases are built join the first set (the menu hold makes them, also with `LARP_WARM_FIRST`) and are kept resident like the drawn ones (paused below 4 GiB of Windows commit headroom), at most 8192. Without it one that no earlier run drew is made only for its blob and released, or skipped by the warm manifest, and its first draw in play makes it again (translation and driver load) while the frame waits. Costs RAM for each kept pipeline and a few seconds more of menu hold. One start line when set; at the hold's end `pipelines (LARP_PREWARM_EFFECT_QUADS): effect pipelines kept resident at the hold's end kept=.. not_drawn_before=..`. Runtime-only: which pipelines are made ahead, not what they are made from. Any other value warns and is off. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_PSO_MEMORY_LIMIT` | off (unset) | `0`/`off`, `1`/`on` | - | Runtime | Opt-in. While the pipeline workers build, how many may start a pipeline follows free memory (the smaller of free RAM and Windows commit headroom including page-file growth, read at most every 250 ms): all from 3.5 GiB free, half (at least two) below 3 GiB, two below 1 GiB, back to half from 1.5 GiB; each step up needs 512 MiB more than the step down. A worker past the limit takes only pipelines a draw or dispatch asked for; nothing is dropped, every queued pipeline is still made, and a compile already in the driver is not stopped. Meant for rebuilds after a new build under memory pressure (one 2.5 s stall seen). Logs one line when set and one at each change: `pipelines (LARP_PSO_MEMORY_LIMIT): N of M workers may start a pipeline (free memory below 3 GiB)`. Runtime-only. Any other value warns and is off. | - |
| `LARP_PSO_WORLD_BOUND` | 0 | - | - | Manifest | not described yet | - |
| `LARP_WARM_FIRST` | `drawn` | `off`, `drawn`, `lazy` | - | Runtime | Select which pipelines finish warming before play begins. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_WARM_HOLD_MAX_S` | - | - | - | Runtime | not described yet | - |
| `LARP_WARM_MANIFEST_SETS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Group the warm pipeline manifest into sets. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_PIPELINE_ADMIT_MB` | 0 | - | - | Runtime | Limit speculative pipeline retention when free memory is below this many MiB. | - |
| `LARP_PIPELINE_BLOBS_MEMORY_MB` | `1024` | `<MiB>`, `0` to disable | - | Runtime | Cap on the compiled pipelines kept in memory for the current run when there is no folder for them on disk (the native adapter or driver identity is unavailable); the oldest are dropped first and compiled again if asked for. `0` keeps none. Has no effect while they are kept on disk. | - |
| `LARP_PIPELINE_HOLD_PRIORITY` | `below` | `below`, `normal` | - | Runtime | Priority of the compilation workers while the game is held at its menu. `normal` competes with everything else running on the PC for the whole first compilation, for a gain of about 3% in the one measured pair of runs; after the hold the workers are always below normal. | - |
| `LARP_PIPELINE_STREAM_CLEAR_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_PIPELINE_STREAM_LOW_MB` | 2048 | MiB | - | Runtime | Start releasing unused preloaded graphics pipelines below this much free RAM in MiB. | - |
| `LARP_PRELOAD_THREADS` | by processors and memory (capped at 8 on AMD) | `low`, `medium`/`med`, `high`, `max`/`full`, `<1..32>` | - | Runtime | Worker thread count for background shader/pipeline compilation. Unset: 75% of the logical processors (2 to 24), and one per logical processor (2 to 24) while the game is held at its menu for the first compilation; both capped by installed memory (4 workers up to 16 GB, 6 up to 24 GB, 12 up to 32 GB, 16 up to 64 GB, 24 above). The named modes scale with the logical processors: `low` ¼ (min 1), `medium` ½ (min 2), `high` ¾ (clamped 2–24), `max` all (clamped 2–32); a number is clamped 1–32. A value here sets one count for both phases and is **not** memory-capped. `LARP_PRELOAD_CPU` is read as a fallback when this is unset. Each worker adds about 0.5 GB to `larp.exe` while compiling. | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CACHE_KEY_CODE` | 0 | - | - | Manifest | Derive translation cache keys from source tokens. | - |
| `LARP_CACHE_KEY_PER_SHADER` | - | - | - | Manifest | not described yet | - |
| `LARP_CACHE_KEY_STABLE` | - | - | - | Manifest | not described yet | - |
| `LARP_CACHE_RECORDS` | 0 | - | - | Manifest | Store identical shader translations once and refer to them by content. | - |
| `LARP_PIPELINE_ADMIT_DRAWN` | 0 | - | - | Manifest | not described yet | - |
| `LARP_PIPELINE_BLOBS` | `1` | `0`, `1` | - | Manifest | `0` keeps no compiled pipelines on disk (`pipelines\blobs-*`) and loads none from there: every pipeline is compiled anew each run, while the lists of earlier runs' pipelines are kept. A workaround for corruption from cached blobs under Wine with Mesa RADV (#732). | - |
| `LARP_PIPELINE_PACE` | - | - | - | Manifest | not described yet | - |
| `LARP_PIPELINE_STREAM` | off (unset) | `0`/`off`, `1`/`on` | - | Runtime | Opt-in (PIPELINE-SPEED-1). Graphics pipelines made ahead that no draw of this session has used are let go while the PC's free physical memory is low, and made again in the background. With the switch on, a graphics pipeline the keep rules keep before any draw asked for it sits in a held slot; its first draw moves it to the made slot (once a pipeline), and only a held one can be let go, so nothing a list, a bound state or a memo has seen is ever released. Never a compute pipeline, never during the menu's hold or the first 20 s of the world, at most 200 a second; effect pipelines no listed run drew go first, then the others no listed run drew, then those an earlier run drew. One let go is queued on the workers again when a draw first uses a pipeline that precedes it in the first-use order of earlier runs, and all of them once memory is back. Risk: one no listed run ever drew cannot be foreseen; its first draw under low memory waits for the driver to load it (counted, with time and key). Marks: `LARP_PIPELINE_STREAM_LOW_MB` (default 2048, sets the low mark) and `LARP_PIPELINE_STREAM_CLEAR_MB` (default the low value + 1536, leaves it; at least 512 over it). Lines: `pipelines (LARP_PIPELINE_STREAM): the low mark is set/left`, `... let go and back` with `let_go`, `regained_mb` (the process's private memory measured around each release), `made_again_ahead`, `queued_again`, `draws_waited`; `... a draw waited for a pipeline that was let go` with `ms`, `pipeline` and `in_the_first_use_order` (false: no listed run ever drew it, counted apart as `of_them_no_list_knows`); `... memory is low and no pipeline is left to let go`. Runtime-only: no pipeline or cache key changes. | - |
| `LARP_PIPELINE_WAIT_DROPS` | - | - | - | Manifest | not described yet | - |
| `LARP_PRELOAD` | `0` | `0`, `1` | - | Runtime | Pipeline preload run: makes the pipelines earlier runs listed, saves the list and blobs, then exits before any input, so the next start's menu hold is short. `LARP_PRELOAD_FLUSH_S` (default `120`) is the longest wait for the blob writer before exiting; the run leaves as soon as every blob is written. | - |
| `LARP_PRELOAD_CPU` | 0 | - | - | Runtime | not described yet | - |
| `LARP_PRELOAD_D3D_CACHE_OFF` | unset (off) | `1`, `run`, `driver`, `all` | - | Runtime | Experiment, native Windows only, needs Windows' developer mode (`ID3D12Device9::ShaderCacheControl` is refused without it; the log line then says so). Nothing is ever cleared. `1`: Direct3D's cache of driver compilations (`%LOCALAPPDATA%\D3DSCache`, one folder per program path) is switched off while the title is held at its menu and on again at the hold's end. `run` (PIPELINE-SPEED-1): switched off when the listed pipelines are queued and left off until the process ends. `driver`: the driver's own cache instead, a hint the driver may ignore. `all`: both. larp's own blobs (`pipelines\blobs-*`) hold what the driver compiled, so a pipeline loads again without either cache; at the first start of a build from a new path, loading 10 to 13 thousand pipelines from blobs took 700 to 3,579 worker-seconds against 111 to 183 at later starts, the workers waiting on a lock in `D3DSCache.dll`. Not yet tested in the game. Lines: `pipelines (LARP_PRELOAD_D3D_CACHE_OFF): switched off for this run` per cache, or `not switched off` with the error. | - |
| `LARP_PSO_IDENTITY` | off | `1`, `best` | - | Runtime | Diagnostics. One `pso identity: first bind` line per host pipeline at its first bind: the SHA-256 of each stage's final code (after shader replacements and native graphics programs), of the root signature, the pipeline's name on disk and its object name, each stage's program, title name and form (own, quad mask, 64/64, split, `LARP_SPEC`), the replacement file, whether the driver made it from its blob or compiled it, and for a program `LARP_RECOMPILE=best` lists whether its chosen set is what was bound. To match an Nsight or PIX capture to our shaders. `best`: only pipelines with a listed program. Changes no pipeline. | - |
| `LARP_QUAD_PREWARM` | `0` | `0`, `1`, `drawn` | - | Runtime | Also prewarms the quad sample mask variant (the dithered fade-in) of every pipeline that can take it, not only those an earlier run's draw asked a variant of; an unseen variant is otherwise not ready at its first fade-in draw, which is then drawn whole with its base pipeline until the workers have made it (by default) or waits for it to be compiled on the draw thread (0.3-1.8 s each, `LARP_QUAD_VARIANT_WAIT=1`). The prewarmed variants are kept resident like every quad mask variant made (paused below 4 GiB of Windows commit headroom), so they cost RAM. Opt-in because guessing variants caused real creations on warm starts (#109). `drawn` (opt-in, PIPELINE-SPEED-1) keeps the guess to the pipelines a draw of an earlier run asked for (`drawn-pipelines.txt`): of one install's 16,509 pipelines that can take the mask, draws ever asked for at most 5,335, so a rebuild makes at least 10,400 fewer pipelines (each with a pixel program of its own to translate and compile) and every start loads and keeps as many fewer; a fade-in of a pipeline never drawn before is then as with `0`. Its start line: `pipelines (LARP_QUAD_PREWARM=drawn)`; the count queued is `quad_mask_variants` in `pipelines: those of the title's creations in earlier runs are queued`. | - |
| `LARP_QUAD_VARIANT_WAIT` | off | `1` | - | Runtime | A draw waits for its quad mask variant being made, as before. Off: drawn with its base pipeline until the workers have made it (a few frames, the first time), instead of the title's thread making it (up to seconds). | - |
| `LARP_WARM_BAD` | on | `0` | - | Manifest | `0` leaves `warm-bad.txt` unread: pipelines the driver's compiler crashed on are tried again. | - |
| `LARP_WARM_COM` | 0 | - | - | Manifest | not described yet | - |
| `LARP_WARM_MANIFEST` | on | `0`, `off`, `false`, `no` to disable; `verify` | - | Runtime | Reuse descriptions of pipelines observed in earlier sessions. | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_PIPELINE_STAGE_TIMES` | off (unset) | `0`/`off`, `1`/`on` | - | Runtime | Opt-in, diagnostics only (PIPELINE-SPEED-1). While the pipeline workers make pipelines, one line every 10 s, `pipelines (LARP_PIPELINE_STAGE_TIMES): by stage`, with what the interval made and where its time went: pipelines finished and per second, processors busy (`cores_busy`, the whole process), workers running and how many may start one (`may_start`, `LARP_PSO_MEMORY_LIMIT`), the queue's lanes, and thread-milliseconds by stage: workers waiting for work and making, translations made and waited for, shader cache look-ups with the translations and the stores to disk among them, root signatures, looks for a blob's file, blob reads, the driver's creations with a blob and without by kind (compute, graphics, mesh), `GetCachedBlob`, the workers' time no stage names (`other_ms`), and the writer thread's writes. The same line for everything since the start is said at the hold's end and when the workers run out of work. Off, no clock is read for the stages it adds and nothing is said. Runtime-only: no pipeline or cache key changes. | - |

### Test only

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CACHE_KEY_BOOK` | - | - | - | - | not described yet | - |
| `LARP_CACHE_KEY_JOBS` | - | - | - | - | not described yet | - |
| `LARP_CACHE_KEY_LIMIT` | - | - | - | - | not described yet | - |

## Ray tracing and lighting

### Player setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_REFLECTION_QUALITY` | `0` | `0`, `1`, `menu` | - | Manifest | Use the menu's reflection quality setting to control the ray sampling rate for Ray Reconstruction. Choose the quality level in the menu. | - |

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_RT_OMM_BAKE_PRIMS` | `8192` | `64` to `1048576` | - | Manifest | The most triangles baked a frame, so the bake spreads over frames. | - |
| `LARP_RT_OMM_LEVEL` | `3` | `2` to `5` | - | Manifest | The subdivision level of every micromap: 4 to the power of the level micro-triangles a triangle, 2 bits each (level 3: 16 bytes a triangle). Only read with `LARP_RT_OMM` on. | - |
| `LARP_RT_STALE_TRIM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Retire stale prebuilt ray tracing structures. | - |
| `LARP_RT_TILE_ISOLATION` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Allocate eligible card tiles from dedicated heaps. | - |
| `LARP_SHADOW_HISTORY` | `strong` | `0`, `careful`, `strong` | - | Manifest | Launch, a named deviation from the title (off = the title's behaviour, the same shader bytes as without the switch): the distant ray-traced sun shadow (`17829ac71aab4e8d`, `afeea48bbb9913ad`, `a1b20bc47e3c9597`, `e8c962358d862e3f`, the four tile classes of one pass) keeps a light and a count per 2 x 2 pixels and stands in turn for the nearest and the farthest of them. Where a word holds two surfaces (a twig before a wall) it is the other one every frame, and the title refuses its history and starts again from one ray; the jitter does the same along a silhouette. `careful` (also `1`) takes at such a refusal the mean light and count of the words beside it (3 x 3) whose previous depth is this surface by the title's own test, if what the word was in the last frame still stands within a pixel and goes along with this surface. `strong` does so also where this surface was uncovered (a twig that moved off it), and where no word beside it fits and the pixel has not moved keeps the old value, held to the range of this frame's rays on the same surface, at half its count (not in `a1b20bc4` and `e8c96235`). Both restart as the title does off the screen, at the title's reset, and where the surface moved in the world. Runs the `shadow-history/` or `shadow-history-strong/` builds (under the folder's and `rq/`; `shaders/replace/shadow_history.hlsli`; `tools/shadow-history/build.py` puts them in a copy of a folder) in `LARP_SHADER_REPLACE`; the start logs how many programs have one. Builds made before the half-size previous depth was seen (two programs only) compare the wrong places: on the card test's twigs `careful` kept the wall's history and restarted the twig's. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_RT_OMM_MB` | `384` | `16` to `8192` | - | Manifest | The most memory the micromaps and the bottom-level copies that carry them may take together; a geometry that would pass it is refused (counted) and keeps its structure without micromaps. | - |
| `LARP_RT_POLICY` | `0` | `0`, `1`, `top`, `bottom` | - | Runtime | Build flags of the host's ray-tracing structures (DropItLikeItsHot): `top` builds top levels fast (they are made again every frame), `bottom` makes bottom levels that are built once fast to trace, `1` both; updatable bottom levels keep the title's flags. The log says once for each level and flags what they became. Restart required. | - |
| `LARP_RT_POSITIONS_MB` | - | - | - | Manifest | not described yet | - |

### Picture option

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_GLASS_HISTORY` | off | `careful` / `strong` | - | Manifest | RT-SHIMMER-3: the two programs that resolve the reflections on glass over time (34992f2b, which counts its frames, and 1069ceb5, of a constant weight) blend one raw sample of this frame into their history, and the first keeps as little as a quarter of the history where its luma lies more than two deviations from the mean of nine samples. On, both hold this frame's sample within the range about that mean the title clamps the history to (its own width; two deviations where it does not clamp), and in the first a still surface's history weighs at least 0.75 (`careful`) or 0.96 (`strong`) after that clamp, falling to the title's 0.25 as the surface moves by a fiftieth of the picture a frame. In the second `careful` keeps the title's weight and `strong` takes its square root. Read once at the start; a translator switch: it changes the code and the keys of these two programs alone, and off they are the title's. Logs `CHANGED` with the program at its first dispatch, or `NOTHING CHANGED`. | - |
| `LARP_GLASS_RAYS` | off | `all` / `spread` | - | Manifest | GLASS-RAYS-1: the title culls the reflections' rays by a budget for each screen tile, and a pixel of a glass pane then goes without its ray for 4, 8 or 12 frames in a row: a car window's reflection smears and swims. `all` keeps every ray on glass, whatever the budget, while a dispatch wants no more than 1,500,000 rays (past that the title's rule stands); `spread` drops as many as the title does, never many frames in a row. Other surfaces are the title's. Read once at the start; a translator switch: it changes the code and the keys of the two cull programs alone (03e3e267, 88def822), and off they are the title's. It costs the rays it keeps. A shader replacement folder that holds either program wins over it. Logs `CHANGED` with the program at its first dispatch, or `NOTHING CHANGED`. | - |
| `LARP_RAY_HITS` | `0` | `0`, `1` | - | Runtime | Diagnostic: do the host's rays hit? Each report window logs, a second, the instances of the top-level builds that name no host structure (no ray can hit them; with their places), the title's own empty and hidden ones, and the builds refused by reason; and, with a counting replacements' folder (`tools/ray-hits/build.py`, then `LARP_SHADER_REPLACE=&lt;that folder&gt;` and `LARP_RQ_5475=1`), per program and per query the rays cast, hits, misses, misses that met candidates, and rays ended at the title's cap. Maps the ray tracing counts buffer for the CPU. Changes no ray, hit or picture; not part of the warm manifest's identity. | - |
| `LARP_REFLECTION_LAYERS` | off | three digits `1`..`7` (water, glass, opaque) / `off` | reflection_layers | Runtime | With `LARP_REFLECTION_QUALITY`: a ray rate for each layer in place of the menu's one. `1`, `2`, `3` are quarters of a ray a pixel, `4` is one ray, `5`, `6`, `7` are the adaptive rates of low, medium and high. `444` is ultra; `747` keeps the glass at ultra and gives water and opaque surfaces high's. The control port sets it live as `reflection_layers`. Changes no shader and is not part of the warm manifest's identity. | 2026-12-20, 747 saved 0.36 ±0.06 ms with fewer rays |
| `LARP_RT_NOISE_SHUFFLE` | `0` (off) | `0`, `1`, `freeze`, `+<n>`, `freeze-alt`, `+<n>-alt` | - | Manifest | RT-CYCLE, launch: the ray-traced shadow traces and the reflections' trace among the replacements (`CS_TraceShadowRays_*`, `CS_RTShadowTrace32*`, `CS_PPR_Raytrace`) read the title's 128 x 128 x 8 blue-noise volume at a layer stepped by the frame count, so a pixel's noise repeats exactly every pass through the 8 layers: 8 frames at full rate, 16 at half, 32 at quarter (`TraceShadowRays_Quarter`, `OneOver4RPP`: the 32-frame cycle of the indirect light), 64 at eighth. `1` runs their `noise-shuffle/` builds (`LARP_NOISE_SHUFFLE`, `shaders/replace/noise_shuffle.hlsli`, under the folder's, `loads3765/`, `rq/` and `rq/loads3765/` builds), which move the volume in x and y by an offset hashed from the pass number: the layers and their order within a pass are the title's, the next pass reads other values. Needs those folders in `LARP_SHADER_REPLACE` (the start logs how many programs have one); off, or without them, every program runs the build it ran before. Translated programs that read the volume (final gathers, bent cones, composite) are not changed. Diagnostics (never defaults; their builds are made only with `LARP_NOISE_DIAG_BUILDS=1` in the build's environment, built: `freeze`, `freeze-alt`, `+4-alt`, `+8-alt`, `+16-alt`): `freeze` (`noise-freeze/`) reads layer 0 always, `+&lt;n&gt;` (`noise-plus&lt;n&gt;/`) the layer of the counter plus n; with `-alt` (`noise-freeze-alt/`, `noise-plus&lt;n&gt;-alt/`) only while bit 7 of the program's own counter is set, so one capture holds 128 counts of the title's sequence and 128 changed. | - |
| `LARP_RT_OMM` | `0` | `0`, `1`, `2` | - | Manifest | Opacity micromaps (DXR 1.2) on the host ray-tracing structures, read once. `0`: off, every pipeline and shader as before. `1`: bottom levels of geometries the title marks non-opaque get micromaps baked on the card from the title's own alpha decision (its material record, texture coordinates, texture and 0.1 cutoff); a micro-triangle is opaque or transparent only where every sample the title's alpha test can take agrees, else unknown and the title's own test decides as before. `2`: opaque micro-triangles only (a transparent one stays unknown and the title's test rejects it), which keeps every hit and every reject the title's body decides, its reject budget and its records (the walk's pass count is lower: an opaque micro-triangle no longer reaches the body, so a ray that reached a walk's cap before may not now); mode `1` also skips the transparent ones, which is not the same picture for rays whose alpha test is off or whose reject budget the transparent hits used up. Only the replacement program `6d7fe774` (its structure views 0 and 1) traces the structure with micromaps; every other program, replaced or translated, and the view heap's structure slots, trace a top level built from the title's own bottom levels beside it (more memory and one more top-level build a frame). Needs a device at ray-tracing tier 1.2 and Agility 1.619 or later; on a lower tier it logs once and stays off. While on, every pipeline that can hold a ray query is made with the pipeline flag that lets it meet micromaps (the cached pipelines are named apart), and a count line is logged every few seconds. | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_BVH_BOX_EXACT` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): the edge cases of the box test of `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` (not measured on the console's hardware). A box whose minimum lies over its maximum on an axis (how a child that is not there is written) or holds a NaN is missed; the translation took it for one around everything, returned its empty pointer in front of the real hits, and a walk that stops at an empty pointer ended there. A box entered behind the ray's origin is entered at 0, boxes entered at one distance come back in the order the sort's swaps leave them, and a box entered just at the ray's extent is hit. Only programs that walk the title's ray structures themselves, which the game never builds while the host builds its own: for the tests that hold a replacement to the translation. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_RT_LEVEL_BARRIER` | 0 | - | - | Manifest | Order dependent ray tracing builds by level. | - |
| `LARP_RT_PARALLEL_BLAS` | - | - | - | Runtime | not described yet | - |
| `LARP_RT_PREBUILT_COMPACT` | 0 | - | - | Manifest | Compact prebuilt ray tracing structures on supported NVIDIA drivers. | - |
| `LARP_SHADOW_ATLAS_2806` | 0 | - | - | Shader | not described yet | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_RT_ACCOUNT` | `0` | `0`, `1` | - | Runtime | Measuring: the memory account (every 30 s, at INFO) lists the render targets and other textures made one by one, how many and their MB by format, use and size against the render and output size. Restart required. | - |
| `LARP_RT_COUNTS` | - | - | - | Manifest | not described yet | - |
| `LARP_RT_COUNTS_VRAM` | on | `0`, `off`, `false`, `no` to disable; `mapped` / `2` | - | Runtime | Host ray tracing: the counts buffer the replacement shaders add to is in card memory instead of system memory. On: where no CPU reader needs the counts (no `diagnostics` build, `LARP_RT_OMM` off) it is upstream rc.4's DEFAULT card buffer with no mapping; otherwise card memory the CPU maps (GPU upload heap, unordered access). `mapped` keeps the CPU-mapped card buffer always (the route before rc.4). Measured on an RTX 5080 (Balanced): the compute program that adds to it went from 1.50 to 0.147 ms a frame. Without card memory the CPU maps (no resizable BAR / GPU upload heaps) it falls back to system memory by itself; the route is logged (`host ray tracing counts buffer`). `0` gives the system-memory route. Changes no shader, so the warm manifest keeps its pipelines. | - |
| `LARP_RT_LEDGER` | 0 | - | - | Manifest | Log ray tracing allocation sizes and reserved memory. | - |
| `LARP_RT_WHOLE` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Manifest | Makes ray tracing's structure memory and the positions' pool whole buffers even where the device has tiled resources, for a frame capture whose replay maps the buffers itself. Under Wine `LARP_WINE_NO_SPARSE` already does this. | - |

### Test only

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_GLASS_CONTAINERS` | - | - | - | - | not described yet | - |
| `LARP_GLASS_CULL` | - | - | - | - | not described yet | - |
| `LARP_GLASS_DUMP` | - | - | - | - | not described yet | - |
| `LARP_GLASS_FORM` | - | - | - | - | not described yet | - |
| `LARP_REFLECTION_IN` | - | - | - | - | not described yet | - |
| `LARP_SHADOW_TEST_SHADERS` | - | - | - | - | not described yet | - |

## Runtime and system services

### Player setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_ADS_SENS` | `1.0` | `0.1`-`2.0` | - | Manifest | Look sensitivity multiplier while aiming a weapon on foot, stick and direct camera (`ads_sensitivity`). Needs build 1.0.2.1. | - |
| `LARP_LMB_MELEE` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Manifest | On foot and unarmed, LMB also presses X (melee); never with a weapon. Needs build 1.0.2.1 (`lmb_melee` in `controls.ini`, same switch words). | - |
| `LARP_SKIP_INTRO` | `0` | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | - | Runtime | Skips the intro movie at start (the 3840x2160, 450-frame first movie), straight to the menu. No later movie is skipped. | - |
| `LARP_STRETCH` | `0` (off) | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | - | Runtime | `1` stretches the picture to the window instead of keeping its aspect with black letter/pillar-box bars on non-16:9 windows. | - |
| `LARP_TEXTURE_DETAIL` | `full` (`0`) | `full`, `1 level down`, `2 levels down` (or `0`, `1`, `2`) | - | Manifest | Streamed textures one or two levels coarser than the title asks for, at every distance — for a card whose memory fills. | - |
| `LARP_WALK_KEY` | unset (no walk key) | key name(s), e.g. `G` | - | Manifest | Hold to walk: the left stick is shortened to `LARP_WALK_SCALE`. `walk` in `controls.ini` wins. | - |

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_AGILITY` | unset (Agility SDK 1.620 from `bin\D3D12\`) | `0` | - | Manifest | `0` runs on Windows' own D3D12 runtime instead of the bundled Agility SDK; buffer views then fall back to by-element. Without a `bin\D3D12\D3D12Core.dll`, or with one of another version, larp also asks Windows for that runtime or version. For bisecting `0x887A0005`. | - |
| `LARP_COMMIT` | 0 | - | - | Manifest | not described yet | - |
| `LARP_COMMIT_BUILT` | - | - | - | Manifest | not described yet | - |
| `LARP_CONTROL` | `0` | `0`, `1` (and the other words `LARP_D3D12_DEBUG` takes) | - | Runtime | Opens the control port for test tools on this PC (`docs/control-port.md`): figures, pictures of the next frames, pad and keyboard input, the settings menu's options for this run, pixel and view read-back. On 127.0.0.1 only. Leave it off for play. | - |
| `LARP_CORES` | `fast` | `fast`, `ccd`, `title`, `free` | - | Manifest | Where the game's threads run. `fast` binds them to the CPU's better cores (the larger-cache CCD of an X3D part, or the performance cores of a hybrid CPU) and leaves every other thread on all cores; on a CPU whose cores are all alike, including symmetric multi-CCD parts such as a Ryzen 9 5950X / 7950X / 9950X, nothing is bound. `ccd` is `fast` but binds to the first CCD on symmetric multi-CCD parts (may help CPU-bound low-settings runs; gave more long frames while streaming, #1802). `title` follows the game's own console placement, one host core per console processor. `free` binds nothing. | - |
| `LARP_DARK_TITLE` | `auto` | `auto`, `1`, `0` | - | Manifest | Applies Windows 10/11 dark title bar (`auto` follows system theme). | - |
| `LARP_DATA_DIR` | unset (`%LOCALAPPDATA%\larp\data`; without it `$XDG_DATA_HOME` or `~/.local/share`, then `larp/data`, keeping an existing `<cache base>/larp/data` until the new folder exists) | `<folder>` | - | Manifest | Root for persistent local storage — what titles write and must keep (saves, settings), kept separate from the cache, which may be deleted at any time. An empty value is as unset; the launchers set it next to `larp.exe`. | - |
| `LARP_DXC_JOBS` | `min(cores, 4)` | `<1..16>` | - | Manifest | Build-time worker cap for parallel `dxc` replacement shader compilation in `apps/larp/build.rs`. Every source goes through the pool, largest first; each `dxc` peaks near 260 MB, so the default stays near 1 GB. | - |
| `LARP_FLIGHT_MOUSE` | off | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Manifest | In an aircraft's pilot seat, with flight keys bound (`flight_*`), the mouse flies pitch / roll instead of turning the camera (`flight_mouse` in `controls.ini`, same switch words). Needs build 1.0.2.1. | - |
| `LARP_FRAME_RATE` | unset (title's own) | `30`, `40`, `60`, `<1..1000>`, or `uncap` (also `unlimited`, `0`) | - | Manifest | Frame-rate cap the title aims for (the frame interval it asks for and the least step of its game clock). larp's own frame clock follows it: `uncap` never waits and a rate above 60 adds 120 Hz and the primary display's refresh to the modes the title sees; 1 to 60 is a floor, so the clock never runs faster than that rate or than the interval the title asks for (40 is an even 25 ms). Wins over `settings.ini`. | - |
| `LARP_GAME_DIR` | unset | `<folder>` | - | Manifest | The user's dump of the title. An empty value is as unset. | - |
| `LARP_HAPTICS_GAIN_DB` | `8.0` | float dB, `-24` to `+24` | - | Runtime | Gain in dB applied to the `PadHaptics` USB actuator stream; a value outside the range is clamped to it. Also adjustable live (`0` to `+14 dB`) in `F10 → Controls`. | - |
| `LARP_HAPTICS_LOG` | `0` | `0`, `1` | - | Manifest | Logs `PadHaptics` mixer frame rates, drops, and peak levels every 5 seconds. | - |
| `LARP_HOST_FP16` | 0 | - | - | Manifest | not described yet | - |
| `LARP_HOST_MAX_WAVE` | - | - | - | Manifest | not described yet | - |
| `LARP_HOST_NAME` | unset | `<file name>` (e.g. `host.exe`) | - | Manifest | From the start of `run --execute` until the mods are loaded (a `winmm.dll` proxy beside `larp.exe`, MFG Unlocker, `mods\`; a library loaded early, such as NVIDIA's, can pull the proxy in on its own), the process' main module goes by this file name, in the same folder, for mods that only start in a host program they know (`GetModuleFileNameW(NULL)` in their `DllMain`). Put back right after, so larp's own path is unchanged. `winmm.dll` is delay-loaded, so a proxy beside `larp.exe` is loaded by full path at that point instead of at process start; the log and the run summary name the `winmm.dll` in use. | - |
| `LARP_HUD_PLACEMENT` | `centered` | `centered`, `screen edges` | - | Manifest | Experimental radar placement on native ultrawide output. | - |
| `LARP_HUD_SCALE` | `100%` | `50%`, `75%`, `100%`, `125%`, `150%` | - | Manifest | Experimental radar size, anchored at the bottom left. | - |
| `LARP_IME_DETACH` | - | - | - | Manifest | not described yet | - |
| `LARP_INPUT_RECORD` | unset | `<path>` | - | Manifest | Writes the pad the title is given (host slot 0, or the first connected pad, or the keyboard's stand-in pad with no pad: after a real pad, the mouse and keyboard mapping and an input script are merged) to `&lt;path&gt;` as an input script `LARP_INPUT_SCRIPT` replays as it is. Changes only: `down`/`up` per button, a stick line when an axis moved more than 0.05 from the value last written, a trigger line likewise, rest and full travel always. Times: `&lt;seconds&gt;s` since the process started until the world appears, then `w&lt;seconds&gt;s` since the world's first frame, so a replay's drive lines up however long its load takes. Written by a thread of its own, flushed every second and at exit; a file that cannot be made or written is said once in the log and the recording stops, play goes on. Mouse look with the direct camera (`LARP_MOUSE_CAMERA`, on by default with mouse and keyboard) turns the camera without the pad and is not recorded. Full text: `crates/larp-hle/src/modules/gameinput/record.rs`. | - |
| `LARP_INPUT_SCRIPT` | unset | `<path>` | - | Manifest | A text file of timed steps that press pad slot 0's buttons, sticks and triggers, for runs nobody plays (test harnesses). One step a line: `&lt;seconds&gt;s` (since the process started), `f&lt;frame&gt;` or `w&lt;seconds&gt;s` (since the world's first frame: the first of 30 frames in a row of 1,000 draws or more; in a script with a `w` step the world's coming drops the steps before it still to happen and lets go of what they hold), then `press &lt;button&gt; [&lt;ms&gt;]`, `down &lt;button&gt;`, `up &lt;button&gt;`, `stick l&#124;r &lt;x&gt; &lt;y&gt;` or `trigger l&#124;r &lt;v&gt;` or `mark &lt;n&gt;` (no input: logs `input script: mark &lt;n&gt;` with the time and the player's seat); `#` starts a comment. The script's state is added to the host pad in that slot. An unreadable file or a bad line plays none of it. Full format: `crates/larp-hle/src/modules/gameinput/script.rs`. | - |
| `LARP_KEYBOARD_DRIVING` | `1` in Classic PC, `0` otherwise | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Runtime | At the wheel, W / S are gas / brake, A / D steer, Space is the handbrake, and Shift / Ctrl lean (build 1.0.2.1). Also `keyboard_driving` in `controls.ini` (same switch words). | - |
| `LARP_LINEAR_BATCH` | 0 | - | - | Manifest | Copy adjacent texture rows together when both layouts are contiguous. | - |
| `LARP_MFG_UNLOCKER` | `0` | `0`, `1` *(or `true`, `on`)* | - | Manifest | Enables the built-in native MFG unlocker (`2x`–`6x` on RTX 40 Ada with DLSS-G 310.1+/310.7+ / OTA `.bin` and RTX 50 Blackwell) and loads an external `winmm.dll` / `MFGUnlocker.dll` from `&lt;exe&gt;\mfg\`, `&lt;exe&gt;\..\mfg\`, `%LOCALAPPDATA%\larp\{mfg,mfg-unlocker}\`, `%LOCALAPPDATA%\darner\{mfg,mfg-unlocker}\`, or `&lt;exe&gt;\winmm.dll` before D3D12/Streamline init if present (also the `F10` **MFG Unlocker** toggle: **Frames** tab, under *Compatibility mods*). With `LARP_FG_BACKEND` unset, picks `streamline` automatically when both an external unlocker DLL and Streamline files are found; skips loading the external DLL if Streamline files are missing to avoid NGX `0xBAD00001`. On RTX 20/30, an external unlocker's NGX detours can break DLSS SuperSampling (`0xBAD00004`, `#818`/`#1080`) while Streamline FG still works; a one-shot warning is logged. Unset is not `0`: an MFG Unlocker found in larp's own folder (`&lt;exe&gt;\winmm.dll`, `&lt;exe&gt;\mfg\`, `&lt;exe&gt;\..\mfg\`; known by its version resource, not its name) is used as with `1`, and OptiScaler beside `larp.exe` with `FGInput=dlssg` picks the Streamline backend; `0` (`false`, `off`, `no`) keeps an unlocker that was not asked for out. Setup: [setup-and-quickstart.md](setup-and-quickstart.md#6-mfg-unlocker-and-streamline-dlss-frame-generation), [frame-generation.md](frame-generation.md). | - |
| `LARP_NO_ADVISOR` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Runtime | Silences startup NVIDIA shader heap and XMP/EXPO RAM speed warnings. | - |
| `LARP_NO_MODS` | `0` | `0`, `1` | - | Manifest | Skips loading `.dll`/`.asi` files from `mods\` when `1`. | - |
| `LARP_PAD_EFFECTS_LOG` | `0` | `0`, `1` | - | Manifest | Logs PS5 R2 vehicle throttle notch state transitions. | - |
| `LARP_PATCH_INSERTQ` | on | any switch word | - | Manifest | On a CPU without SSE4a (Intel), each `insertq` the title runs becomes, where it first faults, a call to native code doing its work, instead of an exception emulated at every execution. `0` emulates every execution (for comparison). | - |
| `LARP_PGO_DIR` | - | - | - | Manifest | not described yet | - |
| `LARP_PGO_FLUSH_SECS` | - | - | - | Manifest | not described yet | - |
| `LARP_PGO_GEN_DIR` | - | - | - | Manifest | not described yet | - |
| `LARP_PGO_RESET_SECS` | - | - | - | Manifest | not described yet | - |
| `LARP_RELAUNCHED_FROM` | - | - | - | Manifest | not described yet | - |
| `LARP_RELEASE_DEFAULTS` | 1 | - | - | Manifest | Apply the executable's release settings to missing values. | - |
| `LARP_SAVE_IN_CALL` | 0 | - | - | Manifest | not described yet | - |
| `LARP_SDL_PATH` | Folder containing `larp.exe` | Folder containing `SDL3.dll` | - | Manifest | Sets where the optional SDL controller backend looks for its DLL. See the [controller guide](controls-and-input.md) for SDL and native DualSense support. | - |
| `LARP_SHARPENING` | `off` (`0`) | `off`, or `<0..1>` | - | Manifest | Sharpening of the upscaled picture: FSR's own under FSR, NVIDIA Image Scaling's under DLSS, none with the title's own upscaler. | - |
| `LARP_SKIP_BINK` | `0` | `0`, `1`, `all` | - | Runtime | Skips Bink movies: `1` those that play once (logos, intros), `all` the looping ones too (menu backgrounds, which then stay dark). Movies looked up by `GetProcAddress` are not wrapped. | - |
| `LARP_TITLE_MEMORY` | `process` | `title`, `process` | - | Runtime | What `XMemGetWorkingSetStatistics` tells the title it uses. `process`: everything the process has committed (larp's own memory included). `title`: only the title's own memory (its `XMemVirtualAlloc` reservations' committed pages, its default-allocator blocks and its physical pages); the `title memory:` info line then shows both. Another value is taken as `process`, with a warning. | - |
| `LARP_TRAINER` | `0` | `0`, `1` | - | Manifest | Maps Z-ROX shared controller-hold page at `0x5A52_4F58_0000`. | - |
| `LARP_TRANSLATE_PREPASS` | 0 | - | - | Manifest | not described yet | - |
| `LARP_VEHICLE_AUTO_CENTER` | `1` (on) | `1`/`on`, `auto`, `0`/`off` | - | Runtime | `0` keeps the vehicle camera where you left it (no auto-center); `auto` holds it free for 1.5 s after mouse motion, then auto-centers smoothly (build 1.0.2.1). Also `vehicle_auto_center` in `controls.ini`. | - |
| `LARP_VIEW_LIMIT` | - | - | - | Manifest | not described yet | - |
| `LARP_WAIT_SPIN_US` | `0` (off) | Integer microseconds, capped at 200 | - | Manifest | Polls briefly before blocking on title single-object waits with a nonzero timeout. Alertable waits bypass polling. A longer spin uses more CPU and can extend a finite wait. | - |
| `LARP_WALK_SCALE` | `0.4` | `0.1`-`0.95` | - | Manifest | Left-stick length while the walk key is held (`walk_scale` in `controls.ini`). | - |
| `LARP_WEATHER_FIX` | `0` (off) | `0`, `1` | - | Manifest | Experimental fix for the title's stuck weather (also the `F10` `weather_fix` row and `weather_fix` in `settings.ini`; the variable wins): clears expired weather holds, lets go of weather locks that scripts leave behind, and sets the season of the story chapter reached. Read once at start; one hook, placed only when every checked byte of the game's code is as expected. Game build 1.0.2.1 only; other builds are left untouched. `0` is the off switch. See [weather.md](weather.md). | - |
| `LARP_WEATHER_PROGRESSION` | `0` (off) | `1` to install | - | Manifest | The combo base's weather progression fixes (19353fc; on that base the switch was named `LARP_WEATHER_FIX`, which here is the stuck-weather fix above): a weather override's `persist_after_overtime` no longer outlives the preset it belongs to (`SET_WEATHER_TYPE` honours `bPersist`); the seasonal lookup resolves generic and cross-season types; `CLEAR_WEATHER_TYPE_PERSIST` works mid-overtime; `_RESET_WEATHER_OVERRIDES` releases what it should; the Stage-2 release and the forecast clock include the day and time offsets; the day-0 pattern lookup no longer wraps. Eleven sites; the one at the entry of the weather update (expired holds, the season of the story, the free-roam watchdog) is installed only while the stuck-weather fix (`LARP_WEATHER_FIX` / `weather_fix`) is not placed, since that fix covers the same three faults there; then ten. Every site is verified against the loaded image before anything is placed. Ported from [sov87/larp-weather-fix](https://github.com/sov87/larp-weather-fix) (GPL-3.0-or-later). | - |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_LIGHTING_PHASE_SMALL_CCD` | 0 | - | - | Runtime | not described yet | 2026-12-20, r126 flat |
| `LARP_LIST_WORKER_SMALL_CCD` | 0 | - | - | Runtime | not described yet | 2026-12-20, r126 did not isolate an effect |
| `LARP_LONGEST_FIRST` | 0 | - | - | Manifest | Prioritize longer recording jobs in the title's work queue. | - |
| `LARP_SUBRENDER_WORKERS` | 5 | - | - | Manifest | Set the number of parallel recording workers used by the title. | - |
| `LARP_UNFOCUSED_HIGHQOS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Keep scheduling priority elevated when the game loses focus. | 2026-12-20, 53.52 fps visible without focus, 53.45 focused |
| `LARP_UNFOCUSED_WDDM_HIGH` | - | - | - | Runtime | not described yet | - |

### Picture option

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_EXPOSURE` | `0.0` | `-2.0` .. `+2.0` | - | Manifest | Live brightness offset in EV (also adjustable live in the `F10` menu). The `F10` menu's choices step by `0.25` between `-1.0` and `+1.0` and by `0.5` beyond; the variable takes any value in range, e.g. `0.1`. | - |
| `LARP_FIRST_PERSON` | `0` | `0`, `1` | - | Manifest | The title's own first-person view (also the `F10` `first_person` row and `F7` in game). Game build 1.0.2.1 only. | - |
| `LARP_KEEP_GRAPHICS_PIPELINES` | `0` (off) | `0`, `1` | - | Runtime | Keeps warmed graphics pipelines in system RAM to reduce first-use hitches. Enable only with **64 GB or more of installed system RAM** and sufficient Windows commit headroom. The page file and memory committed by other processes affect that headroom. The log reports current commit and the limit at startup, warns below 64 GiB of startup headroom, and checks every 30 seconds for headroom below 8 GiB during play. Set `keep_graphics_pipelines = on` under `[layer]` in `data\&lt;title id&gt;\settings.ini` for a persistent setting. The environment variable takes precedence when set. Restart to apply. | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CRASH_DUMP_INSIDE` | unset (off) | any switch word | - | Runtime | `1` writes the crash dump from inside the crashing process, as earlier builds did, in place of a second `larp.exe`. That way can freeze the game at a crash, not responding, with a 0-byte `crash-….dmp.part` (a thread stopped by the dump held a lock the dump needed). Only for comparing the two ways or when the second process is blocked; under Wine/Proton the dump is always written this way. The crashing thread then waits for the dump at most 2 min (`small`) or 20 min (`full`), as in earlier builds. (A second `larp.exe` that cannot be started also leaves the dump to the process, which is then given a minute more.) | - |
| `LARP_FRAME_CCD_SPLIT` | 0 | - | - | Runtime | not described yet | - |
| `LARP_LANE_BALLAST` | unset (off) | loads joined by `;`, or `live` | lane_ballast | Runtime | Larp-perf, a measuring fake, needs `LARP_ASYNC_COMPUTE=1` and not `LARP_ONE_QUEUE=1` (else it refuses and the log says so): a made-up compute load on the host's compute queue beside a part of each frame, to measure how many ms of compute the card takes there for how much frame time. It writes a 1 MB buffer of its own; nothing of the title's moves and the picture is the same, the frame can only get longer. A load is `&lt;kind&gt;:&lt;ms&gt;@&lt;where&gt;`: kind `t` one large dispatch, `s` a chain of small ones with a barrier behind each; ms (0 to 20) what it takes by itself, for which it is sized at its first runs; where `first` (the frame's first graphics lists), 8 to 16 digits of a compute program's hash (the list with its first dispatch of the frame) or `rr` (Ray Reconstruction's list; none runs while `LARP_RR_QUEUE` has it on the compute queue). `+serial` behind it makes the graphics queue wait for it: the control, all of it must show. Up to 4. `live` starts with none and follows the control port's `set_switch lane_ballast`. A `lane ballast:` line each second says what each load did, or that its part was not seen; `get_stats` has the sums. Runtime only. | - |
| `LARP_LIST_FIRST` | off | `1` to enable | - | Runtime | Larp-perf, with deferred lists (`LARP_DEFER_LISTS`): the threads that translate and submit the title's lists run at the priority of the title's job pools (highest with `LARP_RECORD_SIDE=1`, else above normal), and a submission translates its own queued lists instead of sleeping until a thread takes them. | - |
| `LARP_PATCH_CLZERO` | - | - | - | Manifest | not described yet | - |
| `LARP_PATCH_WAITS` | - | - | - | Manifest | not described yet | - |
| `LARP_SMOOTH_STEERING` | `0` (off) | `0`/`off`, `1`/`on`, or `30`-`500` (ms) | - | Runtime | Progressive exponential keyboard steering ramp while driving (`Seat::Driver`; `smooth_steering` in `controls.ini`, read at startup). `1`/`on` uses a `120 ms` attack time constant (`0.55×` on release); a number `30`-`500` sets custom ms. Bypasses on-foot, aircraft, radial wheel, map, and puzzle drag. | - |
| `LARP_TITLE_DENOISERS` | auto | `0`, `1` | - | Manifest | `0` disables both spatial filters & temporal history; `1` leaves all title denoisers intact even with RR enabled. | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CAPTURE` | - | - | - | Manifest | not described yet | - |
| `LARP_CRASH_DUMP` | `small` | `small`, `full`, `0` | - | Manifest | On a crash nobody handles, writes a memory dump (`crash-&lt;time&gt;-&lt;pid&gt;.dmp`) next to `crashes.log`, to open in WinDbg or Visual Studio. `small`: threads, stacks, the memory they point at and the modules' globals (about 250 MB). `full`: all of the process's memory (often over 10 GB, which can take longer than the title's 30 s watchdog: set `LARP_TITLE_WATCHDOG=0` with it, or the dump may be cut off and left as `.dmp.part`). `0`: none. The dump is written by a second `larp.exe` started for it (`larp crash-dump`, seen briefly in Task Manager), so a crash cannot freeze the game while dumping. The crashing game makes the dump file itself, readable by your account only and never over an existing file, and hands that file and itself to the second `larp.exe`, which serves only the game that started it. If the dump is not done within 2 min (`small`) or 20 min (`full`), that helper ends the game (the crashing thread itself waits a minute longer than that before it goes on without a dump). The crash log then says `larp: memory dump written: …` or `larp: no memory dump: &lt;why&gt;`; when the helper had to end the game neither line is written, and the unfinished `crash-….dmp.part` stays. The newest 3 are kept. A dump can hold account names, paths and tokens from memory: don't attach one to a public issue; share it privately if a maintainer asks for it. | - |
| `LARP_EMIT_DUMP` | - | - | - | Manifest | not described yet | - |
| `LARP_LIGHTING_PHASE_CCD_BENCH` | 0 | - | - | Runtime | not described yet | - |
| `LARP_LIGHTING_QUEUE_TRACE` | 0 | - | - | Runtime | not described yet | - |
| `LARP_LOG` | unset (`info` in release builds; `info,larp=debug` in diagnostics builds) | `<filter>` (e.g. `larp_loader=trace,info`) | - | Runtime | Tracing log filter for `play.log`; falls back to `RUST_LOG` when unset. In a release build the filter is capped at info level however it is set. | - |
| `LARP_LOG_ASYNC` | 0 | - | - | Runtime | Write logs from a background worker. | - |
| `LARP_LOG_ASYNC_MB` | - | - | - | Runtime | not described yet | - |
| `LARP_LOG_DETACH_DRAIN` | 0 | - | - | Runtime | not described yet | - |
| `LARP_NOISE_DIAG_BUILDS` | 0 | - | - | Manifest | not described yet | - |
| `LARP_RECORD_POOL` | `40000` | `0` disables; positive integer (clamped to `20,000..=40,000`) | - | Runtime | Windows-only experimental record-pool capacity and overflow guard. Positive values keep the guard and request the clamped capacity; growth occurs only for the known image layout and an allowlisted, bounds-checked memory region. `0` skips both patches and restores stock behavior, including the original exhaustion risk. Runtime-only (`Cache: NONE`). | 2026-12-20, four drives without measured cost |
| `LARP_RECORD_SET_GUARD` | off | `1` | - | Runtime | Experimental. Only `LARP_RECORD_SET_GUARD=1` requests the type-0x1a overflow guard on retail 1.0.2.1 (BLAKE3 `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`). A second observed thread permanently disables trimming and compaction for that address. The hook cannot lock the original push. Both helper ABIs and the assumed 48-byte push await live retail verification. Remove the flag and enable by default only after confirming those assumptions, ownership and locking, and recording before/after counts, used bytes and a valid post-compaction walk in a long session. Remove the hook and flag if those checks cannot be satisfied. | - |
| `LARP_STACKS` | - | - | - | Runtime | not described yet | - |
| `LARP_STACKS_AT_KILL` | `0` | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | - | Runtime | `1` prints every thread's stack when the title's 30 s watchdog kills the run (write to address 0, `+0x23cf683`), to name what the frame loop was stuck in. | - |
| `LARP_TELEPORT` | `0` | `0`, `1` | - | Runtime | For measuring: the control port's `teleport` (`x`, `y`, `z` in metres, `heading` in degrees) puts the player, on foot, there through the title's own function. `LARP_BENCH_CAM=1` has it too. Build 1.0.2.1 only. Runtime only. | - |
| `LARP_TITLE_WATCHDOG` | unset (left alone) | `0` | - | Runtime | `0` tells the title's 30 s watchdog to quit (1.0.2.1 only), so a long stall is not ended as a crash at `+0x23cf683`. A real hang then stays a hang. | - |

### Test only

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_MENU_SHOT` | - | - | - | - | not described yet | - |
| `LARP_PAD_SECONDS` | - | - | - | - | not described yet | - |
| `LARP_PGO_TEST_DIR` | - | - | - | - | not described yet | - |
| `LARP_TEST_663_UPSCALER_SCALE` | - | - | - | - | not described yet | - |
| `LARP_TEST_CAMERA_FRAME_RATE` | - | - | - | - | not described yet | - |
| `LARP_TEST_CAMERA_NITS` | - | - | - | - | not described yet | - |
| `LARP_TEST_CAMERA_SWITCH` | - | - | - | - | not described yet | - |
| `LARP_TEST_F10_CONTROLS_CHILD` | - | - | - | - | not described yet | - |
| `LARP_TEST_LAYOUT_LABELS_CASE` | - | - | - | - | not described yet | - |
| `LARP_TEST_OVR` | - | - | - | - | not described yet | - |
| `LARP_TEST_OVR_NEVER` | - | - | - | - | not described yet | - |
| `LARP_TEST_RESET_CAMERA_EXPECTED` | - | - | - | - | not described yet | - |

## Shader translation

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_BITCODE_BYTES` | 0 | - | - | Manifest | Write shader bitcode in blocks of little-endian bytes. | - |
| `LARP_CUT_BARRIERS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Remove redundant barriers within a shader block. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_BFE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Fold redundant bit field extraction operations. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_CLASS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Test floating-point classes using integer bits when the class mask is constant. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_DECODE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Grow the instruction index only as the decoder reaches new offsets. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_FAULT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Compute the ring position only on the fault path. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_FENCE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Keep shader memory fences only for the memory types requiring synchronization. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_HALF` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Use a shorter sequence of bit operations to pack half-precision values. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_MASK` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Remove bit masks when the value is already in range. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_MUL24` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Use masks to extract the low 24 bits of multiply operands. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_NORM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Simplify normalization operations for fixed bit widths. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_SHADOW_LOADS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Reuse light records and combine adjacent reads when tracing shadow rays. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_SHIFT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Simplify shifts used in shader address calculations. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_SMEM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Combine fixed-offset scalar buffer reads into a single vector read. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_CUT_USHORT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Read aligned 16-bit buffer elements from a single 32-bit word. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_F16_NATIVE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Use native 16-bit operations for eligible half-precision conversions. | - |
| `LARP_GATHER18_TABLE_HOIST` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Reuse descriptor table address calculations in Gather_Classified_18. | - |
| `LARP_JOIN_EDGES` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Shader translation: empty edge blocks are left out, so a loop whose exits all lead to one place has one exit block as DXC writes it. Fewer registers on AMD (for example 144 to 72 VGPRs). Exact: no instruction moves. Measured on an RX 7900 XT under Windows only, never under vkd3d-proton. Part of the shader cache key. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_LEGACY_MUL_FAST` | `3` | `0`, `1`, `2`, `3` | - | Shader | Larp-perf: `v_mul_legacy_f32` (0 × anything = +0) as the product with one unordered compare of it against zero, not one of each factor. `1`: that only; a product of two non-zero factors that is a NaN, or that underflows to -0, gives +0. `2`: also no compare where neither factor can be an infinity or a NaN made in the program (a division, a root, a logarithm, an exponential, an overflowing constant, built bits), taking what the program is given as finite. `3`: no compare unless a factor is such a result itself; a NaN may show as a black or bright dot. Shaders are translated again when it is changed. (`2`/`3` ported from vfrcp/Larp-vfrcp e27eb73.) | 2026-12-17, median fell from 26.8 to 22.3 ms |
| `LARP_LEGACY_MUL_STAGES` | 0 | - | - | Shader | not described yet | - |
| `LARP_LIBDEFLATE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Use libdeflate to decompress and check compressed data. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_LOOP_EXIT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Shader translation: a loop that reaches its iteration limit leaves through its own exit instead of returning from inside the loop. The AMD compiler kept the whole program's values live through such loops (for example 256 VGPRs with spills down to 144). A lane stopped by the limit then goes on after the loop (a pixel is no longer discarded there). Measured on an RX 7900 XT under Windows only, never under vkd3d-proton. Part of the shader cache key. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_MESH_BATCH` | - | - | - | Manifest | not described yet | - |
| `LARP_MESH_LOOP` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Shader | Shader translation (LARP-SHADER-2): a mesh program of a console group of 64 to 128 threads (whole waves of 32) is declared as one wave of 32 threads that runs its code once per wave of the group, as those threads; NVIDIA keeps a whole mesh group in one warp, so a lane then holds one pass's state, not four. Programs it would change the meaning of (group shared memory, barriers, thread ids other than the flat index, output counts made of what cannot be made once before the loop, a wave operation in a program some of whose lanes may return early; an empty group's return, which every lane takes, is not one — ported from `vfrcp/Larp-vfrcp` `39d1f91d`, GPL-3.0-or-later) are left as they were. Shaders are translated again when it is switched. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_MESH_PREPASS` | `0` | `1` (the two programs of the port: `df4b2c77+a6a6702e`), hash prefixes of 4 to 16 hex digits (`<hash>+<hash>`) or `all`; unset/empty/`0` off | - | Runtime | Mesh vertex prepass (`crates/larp-shader/src/emit`, `crates/larp-gpu/src/{pipeline,draw,list/thin}.rs`; ported from `vfrcp/Larp-vfrcp` `d66754e0` and `4dc383f5`, GPL-3.0-or-later): a listed mesh program runs as two programs — its own code lowered as a compute program storing output counts, vertex/primitive outputs and packed indices into a ring of 1 KiB pages in a 256 MiB prepass buffer (`u247` space 1), and a thin mesh program reading the record (`t247`) and writing it out with the original signatures, maxima and group size. Consecutive mesh dispatches of listed programs with only state changes between them are held by the deferred list translator (`LARP_DEFER_LISTS`) and executed in two passes with one compute-to-shading barrier per run. Prepass forms are translated asynchronously by two background workers; draws run as before until ready. Runtime-only (keeps the warm manifest; base DXIL and shader cache keys unchanged). Off also in a release run (which set `1` before): default since 21 Dec, measured -0.59 ms native RR off, with `LARP_NATIVE_COMPUTE_QUEUE`'s set. | 2026-12-21, as one set (22.12 to 21.53 ms, native, RR off) |
| `LARP_MESH_PREPASS_DRAWS` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Sub-knob of `LARP_MESH_PREPASS` (`vfrcp/Larp-vfrcp` `4dc383f5`, GPL-3.0-or-later): `1` keeps non-prepassed draws inside a held prepass run (drawn in order during the run's second pass). Off by default (wider lists showed artifacts). Runtime-only. | - |
| `LARP_MESH_PREPASS_WAIT` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Sub-knob of `LARP_MESH_PREPASS` (`vfrcp/Larp-vfrcp` `4dc383f5`, GPL-3.0-or-later): `1` records a global pre-wait (`Wait::PrepassBefore`) before every prepass compute dispatch. Runtime-only. | - |
| `LARP_MESH_REPACK_K1` | 0 | `0`, `1`, `decl64` | - | Runtime | Use a 64/64 mesh declaration with the original records and group count. | - |
| `LARP_MESH_REPACK_ONLY` | built-in program list | - | - | Runtime | Limit mesh repacking to selected programs. | - |
| `LARP_SHADER_DXIL_EVICT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Release unused compiled shader bytes. | 403 MB less, no reload (pc5-memb) |
| `LARP_SHADER_LOOP_LIMIT` | Per-stage limits | Positive 32-bit integer, decimal or `0x` hex | - | Shader | Diagnostics builds can override the translated loop iteration limit. Unset, invalid, `0` or `1048576` selects the stage defaults (128 for pixel, 256 for vertex or mesh, 4096 for compute). | - |
| `LARP_SHADER_REPLACE` | `bin\shader-replace` | `<folder>`, `0` | - | Manifest | Folder of replacement shaders; `0` runs every shader as translated (no folder needed). For bisecting `0x887A0005`. | - |
| `LARP_STATIC_VIEW_PROMO` | `all` | unset or `all`: every program; `1`: gated (700 instructions, 12 views); `0`: off | - | Shader | STATICVIEW-1, launch, read once (port of larp-more-better v0.8.0's static view promotion, GPL-3.0-or-later): a compute program's typed views that it loads from one fixed table entry are declared as registers of their own, so the program no longer reads the entry's slot from its list and picks the view from the heap by it. Off: every translation, its root signature and its cache entry are as before the port. `all`: default since 21 Dec, measured -0.59 ms native RR off, with `LARP_NATIVE_COMPUTE_QUEUE`'s set. | 2026-12-21, as one set (22.12 to 21.53 ms, native, RR off) |
| `LARP_UNIFORM_JOINS` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Track values that remain uniform across shader control flow joins. | - |
| `LARP_XLATE_LOADS` | `dom` | - | - | Shader | Select how the translator reuses earlier shader loads. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_DIRECT_CBV` | `0` (off) | `0`, `1` | - | Shader | Larp-perf, NVIDIA only: a table's constant view read at fixed offsets through a root view of its own (`DirectConstant`) is a root CBV read by constant rows, not a root SRV read raw. In play the views are on 16 bytes (half are not on 256, D3D12's step for CBVs); NVIDIA's root CBVs read from a 16-byte address as it is (probed on an RTX 4070 SUPER). A view off 16 bytes reads zeros (said once). Shaders are translated again when it is switched. | - |
| `LARP_DIRECT_CBV_SHIFT` | `0` (off) | `0`, `1` | - | Shader | ROOT-VIEWS-50, with `LARP_DIRECT_CBV=1` and direct views on: a direct view's root CBV is bound at its first byte taken down to 256 bytes, and the shader adds the 16-byte rows between (a user-data dword the host sets at each bind). The RTX 5080 reads a root CBV with the low 8 address bits dropped, so without it every view off 256 was copied on the card at every draw (thousands a frame). Also turns `LARP_DIRECT_BUFFERS_HOST` on (buffer views read their host copy, not stale title memory) unless that is set to `0`. Shaders are translated again when it is switched. | - |
| `LARP_LOAD_SPEC_BUDGET` | - | - | - | Manifest | not described yet | - |
| `LARP_NATIVE_2DC364DF` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Select native code for shader 2DC364DF. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_NATIVE_34FB51B8` | 0 | - | - | Manifest | Select native code for shader 34FB51B8. | - |
| `LARP_NATIVE_87DF9971` | - | - | - | Manifest | Select native code for shader 87DF9971. | - |
| `LARP_NATIVE_8BBCBDA6` | 0 | - | - | Manifest | Select native code for shader 8BBCBDA6. | Crashed at world load twice when enabled |
| `LARP_NATIVE_915ED81E` | - | - | - | Manifest | Select native code for shader 915ED81E. | - |
| `LARP_NATIVE_940C2635` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Select native code for shader 940C2635. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_NATIVE_AHEAD` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | On unless set; set, only `1` is on and `0` (or any other value) is off. Acts only where a native compute program is switched on (`LARP_NATIVE_&lt;hash&gt;`): its native pipelines are made when its host pipeline is, by the thread that makes that one (a pipeline worker while the menu is held), not at the program's first dispatch by the thread that records it (one first dispatch held a frame 2.4 s, MEM-STALL-1). One `native compute: made ahead of its first dispatch` line per pipeline made so. Off (`0`, the default before): made at the first dispatch. Restart required; changes no pipeline or cache key. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_NATIVE_COMPUTE_QUEUE` | `1` | unset or `1`: on; `0` turns it off | - | Runtime | Send eligible native compute work to the compute queue. On: default since 21 Dec, measured -0.59 ms native RR off, as one set (`LARP_NATIVE_COMPUTE_QUEUE=1`, `LARP_NATIVE_COMPUTE_RT=1`, `LARP_STATIC_VIEW_PROMO=all`, `LARP_MESH_PREPASS=0`). While it is on `LARP_ASYNC_COMPUTE` decides nothing; it is inert with `LARP_ONE_QUEUE=1` or in a build without `defer-lists`. Restart required. | 2026-12-21, as one set (22.12 to 21.53 ms, native, RR off) |
| `LARP_NATIVE_F8425D3C` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Select native code for shader F8425D3C. | - |
| `LARP_NATIVE_IR` | 0 | - | - | Manifest | not described yet | - |
| `LARP_NATIVE_OUTPUT` | - | - | - | Manifest | not described yet | - |
| `LARP_NATIVE_SIZE` | - | - | - | Manifest | not described yet | - |
| `LARP_REG_BUDGET` | - | - | - | Manifest | not described yet | - |
| `LARP_ROOT_VIEWS` | `0` (off) | `0`, `1` | - | Shader | Bind buffer views directly in the root signature. | - |
| `LARP_ROOT_VIEWS_EXCEPT` | unset | - | - | Manifest | Exclude the listed shader programs from root view translation. | - |
| `LARP_ROOT_VIEWS_FOR` | - | - | - | Manifest | not described yet | - |
| `LARP_VODKA_A25ED0E3` | 0 | - | - | Manifest | Select the alternative implementation of shader A25ED0E3. | - |
| `LARP_VODKA_B1317A69` | 0 | - | - | Manifest | Select the alternative implementation of shader B1317A69. | - |
| `LARP_VODKA_EAE3498E` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Select the alternative implementation of shader EAE3498E. | - |
| `LARP_VODKA_F0C91B4D` | 0 | - | - | Manifest | Select the alternative implementation of shader F0C91B4D. | - |
| `LARP_VODKA_FOR` | off | hash prefixes (4 to 16 hex digits) and/or `pixel`, `mesh`, `compute`, `vertex`, joined by `+`; `1` for every program | - | Manifest | Shader translation (DRAW-TIME-1): the programs it names take the select-tree pass of `LARP_VODKA_PASSES` (bit 2097152), whatever that switch and `LARP_XLATE_SCOPE` say; only their keys change. A list with an item that is not understood names none. Log: `LARP_VODKA_FOR: N named program(s) translated with the select-tree pass, so far`. | - |
| `LARP_VODKA_PASSES` | `0` (off) | `1` for every pass ported, or a number (decimal or `0x` hex) of pass bits; `0`/unset off | - | Shader | Shader translation: clean-up passes over the translated DXIL from vodka 0.6.1 (skuza-oss/vodka a3afc7a) by way of dilih 1.4.1 (RicerBoy/DropItLikeItsHot b01eee1d2), with dilih's bit numbers: 131072 a raw read of more dwords than are taken reads up to the last one taken (the leading dwords stay; NVIDIA hosts only); 524288 a two-armed branch whose arms hold at most four instructions without an effect runs them above the branch and selects at the join (where an arm takes a component of a read or the branch tests a value below 0); 2097152 selects of selects under two conditions are one select under both, and what both sides of a select share comes out of it. dilih's other eight passes are not ported (`crates/larp-shader/src/emit/bitcode/opt/vodka.rs` says why: this tree has four of them in other forms, and four rest on an analysis it has in another form). On by default in dilih; off here. Programs the passes change are translated again. Part of the shader cache key. | - |

### Picture option

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CUT2_D4FX` | 0 | - | - | Manifest | not described yet | - |
| `LARP_CUT2_D4FX_SAY` | 0 | - | - | Manifest | not described yet | - |
| `LARP_CUT_UBFE` | - | - | - | Shader | not described yet | - |
| `LARP_LOOP_VER` | - | - | - | Manifest | not described yet | - |
| `LARP_LOOP_VER_SAY` | 0 | - | - | Manifest | not described yet | - |
| `LARP_REG_REREAD` | - | - | - | Manifest | not described yet | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_CLAMP_PROVE` | - | - | - | Shader | not described yet | - |
| `LARP_CONST_EXACT` | - | - | - | Manifest | not described yet | - |
| `LARP_CUBE_ARRAYS` | off | `1` to enable | - | Manifest | Shader translation (VODKA 599d6c41): the far lamp profile of the six point and capsule light programs is read from the cube array the title binds (face + 8 x profile), not from a 2D array, which read nothing. Keyed into those programs only. | - |
| `LARP_CUT2_0144` | 0 | - | - | Manifest | Apply a specialized translation to pixel shader 01444918b01f75f2. | - |
| `LARP_CUT2_3B8E` | - | - | - | Manifest | not described yet | About 2.5% slower |
| `LARP_CUT2_D4F7` | - | - | - | Manifest | not described yet | 2026-12-20, flat or slower |
| `LARP_CUT2_D4F7_SAY` | 0 | - | - | Manifest | not described yet | - |
| `LARP_CUT2_DE41` | - | - | - | Manifest | not described yet | 2026-12-20, flat or slower |
| `LARP_CUT_LICM` | 0 | - | - | Shader | Move invariant shader operations out of loops within a register budget. | - |
| `LARP_CUT_TABLE_WORDS` | 0 | - | - | Shader | not described yet | - |
| `LARP_CUT_VIEW_SHIFTS` | 0 | - | - | Shader | not described yet | - |
| `LARP_DENORM_EXACT` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): `v_cndmask_b32` and `v_mov_b32` with an absolute value keep a denormal (the sign bit alone is changed, as on the console; the host's `FAbs` flushes it), and `v_cvt_f32_f64` gives a zero of the same sign for a result under the least normal f32. Seen only where the result is read as bits. Test `denorm_exact_on_the_card`. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_DIRECT_ALONE` | 0 | - | - | Shader | not described yet | - |
| `LARP_DIRECT_BUFFERS` | `0` (off) | `0`, `1` | - | Shader | Read buffer data from direct bindings. | - |
| `LARP_DIRECT_BUFFERS_SRV` | 0 | - | - | Shader | not described yet | - |
| `LARP_DOM_PRESSURE` | off | `1` | - | Manifest | Experimental: a buffer reread in another block than the dominating read it would reuse (`LARP_XLATE_LOADS=dom`, and the reuse of reads of buffers the program never writes) keeps its own read when the reuse would hold the read's words through blocks where more than 128 words are already live. Rereads in the same block are reused as before. Keyed into the shader cache by program (unset: keys and code as before). An estimate, not a measured register count. | - |
| `LARP_EXCHANGE_PAIR` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation: a console wave64 program run as two host waves of 32 that exchange through group memory gives two words at one place in one exchange (the guarded first-lane read `v_readfirstlane_b32` and the halves of a 64-bit wave sum): two group barriers where there were four, the same values, two more dwords of group memory a console wave. Keyed into the shader and pipeline caches (the programs with such a place are translated again); governed by `LARP_XLATE_SCOPE`. Not yet measured in the game. | - |
| `LARP_EXPORT_CHANNELS` | 0 | - | - | Manifest | Preserve the channel selection of packed console exports. | - |
| `LARP_EXPORT_HALF` | 0 | - | - | Manifest | Use half-precision values for eligible pixel shader color exports. | - |
| `LARP_FAST_FP` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation: LLVM `fast` math flags on the 32-bit float adds, subtractions and products of the translated DXIL, except in what the position, depth, render-target or viewport index, clip and cull outputs are computed from, what a NaN or infinity test reads, quotients, and sums or products of a value that may be an infinity (a reciprocal, `log2`, `exp2`, `rsqrt`); the multiply and add `LARP_FMA_SPLIT` makes keep no flags (`crates/larp-shader/src/emit/bitcode/fastfp.rs`). The flags of vodka's `FAST_FP` (skuza-oss/vodka a3afc7a) by way of dilih 1.4.1 (RicerBoy/DropItLikeItsHot b01eee1d2; on by default there); the lowerings dilih's switch also changes (f16 narrowing, max/min, `med3`, sine and cosine, legacy multiply) are not ported. NOT exact: the driver may reassociate and fuse what carries the flags, so the picture changes wherever a NaN, an infinity, the sign of a zero or a last bit matters: check water foam, skin and clothing (depth-equal passes), shadows and reflections. It also lets the driver fuse a multiply and an add the console keeps apart (`v_mad_f32`, `v_mac_f32`: two roundings on the console, one if fused), unless `LARP_FMA_PRECISE` is on, which keeps that pair without flags. Not exact by definition, so not part of the shipped set (shaders are to stay exact); kept as a switch for comparison runs. Every shader with float arithmetic is translated again. Part of the shader cache key. | - |
| `LARP_FIRST_LANE_SELECT` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation: the first-lane read (`v_readfirstlane_b32`) of a console wave64 run as two host waves picks between the halves with one select (`upper has a lane and lower has none ? upper : lower`) instead of two nested ones. Same truth table; an RTX 5070 Ti (driver 610.88) compiled the nested form wrongly where no lane is active (upstream larpcity/larp ca056094, #5912, vanya890). A correctness fix, off here until a game run on the RTX 5080. Translates the programs with such a read again. Part of the shader cache key. | - |
| `LARP_FMA_PRECISE` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS, for RT-SHIMMER-2): the multiply-adds of a translation say which kind they are. The console fuses `v_fma_f32`, `v_fmaak_f32`, `v_fmamk_f32`, `v_fmac_f32`, `v_div_fmas_f32` and `v_fma_mix_f32` (one rounding); a translation writes them as DXIL `FMad` without a mark, which a driver may fuse or split place by place. With the switch every `FMad` of a module carries `!dx.precise !{i32 1}`, as DXC marks a precise `mad`, so the driver has to treat them alike: one rounding, the console's, on a card that fuses a marked `FMad` (test `fma_precise_is_one_rounding_on_the_card`). The multiply-adds the console does not fuse (`v_mad_f32`, `v_madak_f32`, `v_madmk_f32`, `v_mac_f32`, the legacy forms) are a multiply and an add without fast-math flags already; with `LARP_FAST_FP` the switch keeps that pair without flags. The console's fused f16 multiply-adds (`v_fma_f16`, `v_fmac_f16`, `v_pk_fma_f16`) are an f32 `FMad` narrowed, which rounds twice (off by one half where the f32 sum lands on a tie between two halves); with the switch and native halves (`LARP_F16_NATIVE=1` or `LARP_FP16_FULL=1`; to nearest even, no output modifier or clamp) each is one half `FMad`, marked: the exact sum rounded once on a card that fuses a marked half `FMad` (test `fma_precise_rounds_the_half_multiply_adds_once_on_the_card`); a NaN's bits are then the host's. The module's other `FMad` are marked with them: the f16 multiply-adds left in f32 (`v_fma_mixlo_f16`, `v_fma_mixhi_f16`, and all of them without native halves), the input interpolation, `LARP_CUT_NORM`'s quotient. With `LARP_FMA_SPLIT` also on the split wins for the console's fused f32 multiply-adds and a warning says so. In the build key; governed by `LARP_XLATE_SCOPE`. Log: `LARP_FMA_PRECISE: N multiply-add(s) lowered as FMad marked precise`. Not yet run in the game. | - |
| `LARP_FMA_SPLIT` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation: the console's fused f32 multiply-adds (`v_fma_f32`, `v_fmaak_f32`, `v_fmamk_f32`, `v_fmac_f32`) are a multiply then an add, each rounded, instead of DXIL `FMad`, which a driver may or may not fuse. From the bandaid larp fork by way of dilih 1.4.1 (RicerBoy/DropItLikeItsHot b01eee1d2; on by default there), which saw a tiled shadow pass shadow sunlit faces in 16 x 16 blocks under `FMad` on NVIDIA. Changes the last bit of every such sum: a picture change, check shadows and depth-equal passes. f16, f64 and mixed-precision multiply-adds and `v_div_fmas_f32` keep `FMad`. Programs with such an instruction are translated again. Part of the shader cache key. | - |
| `LARP_FP16_FULL` | `0` (off) | `1` to enable, `0` to disable | - | Shader | Experimental opt-in native SM 6.2 `half` (`f16`) lowering for unmodified GFX10 scalar and packed 16-bit float ops (`v_add_f16`, `v_sub_f16`, `v_subrev_f16`, `v_mul_f16`, `v_pk_add_f16`, `v_pk_mul_f16`) on GPUs reporting `D3D12_OPTIONS4::Native16BitShaderOpsSupported`. Keyed into the shader and pipeline caches. Tested on Windows NVIDIA Ada (Wave32); AMD Wave64 is not yet verified. | - |
| `LARP_FP16_NATIVE_CVT` | `0` (off) | `0`, `1`, `fast` | - | Shader | Larp-perf: with `LARP_FP16_FULL=1` on an NVIDIA card with native 16-bit operations, the console's f32 -&gt; f16 rounding to nearest even (16-bit results, d16 loads and stores) is the host's `fptrunc`, not ~40 integer operations, and its rounding toward zero (`v_cvt_pkrtz_f16_f32`, MODE's) that conversion stepped back toward zero where it rounded away, NaNs still made as the console makes them; both bit-exact on an RTX 4070 SUPER over every half value, midpoint and its neighbours (`a5b_...`). The title's heaviest pixel program: -46% DXIL instructions. Rounding toward zero stays as it was. `fast`: the same, but a NaN is taken as the host converts it (still a NaN, its sign and payload the host's), about nine integer operations fewer per conversion: half-heavy pixel programs -28% DXIL instructions. Shaders are translated again when it is switched. | - |
| `LARP_GATHER_BITS` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): a gather whose texels the program takes as packed words gives those words. On the host a gather through a float view turns a word below `0x00800000` into 0 and every NaN pattern into one NaN; where the gather gives a 0 or a NaN, the texel is read by a load, which keeps it. No difference where the view is an integer format. Four loads more per such gather: meant for the programs whose views are float formats, named by `LARP_XLATE_SCOPE`. Test `gather_bits_on_the_device`. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_GONE_ALL` | `0` (off) | `1` to enable, `0`/unset off | - | Manifest | Shader translation (TRANSLATOR-2): a compute program of 64-lane waves that runs as two host waves of 32 is often translated without its early exits, because every thread has to reach the group barriers. A wave the console ends there (no lane left) then walked the rest with no lane: nothing is stored, but scalar loads and loops ran on records the console does not read (`CS_Emit_Static_Model`, 9662515112a3f961, hung the card so in the title test). On, such a wave does what the console does, as the programs `by_hash/stripped_gone.rs` names do already. A program this leaves no form of 32-lane waves (which a host such as an RTX card refuses: `host pipeline: refused`) keeps the form it has without it. In the cache key of the programs it can change alone; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_HALF_EXACT` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): the console's 16-bit float results where the translation's way through f32 differs from them. `v_fma_mixlo_f16` / `v_fma_mixhi_f16` round the exact sum once, straight to the half, as RDNA2 does (the translation rounds to an f32, then to a half); the same for `v_fma_f16`, `v_fmac_f16` and `v_pk_fma_f16` where `LARP_FMA_PRECISE`'s half `FMad` does not stand (clamped, or rounding toward zero), and for sums of halves rounding toward zero. The clamp is taken on the half (a NaN and -0 give +0) and an output modifier on a half result does nothing (halves keep their denormals in the title). Its multiply-adds go through an f32 rounded to odd (Boldo and Melquiond), which needs the module's `FMad` marked precise, as `LARP_FMA_PRECISE` marks them. Test `half_exact_rounds_once_on_the_card`. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. | - |
| `LARP_HALF_LEAN` | unset | - | - | Manifest | Simplify rounding for multiply-adds that produce half-precision results in selected shaders. | - |
| `LARP_HALF_TIES` | - | - | - | Manifest | not described yet | - |
| `LARP_HOST_FLOAT` | `0` (off) | `0`/`off`, `1`/`on`, bitmask `1..7` | - | Manifest | Opt-in NVIDIA-only float lowering fast-paths (`1` / `on` enables `0b111`; bit `0` = native `FMax`/`FMin`, bit `1` = `legacy_mul` normal non-zero constant shortcut, bit `2` = `med3` clamp for two non-NaN constants). Gated strictly to DXGI `VendorId == 0x10de` at runtime (no-op on AMD/Intel) and folded into `shader_cache.rs` `build()` so `=0` and `=1` shader caches stay isolated. | - |
| `LARP_INDEX_WRAP` | 0 | - | - | Manifest | Guard indexed buffer reads against offsets that wrap around. | - |
| `LARP_LANE_EXACT` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): compute programs read and write the registers of other lanes as the console does. Lane writes (`v_writelane_b32`) ignore EXEC; DPP, `v_permlane*` and `ds_swizzle_b32` follow the console's rule for a source lane outside EXEC (its register with fetch-inactive, else 0 with bound control, else the reading lane is not written); and a program that asks other lanes where a lane may have left a loop or branch is translated with the branches around that code taken by the whole wave; there a set of lanes that began as a number (a ray walk's lanes still going, from its stack) is read as a number again where the groups are whole waves. A program that does not translate so keeps its form; the log counts both (`LARP_LANE_EXACT: n program(s) ...`). Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. | - |
| `LARP_LEGACY_MUL_PROVE` | - | - | - | Shader | not described yet | - |
| `LARP_LICM_PRESSURE` | off | `1` | - | Manifest | Experimental, with `LARP_CUT_LICM=1`: each loop-invariant hoist is charged the 32-bit words it adds to what is live through its loop (less the operands it leaves unread there); a hoist that would take its loop past 16 added words stays in the loop. The proofs that decide what may move are unchanged. Keyed into the shader cache by program (with the switch unset, keys and code are as before). An estimate on the translated code, not the driver's register count: judge it by card time. | - |
| `LARP_LIVERY_MASK` | - | - | - | Manifest | not described yet | - |
| `LARP_LOAD_SPEC` | - | - | - | Shader | not described yet | - |
| `LARP_LOOP_PREFETCH` | - | - | - | Shader | not described yet | - |
| `LARP_MASK_JOINS` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): where paths join, a scalar register may hold a lane mask on one path and an old descriptor on the other. An edge over which no read of the joined mask can be reached is taken for dead, as the translation already does for joins of numbers. Without the switch the form that reads and writes other lanes as the console does (`LARP_LANE_EXACT`) was refused for such a program ("a constant buffer's descriptor read as data"), and it got the one that loses the values of lanes that have left a loop. Programs that were not refused do not change. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_MAXMIN_PROVE` | - | - | - | Shader | not described yet | - |
| `LARP_MED3_ZERO` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): the zero that `v_med3_f32` and `v_med3_f16` give has the sign of the formula in AMD's RDNA 2 ISA guide (the larger of the two operands left without the first that equals the largest), not that of the middle operand by order. Rests on the guide's text, not on a measurement of the console's hardware. Medians with two constants other than 0 do not change. Test `med3_zero_on_the_card`. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_MESH_DECL_BOUNDS` | - | - | - | Shader | not described yet | - |
| `LARP_MESH_EDGE_FLAGS` | Off | `1` to enable | - | Shader | Reads each mesh primitive corner as a 9-bit vertex index plus an edge flag. By default all 10 bits form the index. | - |
| `LARP_MESH_FP16` | - | - | - | Manifest | not described yet | - |
| `LARP_MESH_LOOP_READS` | `0` (off) | `1` to enable, `0`/unset off | - | Manifest | Shader translation (DRAW-TIME-1): a mesh program that `LARP_MESH_LOOP` runs as one wave of 32 threads looping over its group makes the descriptor and constant reads that are the same in every pass once, before the loop, instead of in each of the (up to four) passes. Only a read every pass makes anyway is moved, through a view the program cannot write, and only in a program that writes nothing but its outputs, so nothing is read that was not read before and every value is the same. Measured on the card with captured title data (not in the game): the same triangles and vertex outputs, no gain in card time that stands out from the noise of about 4 % either way. Needs `LARP_MESH_LOOP=1`. Only mesh programs' keys change; governed by `LARP_XLATE_SCOPE`. Log: `LARP_MESH_LOOP_READS: N looped mesh program(s) make M read(s) once, not in every pass; L had none to move`. Not yet run in the game. | - |
| `LARP_MESH_LOOP_SKIP` | unset (off) | the first 4 to 16 hex digits of mesh programs' hashes, separated by commas | - | Manifest | Shader translation (DRAW-TIME-1): the mesh programs named keep their whole group of 64 to 128 threads while `LARP_MESH_LOOP=1` runs the others as one wave of 32 threads looping over them. Both are translations of the same program with the same outputs; looped, a group's reads are made one pass after the other, whole, they go out together, so a program that waits for the card's memory may be faster whole. Only the keys of the programs named change. A stage name or an item that is no hash names nothing. Measured on the card with captured title data (not in the game): the loop is faster for most mesh programs (1.1 to 1.4 times) and slower for `df4b2c77` (0.84) and `b7a81f5b` (0.93 to 0.98). Without `LARP_MESH_LOOP=1` it does nothing. Log: `LARP_MESH_LOOP_SKIP: N mesh translation(s) kept whole, not looped, so far` (no such line: none of the list was translated in this run). Not yet run in the game. | - |
| `LARP_MESH_ONCE` | unset (off) | `+`-joined `<8 to 16 hex digits of the program hash>[:<form>]` | - | Manifest | Shader translation (MESH-1), per program: a mesh program that `LARP_MESH_LOOP` runs as one wave of 32 threads looping over its group gets a prelude before the loop, which follows the path thread 0 of the first pass takes and makes there the reads and the branch decisions that are the same in every pass; the passes use its values. Nothing is read that thread 0 did not read itself and no draw or output changes. The form is a sum: `1` always, `2` past the thread-count test too, `4` constant-buffer rows cross as well, `8` only values that place a read or decide a branch cross (fewer registers held), `16` a copy of the loop for one instance a group, for programs that can pack several (no effect on a program that cannot: it is left as it was). No form: `3`. Only a named program's cache key changes. The log says `LARP_MESH_ONCE: &lt;n&gt; mesh program(s) make &lt;r&gt; read(s) once`. | - |
| `LARP_MESH_PASSES` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): a mesh program that `LARP_MESH_LOOP` runs as one wave of 32 threads looping over the waves of its console group ends its loop after the last pass that holds a thread below either count the program asked the console for (its allocation request), instead of running every pass (four for a group of 128 threads). Threads at or past both counts write nothing of the program's (the title guards each output with its count); the translation's own cull of their primitives is done before the loop for the passes after the first, so the outputs are the same. The thread that sends the request notes the larger count, the wave takes it at each pass's end; until a request was seen every pass runs. Left as it was: a program with a write that is not a stage output, a program whose request the translator does not follow, a program that is not looped. Needs `LARP_MESH_LOOP=1`. In the build key; governed by `LARP_XLATE_SCOPE` (`mesh`). Log: `LARP_MESH_PASSES: N looped mesh program(s) end at the counts they ask for, M left as they were`. Not yet run in the game. | - |
| `LARP_MESH_PREPASS_BOUNDED` | 0 | - | - | Runtime | Limit each mesh prepass batch to its available pages. | - |
| `LARP_MESH_PREPASS_CULL` | unset (off) | `count` (or `1`) to count, unset off | - | Runtime | Measurement (VFRCP-MESH-PREPASS-1, `crates/larp-gpu/src/cullcount.rs`): COUNTS, culls nothing. For the draws `LARP_MESH_PREPASS` runs as a prepass, a compute pass over the finished positions puts each triangle in the first class that fits: the program's own clip distance, backface (by the pipeline's cull mode and front face; two-sided draws have counters of their own), off screen (past one plane of the view with all corners, or beside the scissor), zero area, covers no sample (at the target's 1, 2, 4 or 8 standard places), survives; and it counts the groups and the draws in which nothing survives. In doubt a triangle survives: a corner with `w &lt;= 0`, a triangle over 256 pixels, a facing the card's rounding could turn. Depth-hidden and alpha-tested triangles are not looked for. Adds a wait, a dispatch over the draw's groups and one more for each draw: not a play setting, and no frame time of such a run means anything. Runtime-only. Log, with the frame line: `mesh prepass cull count, &lt;hash&gt;, one-sided: ...`. | - |
| `LARP_MESH_PREPASS_RUNS` | off while `LARP_MESH_PREPASS` is off (`1` when `LARP_MESH_PREPASS` lists programs; `0` disables runs) | `0` (no runs: one barrier per draw), `1` (held runs when `LARP_MESH_PREPASS` lists programs) | - | Runtime | Sub-knob of `LARP_MESH_PREPASS` (`vfrcp/Larp-vfrcp` `4dc383f5`, GPL-3.0-or-later): `0` disables held runs in `list::thin` so each prepassed mesh dispatch waits for its own compute form immediately before its thin draw. Runtime-only. | - |
| `LARP_MESH_REPACK` | 0 | `off`, `on`, `census`, `variant`, `split`, `split-loop` | - | Shader | Select how mesh shader work is grouped or split for dispatch. | - |
| `LARP_MESH_SPLIT_GROUPS` | - | - | - | Shader | not described yet | 15 times slower |
| `LARP_OMOD_ZERO` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (TRANSLATOR-GAPS): an output modifier (x2, x4, /2) on an f32 result gives +0 where the result is -0, as the console does (AMD's RDNA 2 ISA guide, 6.2.2); the translation's multiplication keeps the sign. The multiplication stays, and a result whose bits are -0 becomes 0 (until 12-14 one precise `FMad` with +0, which the card joined with a product before it: values that leave the range between the two came out wrong). Only the sign of zero is at stake. Not known: whether the console flushes a tiny product before or after the modifier; the card decides that the same way with the switch and without. Test `omod_zero_on_the_card`. Part of the shader cache key; per program under `LARP_XLATE_SCOPE`. Not yet run in the game. | - |
| `LARP_PROVEN_READS` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation (upstream #550, c3b32ce1): reads made once, or not at all, where the code itself proves that nothing is lost. A read of the title's memory by address that is aligned to its own size lies in one 64 KiB page: it gets no second way for a read over the page's end, and a scalar load of 8 or 16 dwords looks in the directory once, not two or four times. A write of group memory or of a shader output no longer ends a raw buffer's reads (a barrier, a UAV write and a discard still do), so with `LARP_XLATE_LOADS` they are joined, or made once, over it. LDS reads of several dwords in the programs of `by_hash/idle_lds_reads.rs` are made by the lanes in EXEC alone. A console wave run as 32 host lanes of two takes its number only where the program asks for one, one lane a wave. The results are the same bits. Aimed at the GPU time of ray walks and compute programs; no log line of its own: `shaders translated` counts again, since it is part of every shader's cache key (per program under `LARP_XLATE_SCOPE`). Tests: `emit/proven_tests.rs`, `emit/bitcode/proven.rs`. Not yet run in the game. | - |
| `LARP_PS_FEW_INPUTS` | - | - | - | Manifest | not described yet | - |
| `LARP_RECOMPILE` | unset (off) | `best`, `best:<hex>[,<hex>...]` | - | Manifest | Shader translation: each program listed in `crates/larp-shader/src/emit/recompile_best.txt` is translated with its listed switch set on top of the launch's (a set that gave the same bytes as the translation on the device harness at both input fills, with a planted error caught, and timed faster). `best:&lt;hex&gt;,...` takes only the rows whose hash starts with one of the hex prefixes (`best:c7feccae`: that program alone); a value of neither form is off. Only the listed programs' shader cache keys change (`by_hash::best_keyed`), so only they are translated again and only pipelines holding them are made again; not runtime-only (part of the warm manifest's identity). Positive control: the log line `LARP_RECOMPILE=best: N listed program(s) translated with their chosen set`. | - |
| `LARP_REG_SCHEDULE` | - | - | - | Manifest | not described yet | - |
| `LARP_REG_SINK` | unset | - | - | Manifest | Move selected shader calculations closer to their uses to reduce register lifetimes. | - |
| `LARP_REMAT` | - | - | - | Shader | not described yet | - |
| `LARP_ROW_JOINS` | unset | - | - | Manifest | Combine adjacent reads from the same aligned buffer record. | - |
| `LARP_SHADER_CUT` | unset | - | - | Manifest | Select shader programs by ID for additional translation passes. | - |
| `LARP_SHADER_OPT` | All passes | Decimal or `0x` hex bitmask | - | Shader | Selects cleanup passes on translated shaders. Use `0` to disable all passes when isolating a translation problem. | - |
| `LARP_SINK` | - | - | - | Shader | not described yet | - |
| `LARP_SMEM_VEC` | `0` (off) | `1` to enable, `0`/unset off | - | Shader | Shader translation: the dwords of a scalar load of several (`s_buffer_load_dwordx2` to `x16` at an offset the code computes, `global_load_dwordx2` to `x4`) are read by raw loads of up to four dwords instead of one load, offset sum, shift and clamp per dword. Acts on NVIDIA hosts only, like `LARP_CUT_SMEM` (which reads the rows at fixed offsets and goes first): WARP does not zero the dwords of a wide load past a view's end. Ported from sozialamt's switch of the same name (dilih PR #354, 0923a611; on by default there). Not the same read where a load's own bytes pass 2^32 (`emit/lower/wide.rs`). Every shader is translated again. Part of the shader cache key. | - |
| `LARP_SUN_TILE_PACK` | off | `1` to enable | - | Manifest | Shader translation (VODKA, from Whiskey v0.1.1): 2f03a2df packs the kept low nibble of its tile flags (black squares in sunlight). Keyed into that program only. | - |
| `LARP_TABLE_WORDS_FOR` | off | hash prefixes (4 to 16 hex digits) and/or `pixel`, `mesh`, `compute`, `vertex`, joined by `+`; `1` for every program | - | Manifest | Shader translation: the programs it names have the fixed entries of their descriptor tables in user data, as `LARP_CUT_TABLE_WORDS=1` gives every program. Only their cache keys change. Compute and pixel programs gain, mesh programs lose | - |
| `LARP_UNIFORM` | - | - | - | Shader | not described yet | - |
| `LARP_VIEW_BASES` | off | hash prefixes (4 to 16 hex digits) and/or `pixel`, `mesh`, `compute`, `vertex`, joined by `+`; `1` for every program | - | Manifest | Shader translation (DRAW-TIME-1): in the programs it names, the place of a buffer record is worked out once and its dwords are read at that place plus a constant, instead of two sums, a maximum and a minimum for every dword; on NVIDIA, neighbouring dwords of one record in one block are then read by one read. Done only where the record's base has a known bound and the view's shift comes from the host's own table, so that every dword is the same byte or lies past every view as before (then 0). No arithmetic of the title's changes. Only the named programs' keys change. A list with an item that is not understood names none. Log: `LARP_VIEW_BASES: N read(s) of P program(s) at a record's place, J joined to a neighbour's, K kept for want of a proof`. | - |
| `LARP_VIEW_SHIFTS_FOR` | off | as `LARP_TABLE_WORDS_FOR` | - | Manifest | Shader translation: the programs it names have the byte shifts of their raw buffer views in user data, as `LARP_CUT_VIEW_SHIFTS=1` gives every program. Only their cache keys change. Takes free user-data dwords beside the table entries | - |
| `LARP_WATERFALL_FLAT` | off | `1` to enable, `0`/`off`/unset off | - | Shader | Shader translation, mesh programs only: a loop of one block that goes over the wave's first lanes around work whose operands are all made before it (14 programs keep such loops round one `sampleLevel`) is that work, once. Same bits for every input (`crates/larp-shader/src/emit/bitcode/waterfall.rs` says why); loops with an implicit-derivative sample, a store or an operand made inside are left alone. Log: `LARP_WATERFALL_FLAT: N first-lane loop(s) in M mesh program(s) made straight, so far`. Part of the shader cache key: set on, every shader is translated again. | - |
| `LARP_WAVE_ORDER` | - | - | - | Manifest | not described yet | - |
| `LARP_WAVE_TICKET_LEADER` | off | `1` to enable, `0`/`off`/unset off | - | Shader | Shader translation, a console wave64 compute program run in host waves of 32 (NVIDIA): the LDS counter from which each host wave takes its run of 32 console threads is zeroed by thread 0 of the group alone, and only each wave's first active lane adds to it (behind a branch); the wave reads that lane's result where the branch's ways meet again. Off: every thread zeroes it and every lane executes the atomic (adding 0 but in lane 0), as before. Restart required; part of the shader cache key. | - |
| `LARP_WAVE_TICKET_ONE` | off | `1` to enable, `0`/`off`/unset off | - | Shader | Shader translation, the same programs with at most 32 threads in a group (one host wave): base 0 with no LDS counter, atomic or group barrier. Off: the counter as before. Restart required; part of the shader cache key. | - |
| `LARP_WAVE_TICKET_SHORT` | off | `1` to enable, `0`/`off`/unset off | - | Shader | Shader translation, the same programs: in a group whose thread count is not a multiple of 32 (6x6, 8x6), the host wave that is not full takes the last run of console threads without the counter, the full waves theirs from it. Off: a short wave that reaches the counter first takes run 0 (48 threads: ids 0-15 and 32-63, none 16-31), as before. Restart required; part of the shader cache key. | - |
| `LARP_WAVE_WHOLE` | 0 | - | - | Manifest | Preserve the console's 64-lane wave behavior for selected compute shaders. | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_D3D12_DEBUG` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | - | Manifest | Enables the Windows D3D12 debug layer (requires Graphics Tools optional feature). The offline translator's own device (`larp translate`, `larp-shader`) still turns the layer on for any value, `0` included, until #1443. | - |
| `LARP_DEBUG_MESH_MAX` | unset (off) | `<1..128>` or `<1..128>c`; unset/0/off inactive | - | Shader | Measurement-only switch (`vfrcp/Larp-vfrcp` `d66754e0`, GPL-3.0-or-later; drops geometry on purpose — never a play setting): lowers every mesh program's maximum vertices and primitives to `&lt;n&gt;` (`&lt;n&gt;c` lowers the counts/guards only while keeping the container's declared maxima). Keyed into the shader cache only when active (`1..=128` or `1c..=128c`). | - |
| `LARP_DIRECT_STATS` | 0 | - | - | Manifest | not described yet | - |
| `LARP_DXIL` | Newest installed x64 Windows SDK validator, then DLL search path | Path to `dxil.dll` | - | Manifest | Overrides the validator library used by `larp.exe translate &lt;path&gt; --validate`. | - |
| `LARP_LOOP_REPORT` | Off | `1` to enable, `0` to disable | - | Shader | In a diagnostics build, logs the shader hash and loop offset when a translated loop hits its iteration limit. Any set value other than the literal `0` enables it. | - |
| `LARP_MESH_REPACK_DUMP` | - | - | - | Manifest | not described yet | - |
| `LARP_PICK_SEEN` | unset (off) | `head`, or hash prefixes (8 to 16 hex digits) joined by `+` | - | Manifest | Record the shaders used during play. | - |
| `LARP_PICK_SEEN_LIST` | unset | a file | - | Manifest | The programs of `LARP_PICK_SEEN=head`; `#` begins a remark. Another list of other programs wants another file name: the warm manifest knows the name alone. | - |
| `LARP_PROBE_EXEC` | 0 | - | - | Manifest | not described yet | - |
| `LARP_REFERENCE_WATCH` | - | - | - | Manifest | not described yet | - |
| `LARP_ROUNDED_POINT_SAMPLES` | off | `1` to enable | - | Manifest | Shader translation (VODKA 599d6c41): the sun shadow's min/max pyramid (52a86f2c) point-samples at texel corners; the console rounds there and NVIDIA truncates, so at atlas widths that are no power of two lit tiles could be classed as shadowed. Keyed into that program only. | - |
| `LARP_SHADER_NAMES` | - | - | - | Runtime | not described yet | - |
| `LARP_SHADER_PROFILE` | off | hash prefixes (4 to 16 hex digits) joined by commas, or `top`; with `LARP_SHADER_PROFILE_OUT=<folder>` | - | Manifest | SHADER-PGO, step 1 (measuring): a profile of the listed console programs' draws, taken on the processor: no shader and no picture changes. One draw in `LARP_SHADER_PROFILE_RATE` (default 64, at most 32 a frame) is followed from the registers its root arguments give through the tables' entries and title memory: the values that are the same for a whole draw, the reads whose address is, the branches on them, each held against the bound pipeline, targets and tables. `LARP_SHADER_PROFILE_DRAWS` (default 8, `LARP_SHADER_PROFILE_GAP_MS` 5000 apart) whole draws a program are captured for replay in the translator's reference. Files go to the folder (`&lt;hash&gt;.values.txt`, `&lt;hash&gt;.draw-&lt;n&gt;.txt`, `profile-run.txt`); they hold game data, so a folder inside a git work tree is refused and the switch stays off, as it does with no folder or a word it does not know. `larp-shader`'s `profile_report` test (`LARP_SHADER_PROFILE_DIR=&lt;folder&gt;`) turns the folder into a report a program. Costs processor time in the draws it follows, so leave it unset when measuring speed. Restart required. | - |
| `LARP_SHADER_PROFILE_DRAWS` | - | - | - | Manifest | not described yet | - |
| `LARP_SHADER_PROFILE_GAP_MS` | - | - | - | Manifest | not described yet | - |
| `LARP_SHADER_PROFILE_OUT` | - | - | - | Manifest | not described yet | - |
| `LARP_SHADER_PROFILE_RATE` | - | - | - | Manifest | not described yet | - |
| `LARP_SHADER_SAVE` | unset | `<folder>` | - | Runtime | Set before launch. Saves each shader's original container as `&lt;hash&gt;.&lt;stage&gt;.cdxil` and, when available, the translated output as `.dxil`. The hash and stage match crash-report identifiers. Diagnostic output only; it can create many files and add disk I/O. It does not change shader output or warm-manifest identity. In cmd, use `set "LARP_SHADER_SAVE=D:\shader dumps"` for a path with spaces. | - |
| `LARP_WARP` | 0 | - | - | Manifest | not described yet | - |
| `LARP_XLATE_SCOPE` | unset (off) | stages and program hash prefixes: `compute`, `pixel`, `mesh`, `vertex` (or `cs`, `ps`, `ms`, `vs`) and the first 4 to 16 hex digits of a program's hash, separated by commas | - | Manifest | Shader translation: names the programs the translator switches `LARP_WAVE_TICKET_LEADER`, `LARP_WAVE_TICKET_SHORT`, `LARP_WAVE_TICKET_ONE`, `LARP_SMEM_VEC`, `LARP_FIRST_LANE_SELECT`, `LARP_VODKA_PASSES`, `LARP_FMA_SPLIT`, `LARP_FAST_FP`, `LARP_EXCHANGE_PAIR`, `LARP_MESH_PASSES`, `LARP_FMA_PRECISE`, `LARP_LANE_EXACT`, `LARP_HALF_EXACT`, `LARP_OMOD_ZERO`, `LARP_GATHER_BITS`, `LARP_DENORM_EXACT`, `LARP_MED3_ZERO`, `LARP_BVH_BOX_EXACT`, `LARP_PROVEN_READS`, `LARP_LICM_PRESSURE`, `LARP_DOM_PRESSURE`, `LARP_LOAD_SPEC_BUDGET`, `LARP_LIVERY_MASK` and `LARP_UNIFORM_JOINS` act on. Unset, empty or `0`: each of them acts on every program, as before. With a scope, a program outside it is translated and keyed as with those switches unset (its kept translation and its pipelines' blobs are found), and a program in it takes the switches' settings in its own key, so a run translates again and compiles only what the scope names. An item that is neither a stage nor 4 to 16 hex digits puts nothing in scope (a typing error never widens it); the log says so. `LARP_XLATE_SCOPE: N program(s) in scope translated` is the positive control: no such line means none was translated in this run. The scope does nothing by itself: it changes no key while every governed switch is off. | - |

### Test only

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_AGAINST` | - | - | - | - | not described yet | - |
| `LARP_AGAINST_OUT` | - | - | - | - | not described yet | - |
| `LARP_ARMS` | - | - | - | - | not described yet | - |
| `LARP_ARMS_ROUNDS` | - | - | - | - | not described yet | - |
| `LARP_ARMS_TIMED` | - | - | - | - | not described yet | - |
| `LARP_ATTEMPTS` | required | - | - | - | List the shader containers whose translation attempts the test should record. | - |
| `LARP_CHIP_ONLY` | all | - | - | - | Filter chip comparison cases by part of the case name. | - |
| `LARP_CHIP_OUT` | unset | - | - | - | Write the comparison table and raw device results. | - |
| `LARP_CHIP_PLANT` | 0 | `0`, `1` | - | - | Change one result bit per case to verify that the comparison detects a mismatch. | - |
| `LARP_CHIP_SNIPS` | unset | - | - | - | Read test cases with recorded chip results from these files. | - |
| `LARP_CHIP_WARP` | - | - | - | - | not described yet | - |
| `LARP_CUT2_DIR` | - | - | - | - | not described yet | - |
| `LARP_CUT_CASES` | - | - | - | - | not described yet | - |
| `LARP_CUT_DUMP` | - | - | - | - | not described yet | - |
| `LARP_CUT_LIST` | - | - | - | - | not described yet | - |
| `LARP_CUT_RAY` | - | - | - | - | not described yet | - |
| `LARP_CUT_ROWS` | - | - | - | - | not described yet | - |
| `LARP_CUT_UVS` | - | - | - | - | not described yet | - |
| `LARP_CYCLE_OUT` | - | - | - | - | not described yet | - |
| `LARP_D4FX_DRAW` | - | - | - | - | not described yet | - |
| `LARP_EMIT_DIR` | - | - | - | - | not described yet | - |
| `LARP_EMIT_FIX` | `0` | `0`, `1`, a number of rounds (2 to 4096) | - | - | Shader translation (DropItLikeItsHot): the work loop of the six particle emitters that place particles on models (flames along burning cars, objects, people) is left after 256 rounds (`1`) or that many, in place of the compute stage's 4,096. Only those six programs are translated again. Restart required. | - |
| `LARP_EQUIV_APART` | unset | - | - | - | Use a scene with non-overlapping boxes. | - |
| `LARP_EQUIV_BASE` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_CONSTANTS` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_CONTAINER` | required | - | - | - | Supply the console compute shader for the equivalence test. | - |
| `LARP_EQUIV_COUNTS` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_DUMP` | unset | - | - | - | Write the translated shader container with the launch configuration. | - |
| `LARP_EQUIV_EXACT_STABLE` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_FILL` | 1 | - | - | - | Choose the range of floating-point inputs for the comparison. | - |
| `LARP_EQUIV_FORM` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_GROUPS` | 16 | - | - | - | Set the number of groups dispatched for the equivalence comparison. | - |
| `LARP_EQUIV_JOIN_PLANT` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_KEEP` | unset | - | - | - | Save the bytes of views that differ in the exact comparison. | - |
| `LARP_EQUIV_KONST_DWORD` | 6 | - | - | - | Select the user data word that holds the constants slot. | - |
| `LARP_EQUIV_LAUNCH_NV` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_LOOP` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_ONLY` | unset | - | - | - | Choose the one nonempty acceleration structure. | - |
| `LARP_EQUIV_PLANTED` | unset | - | - | - | Select a deliberately different replacement to check mismatch detection. | - |
| `LARP_EQUIV_PLANTED_PREPASS` | unset | - | - | - | Provide the deliberately incorrect constant bank prepass. | - |
| `LARP_EQUIV_PREPASS` | unset | - | - | - | Provide the prepass program that prepares the constant bank. | - |
| `LARP_EQUIV_REG_PLANT` | 0 | - | - | - | not described yet | - |
| `LARP_EQUIV_REPLACEMENT` | required | - | - | - | Select the compiled replacement to compare with the translation. | - |
| `LARP_EQUIV_REPS` | per test | - | - | - | Set dispatches per timed batch, normally 64 or 256 for the constant bank test. | - |
| `LARP_EQUIV_RUNS` | 4 | - | - | - | Repeat the translation to find outputs that vary across runs. | - |
| `LARP_EQUIV_SCENE` | 1 | - | - | - | Scale the test scene geometry. | - |
| `LARP_EQUIV_SWITCHES` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_TIME_ONLY` | unset | - | - | - | Time only the translation to select benchmark inputs. | - |
| `LARP_EQUIV_TRANSLATE` | 0 | - | - | - | not described yet | - |
| `LARP_EQUIV_TRANSLATION` | unset | - | - | - | Substitute a supplied translation to isolate the source of a difference. | - |
| `LARP_EQUIV_TWICE` | unset | - | - | - | Include each triangle twice to exercise hits at the same distance. | - |
| `LARP_EQUIV_ULP` | 0 | - | - | - | Set the allowed floating-point difference in units of the last place. | - |
| `LARP_EQUIV_VIEWS` | required | - | - | - | Describe the resource table entries that the test must populate. | - |
| `LARP_EQUIV_VODKA` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_VODKA_PLANT` | - | - | - | - | not described yet | - |
| `LARP_EQUIV_VODKA_RULE` | - | - | - | - | not described yet | - |
| `LARP_EXACT_CASES` | - | - | - | - | not described yet | - |
| `LARP_EXACT_DUMP` | - | - | - | - | not described yet | - |
| `LARP_EXACT_DXIL` | - | - | - | - | not described yet | - |
| `LARP_EXACT_LIST` | - | - | - | - | not described yet | - |
| `LARP_EXACT_OLD` | - | - | - | - | not described yet | - |
| `LARP_EXACT_ONLY` | - | - | - | - | not described yet | - |
| `LARP_EXACT_OUT` | - | - | - | - | Set the output file prefix for translation comparison tests. | - |
| `LARP_EXACT_SETS` | - | - | - | - | not described yet | - |
| `LARP_FEEDBACK_DEBUG` | - | - | - | - | not described yet | - |
| `LARP_FEEDBACK_FRAMES` | - | - | - | - | not described yet | - |
| `LARP_IGPU_CASES` | unset | - | - | - | Read recorded integrated GPU test cases from these folders. | - |
| `LARP_IGPU_NAMES` | unset | - | - | - | Report which instructions each case exercised. | - |
| `LARP_IGPU_ONLY` | all | - | - | - | Filter the recorded cases by name. | - |
| `LARP_IGPU_STRICT` | 0 | `0`, `1` | - | - | Fail the comparison test on a difference instead of only reporting it. | - |
| `LARP_IGPU_TABLES` | unset | - | - | - | Read recorded chip answers for vector functions from this directory. | - |
| `LARP_INTEGER_VIEWS` | - | - | - | - | not described yet | - |
| `LARP_LIFT_CONTAINER` | required | - | - | - | Supply the console mesh program's container the lifter (AUTOREWRITE-2, tools/same/lift.sh) writes native HLSL for. | - |
| `LARP_LIFT_LIST` | off | 0, 1 | - | - | List the program's SSA on stderr before the lifter writes it. | - |
| `LARP_LIFT_OUT` | - | `<file.hlsl>` | - | - | Where the lifter writes the lifted HLSL (none: refused or listed only). | - |
| `LARP_MESH_GROUPS` | - | - | - | - | not described yet | - |
| `LARP_MESH_LOOP_READS_PLANT` | - | - | - | - | not described yet | - |
| `LARP_MESH_ONCE_PLANT` | - | - | - | - | not described yet | - |
| `LARP_NATIVE_CONTAINER` | - | - | - | - | not described yet | - |
| `LARP_NATIVE_DIR` | - | - | - | - | not described yet | - |
| `LARP_NATIVE_REPS` | - | - | - | - | not described yet | - |
| `LARP_NATIVE_SHADERS` | - | - | - | - | not described yet | - |
| `LARP_NATIVE_TEST_AA` | - | - | - | - | not described yet | - |
| `LARP_OCC_AB` | - | - | - | - | not described yet | - |
| `LARP_OCC_COLD` | 0 | - | - | - | not described yet | - |
| `LARP_OCC_DUMP` | unset | - | - | - | Save translated job containers in this folder. | - |
| `LARP_OCC_FILL` | unset | - | - | - | Fill input views with a repeatable pattern when set to `pattern`. | - |
| `LARP_OCC_FORM` | - | - | - | - | not described yet | - |
| `LARP_OCC_FP16_AB` | - | - | - | - | not described yet | - |
| `LARP_OCC_FRESH` | 0 | `0`, `1` | - | - | Clear the writable buffer before each call. | - |
| `LARP_OCC_GROUPS` | per test | - | - | - | Set the work group count for each dispatch or draw. | - |
| `LARP_OCC_HOST_NVIDIA` | - | - | - | - | not described yet | - |
| `LARP_OCC_JOBS` | required | - | - | - | Read a list of shader jobs for occupancy measurements. | - |
| `LARP_OCC_LEVERS` | - | - | - | - | not described yet | - |
| `LARP_OCC_LEVERS_ON` | - | - | - | - | not described yet | - |
| `LARP_OCC_LOOK` | - | - | - | - | not described yet | - |
| `LARP_OCC_MAGIC` | - | - | - | - | not described yet | - |
| `LARP_OCC_MESH_PASSES` | - | - | - | - | not described yet | - |
| `LARP_OCC_MESH_READS` | - | - | - | - | not described yet | - |
| `LARP_OCC_REPS` | per test | - | - | - | Set the number of calls per job in a round. | - |
| `LARP_OCC_ROUNDS` | - | - | - | - | not described yet | - |
| `LARP_OCC_SAMPLER` | unset | - | - | - | Select filtering samplers for the height map tests. | - |
| `LARP_OCC_SAVE` | - | - | - | - | not described yet | - |
| `LARP_OCC_SECS` | 6 | - | - | - | Set how long the occupancy measurement loop runs in seconds. | - |
| `LARP_OCC_SEED` | unset | - | - | - | Choose the seed for patterned input data. | - |
| `LARP_OCC_SEEDS` | 1 | - | - | - | Choose how many input patterns to compare per job. | - |
| `LARP_OCC_SEED_FROM` | 0 | - | - | - | Choose the starting seed for the pattern sequence. | - |
| `LARP_OCC_SET` | unset | - | - | - | Set specific input buffer words for the test. | - |
| `LARP_OCC_SIZE` | per test | - | - | - | Choose the width and height of the test render targets. | - |
| `LARP_OCC_TEX` | unset | - | - | - | Bind height maps at the chosen texture slots. | - |
| `LARP_OCC_TEX_Z` | unset | - | - | - | Set a constant byte value for the test height map. | - |
| `LARP_OCC_TIME_GROUPS` | - | - | - | - | not described yet | - |
| `LARP_OCC_UD` | unset | - | - | - | Use the test pattern for user data as well as input views. | - |
| `LARP_OWN_CONTAINERS` | - | - | - | - | not described yet | - |
| `LARP_PAIR_LIST` | - | - | - | - | not described yet | - |
| `LARP_PICK_SEEN_BOOK` | - | - | - | - | not described yet | - |
| `LARP_PICK_SEEN_HASHES` | - | - | - | - | not described yet | - |
| `LARP_PORTS_BOOK` | - | - | - | - | Select the pipeline book for offline translation tests. | - |
| `LARP_PORTS_DIGEST` | unset | - | - | - | Save container and DXIL digests with the compared switches off. | - |
| `LARP_PORTS_DUMP` | unset | - | - | - | Write selected shader containers to this folder. | - |
| `LARP_PORTS_JOBS` | - | - | - | - | Choose the number of offline translation workers. | - |
| `LARP_PORTS_LIMIT` | all | - | - | - | Limit how many containers the port comparison translates. | - |
| `LARP_PORTS_ONLY` | all | - | - | - | Select programs by hash prefix for the port comparison. | - |
| `LARP_PORTS_PART` | - | - | - | - | not described yet | - |
| `LARP_PORTS_ROWS` | unset | - | - | - | Write per-program changes in instruction and memory operation counts. | - |
| `LARP_PORTS_SWITCH` | required | - | - | - | List the translation switches to compare individually against the disabled set. | - |
| `LARP_PRESSURE_CENSUS` | - | - | - | - | not described yet | - |
| `LARP_PROBE_MATH` | - | - | - | - | not described yet | - |
| `LARP_PROBE_PCS` | - | - | - | - | not described yet | - |
| `LARP_RD_BLOB` | - | - | - | - | not described yet | - |
| `LARP_RD_BONES` | - | - | - | - | not described yet | - |
| `LARP_RD_COVER` | - | - | - | - | not described yet | - |
| `LARP_RD_DRAWS` | - | - | - | - | not described yet | - |
| `LARP_RD_FILL` | - | - | - | - | not described yet | - |
| `LARP_RD_FORM` | - | - | - | - | not described yet | - |
| `LARP_RD_GROUPS` | - | - | - | - | not described yet | - |
| `LARP_RD_LIST` | - | - | - | - | not described yet | - |
| `LARP_RD_MESH` | - | - | - | - | not described yet | - |
| `LARP_RD_PIXEL` | - | - | - | - | not described yet | - |
| `LARP_RD_POKE` | - | - | - | - | not described yet | - |
| `LARP_RD_RECORDS` | - | - | - | - | not described yet | - |
| `LARP_RD_ROOT_CONSTS` | - | - | - | - | not described yet | - |
| `LARP_RD_SHIFT_D` | - | - | - | - | not described yet | - |
| `LARP_RD_UD` | - | - | - | - | not described yet | - |
| `LARP_RD_VIEW` | - | - | - | - | not described yet | - |
| `LARP_RD_WHOLE` | - | - | - | - | not described yet | - |
| `LARP_REFERENCE_CONSTANTS` | - | - | - | - | not described yet | - |
| `LARP_REFERENCE_INTERFACE` | - | - | - | - | not described yet | - |
| `LARP_REFERENCE_LIMIT` | - | - | - | - | not described yet | - |
| `LARP_REFERENCE_LIST` | - | - | - | - | not described yet | - |
| `LARP_REFERENCE_PLACE` | - | - | - | - | not described yet | - |
| `LARP_REFERENCE_RAYS` | - | - | - | - | not described yet | - |
| `LARP_SAME_CONTAINER` | required | - | - | - | Supply the original console shader container for the native comparison. | - |
| `LARP_SAME_EDGE` | 0 | `0`, `1` | - | - | Include boundary values in input views. | - |
| `LARP_SAME_GROUPS` | 4 | - | - | - | Set how many thread groups to dispatch for comparison. | - |
| `LARP_SAME_INPUTS` | - | - | - | - | not described yet | - |
| `LARP_SAME_KEEP_TRANSLATION` | unset | - | - | - | Save the translated mesh shader for inspection. | - |
| `LARP_SAME_MEMORY_MB` | 2048 | - | - | - | Limit private memory during the comparison in MiB. | - |
| `LARP_SAME_NAME` | native filename | - | - | - | Label the program when the input file has a temporary name. | - |
| `LARP_SAME_NATIVE` | required | - | - | - | Supply the native shader to compare against the translation. | - |
| `LARP_SAME_ORACLE` | - | - | - | - | not described yet | - |
| `LARP_SAME_OUT` | unset | - | - | - | Append a comparison result to this file. | - |
| `LARP_SAME_RECORDS` | - | `<from>-<to>` | - | - | The sameness harness prints the translator tap's raw records of group 0 in that range. | - |
| `LARP_SAME_REFERENCE` | 1 | `0`, `1` | - | - | Include the reference interpreter in the native versus translated comparison. | - |
| `LARP_SAME_REFERENCE_SECONDS` | 60 | - | - | - | Limit the reference interpreter phase in seconds. | - |
| `LARP_SAME_RETAPPED` | - | - | - | - | not described yet | - |
| `LARP_SAME_SECONDS` | 150 | - | - | - | Set the total time limit for the comparison in seconds. | - |
| `LARP_SAME_SEED` | 1 | - | - | - | Set the first input seed for the native comparison. | - |
| `LARP_SAME_SEEDS` | 2 | - | - | - | Set the number of input patterns for the native comparison. | - |
| `LARP_SAME_SET` | - | - | - | - | not described yet | - |
| `LARP_SAME_TRACE` | 1 | `0`, `1` | - | - | Enable tracing during the comparison. | - |
| `LARP_SAME_ULP` | 0 | - | - | - | Set the additional floating-point comparison tolerance in units of the last place. | - |
| `LARP_SAME_WARP` | 1 | `0`, `1` | - | - | Run the native comparison on the Windows software adapter. | - |
| `LARP_SCREEN_DUMP` | - | - | - | - | not described yet | - |
| `LARP_SCREEN_LIST` | - | - | - | - | not described yet | - |
| `LARP_SCREEN_ROUNDS` | - | - | - | - | not described yet | - |
| `LARP_SCREEN_SEEDS` | - | - | - | - | not described yet | - |
| `LARP_SCREEN_SETS` | - | - | - | - | not described yet | - |
| `LARP_SCREEN_US` | - | - | - | - | not described yet | - |
| `LARP_SD_DECL` | - | - | - | - | not described yet | - |
| `LARP_SD_DOWN` | - | - | - | - | not described yet | - |
| `LARP_SD_EVICT` | - | - | - | - | not described yet | - |
| `LARP_SD_INPUT` | - | - | - | - | not described yet | - |
| `LARP_SD_ROWS` | - | - | - | - | not described yet | - |
| `LARP_SD_SAME` | - | - | - | - | not described yet | - |
| `LARP_SD_SIDES` | - | - | - | - | not described yet | - |
| `LARP_SD_SPREAD` | - | - | - | - | not described yet | - |
| `LARP_SGPR_CENSUS` | - | - | - | - | not described yet | - |
| `LARP_SGPR_READS` | - | - | - | - | not described yet | - |
| `LARP_SHADER_PROFILE_DIR` | - | - | - | - | not described yet | - |
| `LARP_STATIC_VIEW_CENSUS` | - | folders of `.cdxil` joined by `;` | - | - | By hand, the ignored static_view_census test: the views each compute container there would declare under `LARP_STATIC_VIEW_PROMO`, or why it is refused, and the totals. | - |
| `LARP_STATIC_VIEW_CENSUS_FORM` | - | `gated` or `all` | - | - | `LARP_STATIC_VIEW_CENSUS` for that form alone. | - |
| `LARP_TEST_GBV` | - | - | - | - | not described yet | - |
| `LARP_TITLE_CARD` | 1 | `0`, `1` | - | - | Set to zero to run only the reference implementation without a graphics device. | - |
| `LARP_TITLE_CARD_SET` | unset | - | - | - | Apply input overrides to the device run alone to check mismatch detection. | - |
| `LARP_TITLE_CORNER` | - | - | - | - | not described yet | - |
| `LARP_TITLE_GROUPS` | 4 | - | - | - | Set the number of consecutive thread groups tested. | - |
| `LARP_TITLE_KEEP` | unset | - | - | - | Save translated DXIL for each tested title program in this directory. | - |
| `LARP_TITLE_ONLY` | all | - | - | - | Select title programs by filename prefix. | - |
| `LARP_TITLE_OUT` | unset | - | - | - | Write one comparison result per title program. | - |
| `LARP_TITLE_PLANT` | 0 | `0`, `1`, `2` | - | - | Change device inputs to verify mismatch detection. Use 1 for bit changes and 2 for floating-point changes. | - |
| `LARP_TITLE_PROGRAMS` | required | - | - | - | Read the folder of title shader containers for comparison. | - |
| `LARP_TITLE_ROUND` | - | - | - | - | not described yet | - |
| `LARP_TITLE_SEED` | 1 | - | - | - | Choose the first input seed for the title program test. | - |
| `LARP_TITLE_SEEDS` | 4 | - | - | - | Set how many input seeds to test for each title program. | - |
| `LARP_TITLE_SET` | unset | - | - | - | Supply input values from a file in place of generated values. | - |
| `LARP_TITLE_SHOW` | 0 | `0`, `1` | - | - | Print the reference outputs and instruction offsets reached. | - |
| `LARP_TITLE_WARP` | 0 | `0`, `1` | - | - | Use the Windows software adapter for the title program test. | - |
| `LARP_WATER_TILES_CONTAINER` | - | - | - | - | not described yet | - |
| `LARP_WATER_TILES_PLANTED` | - | - | - | - | not described yet | - |
| `LARP_WATER_TILES_REPLACEMENT` | - | - | - | - | not described yet | - |
| `LARP_WAVES` | - | - | - | - | not described yet | - |
| `LARP_WAVES_DUMP` | - | - | - | - | not described yet | - |
| `LARP_WAVES_GROUP` | - | - | - | - | not described yet | - |
| `LARP_WAVES_MIDDLE` | 0 | - | - | - | not described yet | - |
| `LARP_WAVES_OUT` | - | - | - | - | not described yet | - |
| `LARP_WAVES_PAIRS` | 0 | - | - | - | not described yet | - |
| `LARP_WAVES_SEED` | - | - | - | - | not described yet | - |
| `LARP_WAVES_SHOW` | - | - | - | - | not described yet | - |
| `LARP_WAVES_SHOW_DIR` | - | - | - | - | not described yet | - |
| `LARP_WAVE_TICKET_BOOK` | - | - | - | - | not described yet | - |
| `LARP_WAVE_TICKET_HASHES` | - | - | - | - | not described yet | - |
| `LARP_XLATE_CPU_AGAINST` | unset | - | - | - | Compare translation records against this earlier output file. | - |
| `LARP_XLATE_CPU_BOOK` | required | - | - | - | Read the pipeline books used to measure CPU translation work. | - |
| `LARP_XLATE_CPU_JOBS` | 8 | - | - | - | Set the number of threads translating the pipeline book. | - |
| `LARP_XLATE_CPU_LIMIT` | all | - | - | - | Limit how many containers the CPU translation test processes. | - |
| `LARP_XLATE_CPU_REPEATS` | 5 | - | - | - | Set the number of timed passes after the warmup pass. | - |
| `LARP_XLATE_CPU_SELECT` | required | - | - | - | Read the list of shader programs to time. | - |
| `LARP_XLATE_CPU_WRITE` | unset | - | - | - | Write a translation record for each container to this file. | - |

## Storage and streaming

### Setting

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_COPY_ORDER_EARLY` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Check destination order before building scratch storage for copies. | - |
| `LARP_COPY_SLAB_REUSE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Reuse copy slabs after the previous copy completes. | - |
| `LARP_COPY_WAIT_HOST_US` | 0 | - | - | Runtime | Poll the copy fence on the CPU for this many microseconds before requesting a queue wait. | - |
| `LARP_CPU_HELP` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Let spare processor time service queued work. | 2026-12-11, evaluated as a streaming bundle |
| `LARP_CPU_HELP_AHEAD` | - | - | - | Manifest | not described yet | - |
| `LARP_CPU_HELP_TEXTURES_MS` | - | - | - | Manifest | not described yet | - |
| `LARP_DSTORAGE_TLS_TRIM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Release unused thread-local storage after DirectStorage work. | - |
| `LARP_MIPS_WAVE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Batch independent texture copies into ordered groups. | - |
| `LARP_MIP_LAND_POOL` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Move completed mip work to a worker pool. | - |
| `LARP_MIP_PRECREATE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Create textures before the submission thread needs them. | - |
| `LARP_STREAMLINE_DIR` | first holding `sl.interposer.dll` of `&lt;exe&gt;\streamline`, `&lt;exe&gt;\dlss`, `LARP_DLSS_PATH` | `<path>` | - | Manifest | Streamline's folder (`LARP_FG_BACKEND=streamline`, or the automatic pick for `LARP_MFG_UNLOCKER`). | - |
| `LARP_STREAM_BACKOFF` | `floor` | `floor` or `0` | - | Manifest | Pause streaming assistance at the configured memory floor. | 2026-12-11, evaluated as a streaming bundle |
| `LARP_STREAM_BOOST` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Prioritize queued streaming work. | 2026-12-11, evaluated as a streaming bundle |
| `LARP_STREAM_MEM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Assist with memory reads during streaming. | 2026-12-11, evaluated as a streaming bundle |
| `LARP_STREAM_MEM_READS` | - | - | - | Manifest | not described yet | - |
| `LARP_STREAM_NAME` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Limit how often streaming resources receive debug names. | First-use naming fell from 14.5 s to 532 ms |
| `LARP_STREAM_PRESSURE` | 0 | - | - | Runtime | not described yet | - |
| `LARP_STREAM_QUEUE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Queue streaming requests for CPU help. | 2026-12-11, evaluated as a streaming bundle |
| `LARP_STREAM_TRIM` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Manifest | Trim streaming allocations when the helper runs. | 2026-12-11, evaluated as a streaming bundle |
| `LARP_TEX_ARENA_SINGLE` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Serialize requests that miss the shared texture arena. | - |
| `LARP_TEX_BATCH` | - | - | - | Runtime | not described yet | - |
| `LARP_XMEM_LAZY_COMMIT` | `1` | unset or `1`: on (the default since 21 Dec); `0` turns it off | - | Runtime | Commit reserved memory as it is needed. | - |

### Hardware dependent

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_BCPACK_AVX2` | 0 | - | - | Manifest | Use AVX2 instructions for BC texture decompression on supported processors. | - |
| `LARP_CPU_HELP_CACHE_FLOOR_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_CPU_HELP_MEM_LOW_MB` | `512` | MiB | - | Manifest | Start reclaiming memory when available RAM falls below this many MiB. | - |
| `LARP_CPU_HELP_MS` | `auto` | `auto` or 1 to 100 ms | - | Manifest | Limit CPU assistance per frame. Auto adjusts the time budget as load changes. | - |
| `LARP_CPU_HELP_MS_MAX` | 16 | 1 to 100 ms | - | Manifest | Cap the time per frame used by automatic CPU assistance. | - |
| `LARP_CPU_HELP_TEXTURES_LOW_MB` | `512` | MiB | - | Manifest | Stop background texture work below this much available memory in MiB. | - |
| `LARP_DETILE_THREADS` | 1 | - | - | Manifest | Limit the workers converting tiled data to linear layout. | - |
| `LARP_DETILE_WORKERS` | 0 | - | - | Manifest | Convert late texture uploads on worker threads. | - |
| `LARP_DSTORAGE_CACHE_GB` | - | - | - | Manifest | not described yet | - |
| `LARP_DSTORAGE_PRIORITY` | `above` | `below`, `normal`, `above`, `highest` (case-insensitive; read once when the workers start) | dstorage_priority | Runtime | Windows priority of the DirectStorage decompression workers: `below` is `THREAD_PRIORITY_BELOW_NORMAL`, the behaviour without the switch; `normal`, `above` (`ABOVE_NORMAL`) and `highest` raise them so streamed reads the title waits on (late textures while driving) are not queued behind the title's own threads. Never `TIME_CRITICAL`. Any other value warns and is `below`. One log line when set: `dstorage: workers run at ... priority`. Runtime-only: no pipeline or manifest change. | 2026-12-14, bundle only, 46 fps and 31 ms p99 |
| `LARP_DSTORAGE_STAGING_MB` | `32` (the title's requested size when unset) | `<16..512>` (clamped) | - | Manifest | DirectStorage staging buffer size in MiB for fast NVMe drives. | - |
| `LARP_DSTORAGE_WORKERS` | logical processors (`available_parallelism()`, 4 if undetermined), capped by installed memory (`4` up to 16 GiB, `6` up to 24 GiB, `12` up to 32 GiB, `16` up to 64 GiB, `24` above, `8` if unknown) | `<1..64>` (clamped) | dstorage_workers | Runtime | Worker thread count for DirectStorage decompression (unset default shares RAM safely alongside concurrent pipeline compilation and staging buffers; explicit values are not RAM-capped). | - |
| `LARP_STREAM_FLOOR_MB` | `1024` | MiB | - | Manifest | Pause streaming assistance below this amount of free RAM in MiB. | - |
| `LARP_STREAM_MEM_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_STREAM_QUEUE_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_STREAM_TRIM_MIPS_MB` | - | - | - | Manifest | not described yet | - |
| `LARP_TEX_BLOCK_MB` | unset (`64`, as before) | `32`, `64` | - | Runtime | Larp-perf: the size of each heap the placed textures are cut from (`crates/larp-gpu/src/texheap.rs`), whatever the card. A heap goes back only when it is empty, so a smaller one strands less free space with one texture left in it; textures over the size get a heap of their own. Any other value: a warning and 64. Log at start when set: `texture heaps: 32 MB each, whatever the card (LARP_TEX_BLOCK_MB; default 64 MB)`. Runtime only. Ported from vfrcp's fork, `8899ac7`. | - |

### Fix under test

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_BCPACK_OLD_BC7` | 0 | - | - | Manifest | not described yet | - |
| `LARP_COPY_DRAIN_EARLY` | off | `1` to enable | - | Runtime | Send pending fed-heap uploads before submission preparation and drain again before the copy fence. Runtime only. | - |
| `LARP_COPY_HEAPS` | `0` (off) | `1` to enable, `0`/unset off | - | Runtime | Upstream #404 (afdc891c): a copy within one buffer the GPU owns, and a texture upload from such a buffer at an offset that is no multiple of 512, go through a buffer of the list's own. Without the switch that buffer is committed, one driver allocation a copy; with it, it is a piece of a card heap that is kept and used again (`crates/larp-gpu/src/heaps.rs`), where one has room and the pools' lock is free, else committed as before. Log at 1, 10, 100... of them: `copy buffers: LARP_COPY_HEAPS=1, so far placed=N committed=M`. | - |
| `LARP_COPY_MEMO` | `0` (off) | `1`, `on`, `true`, `yes` to enable | - | Runtime | Opt-in per-list 64-slot thread-local weak memo (`Weak&lt;Shadow&gt;`) for repeated `shadow::find` lookups within a command list's `draw::State::bind` scope (invalidated on list close/reset, stage sequence, or frame change, without pinning idle streaming windows above `Arc::strong_count == 1`). Tested only on Linux (Proton / vkd3d-proton) with NVIDIA GeForce RTX 5090; native Windows D3D12, AMD, and Intel are not yet validated. | - |
| `LARP_COPY_ON_GRAPHICS` | off | `1` to enable | - | Runtime | Larp-perf: the copy queue is the graphics queue itself (its lists direct ones), and the graphics queue's GPU waits on the copy and tile fences go; the compute queue still waits. Log at start: `the copy queue's copies go to the graphics queue`. Runtime only. From larp frontier RC12 `53c5fa0` (SFL-Larp, larp-dilih), on by default there. | - |
| `LARP_COPY_RECORD_SPLIT` | 0 | - | - | Runtime | not described yet | - |
| `LARP_CPU_HELP_CARD` | - | - | - | Manifest | not described yet | - |
| `LARP_CPU_HELP_DRIVER_CACHE` | on when CPU help is enabled | - | - | Manifest | Let the CPU helper keep driver pipeline cache pages resident. | - |
| `LARP_CPU_HELP_MEM` | - | - | - | Manifest | not described yet | - |
| `LARP_CPU_HELP_PIPELINES` | - | - | - | Manifest | not described yet | - |
| `LARP_CPU_HELP_STREAM` | - | - | - | Manifest | not described yet | - |
| `LARP_CPU_HELP_TEXTURES` | - | - | - | Manifest | not described yet | - |
| `LARP_MIPS_AHEAD` | `0` (off) | `0`, `1` | - | Runtime | Opt-in (after aptenstudio/larp 7bd608462). The host texture of every queued mip-handle upload, card copy and showing is made by one worker thread (`larp-mips-ahead`, bounded queue, never blocks the queuing thread) before the drain that sends it, so the submitting thread does not create it in `Host::mips_send`. Covers what `LARP_MIP_PRECREATE` and the helper's stream class leave to the drain: loaded handles' textures at world loads, and exchanges. Uses the same non-caching, one-maker-a-texture pre-create as `LARP_MIP_PRECREATE` (either switch turns that lock on). Off = creation on the submit/drain thread. Restart required. Line every 30 s while textures are handed over: `mip handles: LARP_MIPS_AHEAD`. | - |
| `LARP_MIPS_DEFER_SENT` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STREAM_WAKE` | - | - | - | Runtime | not described yet | - |
| `LARP_TEX_COMPACT` | 0 | - | - | Runtime | Compact heaps used for streamed textures. | - |
| `LARP_TEX_COMPACT_BUDGET_US` | `0` (off) | `<us>` (e.g. `300`) | tex_compact_budget_us | Runtime | With `LARP_TEX_COMPACT`: how long a title frame's looks of the compaction may keep the submitting thread and the mip handles' lock. A look past it stops in its walk over the handles or between two moves and goes on from there in the next frame; everything that lets a texture be moved is asked again before its move. One piece of the work is done every frame whatever the number, and the time is 4 times as long while the card is past its target. Off = whole looks, as before. Live: `tex_compact_budget_us`. | - |
| `LARP_TEX_DRAIN_BUDGET_US` | `0` (off) | `<us>` (e.g. `2000`) | tex_drain_budget_us | Runtime | How long a title frame's drains may spend on mip-handle uploads, card copies and showings (`Host::mips_send`). Over it, the rest stays queued in order and the handle goes on showing the texture it has; it goes first in the next frame, and the budget doubles every 16 frames a rest is left (at most 64 times). Never put off: a handle's first texture and all it is copied from, compaction moves, and every upload of a placed texture (its refill is its first real content). Off = everything goes in the drain it is found by. Live: `tex_drain_budget_us`. | - |
| `LARP_TEX_DRAIN_OFFTHREAD` | `0` (off) | `0`, `1` | tex_drain_offthread | Runtime | The placed textures' uploads are read and detiled with the help of the late-bytes pool, which starts on the layer's own writes as they are queued and goes ahead of its other work when a drain waits; writes joining an upload nobody has begun share it (after upstream #489). With `LARP_TEX_DRAIN_BUDGET_US`, a mip handle's texture not made yet is left to `larp-mips-ahead` for up to 8 frames. The drain still waits for every placed upload. Live: `tex_drain_offthread`. | - |
| `LARP_TEX_FORGET_FILTER` | 0 | - | - | Runtime | not described yet | - |
| `LARP_TEX_MAKE_AHEAD` | `0` (off) | `0`, `1` | tex_make_ahead | Runtime | A texture heap (64 MiB) is created with its pool's lock let go, so only the allocation that found no room waits for the driver, and one spare heap per growing pool is made ahead by `larp-tex-heaps` while the card's budget allows (given back when it does not). Also does what `LARP_MIPS_AHEAD` does. Live: `tex_make_ahead`. | - |

### Diagnostic

| Name | Default | Values | Control | Key | What it does | Last result |
|---|---|---|---|---|---|---|
| `LARP_COPY_LEN_HIST` | `0` | `0`, `1` | - | Runtime | Measuring: the memory account (every 30 s, at INFO) says the real lengths of the host copies made on the card alone against the 64 KiB steps their buffers take, and what the rounding costs. Restart required. | - |
| `LARP_CPU_HELP_PLANT` | 0 | - | - | Manifest | Map a test file to check whether the driver cache helper finds it. | - |
| `LARP_DSTORAGE_CACHE_CHECK` | 0 | - | - | Manifest | not described yet | - |
| `LARP_STREAMED_FINAL_CHECK` | - | - | - | Manifest | not described yet | - |
| `LARP_STREAMLINE_LOG` | unset | `<folder>` | - | Manifest | Streamline's own verbose log in that folder (Streamline backend only). | - |
| `LARP_STREAMLINE_VERIFY` | on | `0` to skip | - | Manifest | Authenticode signature check of `sl.interposer.dll` before it is loaded (Streamline backend only). | - |
| `LARP_STREAM_WAITS` | 0 | - | - | Runtime | Record how long streaming work waits. | - |
| `LARP_TEX_DRAIN_TRACE` | 0 | - | - | Runtime | not described yet | - |
