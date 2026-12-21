# Settings for players

Use the settings menu where it has the option. The names below are for a launcher or `user.env`; leave the other switches at their defaults. Every switch is in the [switch reference](switches.md).

<!-- Generated from crates/larp-gpu/src/pipeline/manifest/switches.tsv by write_switch_reference. -->

## Display and reconstruction

| Name | Default | Values | What it changes |
|---|---|---|---|
| `LARP_DISPLAY_MODE` | `windowed` | `windowed`, `borderless` (`fullscreen`/`exclusive`/`borderless-fullscreen` also accepted, all as borderless) | Enters borderless — a frameless window covering its monitor — at startup. `fullscreen` is not a separate exclusive mode: it posts the same borderless switch as `borderless`. |
| `LARP_FRAME_GENERATION` | `off` | `off`, `2x`..`6x` (or `0`..`6`) | Pictures generated between the title's frames: the numbers map `0` off, `1`/`2` → 2x, `3` → 3x, `4` → 4x, `5` → 5x, `6` → 6x. Needs DLSS, FSR or DittoSR upscaling (and see `LARP_FRAME_GENERATOR` for what generates them). |
| `LARP_FRAME_GENERATOR` | unset: DLSS where it can generate, else FSR | `dlss`, `fsr`, `mvfg`, `ditto` (or `1`..`4`, in that order) | What generates the frames between the title's (also the `F10` **Frame generator** row; the variable wins over it): NVIDIA DLSS frame generation, AMD FSR's, MVFG (the layer's own, any card) or DittoSR's. A generator named here is not replaced when it fails: frame generation then stays off for the run. |
| `LARP_HDR` | `0` | `0`, `1` (or `off`, `on`, `true`, `yes`) | Enables native HDR10 (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`) when Windows HDR is on; the title is told the display's luminance and makes its own HDR picture. Also the `F10` **HDR10 output** row (`hdr` in `settings.ini`); takes effect at the next start. |
| `LARP_HDR_MAX_NITS` | EDID | `200..10000` | Overrides display peak luminance reported to the title in HDR10 mode, which its HDR tone mapping aims at. Also the `F10` **HDR peak brightness (nits)** row (`hdr_peak_nits`); takes effect at the next start. |
| `LARP_HDR_PAPER_WHITE` | `150` | `80..500` | SDR HUD / UI brightness in nits when HDR10 is on. Also the `F10` **HDR paper white (nits)** row (`hdr_paper_white`), which changes it while playing. |
| `LARP_RESOLUTION` | title default | `<WxH>`, `4k`/`2160p`, `1440p`, `1080p`, `936p`, `720p` | Selects the output size at startup (`3840x2160`, `2560x1440`, `1920x1080`, `1664x936`, `1280x720`; lowers Series X VRAM usage below 4K while auto-patching the UI pool). On retail build 1.0.2.1, `3440x1440`, `3840x1200`, and `5120x1440` enable native ultrawide output. On Series X a chosen `3840x2160` is not quite the default of the same size: the title then presents its HUD and menus as a plane of their own, so frame generation gets the scene alone, and its UI pool is patched for that (64 MiB more). Unset, the title keeps its own pool and single plane. These sizes are also available under F10 → Picture → Resolution and as `resolution` in `settings.ini`. `LARP_NATIVE_OUTPUT` and `LARP_NATIVE_SIZE` take precedence, in that order. |
| `LARP_UPSCALER` | unset: DLSS where ready, else FSR where ready, else the title's own | `off`, `dlss`, `fsr`, `dittosr` (or `0`..`3`, in that order) | What answers the title's upscaler (wins over `settings.ini`). `off`/`0` leaves the title's own upscaler unhooked. |
| `LARP_UPSCALER_SCALE` | `performance` (`0.5`) | `native`, `ultra quality`, `quality`, `balanced`, `performance`, `ultra performance`, or `0.33` .. `1.0` | Render size while DLSS, FSR or DittoSR upscales, each side as a part of the output's: `native` 1, `ultra quality` 0.77, `quality` 0.667, `balanced` 0.58, `performance` 0.5, `ultra performance` 0.333 (any case). Neither side is rendered at more than 4096 pixels, the most the title's lighting reaches: `native` at 5120x1440 renders 4096x1152. Wins over `upscaler_mode` in `settings.ini` (the `F10` row is then fixed). A value it cannot read is warned about in the log and not used. |

## Graphics and submission

| Name | Default | Values | What it changes |
|---|---|---|---|
| `LARP_NO_TEARING` | unset (off) | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | Disables `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING` and `DXGI_PRESENT_ALLOW_TEARING` even when the OS/driver supports them. Use when focused borderless/direct-flip presentation shows a tear band; leave unset when relying on VRR. Does not change the frame-rate cap. |

## Input

| Name | Default | Values | What it changes |
|---|---|---|---|
| `LARP_CONTROLS` | `auto` | `auto`, `mnk`, `pad` | `mnk` forces PC Mouse & Keyboard mode; `pad` disables Raw Input mouse capture; `auto` uses KB+M until a gamepad is used. |
| `LARP_DS_LIGHTBAR` | dynamic (title-controlled) | `#RRGGBB`, `off`, `blue`, `red`, `amber`, `magenta`, `white` | Overrides the DualSense LED lightbar with a fixed color (or `off` to disable the LED); leave unset to follow the title's live PS5 light bar (police lights, character colors). Also adjustable live in `F10 → Controls`. |
| `LARP_DS_TRIGGERS` | auto (active while a PS pad is connected, including late-connected pads) | `0`/`off`, `1`/`on`, `2`, `3` | `1` forces the title's native PS5 adaptive triggers (`ps5_trigger`), dynamic light bar, R2 vehicle throttle notch, and PS5 rumble curve (build 1.0.2.1); `0` disables all hooks; `2` fixed strong test; `3` PS5 preset demo. Triggers are automatically released (`0x05`) and motors stopped on exit. |
| `LARP_DS_TRIGGER_STRENGTH` | `strong` | `strong`, `medium`, `weak`, `off` | Live adaptive-trigger force intensity scaling, matching the console trigger effect intensity setting. Also adjustable live in `F10 → Controls`. |
| `LARP_DUALSENSE` | `auto` | `0`, `1`, `auto` | Read PlayStation controllers when no XInput pad is present. Use `1` to read both or `0` to disable PlayStation input. |
| `LARP_MAP_DRAG_INVERT` | `0` | `0`, `1` | Reverse the direction the map moves when you drag it. |
| `LARP_MAP_DRAG_SENS` | `2.5` | 0.05 to 50 | Adjust how far the map moves for each mouse movement while dragging. |
| `LARP_MAP_MOUSE` | on (mouse & keyboard) | `0` to disable, `wheel` for the wheel only | Mouse on the world map: click = waypoint, drag = pan, wheel = zoom, right click = back. `wheel`: the mouse stays captured on the map (no cursor; moving it does nothing there), the map is moved with the keys, each wheel notch zooms as a trigger press does, and the buttons keep their usual pad buttons (LMB / RMB are the triggers, which zoom too). |
| `LARP_MAP_WHEEL_INVERT` | `0` | `0`, `1` | Reverse the mouse wheel direction for map zoom. |
| `LARP_MOUSE_CAMERA` | `direct` (when MnK is on) | `direct`, `1`, `native` / `stick`, `0`, `off` | Direct 1:1 mouse camera (no stick deadzone/smoothing, automatic fallback in menus/wheels/non-1.0.2.1 builds), ported from Darner. Set to `stick` or `0` to restore right-stick mouse emulation; `LARP_MOUSE_CAMERA_SENS` sets radians per mouse count (default `0.0015`). |
| `LARP_MOUSE_INVERT_Y` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | Inverts vertical mouse look when on. Also `invert_y` in `controls.ini` accepts the same switch words. |
| `LARP_MOUSE_SENS` | `1.0` | float (e.g. `1.0`, `1.5`) | Mouse look sensitivity multiplier (can also be set in `controls.ini`). |
| `LARP_PROMPTS` | `auto` | `auto`, `playstation`, `keys`, `xbox` (or `pad`) | In-game button icon style. `auto` with `LARP_CONTROLS=auto` follows the last device used (key caps for keyboard/mouse, PlayStation symbols for a DualSense/DS4, otherwise Xbox), switching prompts already on screen; with `LARP_CONTROLS=mnk`/`pad` it is chosen once at start (key caps with `mnk` or when no controller is connected, PlayStation symbols if a DualSense/DS4 is connected, otherwise Xbox); `keys` = PC keyboard key caps. |
| `LARP_STICK_DRAG_RANGE` | `400` | `50`-`5000` | Mouse counts from center to a full stick for the puzzle drag keys (`stick_drag_range`; keys `left_stick_drag` / `right_stick_drag`). |
| `LARP_WHEEL_SCROLL_INVERT` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | Inverts scroll-wheel weapon/radio cycling direction when on. Also `wheel_invert` in `controls.ini` accepts the same switch words. |

## Overlay and measurement

| Name | Default | Values | What it changes |
|---|---|---|---|
| `LARP_PANEL_COLOR` | `black` | black, plum, graphite, navy, petrol, forest, wine, violet, brown, midnight | Choose the overlay background color. |
| `LARP_PANEL_CORNER` | `top-left` | top-left, top-right, bottom-left, bottom-right | Choose which corner holds the overlay. |
| `LARP_PANEL_OPACITY` | `50` | 0 to 100 | Set overlay background opacity as a percentage. |
| `LARP_PANEL_SCALE` | `100` | 50 to 200 | Set the overlay size as a percentage. |
| `LARP_PANEL_SMALL_DETAIL` | `1` | `0`, `1` | Show extra details on the compact overlay. |
| `LARP_PANEL_STYLE` | `new` | `new`, `classic` | Choose the overlay style. |
| `LARP_PERF_OVERLAY` | off | `mini` or `small` (small panel); `full`, `details` or `2` (details); `1`, `medium` or any other value (medium panel); `0`, `off` or blank (no panel) | Shows the performance panel (frame rate/time and the layer's counters) from the start; `F9` goes through small, medium, details and off in game (the classic style has no details: small, medium, off). Case and surrounding spaces are ignored. Set and not blank, it fixes the `F10` menu's start panel row; blank, the row's saved choice is used. |

## Ray tracing and lighting

| Name | Default | Values | What it changes |
|---|---|---|---|
| `LARP_REFLECTION_QUALITY` | `0` | `0`, `1`, `menu` | Use the menu's reflection quality setting to control the ray sampling rate for Ray Reconstruction. Choose the quality level in the menu. |

## Runtime and system services

| Name | Default | Values | What it changes |
|---|---|---|---|
| `LARP_ADS_SENS` | `1.0` | `0.1`-`2.0` | Look sensitivity multiplier while aiming a weapon on foot, stick and direct camera (`ads_sensitivity`). Needs build 1.0.2.1. |
| `LARP_LMB_MELEE` | `0` | `0`, `1` (also `off`/`false`/`no`/empty and `on`/`true`/`yes`; case and surrounding whitespace ignored; any other value turns it on with a warning) | On foot and unarmed, LMB also presses X (melee); never with a weapon. Needs build 1.0.2.1 (`lmb_melee` in `controls.ini`, same switch words). |
| `LARP_SKIP_INTRO` | `0` | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | Skips the intro movie at start (the 3840x2160, 450-frame first movie), straight to the menu. No later movie is skipped. |
| `LARP_STRETCH` | `0` (off) | `1`, `on`, `true`, `yes` / `0`, `off`, `false`, `no` | `1` stretches the picture to the window instead of keeping its aspect with black letter/pillar-box bars on non-16:9 windows. |
| `LARP_TEXTURE_DETAIL` | `full` (`0`) | `full`, `1 level down`, `2 levels down` (or `0`, `1`, `2`) | Streamed textures one or two levels coarser than the title asks for, at every distance — for a card whose memory fills. |
| `LARP_WALK_KEY` | unset (no walk key) | key name(s), e.g. `G` | Hold to walk: the left stick is shortened to `LARP_WALK_SCALE`. `walk` in `controls.ini` wins. |
