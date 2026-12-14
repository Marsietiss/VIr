# Mangrove ? Console ray tracing with NVIDIA DLSS Ray Reconstruction

On supported RTX GPUs, Ray Reconstruction can improve reflection detail and stability. A matched comparison with the console version is still pending.

[![Latest Release](https://img.shields.io/github/v/release/Marsietiss/Mangrove?label=latest%20release)](https://github.com/Marsietiss/Mangrove/releases/latest)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**Download:** [latest release](https://github.com/Marsietiss/Mangrove/releases/latest): unzip, run `configure.cmd` once (it points the
package at your own copy of the game), then `Play.cmd`.

This branch is [LarpCity](https://github.com/larpcity/larp) (upstream v1.3.1-rc.4) plus our performance work for
NVIDIA RTX cards, tested on an RTX 5080 / Ryzen 9 9950X3D / 32 GB. Everything new sits behind a `LARP_*` switch; the
ones judged on real play are on by default and each can be turned off in `user.env`.

**This repository and its releases contain no game files, code or assets.** You need your own copy of the game.

## What Mangrove adds to LarpCity

"on" = set by the release (in `bin\launch.ps1` or as a built-in default); everything else is off unless you set it in `user.env`.

### Streaming and CPU help (new in 0.5.5)
| change | switch | release |
|---|---|---|
| Background helper on idle cores under a per-frame budget | `LARP_CPU_HELP`, `LARP_CPU_HELP_MS=auto` | on |
| The game's texture copies made ahead on their own thread; card upload copies skipped when the bytes did not change | `LARP_CPU_HELP_TEXTURES`, `_TEXTURES_LOW_MB=512`, `_MEM_LOW_MB=512` | on |
| Streamed textures made ahead from a byte-capped queue on their own thread, named when the game creates them | `LARP_STREAM_QUEUE`, `LARP_STREAM_NAME` | on |
| Streaming keeps going through slow frames; only a RAM floor (1 GB) stops it | `LARP_STREAM_BACKOFF=floor`, `LARP_STREAM_FLOOR_MB` | on |
| Memory relief and trims (kept mips, idle chunks, spare heaps) only while Windows pages under 1 GB free; one spare heap per kind always kept | `LARP_STREAM_MEM`, `LARP_STREAM_TRIM`, `LARP_STREAM_MEM_MB` | on |
| A texture the game waits on is made at raised priority | `LARP_STREAM_BOOST` | on |
| Log lines written off the game's threads | `LARP_LOG_ASYNC` | on |

Measured on a 17-minute drive: frames over 33 ms 137 -> 12 a minute, over 100 ms 3.5 -> 0.9 a minute vs the build before.
`LARP_RELEASE_DEFAULTS=0` turns the built-in defaults of this table off at once.

### Frame preparation and submission
| change | switch | release |
|---|---|---|
| Command lists recorded and translated on our own threads (cargo feature `defer-lists`); `auto` tries both ways and keeps the faster | `LARP_DEFER_LISTS=0/1/auto` | on |
| Large late submissions split into closed groups (port of #3326) | `LARP_SENDPREP` | on |
| Mip host textures pre-created off the submit thread (#2694); O(1) lookups and wave-batched mip barriers (#4404) | `LARP_MIP_PRECREATE`, `LARP_MIPS_WAVE` | on |
| Pipelines kept across the session; world-load pipelines and quad variants prewarmed | `LARP_KEEP_GRAPHICS_PIPELINES`, `LARP_KEEP_WORLD_LOAD`, `LARP_QUAD_PREWARM` | on |
| Shader cache key that follows only the code a translation runs | `LARP_CACHE_KEY_STABLE` | on |
| Non-lasting graphics pipelines built async after world load (#2673) | `LARP_ASYNC_PIPELINES` | off |
| Small fed-heap writes coalesced before upload staging (#936); direct feed | `LARP_HEAP_COALESCE`, `LARP_FEED_DIRECT` | off |

### Memory and the CPU side
| change | switch | release |
|---|---|---|
| City CPU pack: pager back-off, 8-shard heap feed, multithreaded detile, AVX2 BC decode, arena keep | `LARP_PAGER_BACKOFF`, `LARP_HEAP_SHARDS=8`, `LARP_DETILE_THREADS=4`, `LARP_BCPACK_AVX2`, `LARP_ARENA_KEEP=64` | on |
| Spilled read-only shadows re-homed to VRAM | `LARP_PLACE_MOVE`, `LARP_PLACE_GATE=target` | on |
| Ray tracing counts buffer on the card (upstream rc.4's buffer by default, a CPU-mapped one for diagnostics) | `LARP_RT_COUNTS_VRAM` | on |
| RAM count by owner and call site, pipeline cap, trims of card-held pages | `LARP_RAM=count/trim`, `LARP_RAM_KEEP_CAP`, `LARP_RAM_TRIM_ALSO` | off (work in progress) |

### Native shader replacements and GPU work
| change | switch | release |
|---|---|---|
| Native compute replacements for hot console programs (fog, GI final gathers, screen-probe resolve) | `LARP_NATIVE_F8425D3C`, `_34FB51B8`, `_940C2635`, `_2DC364DF` | on |
| Four more compute replacements (Poisson, classify counts, radix scatter, material masks) | `LARP_VODKA_A25ED0E3`, `_EAE3498E`, `_B1317A69`, `_F0C91B4D` | on |
| Native half-precision math | `LARP_F16_NATIVE` | on |
| Translator: CFG simplification (#3758), float bitcast folding (#3883), wide loads, proven legacy multiply, mesh loop | `LARP_XLATE_LOADS`, `LARP_LEGACY_MUL_PROVE`, `LARP_MESH_LOOP` | off |
| Console scalar work recovered from the translator IR; exact min/max and buffer-clamp proofs | `LARP_UNIFORM`, `LARP_NATIVE_IR`, `LARP_MAXMIN_PROVE`, `LARP_CLAMP_PROVE` | off |
| Specialization on proven runtime invariants; scheduling census and barrier narrowing | `LARP_SPEC`, `LARP_SCHED_CENSUS`, `LARP_SCHED_NARROW` | off |
| Mesh shader work: meshlet census, repack, split groups, declared bounds | `LARP_MESH_REPACK`, `LARP_MESH_SPLIT_GROUPS`, `LARP_MESH_DECL_BOUNDS` | off |
| Half-rate listed programs; per-program card times | `LARP_AMORTIZE`, `LARP_CARD_TIMES_ALL`, `_TOP` | off |

### Picture, ray tracing and play
| change | switch | release |
|---|---|---|
| DLSS Ray Reconstruction (setting `ray_reconstruction`), with the title's denoisers kept under it | `LARP_TITLE_DENOISERS` | on |
| Weather fix and weather progression | `LARP_WEATHER_FIX`, `LARP_WEATHER_PROGRESSION` | on |
| Opacity micromaps for ray tracing, with the hang/flicker fix | `LARP_RT_OMM` | off |
| DualSense triggers, button prompts, trainer | `LARP_DS_TRIGGERS`, `LARP_PROMPTS=auto`, `LARP_TRAINER` | on |
| Ctrl puts the phone away at the wheel; lean under the radial wheel; mouse buttons in the radial wheel while driving | settings | on |

### Diagnostics
| change | switch | release |
|---|---|---|
| Freeze watchdog: stack dumps of every thread when no frame is shown for 1 s | `LARP_STALL_WATCH` | on |
| Slowdown watch; memory lines with process and system commit; copy traffic with the VRAM budget | `LARP_SLOWDOWN_WATCH` | off |

### Fixes taken from LarpCity pull requests
About 60 fixes from open LarpCity pull requests are merged, among them: ordered cross-queue ray tracing writes (#5507),
streamed geometry committed whole in VRAM on cards with 14 GB or more (#5499), torn-read fixes for window updates (#5538),
APU heap block retention (#5534), DirectStorage file references kept across queued reads (#5461), saves a kill cannot
corrupt (#5133, #5264), command allocators kept on their thread (#5573), the fence spin replaced by WaitOnAddress (#4477),
AMD root signatures (#5401) and many bounds and ordering guards. The full list is in this branch's history.

## Known issues
- RAM use is high: every graphics pipeline is kept for smooth play, which makes the NVIDIA driver hold several GB; a cap is being worked on.
- Rare freezes just over 1 s while Windows is paging.

## Credits, Contributors & License

### Upstream Foundations
- **[LarpCity](https://github.com/larpcity/larp)** and its contributors (`GPL-3.0-or-later`): the base of this fork.
- **CNF (`larp` commit `1c2a608`, `GPL-3.0-or-later`)** — original `larp` base preserved untouched on the [`stock-original`](https://github.com/larpcity/larp/tree/stock-original) branch.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`).
- **[Darner](https://github.com/tyr0nsur/Darner)** and contributors (`GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile`, HDR10, exposure, AMD `amdxc64` fixes, phone audio, direct mouse camera, and Z-ROX controller hold.
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

### Community Contributors & Maintainers
Huge thanks to everyone whose PRs, debugging, DRED/RGD captures, and hardware testing made LarpCity possible:
- **Core Reviewers, GPU, Shaders, Memory & Stability:** `@vanya890`, `@ZerefDragnee1l`, `@Kal0s-design`, `@weidana678-star`, `@snakeed`, `@erdtreefaithful`, `@yyc160`, `@kadiratesdev`, `@ambrosia-works`, `@Lakanya`, `@smacket-dev`, `@prikhi`, `@SteamEngineAmur`, `@ExzoTikStyle`, `@unluckiestly`, `@mikakod`, `@az1111mb`, `@HolyRoses`, `@DriifterSelf`, `@Logan1h`, `@iws322112`, `@rtho782`, `@kirksw`, `@talfour`, `@Sans0001010`, `@owsware`, `@Bud-Open`, **Mitto** (`drawn-pipelines.txt` hot-PSO residency design).
- **AMD RDNA Debugging, Live-Quads Breakthrough & Community Forks:** `@Dyll-Dot`, `@Skilletz-ttv`, `@Spo7ty`, `@iceboerg00` (`larp-amd`), `@Bov3rs` (`larp-amd`), `@Zelbrad` (`VIda-LARP`), `@StormicK` (`larp-amd-linux`), `@MrStuffnStuff` ([`MrStuffnStuff/larp-amd-linux`](https://github.com/MrStuffnStuff/larp-amd-linux)).
- **Linux / SteamOS / Proton:** `@cadae`, `@r32601366`.
- **Controls, Input, Ultrawide, UI & Localisation:** `@greedtv92`, `@IndianStalker`, `@Kassadd`, `@860776819`, `@Logard0`, `@Lynat1k`, `@Wraithstalker90`, `@H-Bole`, `@Magn-coder`, `@SheppardX`, `@Omnicrash`, `@compl3xity1337`.
- **Fluxer Community Moderators:** **Xinsys** (`Xinsys#6772`) and **NotPecunia** (`9soqko#7988`).

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
