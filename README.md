![VIr](docs/vir.svg)

# VIr: RT/Correctness

VIr focuses on accurate console shader translation, native ray tracing and performance without sacrificing rendering correctness.

[![Download VIr](https://img.shields.io/badge/Download-VIr-2463eb)](https://github.com/Marsietiss/VIr/releases)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

VIr (pronounced *veer*) is the performance fork of
[LarpCity](https://github.com/larpcity/larp) runs one Xbox Series game on Windows PCs with NVIDIA RTX graphics.

**Bring your own copy of the game.** VIr does not include the game or its assets.

## What you need

- A 64-bit Windows 11 PC and an NVIDIA RTX card with a current driver.
- The game folder containing `game_scarlett_master.exe`.

The test PC had an RTX 5080, a Ryzen 9 9950X3D and 32 GB of RAM. Windows 10 and other GPUs remain unverified.

## Install and first start

1. Open [Releases](https://github.com/Marsietiss/VIr/releases) and download the **VIr** ZIP under **Assets**.
   Extract it to a new folder outside the game folder.
2. Open **`VIr.exe`**. On the welcome screen, click **Browse** and choose the folder containing
   the EXE. The launcher remembers this folder in `game-dir.txt`.
3. To pick a preset, open **Settings → Graphics → Graphics preset** and click **Save settings**.
   You can also keep the defaults.
4. Open **Library**, choose your console and click **Play**. Give the first launch several minutes to build shaders.

**Prefer starting without the launcher?** Run `configure.cmd` once to select the game folder, then use `Play.cmd`.

## What to expect

- **The first launch is slow.** Shaders are translated and built once (several minutes).
- **Frame time.** Measured on the test PC at 3440x1440 with DLSS quality and ray reconstruction, standing in a
  heavy city scene at about 11,000 draws a frame: about 23 to 24 ms a frame (three test runs and one play
  session).
- **A one-off hitch** of about 2 s can still happen when a graphics pipeline is used for the first time.
- **Ray-traced lighting can still look patchy** in places.
- The slow-down to about 10 fps after a minute of play and the 44 s freeze of earlier builds are fixed: see the
  [release notes](https://github.com/Marsietiss/VIr/releases).

## Settings

- **Settings → Graphics** offers Ultra low, Low, Medium, High and Ultra. The preset sets render scale, texture
  detail, sharpening and ray reconstruction where supported. **Custom** means the current combination differs
  from all five presets. Use **Save settings** to keep your edits or **Discard changes** to undo them.
- **In the game:** see the default key bindings below.
- **`options.ini`:** a frame-rate cap (uncapped by default) and the stream budget for cards
  whose memory fills.
- **`user.env`:** your own switches, one `NAME=value` a line; copy `user.example.env` to start. It is read after
  the release's settings and wins. Every switch is listed in
  [docs/environment-variables.md](docs/environment-variables.md). A `VIR_` name works like its `LARP_` name.
- **Keys and controllers:** [docs/controls-and-input.md](docs/controls-and-input.md); copy
  `controls.example.ini` to `controls.ini` for your own keys.
- **Frame generation:** [docs/frame-generation.md](docs/frame-generation.md).

The release starts with the settings it was tested with. They are listed in `bin\vir-settings.env`; each can
be turned off in `user.env`.

## Key bindings

| Binding | Action |
|---|---|
| `F7` | Toggle first-person view |
| `F9` | Performance profiler |
| `F10` | VIr settings menu |
| `Alt+Enter` | Toggle borderless window |
| `Alt+Tab` | Release mouse capture |
| Left click inside the game window | Capture mouse |
| Controller View + Menu | Open settings menu |

Customize bindings under **F10 → Controls**. See [the full controls guide](docs/controls-and-input.md).

## Troubleshooting

- **Where the logs are:** the `logs\` folder. The launcher's *Run history* page lists each run and opens its
  log. `Play.cmd` writes `logs\play.log`.
- **Reporting a problem:** run `bin\vir.exe zip-logs` and attach the zip from `logs\` to an
  [issue](https://github.com/Marsietiss/VIr/issues), with your card, driver and CPU. Please report VIr problems
  here, not to LarpCity.
- **Game folder missing?** Choose **Game folder** in the launcher and select the folder containing
  `game_scarlett_master.exe`. If you use `Play.cmd`, run `configure.cmd` again.
- **A crash while shaders build on an NVIDIA card:** raise the driver's shader heap once, from an Administrator
  PowerShell in the `bin` folder: `.\vir.exe nv-profile --mb 2048`.
- **Memory runs out?** Close other programs. If the graphics card runs low on memory, lower
  `stream_budget` in `options.ini`.
- **Do not delete `cache\` or `data\`.** `data\` holds your saves.
- More: [docs/troubleshooting-and-crashes.md](docs/troubleshooting-and-crashes.md) and [docs/faq.md](docs/faq.md).
  These two pages are LarpCity's and describe its own releases too.

## Building from source

```pwsh
cargo build --locked --release -p larp --features defer-lists,vir
```

Copy the engine out of the build directory before building the windowed launcher.

```pwsh
cargo build --locked --release -p larp --features defer-lists,launcher-window,launcher-mods
```

Install the second executable as `VIr.exe` in the package root.

The Cargo package and its command keep the upstream name `larp`; install the executable as `vir.exe`. The
`vir` feature gives the build its name and the `VIR_*` spellings of the `LARP_*` switches. Check a build with
`vir.exe --version`. Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

## What VIr changes over LarpCity

Everything VIr adds sits behind a `LARP_*` switch. The work taken over from Mangrove, by area and switch, is in
[docs/mangrove-changes.md](docs/mangrove-changes.md); what is new in each version is in the release notes; code
ported from other projects is credited file by file in [CREDITS.md](CREDITS.md).

## Credits, Contributors & License

### Main contributors
- **[vfrcp](https://github.com/vfrcp)**: the title's compute work on a compute queue of its own (`LARP_ASYNC_COMPUTE`), the guard-free legacy multiplies (`LARP_LEGACY_MUL_FAST`), direct constant buffers and buffers (`LARP_DIRECT_CBV`, `LARP_DIRECT_BUFFERS`), the queue overlap and frame-generation probes, and the measuring that went with them.
- **Zeonymous (Zeo)**, author of **Frontgrove** (`git.gtahub.st/Zeonymous/Frontgrove`): the ray-traced V-buffer wave binning (P9, `LARP_P9_6D7FE774`).

Their work is listed file by file in [CREDITS.md](CREDITS.md).

### Upstream Foundations
- **[LarpCity](https://github.com/larpcity/larp)** and its contributors (`GPL-3.0-or-later`): the base of this fork.
- **CNF (`larp` commit `1c2a608`, `GPL-3.0-or-later`)** — original `larp` base preserved untouched on the [`stock-original`](https://github.com/larpcity/larp/tree/stock-original) branch.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`).
- **[Darner](https://github.com/tyr0nsur/Darner)** and contributors (`GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile`, HDR10, exposure, AMD `amdxc64` fixes, phone audio, direct mouse camera, and Z-ROX controller hold.
- **Atlas Package** (Atlas, Mid-Layer, Loom; "Atlas Package Contributors", `GPL-3.0-or-later`): Loom's barrier work on the title's barriers (`LARP_COMPUTE_CHAIN`, `LARP_COMPUTE_CHAIN_TEX`, `LARP_BARRIER_COALESCE`, `LARP_SYNC_AFTER_COMPUTE`, `crates/larp-gpu/src/barriers/loom.rs`) and the scoped ray-tracing structure barriers (`LARP_RT_ENHANCED_BARRIERS`, its C44), ported by intent behind switches, with stricter chain, owed-wait and structure-barrier scopes (LOOM-PORT-1).
- **[DropItLikeItsHot](https://github.com/RicerBoy/DropItLikeItsHot)** (larp-dilih 1.3, `c39a535492`, and dilih-stable 1.4.1, `b01eee1d2`, `GPL-3.0`): the source of the Loom and ray-tracing barrier ports above, of `LARP_SCOPED_COPY_BARRIER` (after DelusionFix 1.5.2, by way of CNF's larp source), `LARP_BARRIER_DEDUP` and `LARP_BARRIER_SUBSUME` (after uwutaube's PR #272), and of `LARP_DEEP_BARRIERS`, `LARP_NARROW_INDIRECT`, `LARP_SKIP_EMPTY_WORK` and `LARP_RETIRE_BUCKETS`.
- **Darner** (`DARNER_NARROW_BARRIERS`, by way of VIctory's `VICTORY_NARROW_BARRIERS` and trustno1 #799): `LARP_NARROW_BARRIERS`.
- **[aptenstudio/larp](https://github.com/aptenstudio/larp)** (`GPL-3.0`): `LARP_MIPS_AHEAD`, per-list draw counts, the memory line off the presenting thread.
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

### Community Contributors & Maintainers
Huge thanks to everyone whose PRs, debugging, DRED/RGD captures, and hardware testing made LarpCity possible:
- **Core Reviewers, GPU, Shaders, Memory & Stability:** `@vanya890`, `@ZerefDragnee1l`, `@Kal0s-design`, `@weidana678-star`, `@snakeed`, `@erdtreefaithful`, `@yyc160`, `@kadiratesdev`, `@ambrosia-works`, `@Lakanya`, `@smacket-dev`, `@prikhi`, `@SteamEngineAmur`, `@ExzoTikStyle`, `@unluckiestly`, `@mikakod`, `@az1111mb`, `@HolyRoses`, `@DriifterSelf`, `@Logan1h`, `@iws322112`, `@rtho782`, `@kirksw`, `@talfour`, `@Sans0001010`, `@owsware`, `@Bud-Open`, **Mitto** (`drawn-pipelines.txt` hot-PSO residency design).
- **AMD RDNA Debugging, Live-Quads Breakthrough & Community Forks:** `@Dyll-Dot`, `@Skilletz-ttv`, `@Spo7ty`, `@iceboerg00` (`larp-amd`), `@Bov3rs` (`larp-amd`), `@Zelbrad` (`VIda-LARP`), `@StormicK` (`larp-amd-linux`), `@MrStuffnStuff` ([`MrStuffnStuff/larp-amd-linux`](https://github.com/MrStuffnStuff/larp-amd-linux)).
- **Linux / SteamOS / Proton:** `@cadae`, `@r32601366`.
- **Controls, Input, Ultrawide, UI & Localisation:** `@greedtv92`, `@IndianStalker`, `@Kassadd`, `@860776819`, `@Logard0`, `@Lynat1k`, `@Wraithstalker90`, `@H-Bole`, `@Magn-coder`, `@SheppardX`, `@Omnicrash`, `@compl3xity1337`.
- **Fluxer Community Moderators:** **Xinsys** (`Xinsys#6772`) and **NotPecunia** (`9soqko#7988`).

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE). Ported code, file by file: [CREDITS.md](CREDITS.md).


### 0.1.1 runtime update

INT29 integrates upstream correctness fixes and shader translation changes. The Windows launcher is unchanged from 0.1.0; its corresponding source is available at the vir-0.1.0 tag.


### 0.1.2 runtime update

Adds the optional custom Ray Reconstruction reflection route and glass ray support, enabled in the release profile. The existing Windows launcher and user overrides are retained.

### 0.5.0 source update

Frame pacing, memory and shader work since 0.1.2: submission on its own thread, less memory held in play, exact cuts in the heaviest shaders, and tools for a profile-guided build (`tools/pgo`). The target of a stable 60 FPS at native 1440p is not reached yet.

### 0.6.0 source update

Frame time and memory work since 0.5.0: compute work and ray-tracing builds on the card's compute queue, compute shaders that read their fixed views without a lookup, fewer repeated loops in mesh shaders, texture uploads spread over frames, and less memory paging. Two fixes came with it: indirect dispatches above 65,535 groups (wet weather at high resolutions) and a missing barrier before the ray-tracing decode.

One packaged setting needs Windows Developer Mode: `LARP_D3D12_BACKGROUND` (no background shader recompiling). Without it the setting is refused with a line in the log and the game runs as before.

### 0.7.0 source update

Less card memory: render targets that are not alive at the same time share memory (`LARP_ALIAS_SHARE_NEED`, 15 by default), small copies lie together in shared heaps (`LARP_COPY_SLAB`), and the title's texture streaming gives way when the card is past its budget (`LARP_STREAM_FIT`). All three are on by default; `0` turns each off.

A new install on an NVIDIA RTX card with 12 GB or more starts with `ray_reconstruction = on` and `reflection_quality = ultra` in its `settings.ini`. A file that is already there is not touched.

The dispatch records of the title's batch culls run from memory of our own and are checked first (`LARP_INDIRECT_GUARD`, on by default; `0` turns it off). Card memory is let go only when a compute submission's own copies are done too.

First draws in the world wait less for pipelines the menu already made: `LARP_DRAWN_SHIPPED` (a list of pipeline ids, hashes only), `LARP_LOAD_AHEAD`, `LARP_CREATE_AHEAD`, `LARP_REKEEP_DRAWN` and `LARP_SHADER_CODE_DIRECT` are on by default; `0` turns each off.
