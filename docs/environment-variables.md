# CLI Commands & Environment Variables Reference

---

## 1. CLI Subcommands (`larp.exe`)

Use the global `--lang <TAG>` option to choose the display language for a command, for example `larp.exe --lang fr config`. An explicit tag takes precedence over `LARP_LANGUAGE`. Use `auto` for the system language.

| Command | Description |
|---|---|
| `larp.exe inspect <PE> [--imports] [--exports]` | Shows a PE image's headers, sections, imports, TLS, and build ID; the optional switches list imported or exported functions. |
| `larp.exe census [PATH ...] [--strict] [--missing]` | Summarises import coverage under the supplied paths, defaulting to `LARP_GAME_DIR`; `--strict` excludes host pass-through and `--missing` lists uncovered imports. |
| `larp.exe lib-exports <LIB> [--list]` | Lists export pairs described by an import library; `--list` prints every pair instead of counts per DLL. |
| `larp.exe shader-info <PATH ...> [--verbose] [--disasm]` | Finds shader containers in files or directories (including uncompressed engine archives); `--disasm` also prints decoded native instructions and implies `--verbose`. |
| `larp.exe translate <PATH ...> [--validate] [--pipelines] [--list] [--jobs <N>]` | Translates shader containers and SGD5 files; `--validate` checks DXIL, `--pipelines` also creates host D3D12 pipelines, and `--jobs` sets worker threads (default: logical core count). |
| `larp.exe run "<game_exe>" --execute [--console series-x\|series-s] [--stream-budget <MB>] [--card-budget <MB>]` | Runs the title (normally invoked via `series-s.cmd` / `series-x.cmd`). `--stream-budget` caps memory for streamed textures and geometry. `--card-budget` caps the GPU memory budget used by the layer at the lower of the requested and system budgets. Each accepts 1 to 1,048,576 MiB and overrides its saved setting. |
| `larp.exe nv-profile` | Shows the current NVIDIA driver shader heap (`0x001ABC0F`) setting for `larp.exe` (no Admin needed). |
| `larp.exe nv-profile --mb 2048` *(or `1024`)* | Creates/updates the `"Larp (shader heap)"` NVIDIA driver profile (run from **Administrator** PowerShell/CMD). |
| `larp.exe nv-profile --remove` | Removes the `"Larp (shader heap)"` NVIDIA profile (requires Administrator). |
| `larp.exe startup-report` | Prints startup timings without opening the game. Uses the newest `logs/play.log` in the current folder, the executable folder, or the package root above `bin/`. Use `--log FILE` only for an archived log or a custom location. See [startup troubleshooting](setup-and-quickstart.md#startup-timings). |
| `larp.exe zip-logs` | Bundles the `*.log` and `*.txt` files from `logs/` and `bin/logs/` (kept under those paths in the archive, so two `play.log` files stay apart), `options.ini`, `BUILD.txt`, `controls.ini`, `crashes.log`, `settings.ini`, and the text files beside the compiled pipelines (`static-samplers.txt`, `quad-pipelines.txt`, `drawn-pipelines.txt`, from `LARP_PIPELINE_CACHE_DIR` or `pipelines\` under the cache) into `larp-logs-<timestamp>.zip`. The zip goes to `Larp\logs\` when that folder exists, otherwise to the package root (`Larp\`). Common profile paths in text are masked. Review the archive before sharing. |
| `larp.exe recommend [<game_exe>] [--apply]` | Prints the settings that work best on this PC (card, memory, processor, display) beside the current ones, each with its reason and source. Changes nothing without `--apply`. See [recommended-settings.md](recommended-settings.md). |
| `larp.exe config` | Displays active `LARP_GAME_DIR`, `LARP_CACHE_DIR`, and `LARP_DATA_DIR` paths. |

`larp.exe config` also checks that the cache and data folders are outside the source tree. See [FAQ #12](faq.md#12-where-are-the-cache-and-data-folders-and-can-i-move-them) for moving them.

---

## 2. Environment Variables (`LARP_*`)

Every variable is in the generated [switch reference](switches.md): its default, the values it takes, what it does, whether it is in a key, and its last measured result. The ones meant for players are in [settings for players](settings-for-players.md). This page keeps the commands and the notes that need more than a line.

The bundled `series-s.cmd` and `series-x.cmd` launchers clear inherited `LARP_*` variables. In the Windows NVIDIA [v1.3.1-rc.1](https://github.com/larpcity/larp/releases/tag/v1.3.1-rc.1) and rc.2 packages, create `Larp\user.env` beside `options.ini` and put one `NAME=value` setting per line (for example, `LARP_D3D12_DRED=1`). The launcher reads `user.env` after applying `options.ini`, then runs `user.ps1` from the same folder if present.

The Windows NVIDIA v1.3.0 launcher ignores both files. To override a variable on that version, set it after the cleanup block in `Larp\bin\launch.ps1` and reapply the edit after updating that script. Running `larp.exe run` directly inherits the shell environment.

Folder and file variables (`LARP_DATA_DIR`, `LARP_CACHE_DIR`, `LARP_GAME_DIR`, `LARP_SHADER_REPLACE`, `LARP_DLSS_PATH`, `LARP_FSR_PATH`, `LARP_DITTOSR_PATH`, `LARP_STREAMLINE_DIR`, `LARP_CAPTURE`, `LARP_CONTROLS_INI`, `LARP_SDL_PATH`, `LARP_MFG_UNLOCKER_DLL`) may be quoted, as cmd keeps the quotes of `set LARP_DLSS_PATH="D:\My Games\dlss"`. The quotes and surrounding spaces are left out, and a value with nothing left counts as unset.

A **switch word**: `1`, `on`, `true` and `yes` turn a switch on; `0`, `off`, `false`, `no` and an empty value turn it off. Case, surrounding spaces and one pair of surrounding double quotes are ignored (cmd keeps the space in `set LARP_X=0 && ...` and the quotes in `set LARP_X="0"`). Any other value reads as on, with a warning in the log.

### Test-only input variables

The F10 unit tests set `LARP_TEST_F10_CONTROLS_CHILD` to the parent test process ID so the child can find its temporary `controls.ini`. Only the test binary reads it. The keyboard-layout export regression similarly sets `LARP_TEST_LAYOUT_LABELS_CASE` only in its isolated child test process to select the fixture; it is not a runtime setting and must not be put in `user.env`. This temporary selector is planned for removal when the regression moves into the standard test harness.

### Name families

- `LARP_NATIVE_<HASH8>` (one switch per program, by hash): `0`, `1`, `exact`, `check`, `check-exact`, `check-bits`, `history` (`_34FB51B8` alone); default `0` (off). Native compute (`crates/larp-gpu/src/native.rs`): the listed program (`LARP_NATIVE_F8425D3C`, `_34FB51B8`, `_940C2635`, `_2DC364DF`, `_87DF9971`, `_915ED81E`, `_8BBCBDA6`) runs as host code of its own in place of its translation, chosen per dispatch where its contract holds (counted otherwise: the `native compute <hash>` log line, `candidates = native + checked + translation [reasons]`). `check` runs both and counts differences, by program; it passes a value within 2^-7 absolute, so dark light can differ by any ratio: judge by `equal` and `max abs`. `check-bits` compares the bits of the code `1` runs (tolerance 0), `check-exact` those of the unfused code; `exact` is the translation's arithmetic for `_F8425D3C` and the three fog gathers alone, for the others it is their own code without fusion. A check's line also counts NaN, infinite, denormal and -0 values, the view's border, and names one texel that differs; a texel only one side writes is not seen. `history` (RT-CYCLE, a diagnostic of the probe resolve) runs the translation, whose result the title keeps, then counts the frames of history each pixel keeps and which term cut them, for the whole picture and three places of the bridge scene: `probe history` lines in presents 0-63 of every 256, `NOTHING READ` if no record came back. Read at launch; no shader cache key and no pipeline name changes (a native pipeline is made beside the translation's); like every launch switch not listed runtime-only, its value is part of the warm manifest's identity. The three fog gathers (`_87DF9971`, `_915ED81E`, `_8BBCBDA6`) record a constants prepass: before NATIVE-RECOMP-1 its barrier made the list fail to close (the reason `LARP_NATIVE_8BBCBDA6=0` is in the play launcher); not run in the game since the fix.
