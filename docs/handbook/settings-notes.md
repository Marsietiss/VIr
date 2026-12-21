# Settings notes

Use [Settings for players](../settings-for-players.md) for individual options. This page explains which changes are previews, which settings take effect, and why the weather controls are separate.

## Review a recommendation before applying it

In F10, **Recommend settings for my PC** shows the proposed changes and why they were suggested. Find it under **Display → Menu** in the new layout or on **Picture** in the classic layout. An eligible new profile can also see the **Recommended settings for this PC** prompt at startup. **Apply** changes eligible settings as if you had selected them yourself. **Not now** leaves the recommendations unapplied and may ask again. **Never ask** saves only your preference not to see that prompt. A recommendation is a starting point, not a benchmark of your current build.

The VIr executable’s `recommend` command previews the proposal without saving it. The separate `--apply` flag writes the proposed values to the selected profile’s settings and menu files. Check the profile path: the command compares saved files, so its preview can differ from what the running launcher sets. Advice about anything outside VIr is informational; neither Apply path performs those actions.

## Check what the launcher fixed

A saved setting and an effective setting can differ. A launcher that supports `user.env` loads it after its preset environment values; it does not replace explicit command-line options. Use one spelling per option: VIr copies `VIR_` values over matching `LARP_` names at startup. The executable’s release preset fills in missing variables only; an explicit `0` is a value.

| Setting | Which value takes effect |
| --- | --- |
| Renderer switches | The launch environment wins over the executable’s preset. If neither supplies a value, the renderer uses its built-in default. |
| Title options such as output size and Ray Reconstruction | A valid launch environment value overrides the saved F10 choice; rejected values are logged and do not lock the row. Otherwise VIr uses the saved choice or the option’s default. |
| Input mode and button prompts | A nonblank environment choice takes precedence at startup. For input mode, an unrecognized nonblank `LARP_CONTROLS` selects Auto; a blank value lets the saved choice apply. |
| Console profile and memory budgets | Explicit launcher command-line arguments can take precedence over matching saved menu choices. A launcher’s options file is not F10’s `settings.ini`. |
| Mouse sensitivity and inversion | `controls.ini` can override matching startup variables. The live F10 edits for these options save to `controls.ini`. |
| Pipeline cache folder | The environment override is checked before the saved cache path. If the selected override is unusable, VIr logs why and uses its standard pipelines folder. |

The in-game recommendation skips fixed settings. The startup `settings` line identifies environment-fixed title choices; the `menu:` and `pipelines` lines help confirm their own categories. A [control-port](control-port.md) change is for this run and does not write `settings.ini`.

**Default (Game)** leaves the choice to the title; **Default (Larp)** uses VIr's default for that option. Neither overrides a value fixed by the launcher. When the detail pane shows **This run**, it gives the value in effect rather than just the selected one. If it only says the change will take effect at the next start, do not report the new selection as active yet.

**Alt+Enter** switches between windowed and borderless display. It changes the window, not the title’s render or output size. The menu remembers the new window mode unless a launch setting fixes it. See [Image reconstruction and frame generation](image-reconstruction.md) for resolution and frame-generation readback.

If a pipeline-cache warning names `LARP_PIPELINE_CACHE_DIR`, remove that launcher override to let VIr try a saved path at the next launch. It does not retry the saved path in the failed launch. If the warning names `pipeline_cache_dir` in `settings.ini`, back up the file with VIr closed and set that row to `default` for the standard cache location. Neither step requires clearing the old cache.

For duplicate ordinary F10 entries, the last valid entry wins; an invalid later entry is logged and ignored. The pipeline cache uses the last matching line instead and can fall back if that path is unusable. Check the exact `settings.ini` named in the startup log and leave one intended entry rather than resetting the whole profile.

## Keep a rollback point for menu changes

Before applying a preset or importing someone else’s settings, use F10 **Export settings**. Keep the export separately because the next export uses the same filename. **Import settings** applies eligible choices; check its applied, skipped, and restart summary. This is a menu snapshot, not a save backup, and cannot override settings fixed by the launcher. See [Runtime services and local data](runtime-services.md) for the distinction.

In the new F10 layout, open **Display → Menu** for Export and Import. In the classic layout, both are on the **Picture** tab. Export writes `larp-settings-export.ini` beside `settings.ini`. Import expects that export format, not a raw `settings.ini`. The export includes selected options waiting for restart but omits machine-specific paths and memory budgets.

## Weather repair and optional progression

**Weather fix** handles stuck weather: an expired hold, a lock left behind by a script, or a season that has not caught up with story progress. It takes effect at startup and only installs on the supported game build when the expected code matches. F10 status and the startup log distinguish an active repair from one left out. It does not redraw rain or force a new preset immediately. The repair does not edit save files directly; a later normal save can retain the season the game reached.

`LARP_WEATHER_PROGRESSION` is a separate startup option for weather transitions, override persistence, and seasonal schedule lookups. Its work overlaps part of Weather fix. When both paths are requested and Weather fix installs, progression leaves the shared weather-update hook to it. Both code paths are off when nothing requests them, but the development launcher can enable both. Check the effective launch settings rather than inferring the state from the F10 Weather fix row alone.

*Checked against train `688adb40f` on 21 December 2026. This describes source behavior, not a new game test.*
