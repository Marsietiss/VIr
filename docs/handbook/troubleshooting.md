# Troubleshooting

Start with the exact launch that failed. Keep the error and log before starting again; a launcher can reuse the same log filename. If you have not reached a working first launch yet, check [Quick start](quickstart.md).

| What you see | First check |
| --- | --- |
| The launcher closes before a game window opens | Run the same launcher from an open terminal in the runtime folder so its message stays visible. If it says `no game-dir.txt` or cannot find the configured game, check the selection with the supplied `configure.cmd`. If the runtime itself reports a missing file, record its name and stop rather than substituting a file from another build. |
| Startup appears stuck | Check whether pipeline progress or new log lines are still appearing. If neither advances, record what is on screen and how long it has been unchanged. A still screen alone does not distinguish compilation from a stall. |
| The game exits or reports a device error | Keep the exit code and the relevant warnings and errors before it. The last line can describe the shutdown rather than its cause; a device-removal code alone does not identify a fix. |
| The game runs but stutters or looks wrong | Note what you were doing and whether it happens after a warm restart. Record the resolution, upscaling, Ray Reconstruction, and frame-generation settings. If the problem started after a setting change, return only that setting to its prior value and compare the same scene. See [Settings for players](../settings-for-players.md). |
| Controller stopped responding | See [controller recovery](controls-and-input.md#if-the-controller-stops-responding) for a disconnected controller or held input after closing F10. |
| Sound is missing or cuts out | See [audio diagnosis](audio.md#diagnose-missing-or-intermittent-sound) for startup output, endpoint changes, and decoder messages. |

## Picture missing after moving or disconnecting a display

If the game window is reachable, use **Alt+Enter** to switch to a window, or select **Display → Output → Window mode → Window** in the new F10 layout. Move the window onto the intended connected display and use **Alt+Enter** for borderless. If the window is unreachable or the toggle leaves it unchanged, quit normally if possible and relaunch with `LARP_DISPLAY_MODE=windowed` in a launcher that accepts overrides. Start with window placement, not render resolution. Check the log for failures to identify window placement or the monitor.

## Which process or subsystem ended the run?

Use the runtime log and test harness outcome from the same launch. Keep the executable identity, startup or gameplay phase, and actual application exit separate from the benchmark's verdict.

| Observation | What to keep |
| --- | --- |
| **CPU exception or panic** | Record the unhandled exception or panic, with code, thread, and module or function if named. A first-chance exception may be handled. An access violation names the exception, not the cause. The crash log can also contain GPU failures, so its filename does not classify the event. |
| **D3D12 device removal** | Record the removal reason and preceding queue or submission messages. If device-removed extended data (DRED) was collected, keep the stopped-list progress and whether a GPU fault was reported. A breadcrumb narrows where work stopped, not which command caused the fault. Missing breadcrumbs are missing evidence, not proof that no GPU fault occurred. Keep a DRED diagnostic repeat separate from scored timing. |
| **Harness stop or invalid sample** | Read the terminal reason and application's own exit. The drive wrapper can return `3` after observing a clean application exit or `6` after closing a cold or compiling run. A timeout, requested close, or invalid score does not establish a crash. Without a terminal receipt, leave the outcome unclassified. |

If you need to change the close or restart path rather than diagnose a player report, follow [Runtime lifecycle internals](runtime-lifecycle-internals.md).

## Bad data or cache folder

If startup reports `creating …`, keep the full error and identify the folder it names. Use `cache directory resolved` and subsequent warnings for the cache; use `title … storage …` for the data path if startup got that far. Close VIr and restore only the bad override to its last working path. An explicit `LARP_CACHE_DIR` does not get the automatic game-volume fallback. When correcting `LARP_DATA_DIR`, verify the expected storage path before saving. Leave the existing folders intact.

## Save a useful diagnostic

For a graphics or pacing regression, name the last build you saw working and the first one where you saw the problem. If the last good build is unknown, say so. Give the shortest reproduction: what to load, where to stand or drive, where to point the camera, and which action makes the problem appear. Say whether it repeats. A cropped before/after pair can help if the defect is visible in screenshots. For a slowdown, name the timing source and note differences in the scene, render settings, or shader warm-up. An unmatched observation is useful, but it does not establish a measured regression.

Copy this for the failing launch. Write `unknown` rather than guessing.

```text
VIr build or version and commit (if known) / launcher:
Release channel / console profile (if known):
Windows version / GPU / driver / CPU / RAM:
Pipeline state (cold, still compiling, warm, or unknown):
Effective mode (output/render size, upscaler, Ray Reconstruction, frame generation):
Relevant overrides / mods (or none):
Shortest steps to reproduce / how often it happens:
Expected:
Observed (exact error or exit code if shown):
```

After the run ends, open the exact file printed on the launcher's `log:` line. For a startup issue, you can ask the same VIr executable to summarize that file. In PowerShell, from the runtime folder:

```powershell
.\bin\vir.exe startup-report --log ".\logs\play-vir.log"
```

The executable and log paths above are examples. Use the build the launcher selected and the log it printed. `startup-report` reads the file without launching the game. It summarizes recorded milestones; missing milestones do not prove a crash.

If a PIX launch compiles again, compare **Pipelines made without a blob** and **Shader cache misses** in the same startup report. These are separate counts before menu input release; a missing field is unknown, not zero. On native Windows, loading the PIX GPU capturer before device creation changes the persistent pipeline-blob scope. Loading only its timing capturer can enable markers without changing that scope. If the startup log includes `pipeline blobs: scoped entries`, note whether it says `pix` or `plain`. Keep both caches and leave the full path out of anything you share.

An archive can contain files from more than one launch. Identify the exact failing log and note any settings changed afterward. If the report needs a diagnostic, share only a short, reviewed excerpt from the failing launch. Leave out private paths, account or device identifiers, and unrelated lines. For sound, see [Audio](audio.md#diagnose-missing-or-intermittent-sound); for local data, see [Runtime services and local data](runtime-services.md).

For a standard installation with `vir.exe` directly under `bin`, `.\bin\vir.exe zip-logs` can create a **local** archive and print its location. If your launcher selects a build in another directory, keep the named log manually rather than assuming the bundle found it. Nothing is uploaded. Keep raw logs, archives, and memory dumps local by default.

You can stop once you have the failing launch's details. Deleting caches, moving saves, and changing Windows or driver settings are not required to collect this evidence.
