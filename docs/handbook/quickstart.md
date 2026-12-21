# Quick start

This guide assumes you already have a supported Windows VIr runtime and your own game installation. Use the launcher supplied with that runtime. The development runtime uses `Play-VIr.cmd`; a packaged runtime can use `Play.cmd`. Use the one that came with your runtime.

1. **Check the game folder.** If the runtime is already configured, leave it alone. For a first launch, follow the package's setup instructions. If it includes `configure.cmd`, use it to select your existing game folder. This saves the selection in `game-dir.txt` beside the launcher.
2. **Start from the launcher.** Run your supplied launcher rather than opening the executable directly. The launcher selects the executable, runtime directories, and settings. For the first attempt, leave the supplied settings alone.
3. **Let startup finish.** A first run, or the first run after changing builds, can spend time preparing shader pipelines. If progress is still advancing, wait. VIr can show the title menu while it temporarily holds game input. If **Recommended settings for this PC** opens and you want to test the supplied settings first, choose **Not now**. Once the menu accepts input, take a short test run before changing settings.

If startup exits or stops advancing, keep the launcher window open and note its `log:` path and any error it printed. See [Troubleshooting](troubleshooting.md) before restarting or changing files. For what the launcher and renderer check at startup, see [Compatibility and known issues](compatibility.md#what-the-runtime-checks).

If the game runs, you can stop here. To tune the picture or frame rate, press **F10** in game and change one setting at a time. See [Settings notes](settings-notes.md) for what takes effect and [Settings for players](../settings-for-players.md) for launcher overrides. For controller choice and button prompts, see [Controls and input](controls-and-input.md).
