# Controls and input

Start VIr with the supplied launcher and wait until the game menu accepts input. See [Quick start](quickstart.md) for setup.

## Choose a device and layout

Open VIr settings with `F10`. In the new layout, use **Controls → Controller** for **Input mode** and **Button icons**. On a controller, **View + Menu** (**Create/Share + Options** on PlayStation) or **LB + RB + View** also opens settings. For mouse look, close the menu and left-click inside the game window. Opening the menu with `F10` or switching away releases the mouse.

| Input mode | What it does |
| --- | --- |
| **Auto** (`LARP_CONTROLS=auto`) | Lets an active controller take priority. Keyboard and mouse mappings become available again when all controllers are idle for about 300 ms or disconnect. |
| **Keyboard & Mouse** (`mnk`) | Keeps the PC bindings available even after controller input. |
| **Gamepad** (`pad`) | Disables mouse capture and locks off the live PC mouse-and-keyboard toggle. |

To change the menu layout, find **Menu style** on the classic **Picture** tab or under **Display → Menu** in the new layout. In the classic F10 view, under **Controls profile**, **Classic PC** is the default and pairs with the game’s **Default** controller layout. **Modern PC** uses the game’s **Classic** controller layout. Choosing either preset replaces VIr's key bindings but keeps mouse options. It does not change the layout selected in the game. Editing a binding makes the layout **Custom**. Back up your custom layout before trying a preset.

**Button icons** change the prompts, not the bindings. Choose **Auto**, **Xbox**, **PlayStation**, or **Keyboard**. With both input mode and prompts set to Auto, supported prompt hooks follow the last device used. In a fixed input mode, the automatic prompt style is picked at startup. If the icons don’t match, choose a fixed style rather than changing the bindings. Restart for these startup choices; a nonblank launcher setting for `LARP_CONTROLS` or `LARP_PROMPTS` takes precedence.

## PlayStation controllers

With VIr’s native Windows input reader, automatic PlayStation detection uses DualSense, DualSense Edge, or DualShock 4 when XInput lists no controllers. If you have both kinds connected and want VIr to read both, the startup value is `LARP_DUALSENSE=1`; `on` is not equivalent to `1`. `0` disables native PlayStation detection. A pad can work without all of its effects; use the pad controls in VIr settings for adaptive triggers and the light bar where available.

## If the controller stops responding

If the last connected controller was the pad you were using, the game can intentionally show its controller-disconnected screen. Reconnect a controller. In **Auto** or **Keyboard & Mouse** mode, you can also use the keyboard and follow the game's confirm prompt. If you launched in **Gamepad** mode and had already used a pad, reconnect rather than relying on keyboard handoff.

If input stopped just after closing F10 or rebinding, release any buttons you were holding and press again. VIr briefly withholds held input so it does not reach the game.

## Back up and edit controls.ini

`controls.ini` is optional and stores VIr mouse settings and bindings, not the game’s saves. VIr uses the first readable copy it finds, rather than combining multiple files. Use the classic Controls menu’s file/status line or the `loaded custom controls.ini` log line to find the active file. Close VIr and back up that one file before manually editing or changing presets. If there is no file yet, changing a binding in the menu creates one. The repository has an example at `docs/controls.example.ini`.

The menu can change sensitivity and inversion while VIr is running. Use the classic view to rebind keys; saved prompt hints may update only after restarting. For manual file edits, restart. A valid file value takes priority over its matching startup variable.

| Option | File setting and startup fallback |
| --- | --- |
| Mouse look sensitivity | `sensitivity = 1.0` is the baseline. The file accepts finite numbers starting at `0.01`; `LARP_MOUSE_SENS` accepts finite numbers greater than `0.05`. |
| Aiming sensitivity | On supported builds, `ads_sensitivity` multiplies look sensitivity while aiming on foot. It defaults to `1.0` and is limited to `0.1`–`2.0`; startup fallback is `LARP_ADS_SENS`. |
| Puzzle stick drag | `stick_drag_range` is the movement from stick center to full tilt. It defaults to `400` counts and is limited to `50`–`5000`; startup fallback is `LARP_STICK_DRAG_RANGE`. |
| Walk key | Use `walk = G` or a comma-separated list. Blank, `none`, or `unbound` means no walk key, even if `LARP_WALK_KEY` is set. |

## World-map mouse controls

With mouse and keyboard enabled, full map controls let you click for waypoints, drag to pan, and scroll to zoom. Set `LARP_MAP_MOUSE=wheel` to keep the pointer captured while using the wheel to zoom, or use `LARP_MAP_MOUSE=0` to disable map input hooks, including PlayStation touchpad pan and zoom. This option specifically requires `0`; the word `off` selects full mode.

If input still doesn’t respond, check that startup has finished, close the VIr settings menu, check the device mode and file in use, and retry one change at a time. See [Troubleshooting](troubleshooting.md).

*Checked against train `688adb40f` on 21 December 2026.*
