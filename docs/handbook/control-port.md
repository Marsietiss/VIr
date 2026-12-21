# Control port

The control port lets a trusted test tool inspect or adjust a running VIr session on the same PC. It is off by default. Leave it off during ordinary play. A local connection is not an identity check: while the port is open, other programs on that PC that can connect can also use it.

## Start a test session

Set `LARP_CONTROL=1` in the test launch configuration before starting VIr. The listener binds to IPv4 loopback (`127.0.0.1`) only. Its default port is `47810`; `LARP_CONTROL_PORT` chooses another port from `1024` to `65535` at launch. If the port is invalid or unavailable, VIr logs `LARP_CONTROL: NOTHING CHANGED` and does not open it. Check the startup log before connecting a local client. End the test session and relaunch without the setting to turn the port off.

## Inspect first, change one setting at a time

| Action | What to check |
| --- | --- |
| `hello` | Check that the local tool reached the intended VIr session. |
| `get_stats` | Read recent title-frame timings, draw counts, pipeline activity and reported GPU memory. These timings describe the title’s cadence, not when each image reached the display. |
| `list_switches` | Read the listed controls’ choices, availability, application boundary, and current value when supplied. This is not a full inventory of controls or environment switches. |
| `set_switch` | Record the prior state independently. Check the returned setting name and application boundary, then verify the effective value. A successful reply can omit the prior value or echo the request. |

A live settings-menu change through the port is for this run and does not write `settings.ini`. Restore the old value and verify it after a comparison. Acceptance proves the configuration changed, not that the path found work to do. See [How to read the switch reference](switches.md).

## Find a switch by its control name

The generated `docs/switches.md` reference maps launch variables to short names in its **Control** column. A listed name does not promise that this build or session can change it. A dash means no alias is recorded there; it does not mean the runtime has no such control. The **Key** column describes cache identity, not live support.

| Where you found the name | What it tells you |
| --- | --- |
| Generated reference | The recorded launch-variable and control-name pair. The registry owns this mapping. |
| `list_switches` in the session | Main settings and selected extra controls. Check the current value where present, whether the setting is live, and when it applies. Some entries apply only on restart. |
| Bench menu | The menu includes a separate measurement list that `list_switches` does not return. Those controls can lack a current value or need launch-time setup. An absent value is unknown, not off. |

For example, `LARP_VRAM_GOV` maps to `vram_gov`. Its handler reports that the change applies on the next frame, not that the governor entered a pressure tier or released memory. Check the [governor tiers and activity](vram-residency.md#vram-governor-tiers) for that second claim. Leave the comparison unscored if you cannot establish the previous or effective value.

## Keep inputs and captures separate from a score

Use pad or timed keyboard input only in a controlled test session, not while someone is playing. Use `release_input` when you finish or interrupt the test: it releases the input the port holds and drops steps that have not run. Closing the client does not release its queued input.

A picture or pixel readback can make Present wait for the GPU. Use a separate capture window for visual checks, not the window you use to score performance. File-based captures stay local under `LARP_CONTROL_DIR`, or under `vir-control` in the system temporary directory if unset. See [Benchmark methods](benchmarks.md).

*Checked against train `688adb40f` on 21 December 2026.*
