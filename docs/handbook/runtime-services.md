# Runtime services and local data

The supplied launcher selects the installed title, the VIr executable and its launch options. The `larp` application coordinates startup. `larp-loader` prepares and loads the title for execution; `larp-hle` supplies runtime services the title calls once running, including [input](controls-and-input.md), [storage requests](streaming.md) and local data services. These are separate boundaries. Reaching the renderer does not prove that every later service call is supported. See [Architecture](architecture.md).

For how to separate documented platform guarantees from this runtime and from the game's actual calls, see [XGDK: platform contracts and title evidence](xgdk.md).

## Which data belongs to which part

| Data | Owner and role |
| --- | --- |
| Persistent local storage | `larp-hle` exposes a title-owned storage area backed by a host directory. Its title-level quota and the free space on the host drive are separate limits; writable space is constrained by both. |
| Game saves | The local save service keeps save containers beside persistent storage in the title’s data area, not in the cache. An update prepares a complete new version before committing it. That is a commit boundary, not a backup or recovery promise. |
| Configuration | The launcher supplies startup options; VIr’s `settings.ini` stores title-specific settings beside the saves. An explicit launcher setting may differ from the saved choice. Check the [settings notes](settings-notes.md) before assuming a setting was ignored. |
| Cache | Derived data that VIr can recreate, such as translated shaders or prepared pipelines. A cache miss can add startup work; it does not mean saves or configuration were lost. [Shader translation](shader-translation.md) distinguishes the caches. |

The local save implementation can commit versions and answer an asynchronous remaining-quota request. It leaves the blocking remaining-quota entry unimplemented in this build. A working save in one workflow does not establish support for every call a title can make. Keep *unsupported*, *failed to write* and *not exercised* separate when reporting a problem.

## If the title reports a storage problem

Start with the exact installed build and the message the title or launcher printed. A title can run out of its quota while the host still has free space, or hit the host limit while it still has quota left. Record when the message appears and whether the same launch reaches the menu. Keep the existing data and cache untouched while diagnosing it. Use [Troubleshooting](troubleshooting.md) to collect the relevant report before restarting or changing settings.

For launch failures, start with the app and launcher. For a service call or save/storage behavior, start in `larp-hle`; its `runtime`, `storage`, `xgamesave` and `settings` modules own the corresponding boundaries. A startup report summarizes recorded milestones, not the result of every later service call.

*Checked against train `662087c60` on 21 December 2026.*
