# VIr handbook

For an existing Windows VIr runtime, start with [Quick start](quickstart.md). If a launch fails or a scene stutters, [Troubleshooting](troubleshooting.md) shows what to check and what to record. Use [Settings for players](../settings-for-players.md) for menu and launcher options.

**Comparing FPS?** DLSS Performance renders a smaller image than native even when the output size is the same. Check whether frame generation was on and whether the number counts frames the game rendered, frames sent to the display, or frames actually shown. See [what the session actually used](image-reconstruction.md#read-what-the-session-actually-used).

For the development train, [Architecture](architecture.md) maps the source, [From a title draw to the screen](frame-walk.md) follows work through the queues, and [Memory and residency](memory.md) explains what the RAM and VRAM counters measure. [Renderer defaults](renderer-defaults.md) explains what happens when you leave a renderer switch unset. An older release, a launcher preset, or a profile can supply different values.

Use the [Developer reference](developer-reference.md) when you need to follow an implementation path from the owning code to the rules and tests that protect it.

If you’re testing a change, use [Benchmark methods](benchmarks.md) to pick the right comparison. A parked scene can show a change in steady frame time, but it does not exercise streaming over a full drive.

For shader changes, start with [Shader oracles and verification](shader-oracle.md) and [The RDNA2 shader model](rdna2-model.md). See [Handbook coverage](coverage.md) for what each chapter does and doesn’t establish. Use the [Glossary](glossary.md) for unfamiliar trace terms. [Working on VIr](working-on-vir.md) describes the checks and review handoff for a contribution.

*Checked against train `688adb40f` on 21 December 2026.*
