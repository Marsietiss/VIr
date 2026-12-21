# Working on VIr

Start from the current `int/next-3` integration train and give each change one clear scope. Read the current handoff and check the project’s code and notes for an existing implementation before starting another. Follow the active project rules in `AGENTS.md`.

## Find the right files

- **Implementation paths:** The [Developer reference](developer-reference.md) follows command recording, submission, memory ownership, streaming, pipeline creation, and runtime services through their code and test boundaries.
- **App and configuration:** `Cargo.toml` defines the workspace under `apps/` and `crates/`. Start at `apps/larp/src/main.rs` for CLI and launch choices, `apps/larp/src/run.rs` for startup, or `crates/larp-core/src/config.rs` for shared paths and configuration. Use [Find the owner of a change](architecture.md#find-the-owner-of-a-change) to go from a symptom to the module that owns it.
- **Correctness tests:** app integration tests live in `apps/larp/tests/`; library tests are usually beside the implementation or in that crate’s `tests/` directory. Add a minimal, synthetic fixture next to its test. A test of package behavior is not a smoke test of a release archive.
- **Measurement tools:** `tools/measure/`, `tools/frame-report/`, and `tools/queue-report/` read recorded outputs. Their own fixtures test those tools, not VIr performance. See [Benchmark methods](benchmarks.md) to compare runs.
- **Handbook and packages:** author plain Markdown in `docs/handbook/` and register its routes in `docs/site/sidebar.mjs`. [Preview and edit the book](maintaining.md) owns generated-table checks; [Releases and updates](releases.md#check-application-build-artifacts) owns package evidence and the checks for missing built artifacts.

Before changing a default or a lifetime rule, use the [change-risk matrix](change-risk-matrix.md) to pick a regression check and a rollback path. Check [Engineering decisions](engineering-decisions.md) before repeating a shelved experiment.

## Choose the right check

**Handbook-only changes** need a Starlight build and a link check, not a new VIr executable or a game run. A switch-reference edit is different from ordinary prose: the reference and the player settings table are generated. Edit `crates/larp-gpu/src/pipeline/manifest/switches.tsv`, then run `write_switch_reference` and `switch_registry_is_complete_and_the_reference_current` through the normal test wrapper. Do not edit the generated Markdown by hand.

**Code changes** need the small test that can catch the bug or protect the behavior being changed. Run checks and tests through the project's `t.sh` wrapper from the assigned worktree. The wrapper selects a free warm target, coordinates with the build lock, and frees the target when the job ends. Do not assign a target folder yourself, wrap the wrapper in another lock, or create a cold target as a shortcut.

**Executables** are built by the train owner in the designated existing build checkout, using its warm target. Do not build in fresh worktrees. Before a build or test, make sure the selected checkout passes the project’s preflight. If it does not, stop at that boundary and hand the blocker to the train owner. Do not start a build or test alongside gameplay.

## Build profiles and instrumentation

A Cargo profile controls code generation. Features control which facilities are compiled into the executable. The `diag` and `tracy` profiles inherit release settings; the profile name alone does not enable diagnostics or profiling. A release-profile executable is not necessarily the distributed release.

| Build | What it is for |
| --- | --- |
| **Ordinary runtime** | Normal gameplay. An ordinary release build omits the Tracy feature and compiler training configuration. Record the executable and enabled features rather than inferring them from its name or folder. |
| **Diagnostics** | The `diagnostics` feature adds developer facilities such as frame capture. It does not enable Tracy. |
| **Tracy profiling** | The `tracy` feature enables CPU zones, frame markers, plots and instrumented GPU queue timestamps. The on-demand client records after a local profiler connects. Use traces to explain timing, not as the uninstrumented benchmark score. |
| **PGO training** | Profile-guided optimization training uses a compiler-instrumented executable to collect execution counts. These counts describe the workload; they are not a frame-time trace or a gameplay score. The merge tool selects the newest complete snapshot per process rather than counting two cumulative snapshots from the same process. |
| **PGO-optimized runtime** | A separate build consumes the merged counts during compilation and does not run the training writer. Its check uses a deliberately changed function to check that the compiler saw the profile, and reports functions without usable data. A successful check does not show speedup or prove the workload represents every scene. |

For a performance claim, compare the ordinary candidate against the appropriate ordinary baseline. Keep the executable, feature set, profile and workload in the result. See [Benchmark methods](benchmarks.md) and [Releases and updates](releases.md).

*Build profiles checked against train `662087c60` on 21 December 2026.*

A normal Windows build can request the D3D12 debug layer at startup if the host offers it. Aftermath has a separate build feature and startup initialization; a requested dump is not proof the device accepted tracking. Keep crash dumps, decoded reports, and shader-debug sidecars local by default. Share a reviewed excerpt with the matching build and device-removal reason instead of raw artifacts.

**Tracy shows CPU zones but no GPU rows.** On a Tracy build, `LARP_CARD_TIMES_TRACY=0` disables the profiler-triggered timestamp path without disabling CPU zones. Check whether `LARP_CARD_TIMES` was armed separately; its log summaries do not require Tracy. `prepared title list timestamp storage before Tracy attachment` reports an allocation, not timestamps collected. If the run did take timestamps, `card time zones: none for this queue; its clock could not be read against ours` means Tracy could not create that queue's row. A missing row does not establish an idle queue. See [Tracing internals: missing labels](tracing-internals.md#tell-missing-labels-from-missing-work) for producer-side checks.

## Review a PGO profile before combining or using it

A raw profile is a snapshot of execution counters, not a trace or a count of
frames. Read `crates/larp-pgo/src/lib.rs` (`generate::Writer::write`,
`generate::start`) and `tools/pgo/build-pgo.py` (`pick_raw`, `stage_merge`,
`stage_use`, `check_use`) before changing training or accepting a candidate.

1. **Identify the workload that actually reached disk.** The instrumented
   writer writes once at startup and periodically by default, alternating
   between two files. Each write contains counts since launch or the last
   reset, not just activity since the previous write. The writer does not
   stop worker threads to take a snapshot. A reset zeroes the live
   counters, not the files already written. For a route-only profile keep
   cold fill and warm-up separate, and check that a successful write
   followed the intended reset and covered the training interval. If the
   process stopped before a later write, the last accepted snapshot may
   predate part of the interval or even the reset.
2. **Combine independent samples, not cumulative snapshots.** For
   writer-pattern files, `pick_raw` groups by containing directory and
   PID, orders by modification time, and takes the newest file with a valid
   raw header that `llvm-profdata show` accepts. An interrupted newest
   write can leave the older slot as the accepted input. Do not feed both
   slots or copies of the same run in separate directories. The tool also
   includes readable raw files with other names without this
   deduplication. Use isolated training directories and verify the actual
   input list; neither a PID nor a file timestamp uniquely proves a run's
   identity. Independent runs add counts when merged, so a longer run can
   contribute more weight.
3. **Check the build that produced the counts.** Merge expects generation
   metadata for the chosen Cargo profile and ordinarily rejects selected
   files older than that executable's build timestamp. That is a stale-file
   screen, not proof the files came from the recorded executable. Verify
   the generator commit, executable digest and profile separately. Merge
   also requires at least 1,000 function records, a nonzero maximum
   count, at least 100 project function names, and at least 50 project
   functions with nonzero block counts. The script identifies project
   functions by `larp` in the reported name. These are nonempty-profile
   checks, not workload coverage targets.
4. **Check the consumer and the canary.** The tool locates
   `llvm-profdata` in the active compiler's sysroot and checks the LLVM
   major version; `use` compares the profile's recorded LLVM major and
   Cargo profile with the consumer. It requires a tracked-clean checkout.
   If the commits differ, it checks for differences under `crates/`,
   `apps/`, `shaders/`, `Cargo.toml`, `Cargo.lock` and
   `rust-toolchain.toml`. Train again for a source change rather than
   treating an exception as equivalent. Check which merged profile was
   selected: without an explicit input the tool chooses the newest
   profile by modification time for the requested Cargo profile. A
   successful compile alone is not enough. `check_use` expects
   `-Cprofile-use` on the logged rustc invocations for the checked project
   crates and an LLVM hash-mismatch warning for the deliberately changed
   `larp_pgo::pgo_canary`. It rejects when the missing-plus-mismatch
   warning count exceeds half the merged profile's project-function
   count. The expected canary proves LLVM found an identifiable record
   and compared it; the ratio is a warning-based guard, not a percentage
   of gameplay code optimized.

For review, record the generator and consumer commit/profile, compiler and
LLVM versions, generator and merged-profile digests, the selected input
count and training/reset coverage, and the canary and warning totals. Keep
raw profiles, path-bearing manifests and compiler logs local. The script's
small-crate self-test checks the writer and compiler handoff, not gameplay.
A profile accepted by the tool still needs separate runtime and
[release checks](releases.md); it is not a performance result.

*PGO writer and review gates checked against train `ae3fb5bef` on
21 December 2026.*

## Move a change through the train

1. Commit the scoped branch and post `READY` in the shared project handoff. Include the change, the checks that actually ran, what is still unverified, and the next step. For handbook changes, list the pages and reviewed claims; for registry batches, include the number of rows described.
2. The train owner merges approved branches and builds one executable for the train. Do not build a separate executable for each fix. Once the train executable is available, the owner coordinates game runs so each candidate can be tested as a separate configuration on that same executable.
3. For a runtime change, name its **proof line**: a log line or counter that says the candidate path actually did work. A launch message showing that a switch was read is not proof that any eligible work reached it. If it did not act, report *not exercised*, not *no gain*.

## Review a switch before changing a default

New switches start off. Test the enabled and disabled paths, including fallback behavior. Give the switch a registry row that explains what unset means, accepted values, prerequisites, and whether it is live or launch-only. Where the candidate can be toggled safely while running, prefer a same-launch, rotated comparison. Confirm picture changes over a sequence, not one still; score uninstrumented frames and use Tracy after a measurable gain to check what changed on the critical path. See [Benchmark methods](benchmarks.md).

A proven win can become a default through the train owner. Update the applicable launcher and release preset deliberately, and never edit a launcher while it is running. Distinguish a built-in default from a launcher override in the reference. An unexercised switch, a test-only result, or a faster substep without a verified outcome is not a default promotion. See [Renderer defaults](renderer-defaults.md) and [How to read the switch reference](switches.md).

*Checked against train `688adb40f` on 21 December 2026.*
