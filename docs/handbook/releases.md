# Releases and updates

A merged change is not a release. The integration train collects changes for testing; a commit, tag, or passing check does not tell you which runtime, if any, was distributed. A handbook update can be merged and previewed without building or changing VIr. See [Preview and edit the book](maintaining.md).

This page is not a download index. Use the instructions for the exact VIr package you were given. Older release instructions do not establish VIr’s current channels, compatibility, or archive names.

## Before updating

Keep the previous working installation. For a full package, extract to a separate folder. Back up your saves and settings before moving them, and carry over only the files called out by the notes for that package. Do not copy old executables or launch scripts into the new installation. Follow [Quick start](quickstart.md) for the first launch and [Troubleshooting](troubleshooting.md) if it stalls.

After switching packages or rolling back, check the startup log's `title … storage …` line before assuming your progress is missing. The `saves` folder and `settings.ini` sit beside that `storage` folder. Separate installation folders can still share a data location if their launchers point there. Selecting Series S or Series X does not itself change the save location. If the paths differ, leave both copies intact until you identify the one you want.

If the publisher supplied a SHA-256 digest, compare it with the digest of the exact file you received:

```powershell
Get-FileHash .\package.zip -Algorithm SHA256
```

A match checks the file against the expected digest; it does not establish who published it. If the digest differs, don't use the archive.

## Defaults and the first start

“Daily settings,” package settings, and executable defaults are not interchangeable. Check them in this order when comparing launches:

1. **Daily run:** Use the startup `launch` line from the specific run as evidence. It shows the run options and `LARP_` values present after VIr maps `VIR_` aliases and fills in its executable preset. It does not say where each value came from, report every built-in fallback, or prove that a feature ran.
2. **Packaged launch:** Check the exact package’s launcher, settings file, and local overrides. A launcher that supports `user.env` reads it after its preset environment values. Use the same startup line to check what reached the executable, then check the setting’s own readback where available. See [Settings notes](settings-notes.md#check-what-the-launcher-fixed).
3. **Executable fallback:** Direct launch skips settings supplied only by the launcher. After aliasing, the executable’s `RELEASE_DEFAULTS` table fills missing variables only; an explicit value such as `0` is not missing. `LARP_RELEASE_DEFAULTS=0` skips that table, but does not clear supplied values or disable defaults in individual readers. The four [Renderer defaults](renderer-defaults.md) are now reader defaults, not entries in the table.

The historical 0.5.0 package shipped selected values from a daily run in `bin/vir-settings.env`. Its profile supplied `LARP_MESH_PREPASS=1` and `LARP_MI_PURGE=10` before user overrides. On the reviewed train, mesh prepass is off when unset and the allocator purge-delay default is 1,000 ms. These differences do not quantify a performance change, establish today’s package profile, or make the 0.5.0 package the latest release.

Shader translation, graphics-driver pipeline compilation, and rebuilding the startup list of pipelines are separate. A first start can do one without doing all three. On Windows, driver pipeline blobs are also scoped to the adapter and driver, so a driver change can cause a cold start without a VIr update. Don't delete a working cache to prepare for an update. Reuse it only where the package's notes say to, and allow time for any documented first-start work.

## Check application build artifacts

If a new package reports `files built for this executable are missing`, check where the executable and its replacement shader files stopped matching. This is separate from the driver compiling pipelines on first start.

| Boundary | What to verify |
| --- | --- |
| **Build output** | `apps/larp/build.rs` collects the replacement sources and build inputs, compiles changed outputs with DXC and checks the temporary DXIL before replacing the output. It also brings over matching `.views` and `.interface` sidecars when supplied. The sidecar copy compares bytes, not just modification times. An older output can still be on disk after a failed compile: its presence does not make that build successful. |
| **Executable and staged files** | The build writes a list of expected base filenames to `shader-replacements.txt` in Cargo's build output. `apps/larp/src/main.rs` embeds that list in the executable. The reader in `crates/larp-gpu/src/shader_replace.rs` checks the default or recognized packaged folder against it and names missing files. Adding the text file to a ZIP does not replace the required DXIL or sidecars. An explicitly chosen custom folder is not checked against the same built-in list. |
| **Exact archive** | Check the candidate ZIP's digest and the executable and compiled file set extracted from that ZIP, using the launcher and shader location it actually supplies. Do not rely on files from the build checkout or a previous install to complete it. The PR test artifact in `.github/workflows/ci.yml` contains an executable, not the distribution ZIP. |
| **Runtime exercise** | A clean presence check says the named files were found, not that a replacement was accepted or bound. If a release claim depends on a replacement, verify that it bound in the intended workload on the exact packaged executable. A correctness or speed claim needs its own evidence. See [Native shader replacements](native-shaders.md) and [Verify a shader candidate](shader-verification-workflow.md). |

For changes to these boundaries, `sync_sidecar_updates_changed_bytes_even_when_destination_is_newer` in `apps/larp/tests/shader_sources.rs` covers stale sidecar bytes. In `apps/larp/tests/packaged_replacements.rs`, `packaged_executable_names_the_missing_built_shader` and `packaged_executable_names_a_missing_built_sidecar` check a staged fixture with a built executable, first complete and then with files deliberately omitted. The Windows fixture invokes offline translation on an empty input directory and explicitly selects the beside-executable `shader-replace` folder. The tests verify missing-file warnings, not shader translation itself or automatic folder discovery. They do not exercise an external ZIP, its launcher, or a draw in the game. Keep archive identity, fixture results, and runtime evidence separate in the release notes.

## What to put in release notes

- **Build identity:** package version, source commit, executable and archive digests, build profile and relevant features, and what the package actually contains. Note any launcher changes. A version banner is not a substitute for checking the executable.
- **Player changes and compatibility:** changes to defaults, expected hardware and known limits, install and rollback steps. Say what is untested rather than assuming it works.
- **Cache impact:** what will be reused, what must be prepared again, and from which previous package the comparison was made. Report none, partial, broad, or unknown impact separately for translation and driver pipelines. Don't promise a warm update based on a source diff alone.
- **Validation:** describe what was tested on the exact packaged executable and settings. Label first-start smoke checks as smoke checks. Keep results from another executable or build profile separate, even when it came from the same commit. For performance claims, include the workload, hardware, cache state, render and output resolution, frame generation, and frame-time results. See [Benchmark methods](benchmarks.md).

Preparing notes, merging source or docs, and building a candidate do not authorize publication. A source push is not permission to upload archives, create a release, or mark it Latest. Before distributing anything, confirm the destination, exact tag and files, and release status with the project owner. Report publication only after verifying the result at that destination.

*Startup precedence and application artifact checks verified in source against train `ae3fb5bef` on 21 December 2026. No ZIP, runtime test, public listing, release channel, or Latest status was verified for this page.*
