# XGDK: platform contracts and title evidence

The [Microsoft Game Development Kit with Xbox Extensions (GDKX)](https://learn.microsoft.com/en-us/xbox/gdk/docs/gdk-dev/whatsnew/release-notes?view=gdk-2604), referred to here as XGDK, documents interfaces available to Xbox titles. It is a reference for **what a title can ask the platform to do and what the platform promises in return**. It is not a specification of this game's engine, and it does not describe how VIr implements those operations on Windows.

## Which kit this project references

The VIr research reference is GDKX **10.0.26100.9661**. The local version file identifies the snapshot; its file inventory and digest manifest let a researcher check which reference artifacts were used. A matching inventory identifies the reference, not the SDK used to build the title or the platform code the title actually called.

Use this exact revision when recording kit-derived provenance. The public links below explain the APIs; they are not a mirror of that local snapshot. If the public reference and local revision cannot be reconciled, mark the contract as version-dependent or unverified. Keep the local kit read-only and outside the repo. Record the revision and the conclusion, not copies of headers, documentation, or files from the kit.

## What to take from it

| Public reference | What it can tell us | What still needs project evidence |
| --- | --- | --- |
| [Xbox Series X\|S DirectStorage](https://learn.microsoft.com/en-us/gaming/gdk/docs/features/console/storage/directstorage/directstorage-overview?view=gdk-2610) | The meaning of a request and a queued notification. A completed status entry and a successful, usable read are different facts; inspect the result for that status batch. In VIr, the result belongs to this queue and status interval, not to the whole queue or later requests. | Which requests the title actually batches, which bytes landed, when VIr ordered the host upload, and which mip or view a draw sampled. Storage completion is not proof of GPU visibility. See [Streaming](streaming.md). |
| [GameInput readings](https://learn.microsoft.com/en-us/gaming/gdk/docs/features/common/input/overviews/input-readings?view=gdk-2604) | A reading describes input at a position in the input stream; the API can filter by input kind or device. | Which device or kinds the title requests in a given state, which controls it maps, and when VIr switches between input sources. See [Controls and input](controls-and-input.md). |
| [XGameSave](https://learn.microsoft.com/en-us/gaming/gdk/docs/features/common/game-save/xgamesave?view=gdk-2610) | The service groups blobs into containers and defines the boundary for an atomic container update. | What the title writes into the blobs, when it saves, which calls VIr implements locally, or whether the local data matches a console or cloud save. See [Runtime services and local data](runtime-services.md). |

Use documented guarantees to write **observable compatibility tests**: verify the order and failure result of a status batch separately from whether the intended bytes were produced; an input reading should name the right source; a partially failed save update must not expose a half-written container. Use the supported platform and API revision for each claim. A sample is an example of a valid usage, not evidence that the game follows it.

## What it cannot answer

- **Whether a path runs in the game.** A reference or sample shows a platform capability. An import shows that a binary references an entry point. Neither shows that this build called it in the tested scene.
- **Why the game chose a policy.** The platform's resource limits or features do not give the title's texture budget, worker count, rendering passes, streaming priorities, or fallback rules.
- **What the PC implementation costs.** Console queue or memory behavior does not predict PC submission stalls, host copies, VRAM residency, frame pacing, or FPS. The same title-facing behavior can be implemented with different host work.

## Keep the evidence with the claim

Record these separately in a note or review: **platform contract** (public page, platform and API revision); **VIr implementation** (source commit, receiver, and focused check); **observed title behavior** (exact build, scene or route, and the event or counter that showed it). Label the last one unverified if the trace did not exercise the path. Don't fill that gap with a kit example or infer a performance gain from a compatibility test.

Keep the handbook to public references, VIr's own code, and reviewed observations. Link to the public reference rather than copying SDK headers, restricted manuals, game data, or raw captures. For the evidence required before calling a change faster, see [Benchmark methods](benchmarks.md).
