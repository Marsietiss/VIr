# Developer reference

Use these chapters when a symptom has survived the player checks and you need to change the code. Start with the boundary that failed, then follow the object or operation through its owners. A log message is an observation at one boundary, not a record of everything downstream.

For a patch review or a live investigation, start with the [Maintainer field guide](maintainer-field-guide.md).

## Pick an implementation path

| You are changing | Start here | Preserve this boundary |
| --- | --- | --- |
| How title commands are recorded, translated, or split | [Command list internals](command-lists-internals.md) | Operations before and after a wait must keep their dependency order even when they become different host recordings. |
| How host lists are admitted, submitted, or retired | [Submission internals](submission-internals.md) | CPU acceptance, host submission, GPU completion, and flight retirement are distinct events. |
| Which backing or view represents bytes that multiple parts of the runtime can access | [Memory ownership internals](memory-ownership-internals.md) | An address, descriptor, or pool entry alone does not establish current bytes or permission to recycle them. |
| How a file request eventually becomes a sampled texture | [Streaming internals](streaming-internals.md) | Read success, upload ordering, publication, and old backing retirement have separate proofs. |
| Why a pipeline is compiled, retained, or not ready | [Pipeline internals](pipeline-internals.md) | A known shader, cached blob, and live ready pipeline are different assets. |
| How a title-facing service maps to local behavior | [Runtime services internals](runtime-services-internals.md) | A working service path does not prove that every call, device, or storage mode is supported. |

## Follow a specific failure farther

| What you can already see | Next place to look |
| --- | --- |
| The new bytes have landed, but a draw still reads the old view. | [Stale mip playbook](incident-stale-mip.md) to find which view the draw sampled, then [Descriptor binding internals](descriptor-binding-internals.md) if the binding is wrong. |
| One mip or plane is wrong after a transition. | [Resource transitions](resource-transitions-internals.md): start with which subresources the barrier covers, then test ordering and backing separately. |
| Title cadence looks steady, but the window visibly stutters. | [Presentation internals](presentation-internals.md): separate output preparation, swap-chain acceptance, and displayed intervals. |
| A blank trace row or a gap looks like queue starvation. | [Hitch playbook](incident-hitch.md) to tell a late send from a missing timestamp or display-only stall. |
| A shader validates but does not produce the right result. | [Shader lowering internals](shader-lowering-internals.md): narrow the discrepancy to decode, IR, lowering, or device behavior. |
| The window closed but the process lingered. | [Runtime lifecycle internals](runtime-lifecycle-internals.md): follow close routing, callback completion, deadlines, and cleanup. |

Contributor checks: [application build artifacts](releases.md#check-application-build-artifacts), [CPU detiling fixtures](formats-and-preparation.md#verify-detiling-with-a-cpu-fixture), and [PGO profile review](working-on-vir.md#review-a-pgo-profile-before-combining-or-using-it).

## Follow the dependency, not just the symptom

For a visible stale mip, find the file/status batch first if the bytes might be missing. If the read completed, trace the ordered upload and the view sampled by the draw. If the new view was used but the image is wrong, inspect the shader and its inputs instead of changing texture lifetime. For a late frame, distinguish work not yet handed to the submitter from work already sent but not begun. A wait reported in a queue interval can overlap other work and is not time that can automatically be removed. [Inspect a performance capture](performance-captures.md) shows how to follow those receipts.

For each proposed change, write down:

1. **Identity.** Which object, command-list portion, status entry, or submission does the claim refer to? How do you know it is the same instance across the boundary?
2. **Ownership.** Who can mutate the state, and what keeps it alive until the last consumer is done?
3. **Order.** Which documented condition makes the next operation legal? A queued command is not a finished command.
4. **Fallback.** What happens when preparation, binding, a cache hit, or an optional feature is missing? A correct fallback can explain a flat benchmark.
5. **Proof.** Which test would fail if this change broke the boundary? What observation would establish that the intended path ran in the named workload?

## Use the narrowest test that can fail

| Boundary | Existing test to find in the source | What it cannot establish |
| --- | --- | --- |
| In-flight write indexing | `crates/larp-gpu/src/host/empty_flight.rs`, `empty_flight_skip_gives_the_same_index_and_answers` | Synthetic equality does not establish a GPU wait or frame-time change. |
| Read status across submissions | `crates/larp-hle/src/modules/dstorage.rs`, `repeated_submit_preserves_status_boundaries_and_releases_status_ownership` | Read completion does not prove a later draw used the new bytes. |
| Texture work spanning multiple drains | `crates/larp-gpu/src/texdrain.rs`, `over_the_drains_no_dependent_ops_change_places_and_none_is_lost` | The scheduling test is not a bound on submission time or VRAM. |
| Local save recovery at interruption points | `crates/larp-hle/src/modules/xgamesave.rs`, `a_kill_at_any_step_leaves_old_or_new` | A simulated interruption is not a guarantee of persistence through device or power failure. |

These are source locators, not new test results. Use the existing warm checkout and test wrapper described in [Working on VIr](working-on-vir.md). For shader changes, first establish what the [verification fixture](shader-verification-workflow.md) actually covers. For performance claims, keep instrumented diagnosis and unprofiled scoring separate.

*Source locators checked against train `ae3fb5bef` on 21 December 2026. No tests were run for this page.*
