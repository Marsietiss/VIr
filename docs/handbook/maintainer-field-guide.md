# Maintainer field guide

If the change touches a queue, makes a cached object reusable in a new situation, or moves when a texture becomes visible, start here before picking a benchmark.

| What you're doing | Start with |
| --- | --- |
| Reviewing a patch | [Change-risk matrix](change-risk-matrix.md). Find the invariant, the smallest check that can fail, and what you would have to undo. |
| Reopening an old performance idea | [Engineering decisions](engineering-decisions.md). Check what was tried and what evidence would justify another run. |
| Investigating a bad frame | [Hitch with an apparently idle GPU](incident-hitch.md), [Stale mip after a successful read](incident-stale-mip.md), or [Cold-cache hitch after an update](incident-cold-cache.md). |

## What goes in the review

Name the actual behavior change. “Reuse the existing lookup” isn't enough; say what makes it the same resource, who can still see the old backing, and when its storage can be reused. If a patch changes ordering, point to the first consumer that would observe the wrong result. The smallest useful test should fail when you deliberately break that boundary.

Write down the way back before changing a default. Reverting the code won't undo a cache-format change or undo a write to user data. Keep the known-good build and its compatible caches intact, and say whether rollback means turning off a switch, using the earlier build, or isolating newly written state. If you haven't tested that path, say so.

When a run goes wrong, save the evidence you already have before restarting or changing another setting. Note whether the symptom was in the title frame, the GPU work, or the displayed image. It's fine to end the note at “the copy was queued; we don't know which view the draw sampled.” That's a useful next step, not an incomplete diagnosis.

For the code path itself, use the [Developer reference](developer-reference.md). For what belongs in the handoff, see [Correct a claim](maintaining.md#correct-a-claim).
