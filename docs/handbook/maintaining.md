# Preview and edit the book

From `docs/site/` in an existing checkout, run `npm ci --ignore-scripts --no-audit --no-fund`, then `npm run dev`. The preview listens on the local machine. `npm run build` makes and checks the static site in `docs/site/dist/`; `npm run preview` serves that output locally. These commands do not build VIr or publish anything.

Keep chapters as plain Markdown under `docs/handbook/` and add their flat slugs to `docs/site/sidebar.mjs`. Give each page one opening H1. The sync step projects the pages into Starlight's ignored content directory, adding its metadata there rather than to the authored files. Do not put launchers, private notes, logs, or SDK material in the handbook.

The [player settings table](../settings-for-players.md) and [full switch reference](../switches.md) are created from their checked-in generated Markdown. Edit neither the generated Markdown nor the Starlight projection by hand. After a registry edit, regenerate and verify the tables from the same existing checkout, through the shared `t.sh` test wrapper. Run these in Git Bash from the existing warm checkout, not from `docs/site/`. Substitute the path to its shared wrapper. If none is available, mark the registry check pending rather than building in a new worktree:

```text
bash <path-to-builds>/t.sh DOT cargo test -p larp-gpu --lib write_switch_reference -- --ignored
bash <path-to-builds>/t.sh DOT cargo test -p larp-gpu --lib switch_registry_is_complete_and_the_reference_current
```

Check the changes in both generated tables, then rebuild the handbook. End each edited chapter with `Checked against train COMMIT on DATE.` Annotate measured figures with the tested executable, render mode (including RR), and scene; keep approximate, noisy, and untested claims explicit. Keep the rendered output out of source control. Previewing a book locally does not authorize publishing it.

## Check a change

From `docs/site/`, run `npm run build`. It refreshes the projection, renders Starlight, and checks routes, links and fragments in the static output without fetching external links. Run `npm run sync` after editing canonical Markdown while `npm run dev` is open. If using the static `npm run preview`, rebuild first with `npm run build`.

The website build verifies the rendered routes, not Rust switch readers or registry generation. Keep the two registry tests above as the source-of-truth checks after a registry edit.

### After a train merge

1. Use [Handbook coverage](coverage.md) to find the chapters touched by the merge. Compare their checked-against revisions with the incoming source, including the relevant launcher or configuration defaults. A changed file triggers review, not an automatic stale verdict; an older pin alone proves nothing.
2. Check the actual setting reader, runtime behavior, or recorded evidence. Update prose and its source pin together after review. Keep the original run and build IDs in historical results instead of moving those claims to the new revision. Record what you checked in the handoff.
3. Run `npm run build` for a full render and link check. If the registry changed, use its existing generation and verification tests. A green check does not prove that the engine behaves as described.

For an [implementation chapter](developer-reference.md), use its source map as the review scope. On a train update, diff the named modules from that chapter's pin to the new revision. If a changed boundary has a named test, check that the test still exercises it; do not just search for the function name and move the pin. Update the walkthrough if the owner, fallback, or point of completion changes. In READY, record the changed source or test, its owning chapter section, and one outcome: updated, reviewed with no change, or pending. Do this for engine-only changes too. For example, changes to `apps/larp/build_support/shader_sources.rs` or `apps/larp/tests/packaged_replacements.rs` trigger a review of [Check application build artifacts](releases.md#check-application-build-artifacts), even when the docs were untouched.

## Correct a claim

Use [Handbook coverage](coverage.md) to find the owning chapter. Update or remove the claim where it is owned; link to it from other pages instead of editing duplicate text. If you take material from an older page, name it in the handoff and say whether it was included, merged into an owning chapter, or left as legacy. Check the current implementation or the exact run receipt, not just an old handoff. If you cannot verify a number or a default, label its limits or leave it out. Run the Starlight build and verifier before review. In the [READY handoff](working-on-vir.md#move-a-change-through-the-train), list the changed chapters and five sampled claims per chapter (or every claim if there are fewer), each with its code or run source. For registry edits include the dated described/total row count.

**Label the evidence, not the conclusion.** These labels describe different facts, not steps that certify the next one:

- **Source only:** code or configuration checked; nothing exercised. The checked-against footer is not a test result.
- **Recorded hardware fixture:** device, recording date, model revision, and compared cases or bytes. CPU replay is not a new hardware run or whole-program coverage.
- **Fixture replay:** name the forms, device or software device, inputs, and nonempty outputs checked. Report open, tolerated, refused, empty and not-run cases separately from exact coverage.
- **Live exercised:** name the path and its proof line. Ready, selected and bound are different; bound says nothing about speed.
- **Performance:** name the mode, scene and metric. Keep card-marker, parked-frame and road results separate.
- **Package or published:** distinguish exact-package smoke or validation from verified publication with its destination, tag and artifacts. A merge, build or local preview is neither a smoke test nor a publication.

### Minimum receipt by change

| Change | Record in READY | Do not call it verified if… |
| --- | --- | --- |
| Handbook prose | Affected page and claim, source revision and source section, review date, and checks actually run. | The evidence is from a different revision or mode, the claim has no source, or a link or fragment fails. |
| Switch reference | Changed switch names, source receiver and effective unset behavior, registry revision and dated coverage count, and which consistency checks passed. | Either generated table is stale, or implementation and documented default disagree. A preview is not a registry test. |
| Build feature or instrumented candidate | Source revision, exact executable identifier, build profile and relevant features, profiler state, dated run interval, and proof the intended path ran. | The build, configuration, or proof cannot be matched to the interval. Keep an instrumented result diagnostic, not a clean score. |
| Correctness claim | Baseline and candidate identifiers; fixture/device, inputs and nonempty output coverage; result of the baseline and planted-wrong control; decisive comparison, tolerated/refused/unrun cases and date. | The baseline or planted control does not behave as expected, the case is empty, the wrong target ran, or the claim exceeds fixture coverage. |

Keep immutable evidence in the approved evidence location. In the handoff or book, share a stable receipt ID and the smallest sanitized finding that supports the claim, not raw logs, captures, settings dumps or local paths.

### Update the results history

1. Apply the [score checks](benchmarks.md#before-sharing-a-score). Archive the exact executable digest, run date and measured interval in a stable evidence record, alongside the effective settings, warm-up, route or scene, timing source, observer state and pressure checks. Keep raw artifacts out of the book.
2. Append a dated row in [History and results](history-and-results.md). Compare only matching series: effective render and output sizes, frame generation and RR, scene or route, and timing source and statistic. A changed workload starts a new series. If evidence is missing, label the result as context, not a baseline.
3. For a wrong number or interpretation, mark the old entry superseded or withdrawn and add a dated correction that says what changed and why. Preserve the original value and receipt. A benchmark result is not a release claim.

*Checked against train `688adb40f` on 21 December 2026.*
