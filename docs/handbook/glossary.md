# Glossary

## Work and resources

| Term | Meaning |
| --- | --- |
| Title list | A command list the game records and submits. Its bindings, barriers, waits, draws and dispatches may become more than one host list. |
| Host list | A D3D12 command list VIr records for a Windows GPU queue. A host list is not the same thing as a submission call: one call can send several closed lists. |
| Thin list | A deferred recording path that records the title’s list calls and arguments first. VIr can turn them into host commands on other threads while the title keeps recording. |
| Prelude | Upload commands VIr puts ahead of a submission’s regular lists. Preparing the uploads earlier does not change which work must see them completed. |
| Twin | A companion color texture that stands in for a depth texture when unordered shader access is needed. The two representations have to stay in sync when the title switches how it uses the depth data. |
| Piece | In streaming logs, a range in a buffer VIr keeps on the GPU for a streamed resource. The title’s CPU copy and the GPU piece can have different addresses. |
| Arena | A larger allocation from which VIr lends smaller ranges, for example for uploads. Sharing or reusing an arena does not make a range safe to overwrite before its GPU work completes. |
| Staging | Temporary memory the CPU fills before a GPU copy moves those bytes to their destination. Staging memory is not necessarily ordinary system RAM. |
| Table words | The 32-bit values in a shader’s resource binding table. These values encode information used to find or interpret a resource view; they aren’t the texture or buffer data the shader reads through that view. |
| Static view | A resource view the shader reads through a fixed table entry. If the view qualifies, the translator can give it a dedicated binding; “static” does not mean the underlying resource is immutable. |
| Promo (static view) | Short name for the static-view promotion path. It can name some already-prepared descriptor slots directly; the choice does not make the backing bytes immutable or bypass upload and lifetime rules. |
| Root view | A buffer view bound directly through a root argument rather than looked up in a descriptor heap. Its binding and shader must agree. Not every static view is a root view. |
| Second form | An alternate translated or replacement version of the same shader, loaded alongside the ordinary form in a diagnostic run. Recorder selection is not proof of a bind or nonempty GPU execution. |

## Measurement

| Term | Meaning |
| --- | --- |
| Proof line | A log line or counter that supports a specific stage of a claim. A selector count, a verified bind, and nonempty GPU work are different stages. A startup line saying the setting is on is not proof by itself. |
| Cold start | A launch where the required shader or pipeline cache entries aren’t ready to reuse. Compilation and preparation are part of startup, not a separately warmed gameplay score. |
| Critical path | The sequence of dependencies that determines when an operation can finish. Shortening work that overlaps it might not shorten the frame. |
| Card time | Elapsed GPU time between recorded timestamps on a queue. Check what those marks enclose; not every number is attributable to a single program or additive across queues. |
| Hitch line | A report triggered by a long interval between presents. Some counters land when the wait ends and can overlap across threads, so the numbers do not add up to the cause of the hitch. |
| Parked bench | A timed comparison from a fixed scene, pose and workload. It can expose a small steady change but doesn’t stand in for streaming on the road. |
| Drive | A moving benchmark along a repeatable route. Keep its frame times, memory pressure and completion together, and don’t treat a partial drive as a whole-route result. |

For how the lists and queues connect, see [From a title draw to the screen](frame-walk.md). For memory counters and comparisons, see [Memory and residency](memory.md) and [Benchmark methods](benchmarks.md).

*Checked against train `688adb40f` on 21 December 2026.*
