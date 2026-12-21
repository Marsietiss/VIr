# Streaming: from file request to GPU use

When the title asks for a finer texture level, several things can finish at different times: the file read, upload preparation, the GPU copy, and the last use of the old texture. A completed read is not proof that the GPU has the new bytes, and releasing a title handle is not proof that its old backing is free to reuse.

1. **Read and decode.** The title queues DirectStorage requests. Workers can read and decompress requests in parallel; the queue’s status entry is published in order after the earlier requests on that queue finish, with failure reported if necessary. The storage scheduler budgets the temporary bytes held by active reads, including plain file reads and intermediate decode buffers. A single oversized request can still run when no other request is charged. This is separate from the GPU upload-memory budget.
2. **Prepare the upload.** A streamed-mip read lands in a temporary buffer. Once all bytes needed for that mip buffer have landed successfully, VIr rearranges the completed levels into the host upload layout and queues their copies before publishing the applicable storage status. Placed texture views are a different path: their creation or rewrite queues work that reads the title-owned bytes. Buffer uploads can use ranges cut from reusable staging arenas, and some streamed buffers have a separate GPU piece. These paths can retain both CPU-side bytes and a GPU copy; don't assume that streaming is zero-copy.
3. **Make it safe to sample.** Before exposing the new view to work that can use it, VIr orders the upload ahead of those GPU lists. Work sent through the copy queue uses the copy fence to order a consumer on another queue; graphics-queue uploads can use the order on that queue. A texture report marked `ready` can mean its upload was drained and ordered. It does not mean every queue has completed the copy or that the allocation is already safe to recycle.
4. **Keep the old resource until it can leave.** If the streamed mip handle already shows a valid texture, an eligible replacement can wait behind it. The first upload has nothing to fall back to, and placed-texture uploads are not deferred just because an old view has the same description. Slots that old lists may still read remain valid until those uses finish; upload arena ranges are reused only after queued uses are taken and the consuming work completes.

For a successful managed replacement, the visibility and retirement steps are separate:

```text
New bytes:    full mip buffer -> queued copy -> ordered before the consuming draw
New view:     remake held slots only when readers are ordered after the copy
Old view:     keep it visible while an eligible replacement is waiting
Old backing: keep it alive until earlier readers retire
```

The title can see storage completion before GPU execution. Ordering the copy before the consuming draw does not require the CPU to wait for the copy to finish.

## Diagnose an old or missing mip

Follow the affected handle, requested mip and slice, and the draw that showed the problem. A matching descriptor or an aggregate drain counter is not enough to tie these events together.

| What you can establish | Next boundary to check |
| --- | --- |
| The handle is unknown or its generation is stale. | Check ownership first. Releasing a handle invalidates its generation even if the old host texture is alive. A live handle can also change which mips it owns without changing identity. |
| The handle is live and a replacement is queued, but its upload has not been ordered for the draw. | Check the read and drain that carry the replacement. Seeing the old mip can be expected here. A completed file request is not a GPU fence, and a first upload has no old texture to show. |
| The replacement’s upload is ordered, but the draw still samples the old mip. | Check which host texture and mip/slice range the actual view binds. A sent replacement can become the handle’s current entry before every slot is safe to remake. If the correct new view was bound and ordered ahead of this draw, inspect its contents or a later rendering stage. |
| A slot still shows an old texture after its handle was released. | Check whether the relevant submissions have retired and whether the slot still has a hold. Registry removal is not descriptor retirement; a slot may intentionally retain the old backing. |

For one repeatable old or missing texture, trace the same mip and slice from completed reads through ordered upload to the view the draw actually bound. A kept-mip hit can reuse an already-ordered upload with no new read. A first upload has no old texture to show, and placed-texture refills are not safe to defer just because the description matches. Check failed or incomplete reads before blaming the slot or queue: a change can advance while failed mip uploads are skipped, so a ready or sent marker does not prove every requested piece exists. Once the upload is ordered, check the old slot's hold and retirement. If a recording helper has not started in time, submission can record its work inline without changing the required GPU order.

For code and trace checkpoints, [follow one stale mip through the implementation](streaming-internals.md#debug-one-stale-level).

## Tell a streaming hitch from startup

On a cold start, VIr looks for a matching warm-manifest entry and its driver pipeline blob. Without both, it describes the pipeline; it can still reuse a cached shader translation or find the blob by the host description before it has to compile. Startup can hold game input at the menu while the configured batch of pipelines is prepared. When the hold ends, a draw that needs an unready pipeline can still wait. That is separate from waiting for the texture it samples. See [Shader translation](shader-translation.md#three-different-kinds-of-reuse) for the cache layers.

`LARP_TEX_DRAIN_BUDGET_US` is a CPU-time budget shared by the submission thread's texture drains within a title frame, not a byte limit or a GPU deadline. During loading with no Present, the next drain after 100 ms starts a fresh budget period. The allowance grows if a backlog persists. It can defer eligible mip replacements; required uploads and the earlier operations they depend on still go through. A single upload can overrun the estimate, so this is not a hard cap on frame time. With the budget unset or `0`, it does not defer work on time-budget grounds; other policies can still defer eligible work.

During a matched drive, record when the request completed, when the upload was queued and sent, and which graphics or compute work had to wait. Check what stayed visible while an upload was deferred. Compare both host and card memory, and distinguish bytes sent, bytes released cumulatively, and peak usage. An optimization is not a pacing win if it shows stale or missing textures, shifts the work to a later hitch, or leaves memory too low for a clean comparison.

See [From a title draw to the screen](frame-walk.md), [Memory and residency](memory.md), [Frame pacing and hitches](frame-pacing.md), and [Benchmark methods](benchmarks.md).

*Streaming path checked against train `688adb40f`; startup and drain budgeting checked against `ae3fb5bef` on 21 December 2026.*
