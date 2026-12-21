# Presentation internals

This chapter starts at the title's Present call and ends at the evidence needed to say a frame reached the display. Graphics work, swap-chain acceptance, and the displayed image have different completion boundaries. Here **title-rendered** means the title supplied the picture; it does not mean the internal render size matched the output. See [From a title draw to the screen](frame-walk.md) for the earlier rendering path and [Image reconstruction and frame generation](image-reconstruction.md) for the controls.

## Source map

| What you are following | Start in the source |
| --- | --- |
| The title's Present, submitted work, and plane selection | `crates/larp-gpu/src/queue.rs`: `present`, `base_plane`, `release_held_at_present`; `submitahead.rs`: the Present drain. |
| Output dimensions, copying or drawing the image, and presenter changes | `output_mode.rs`: `for_planes`; `host.rs`: `Host::present`, `Host::execute_own`, `present_back_end_transitions`, `create_presenter_for_hwnd`, `retire_presenter`; `planes.rs` and `hdr.rs` for composition and output color. |
| Backbuffer ownership with a separate present queue | `present_queue.rs`: `before_copy`, `staging`, `Present::copy_to_back`, `Present::presented`, `idle`. |
| Generation, queued pictures, and deadlines | `dlssfg.rs`: `present`, `Presenting::show_from`, `pacer`, `before_resize`. For a proxied chain, see `slfg.rs`: `before_present`, `after_present`. |
| Counted frame versus accepted Present | `queue.rs`: `FRAMES`; `host.rs`: `presented`, `took`; `overlay/perf.rs`: `presented`, `presented_more`. |

Paths in the table are relative to `crates/larp-gpu/src` unless shown in full.

## Hand the title's picture to the presenter

`queue::present` drains already queued submit-ahead calls and handles work held on the presenting queue before selecting the image. This is a CPU submission boundary, not a drain of all GPU work. It increments the title frame number before checking that the title supplied a usable primary resource. In particular, its return value and the Tracy frame mark cannot tell you whether DXGI accepted a picture.

`base_plane` first selects a plane tagged HDR10 with a nonzero count and a nonnull resource array, otherwise the first plane. It does this before host-resource resolution; a chosen base without a usable host resource does not trigger a retry with a different plane. This matters when an interface plane precedes the scene: using the interface as the base would pick the wrong output format and put the opaque scene over it. The host resolves the remaining available planes separately and layers them over the primary image in order. `output_mode::for_planes` uses an explicit output size when present; otherwise it takes the largest width and height of the applicable planes, subject to the implicit cap. The primary plane, the reconstructed image, and the swap chain are not interchangeable size measurements.

`Host::present` validates the format and the active presenter before selecting the swap chain's current backbuffer. A destroyed presentation window or the switch from a fallback window to the title window retires the earlier presenter and can create a different chain. A size or format change uses the resize path instead. Before releasing or replacing buffers, the code attempts to settle earlier present work, asks frame generation to discard pending pictures and wait within its bounds, and attempts to idle the separate presentation queue if one exists. A timeout or failed idle signal keeps earlier staging textures but does not veto resize or presenter retirement; the disposal path may also recognize device removal without treating it as successful execution. Successful resize reapplies the output color space. A failed resize is not a new output mode, and a queue-idle timeout is not proof that its earlier resources can be dropped.

## Record the output work on the right queue

On the direct graphics path, a matching primary size can use a whole-resource copy when there is no exposure adjustment or aspect viewport. Otherwise the host draws the image into the output target, then blends the other planes. It brackets reads of the source textures and restores their layouts. When it sends the output list ahead, `execute_own` tracks the source texture uses so compute writes to a presented resource can be ordered without treating unrelated compute writes as dependencies.

The backbuffer enters this recording path in its present state. A full copy requires copy destination; drawing uses render target; some captures need copy source. If the interface panel is hidden, the final transition goes straight from the actual last state to present. If the panel is shown, its copy expects copy destination before the final transition. A listed or immediate-readback frame uses the waited path instead of the usual send-ahead list pool. The normal image readback is recorded before the layer panel: with planes drawn it reads the composed target, otherwise it reads the primary source. A capture from this point can therefore differ from the final output without either artifact being false.

When the swap chain has a separate present queue, the graphics queue normally draws the image into its **staging texture**, not a swap-chain buffer. `Present::copy_to_back` records the final copy on the queue that owns the chain, waiting for the graphics producer first. It restores both textures to their resting state. The fence signalled after Present protects the next graphics write to staging and the reuse of that presentation copy list. The present turn serializes the copy, call, and signal. If a signal fails, a later turn can retry that value; until then the next graphics write waits on the last successfully signalled value, not a confirmed fence for the failure.

The usual `layer: the present's copy` mark is on the graphics output list. On the staged path it does not report the separate queue's final copy into the actual backbuffer. If allocating the staging texture fails, the output list instead uses the selected backbuffer and the present queue tries to order behind graphics. A failure of the final staged copy is different: both relevant callers can still reach Present without retrying that copy. Acceptance alone is not proof that fresh bytes filled that buffer. Check the recorded queue, current buffer, and any copy or signal failure before blaming the title's render work.

## Plain versus generated output

- **Plain path.** The host prepares one title-rendered picture and calls `Host::present_swap_chain`. That call takes the graphics turn used by other graphics operations, serializing the driver's graphics submission and Present calls with the layer's pacer. Taking the turn on the CPU does not imply a GPU wait or block the separate compute queue by itself.
- **Layer-managed generation.** The title's frame can become a retained image with generated pictures around it. The layer's own presentation side hands pictures to a pacer, with deadlines and, on applicable paths, a fence for when the generation is ready. Some frames step aside to the plain path, for example when the capture calls for an immediate readback or usable generation inputs are missing. If generation fails after the title image is available, the title image can still be shown without the generated pictures. When the pacer catches up, it can discard missed generated pictures rather than counting all queued pictures as displayed. A handled title Present does not tell you how many later swap-chain calls occurred. Per-kind counters record kept/generated Present attempts after output submission; the separate accepted-call count requires `S_OK`.
- **Proxied generation.** With the Streamline swap-chain proxy active, the layer-managed generator stays out. The host runs its normal output path with the proxy's before/after Present calls. The after-Present state adds only the extra presents reported by the generator beyond the title picture. This query does not use the plain call's HRESULT as its gate. A failed state query does not retain an old multiplier for the current readback. This is generator accounting, not observation of scanout.

A generated picture has no new title Present or simulation step. Conversely, an inactive or temporarily bypassed generator does not mean the host stopped producing title pictures. Read the selected path and its effective state for the interval, not just the requested setting.

## Which completion has actually happened?

| Signal | What it establishes | What it does not establish |
| --- | --- | --- |
| Title Present index, CPU timer, or Tracy frame boundary | The title reached or passed the application's presentation path. | A backbuffer copy ran, DXGI accepted the picture, or the display changed. |
| Output list submitted or a GPU timestamp recorded for it | The work was sent, or the marked GPU interval was observed. | Completion of work outside that mark, including a separate final copy. |
| Matching graphics or present-queue fence reached | Work ordered ahead of that signal has reached its GPU/queue lifetime boundary, subject to device status. This can license reuse of the tracked list or staging resource. | The picture was composited, scanned out, or visible to the user. |
| `host::presented` counts `S_OK` | DXGI accepted that Present. Positive statuses such as occluded or mode-change-in-progress are not counted by this path. | A unique displayed frame, its interval on screen, or the root cause of a missed frame. |
| Per-kind generation counters, proxy additional count, or the overlay's `fps shown` | Read the specific counter: it can represent attempts, reported extra frames, or accepted calls plus those extra reports. | Display cadence or title render rate. |
| Matched capture with displayed intervals | Display pacing for the verified process instance, swap chain, and capture period. | Why a particular gap occurred without matching producer and queue evidence. A Present-only capture is not enough. |

## Worked diagnosis: visible but unfocused, motion looks uneven

Start with retained evidence from a focus change where the window stayed visible and the scene, render mode, frame generation, and window geometry did not change. Minimized, covered, resized, and moved-to-another-output samples are not a focus-only comparison. Keep the process instance and actual swap-chain identity fixed. If the log reports window replacement or a resize, separate the affected interval from any steady sample rather than stitching different presentation paths together.

1. Align the last focused, first unfocused, and refocused intervals in the same capture. Compare the title Present boundary with graphics output preparation and, when there is a separate present queue, its final copy and fence. A regular title interval only clears the path as far as that measurement.
2. Check whether the swap chain accepted the relevant calls and whether generation actually contributed pictures. `swap chain: Present did not plainly succeed` is logged once per distinct result, so the absence of repeated warnings is not a count of successful calls. A steady `fps shown` average also does not tell you whether the intervals bunched together.
3. Compare displayed intervals for that same chain. If only displayed intervals deteriorated while the observed title, copy, and acceptance evidence held, report a **display-pacing symptom downstream of the observed boundaries**, not a CPU, GPU, queue, or compositor cause. If the final-copy or display evidence is absent, name the first missing boundary and stop there.

See [Performance captures](performance-captures.md) for reading existing artifacts and [Frame pacing and hitches](frame-pacing.md) for tracing a delay that starts earlier in submission.

## Existing validation seams

These are tests present in the pinned source; they were not run for this chapter.

| File | Test | Scope |
| --- | --- | --- |
| `queue.rs` | `the_hdr10_scene_is_the_base_when_the_interface_comes_first` | Plane selection when scene and interface arrive in the opposite order. |
| `output_mode.rs` | `menus_gameplay_and_hud_toggles_do_not_resize_an_explicit_output` | Explicit output is not replaced by changing plane dimensions. |
| `host.rs` | `skips_copy_dest_bounce_when_overlay_is_hidden` | Final resource transitions with and without a panel across the copy, draw, and capture cases. |
| `host.rs` | `present_touch_orders_compute_writes_to_presented_textures` | The output texture dependency overlaps relevant compute writes but not disjoint writes. |
| `host.rs` | `graphics_queue_lock_serializes_graphics_and_present_without_blocking_compute` | Host graphics-turn exclusion; not a display timing test. |
| `host.rs` | `only_a_present_the_swap_chain_took_is_counted` | `S_OK` counting versus occlusion, mode-change, or error statuses. |
| `present_queue.rs` | `a_value_whose_signal_failed_is_never_waited_for`; `presents_on_two_threads_signal_the_values_their_lists_were_given` | Last-signalled bookkeeping and one retirement value per present turn. |
| `present_queue.rs` | `the_earlier_pictures_go_only_once_the_queue_has_run_to_the_idle_signal` | Timeout or failed signal does not count as a completed idle boundary. |
| `dlssfg.rs` | `a_list_whose_recording_failed_is_never_tried_again` | List retry/reuse differs for an unsent list, a sent list, and a list without a completion signal. |
| `slfg.rs` | `extra_generated_counts_only_frames_beyond_title_present`; `shown_per_frame_resets_after_failed_after_present_query` | Extra-frame accounting excludes the title present and does not carry a stale count across a failed query. |

*Source checked against train `ae3fb5bef11938679952bf3388cc1fed15257cc9`. No new run or display measurement is implied.*
