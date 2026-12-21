# Ray tracing and lighting

The title uses ray queries for parts of its shadows, indirect lighting and reflections. VIr runs those queries against native Direct3D 12 ray-tracing structures. Raster draws still describe the surfaces visible to the camera, and later passes combine and filter the results. A lighting artifact does not, by itself, identify a ray-tracing failure.

## Where the builds run

A bottom-level acceleration structure (BLAS) describes geometry. A top-level acceleration structure (TLAS) describes scene instances and points to their bottom levels. The title asks for builds and updates; VIr records host builds on the command list corresponding to the title’s list. When needed, work to prepare geometry or instance inputs runs before the build. Host ray queries need a supported setup and DXR tier 1.1 or later. This does not depend on Ray Reconstruction being on.

Two kinds of ordering matter:

- **On the same list:** barriers protect the geometry inputs and scratch space that builds share. A top-level build must also see the bottom levels it reads. Disjoint scratch ranges alone cannot prove two builds are independent.
- **Between queues:** a queue wait holds the dependent submission until the producer’s fence reaches the required value. VIr tracks ray-tracing reads and writes across queues. Two read-only ray queries do not need an RT-specific wait against each other; other resource dependencies can still order them.

A long wait does not tell you what took the time. Use [From a title draw to the screen](frame-walk.md) to follow the producer and consumer, then check whether the dependency was on the frame’s critical path.

To investigate a build stall, separate three kinds of markers. `ray tracing: the title asks a structure's sizes` is a CPU query for result and scratch storage, not a build. `ray tracing: host structure builds recorded` is CPU recording time. With GPU timestamps, `layer: ray-tracing structure builds` marks a batch on the executing queue; instance passes and position copies can have separate preparation marks. These are intervals between queue marks, not individual BLAS/TLAS timings or inline ray-query cost.

## Reflection quality is not Ray Reconstruction

Reflection quality changes the work used to sample reflections. With the optional `LARP_REFLECTION_QUALITY` route active, the title’s **Reflection quality** menu sets the ray-sampling rate for Ray Reconstruction; the route applies only when Ray Reconstruction is available and requested and the title build is supported. Water, glass and opaque surfaces can sample at different rates. Changing the ray rate can change both the image and GPU time.

With that route active and no per-layer override, these are the menu's nominal sampling rates, not measured ray counts:

| Reflection quality | Nominal rays per eligible pixel |
| --- | --- |
| Low | Adaptive, 1/16 to 1/4 |
| Medium | Adaptive, 1/8 to 1/2 for water and opaque surfaces; glass is fixed at 1/4 |
| High | Adaptive, 1/4 to 1 |
| Ultra | Fixed at 1 for water, glass and opaque surfaces |

The project's [comparison profile](benchmarks.md) uses **Ultra**. It keeps eligible glass at a fixed full sampling rate instead of letting the glass rate vary or drop with the tier. That makes it a useful control, not a universal player default or proof that Ultra fixes visible shimmer.

Ray Reconstruction (RR) consumes the rendered image, history and scene guides to denoise and reconstruct the output. It does not fire the rays or enable lighting. The RR model preset is a separate feature-creation hint. The code requests preset **F** when no RR preset is specified; the preset letter is not a quality ranking or proof that RR evaluated. HDR describes the display output, not the RR model preset or the reflection ray rate. See [Image reconstruction and frame generation](image-reconstruction.md) for how to verify active HDR and RR, and record those separately from effective reflection quality.

The **Lighting** phase is a piece of title render work, not an upscaler option. The development controls for placing its CPU work or tracing its queue are not switches that turn lighting on.

## Open issue: RT waving

Some scenes show lighting that pulses across surfaces over time. On 20 December, in an **int89 parked run at native 3440 × 1440, HDR and RR on**, suppressing selected raster draws changed the visible wave without changing the ray-build inputs. That makes a screen-space stage worth investigating, but does not identify a pass or exclude other contributors. The root cause and a general fix are not verified.

*Checked against train `ae3fb5bef` on 21 December 2026.*
