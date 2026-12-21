# Renderer objects

A title graphics object is not automatically the native Windows object that does the work. VIr keeps the title-facing interface separate from its host D3D12 objects. When a draw is wrong, first decide whether the problem is in the device, storage, view, pipeline, or output.

## Device and queues

The title gets a compatibility device from `device.rs`. Its methods hand out title-facing queues, resources, views and pipelines. Separately, `host.rs` uses a DXGI factory to enumerate high-performance adapters and creates the host D3D12 device. It looks for enhanced-barrier support, including on the fallback device. This host owns the queues and fences that execute and order work. Success from the title-facing device call does not confirm the expected host adapter was chosen; inspect the host-device startup record for that.

## Storage, views and pipeline state

| Object | What it owns or describes |
| --- | --- |
| **Resource and heap** | A buffer or texture is the storage work reads or writes; a heap provides backing for placed resources. In VIr a title resource and its host backing need not be the same allocation. See [Memory and residency](memory.md). |
| **View and descriptor heap** | A view says how to read or write a resource, including which format and texture levels to expose. It does not own those bytes. VIr maintains native descriptor heaps behind the title’s records, including preserving the title’s slot order where translated shaders index the heap directly. Check the actual host view as well as the title’s descriptor. See [Streaming](streaming.md#diagnose-an-old-or-missing-mip). |
| **Pipeline state and root signature** | A host pipeline state object (PSO) combines the selected shaders with applicable state. For graphics that includes blending, rasterization, depth, target formats and sample count. The root signature says how shaders receive constants and access views and samplers. VIr builds a host layout from translated binding metadata; when binding directly indexed heaps, it sets the heaps before the root signature. A correctly translated shader does not prove that the correct PSO, views or constants were bound. |

A cached descriptor lookup finds a slot, not proof that the data behind it is current. VIr checks readiness separately and can retain replaced staged views while older lists still reference them. Cache reuse does not replace upload ordering or make an allocation safe to recycle.

For stale or wrong bindings, use [Descriptor binding internals](descriptor-binding-internals.md). For a specific mip, slice, or plane with the wrong state, use [Resource transitions](resource-transitions-internals.md).

## Output objects

The title hands VIr one or more picture planes. On the swapchain path, the presenter manages DXGI back buffers for the selected window. It copies or draws the scene and composites any separate interface plane. A separate present queue can stage the picture first and copy it into the swapchain’s current back buffer. That back buffer is an output object, not the title’s source render texture.

If the picture goes missing during a window or display change, distinguish window replacement from buffer resize. `swap chain: title window appeared; switching from fallback window` means the old presenter is being retired, not that the replacement succeeded. `swap chain: buffers made again for another size or format` confirms a resize; keep its `frame`, `width`, `height`, and `format` fields. `swap chain: not made` and `swap chain: not resized` mark failures at different steps. Color space is applied separately on creation and after a successful resize; check the HDR10 message for that attempt. These events identify output changes, not shader compilation, a pipeline failure, or a displayed frame.

See [Image reconstruction and frame generation](image-reconstruction.md) for render and output size, and [From a title draw to the screen](frame-walk.md) for submission, fences and Present timing.

*Checked against train `688adb40f` on 21 December 2026.*
*Output diagnostic checked against `ae3fb5bef`.*
