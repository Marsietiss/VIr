# Descriptor binding internals

Correct bytes in an allocation do not establish that a recorded draw reads
them. The draw may be reading a view of the old copy, a different subrange, a
null descriptor, or nothing at all because no bind could be made. This chapter
follows one table-backed buffer SRV (shader resource view) through those
decisions. Use [Memory ownership internals](memory-ownership-internals.md) to
find which copy owns the bytes,
[Streaming internals](streaming-internals.md) for publication of a streamed
texture, and [Pipeline internals](pipeline-internals.md) if no usable pipeline
exists yet.

## The four identities used at a bind

| Identity | What it names | What it does not prove |
| --- | --- | --- |
| Title descriptor handle | An address of a slot in a VIr descriptor heap. The view and sampler heaps use matching CPU and GPU handle values at this interface. | That the address is a host D3D12 descriptor handle, or that its slot still names a live view. |
| View record | The view's encoding. A resource-backed table record names a view entry and its generation. Constants and some placed or mip views have inline encodings instead. | That the current host copy is the copy found when this record was last bound. |
| Host slot or root GPU address | What the selected host binding plan passes to the shader: an index in a host heap, or a GPU address for a direct root descriptor. | That the bytes have been made readable for this use, or that the slot can be given to a different list now. |
| Recording lifetime | The live draw-state serial and the owning host recording. This is how a previously recorded use remains valid after a newer bind stops finding its view. | That a new lookup should accept the retired view or that a title-side address is still owned by the same allocation. |

## From a title handle to the host binding

1. **Write the synthetic record.** `create_srv` records a `View::Shader`
   in the title-side slot. `write_words` stores a tag and two naming words.
   A table-backed resource view uses `Views::entry_made`; an inline view
   uses its kind's encoding. The view slot is 32 bytes, so a descriptor
   copy takes the full record, including any carried information used by a
   placed/mip fast path. Mirroring a title slot into a host heap is separate
   from copying these bytes: `Heap::host` publishes that heap on first use
   only after replaying earlier pending writes.
2. **Select the binding representation.** `root.rs` serializes the title
   root signature through the host D3D12 serializer, with console-only
   flags removed, and keeps the resulting blob for pipeline translation.
   The host pipeline builds its own per-stage `Plan` and root parameters
   from translation metadata. A stage can use view lists through
   `SLOT_TABLES`; a recognized fixed access can instead be promoted to a
   root view. `bindings_falling` can move eligible stages back to their
   list translation when the direct plan exceeds the 64-DWORD budget.
   It does not manufacture a list variant for a stage that has none.
   Sampler tables and native root arguments are separate paths.
3. **Describe a list-backed table before looking at its entries.** A
   transient table uses the single pending fill note when it matches the address on
   the filling thread; a new note means a new fill even if the handle is
   unchanged. A persistent table instead uses its registered layout and a
   write counter. `CopyDescriptorsSimple` publishes that counter after
   writing overlapping view slots; the reader acquires the counter. In the
   deferred-list path the recording thread takes the thread-local note and
   passes it to replay rather than asking the replay thread to recover it. Without a fresh note, rebinding the same handle can keep its existing description; persistent layout is looked up when the handle changes or the description is missing.
   A bound table address in the selected view heap with neither description is not scanned for
   plausible entries: `stage_lists` fails and the draw or dispatch is
   dropped.
4. **Build the host table or bind the root address.** For the list path,
   `stage_lists` begins a live serial before looking up staged views.
   `stand` expands the layout's entry indices and classes, and
   `list_entry` turns those records into words in host scratch memory.
   The host binds a one-view descriptor table for that scratch chunk.
   The words usually name host view slots, but eligible fed-heap buffer
   records can name the bytes directly and constant entries can name raw
   constants storage. By contrast, `direct_constants` looks up the
   designated entry in the bound title view heap and resolves a GPU
   address. It doesn't consume a staged slot from the list for that
   promoted entry. Inspect the selected stage's plan before reasoning
   from the original shader's root parameters.

## One stale view with correct contents

Suppose a resource-backed buffer SRV's descriptor still names the same live
view entry and generation. Its range now resolves to host copy B rather
than copy A, and the producer wrote the right contents into B. In this
example neither the title slot nor the table layout is rewritten. The
persistent write counter therefore provides no evidence of the change.

- **Invalidate the lookup, not the earlier recording.**
  `stage::changed` records the affected half-open range in its sequence
  log. For an intersecting indexed entry it clears the staged answer if
  the key still names that generation, and advances the movement count.
  The record's view entry and generation still match. The published
  staged answer is different from the record key: its low word is the
  host staging index and its high word is the generation plus any
  classification flag. A matching title record can therefore be valid
  while its old staging answer is not. A relevant change during making
  is checked against the sequence log before caching. If it intersects, the in-progress bind can still receive the made view, but it is not published to the kept cache; retirement and the movement counter protect the next bind.
- **Resolve at the next bind.** Even if the title table handle, layout
  and persistent write count still match, `stand` walks an existing
  built list again when the staged movement count changes. `take_kept`
  can remake a staged view with B as the backing. Entries represented by their bytes' place need not retake a staged view; the old answer is not made
  current by the unchanged record bytes. If an entry word changes,
  `stand` writes fresh words in scratch for this bind rather than
  overwriting the list already referenced by recorded work.
- **Prove the bytes separately.** When this stage reads the entry,
  `readable` uses the resolved staged backing if one is available, or
  resolves the view along the ordinary path. Its refresh/readiness work
  is separate from slot selection. A stable descriptor index is not
  proof of refreshed contents. A moved index is not proof of an upload.
  If this stage actually uses a promoted root address, trace the
  `direct_constants` receiver and its backing instead: an old root
  address does not become fresh because the staging cache was cleared.
  When the host-backed direct buffer route is enabled and succeeds, it
  uses the list entry's host-copy route. If that route does not apply, the legacy constant-byte path can still run. If it was selected but yields no bytes or usable GPU address, the bind tries a valid zero buffer instead of falling back to title bytes; if that cannot provide an address, the bind fails.

Two independent failures can resemble this case. If the table was rewritten,
start with its fill note or persistent counter and the slot's new record.
If the resource ended, the old table record must no longer resolve, even
if the old resource's memory has not been freed yet.

## A missing entry is not a missing table

| Result | The bind does |
| --- | --- |
| `stage::take` finds or makes a staged view | Put its host slot in the scratch list. A repeat can skip work only if the list's readiness bookkeeping permits it. |
| Shared staging isn't used, has no free slot, or a competing maker owns the entry | Make an eligible view at a single slot owned by the list. `Got::Direct` here means this single-slot fallback, not a promoted root descriptor. The list keeps the host resource if creation returns one. |
| The host refuses a known view | Use a slot with a null of the known view's kind. The title's intentional null view can itself be staged. |
| The record is gone, unreadable as a view, or the entry has no title slot | The staged list uses the heap's reserved null slot. A null constant entry has a separate zero-buffer/raw-view path; for a missing promoted root buffer, the bind uses the GPU address of a valid zero-filled buffer where available, not address zero. |
| A bound table in the selected view heap has no description, or required scratch or a necessary single slot is unavailable | The table list cannot be constructed. This is a draw/dispatch failure, not a successfully issued operation reading a null entry. |

## Logical release and physical release are separate

When the title actually releases the resource, `descriptor::forget`
removes its live interning entry while holding `VIEWS`, advances its
generation, and clears any matching published stage key. Old records
therefore cannot resolve to a new view that reuses the same index.
The release then drops the view-table lock before acquiring the kept-entry
lock in `retire_released`. A maker can already hold the kept-entry lock
and need `VIEWS` to resolve the record. The second release step rechecks
the generation so a late release cannot retire a reused entry. It also
handles a kept view whose key was cleared earlier by a backing change.

A staged lookup doesn't take an extra reference for each list. The shared
staged view keeps its slot and host resource, and retirement stamps the
view under the same ordering lock that assigns list serials. The view
cannot be reclaimed while any live state has a serial at or below its
retirement stamp. Only after that gate can retirement null the old
resource-backed slot before recycling it and send the host resource
through the release path. A list-owned single slot follows the state that
allocated it instead. Synchronous execution calls `tables_done` after
the lists run; detached submission moves that state with the last part
of the recording so title list reset alone cannot release its descriptors.
See [Submission internals](submission-internals.md) for the completion
boundary. Keeping a view alive for earlier commands does not make it an
answer to a new lookup.

## Start here when a view looks stale

Match one draw or dispatch and one reader entry first. Record the stage,
root parameter and table offset or direct root slot. Check which of these
four facts was last established:

1. **Was the operation emitted?** For a dropped list-backed bind, look
   for the “nothing described” or “table lists could not be made”
   warning. The `descriptor tables` report distinguishes missing
   descriptions, transient/persistent rebuilds and retaken lists.
2. **What view did this record name at that bind?** Compare tag, entry
   and generation, and check whether it was rewritten or retired. If the
   descriptor is valid but shows the previous copy, compare the affected
   range, the staged movement count at the bind, and the resolved backing
   before concluding that a copy has stale bytes.
3. **Did the selected path find a real view?** Look for shared staging,
   a list-owned fallback, a typed null, or a direct root address. The
   staged-view report distinguishes made, refused and gone views.
   Where diagnostics are available, use the per-stage `nullviews`
   report for the recorded reason. Counts are hints; they do not
   identify the reader without the program, list and slot.
4. **Was reuse legal for this recording?** For a stale view after reuse,
   compare when the old answer stopped being discoverable with when the
   relevant live serials ended. A long-lived list can hold many retired
   slots without any new lookup of those views. Conversely, observing a
   dropped or released title handle does not prove the host list is done.

## Source and verification map

| Start here in `crates/larp-gpu/src` | Read for |
| --- | --- |
| `descriptor.rs`: `Heap::host`, `words_for`, `write_words`, `view_at`, `forget`, `copy_simple` | Synthetic slot representation, host mirroring, source generations and release. |
| `root.rs`: `serialize_versioned`, `create`; `pipeline/host.rs`: `Plan`, `bindings_falling`, `root_signature` | Title signature versus selected host binding representation. |
| `tablefill.rs`: `noted`, `unfilled`, `entries`, `Persistent::written`; `list/thin.rs`: capture of the fill note | Layout provenance and the persistent write check. |
| `draw.rs`: `stage_lists`, `stand`, `list_entry`, `direct_constants`, `readable`, `tables_done` | Scratch words, per-stage binding, data readiness and state cleanup. |
| `descriptor/stage.rs`: `changed`, `take_kept`, `forgot_in`, `Order`, `Live`; `list.rs`: `detach` | Remapping, retirement and list ownership. |

- `descriptor/read_tests.rs`:
  `contended_reader_retries_until_the_record_is_published` exercises
  a record read overlapping a writer.
- `tablefill.rs`:
  `written_and_writes_publish_descriptor_payload_with_release_acquire`
  checks a synthetic reader observing published writes.
- `descriptor/stage.rs`:
  `forget_retires_a_changed_view_outside_views_lock_after_last_live_list`
  sets up an already invalidated staged answer, holds the maker lock
  while releasing, checks that the view-table lock becomes available,
  then verifies that lookup fails while the old live state still pins
  the view. `forgot_preserves_reused_entry_of_newer_generation` covers
  the re-use race. The ignored diagnostics test
  `retired_slots_clear_the_descriptor_after_the_last_list` requires a
  D3D12 device and its own process and checks both kept and per-frame slots.

These checks cover different boundaries. None, alone, proves that a
particular draw sampled newly produced bytes.

*Source locators checked against train `ae3fb5bef` on 21 December 2026.
No build, live capture, or test run was performed for this chapter.*
