# Formats and preparation

VIr separates transforming bytes from deciding when the result is needed. A format reader or decoder does not choose which files to open, schedule GPU copies, or decide when it is safe to reuse memory.

## Format transformations

`larp-formats` contains CPU-side routines for texture layouts and copies between tiled storage and linear rows, for unpacking BCPack texture blocks, and for decoding XMA audio. These are separate operations: detiling changes where existing texture elements are laid out; unpacking restores the block stream; audio decoding produces samples. The format routines take buffers and layout or codec state from their caller. They do not operate the file queue or upload the result themselves.

An XMA decoder turns compressed audio into samples. The runtime owns the live voice, its inputs, and the output ring. Opus decoding and sample-rate conversion have separate runtime service paths. See [Audio](audio.md) and [Architecture](architecture.md#find-the-owner-of-a-change).

The runtime can call these routines directly. For example, a streamed mip can be rearranged into upload memory when its data arrives. Having the right bytes does not make the texture visible to an earlier draw. [Streaming](streaming.md) explains the upload and visibility rules.

## Verify detiling with a CPU fixture

Start with `detile_and_tile_match_reference_walk` in `crates/larp-formats/src/texture.rs`. This normal, GPU-free unit test compares both directions with `reference_walk` across fixed and seeded 2D and 3D layouts. The reference copies linear rows individually and derives tiled offsets directly from the swizzle pattern rather than the optimized lookup tables. It shares the layout description, swizzle generator, and byte-copy helper, so it checks traversal for those layouts, not an independent hardware mapping or whether an external texture was described correctly. The assertions compare the entire destination, including untouched padding, and compare error results for cases such as a short buffer or an out-of-range mip or slice. The timing tests in `tests/detile_bench.rs` are ignored by default.

The separate `a_planted_wrong_byte_is_caught_by_the_roundtrip` test saves the expected first element from the source at `Layout::offset`, checks that detiling returns it, then flips one source byte and checks that the output no longer matches. It is a check that the comparison sees a changed byte, not an independent hardware layout check.

**Worked symptom: the second depth slice starts with part of the first.** In `linear_batch_matches_rows_across_slice_and_row_padding`, mip 1 has a case with 256 payload bytes per row and a 263-byte row pitch. The depth pitch is the padded row pitch times the mip height, plus another 11 bytes. The destination starts filled with `0xab`; the reference writes payload at `z * depth_pitch + y * row_pitch` and leaves the gaps untouched. This case exercises the row fallback, not the contiguous-slice batch. Packing by row payload instead of pitch moves the later rows; ignoring the extra depth padding moves the next slice even if each row itself is correct. Compare the first differing row and slice against the reference before attributing the symptom to streaming.

If the CPU footprint matches but the sampled image is wrong, these fixtures have reached their limit. Check the upload destination and copy order in the [streamed-level walkthrough](streaming-internals.md#debug-one-stale-level), then identify the [view bound by the draw](descriptor-binding-internals.md#start-here-when-a-view-looks-stale). Use a GPU readback matched to that allocation, producer, mip, and slice or depth range to check contents; the readback itself does not identify the draw's binding. A host allocation or a successful CPU comparison does not establish those facts. See [Streaming internals: Debug one stale level](streaming-internals.md#debug-one-stale-level) and [Memory and residency: Keep mip visibility ordered](memory.md#keep-mip-visibility-ordered).

*Fixture source checked against train `ae3fb5bef`. No tests were run for this section.*

## Optional preparation and its cache

`larp-pipeline` provides a converter interface and a local cache that a preparation caller can use. The converter contract is deterministic: the same inputs to the same converter version should produce the same result. A cache entry is selected by converter name, version and input bytes; a change that affects the output needs a new converter version. Do not commit converted outputs or turn a local cache into part of a release.

**Not every launcher runs a separate offline preparation step.** The library is not a requirement to preconvert data before play. The renderer’s translated-shader cache reuses the same cache machinery but stores shader translations using shader-specific inputs. A driver pipeline blob is a different artifact again. Neither kind of cache tells you that scene textures are resident or that their uploads have completed. See [Shader translation](shader-translation.md).

*Checked against train `688adb40f` on 21 December 2026.*
