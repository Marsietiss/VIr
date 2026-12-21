# Shader lowering internals

This chapter follows a small masked compute shader through the translator. It explains what each compiler stage has proved, where host wave behavior can change the lowering, and what to inspect when a translation fails or produces the wrong output. For cache identity and candidate selection, see [Shader translation](shader-translation.md). For how the renderer binds and compiles the result, see [Pipeline internals](pipeline-internals.md).

## One fixture: two shared-memory values under a lane mask

The synthetic fixture in `crates/larp-shader/src/emit/proven_tests.rs` builds a compute program with 64 threads per group, wave32 source semantics, and a small shared-memory region. Each lane initializes two vector registers to zero, compares its thread index with eight, saves and narrows its execution mask, and reads two dwords from local data share (LDS) under that mask. It restores the mask before storing the two registers to an output buffer. The inactive-lane rule requires preserving the earlier zeros. The fixture checks the emitted control-flow shape, not per-lane output; its stores use fixed offsets.

### 1. Container selection and instruction decode

The production entry point is `emit::translate`. It parses the DXBC envelope, selects the first native program with a supported stage from the shader part, and builds IR through `spill::build`. Register count, wave mode, resource layout, and stage I/O come from the selected program and guide the later compiler stages; they are not inferred from an isolated opcode. Spilled compute user data that the translator recognizes is rewritten to entry values before binding analysis, so those reads can be traced to declared parameters.

The fixture constructs a `NativeProgram` directly. It still exercises the GFX10 instruction decoder through `ir::build`, but it does not exercise envelope parsing, native program selection, or the renderer’s pipeline lookup. The decoder walks instructions reachable from the entry and returns them in code order. It retains offsets, opcode fields and any extra instruction words; an offset in a decode error refers to the source instruction stream, not to the emitted DXIL.

### 2. Register reads, control flow, and SSA

`ir::build_on` finds block leaders from branch targets and fallthroughs, links the basic blocks, and renames register dwords into single static assignment (SSA) values. It inserts phi nodes where a register can arrive with different values on different control-flow edges. The instructions still carry their machine opcodes, so this is not yet a translation into higher-level shader operations.

The region under the narrowed mask illustrates why an instruction’s explicit operands are not enough. Vector instructions read `EXEC` implicitly. A vector write also records a read of its old destination: lanes disabled by `EXEC` keep the old value. In the fixture that old value is the zero set before the mask narrowed. Reading through the restored mask later does not make the earlier LDS result valid in the lanes that did not participate. For a branch with two possible predecessors, look up the input on each phi edge rather than reading the last textual write. The IR also records implicit state such as SCC and M0 where used.

### 3. Prove a guard, or keep it

`structure::structure` represents lane masks as per-lane Boolean expressions and tracks what a lane knows on each path. Many wave-wide mask tests can be treated as lane-local branches when the skipped path cannot change the other lanes, or the decision is uniform. If the current path does not imply the mask for a vector instruction, its guard survives. A retained guard is a correctness decision, not a missed opportunity by itself.

Not every branch can be converted this way. When an admitted form must preserve a wave-wide decision, taking that branch no longer proves a lane’s own bit; vector effects still need the mask. Pixel helper lanes are a separate case: a killed lane can still supply values for a live lane’s quad reads or derivatives. The pixel translation can retry with the previous leave-at-kill behavior and report why through `live_quads_fell_back`. A successful retry is not evidence that the whole-quad form worked. Some recognized whole-wave arithmetic sections instead have a symbolic lowering: the compiler classifies the results as reductions or prefixes when it can model the intervening operations, rather than pretending that inactive host lanes executed their source instructions.

### 4. Lower the masked read and emit the host program

Before emission, `resource::track` traces the resources consumed by the instructions, and `io::raise` identifies stage inputs and outputs. The fixture's output store uses a declared writable buffer binding. In the lowerer, the masked read has two distinct obligations: preserve the old register values in lanes outside the mask, and respect the lowering’s rules for issuing the LDS reads. The fixture’s guarded form branches around the reads and merges two values on rejoin. Its census checks exactly one additional branch and two additional phis; in the default-off test environment it also checks byte equality between environment-default and forced-off, and between forced-on and forced-off when the fixture is not admitted. Container validation is optional if the validator can load. Those are compiler-output assertions, not a run of the GPU or a performance result.

`emit/lower.rs` builds the host instruction and control-flow representation, completes its joins, and sends it to `Shader::finish`. Register dwords are normally integer values; floating-point operations use the required typed form. A value the lowerer cannot represent can carry a `Missing` reason until a consuming branch, export, or other effect requires it. This is why the reported failure may be at the consumer, not at the instruction that first produced the missing value. The emitted container includes DXIL, stage signatures and pipeline validation metadata. The production `HostShader` also carries the binding information the renderer needs, including user data, resource views and samplers. A translated blob without its matching bindings is not a valid rendering test.

## Source wave mode and host capability

Separate the source wave size, the thread-group size and the host wave size request. The fixture has two source waves in a group of 64; that does not make it a wave64 program. On the normal D3D12 initialization path, the queried maximum host wave width is passed to the translator. The compute lowerer can request an explicit wave size when an operation depends on lane layout or when sharing within the source wave requires it; a group’s thread count alone is not the criterion.

For a wave64 compute program on a host limited to wave32, a half-local operation may be mapped to one host half without sharing values across halves. A lane read, a mask consumed as a number, or shared-memory communication can require more. The translator has admitted forms that exchange information between halves and checks that the required threads can reach the exchanges. Divergent loops in particular do not make group barriers safe just because all lanes can enter the loop once. Some fallback forms treat halves independently and are only suitable under their own eligibility and semantics; a successful translation alone does not establish exact wave64 behavior. If the result still requests 64 lanes, emitting bytes has not made it runnable on a wave32-only adapter.

## Diagnose the first failing boundary

| Observation | Start here |
| --- | --- |
| Envelope or program selection fails | Separate `NotDxbc` or `Malformed` from absence of a supported stage. The regular entry selects vertex, pixel, compute, or mesh; it is not a general compiler for every stage the decoder can describe. |
| Machine decode or the graph fails | Record the source offset and `Isa` reason, or the exact `Unsupported` construct. A branch to the entry is refused; IR tries to split irreducible loops, but the structurizer still requires reducible control flow. |
| A branch, export, or memory effect needs an unsupported value | Follow the SSA inputs backward, including old destination, `EXEC`, phi edges and descriptor provenance. Check whether a mask crossed host waves or was used as data, and whether the active form retained the necessary lane participation. Do not repair the symptom by removing a guard or barrier. |
| The container validates but output differs | Check the actual bound translation and binding metadata, then compare per-lane results or image output with an appropriate reference. Container acceptance checks the emitted representation; it does not validate source arithmetic, inactive lanes, or a particular host pipeline’s output. See [Shader oracle](shader-oracle.md) and [Shader verification workflow](shader-verification-workflow.md). |

## Source and regression map

The paths below are under `crates/larp-shader/src/` unless noted. They identify existing tests and their limits, not new test results.

| Boundary | Code or test |
| --- | --- |
| Production entry versus synthetic entry | `emit/mod.rs:610–624,1065–1081,1195–1202`; `spill.rs:27–34`; fixture construction and direct build in `emit/proven_tests.rs:49–95`. |
| Decode, SSA and masks | `gfx10/mod.rs:54–68`, `ir.rs:176–284`, `structure.rs:1028–1064`. `implies_and_disjoint_match_bdd_operations` checks the Boolean implication and disjointness routines, not device execution. |
| Divergent source path | `ir/tests.rs`: `a_skip_whose_scalar_an_inner_branch_changes_is_kept` verifies that the apparently redundant skip is preserved when the scalar changes. |
| Masked memory and effects | `emit/proven_tests.rs`: `idle_lanes_make_no_read_of_several_dwords` checks the guarded emitted shape and off-path invariance; `a_store_by_address_is_a_uav_write` checks that the store, not the load, is classified as a UAV write. |
| Host wave mode and emission | `emit/lower.rs:3613–3624,4300–4475,5585–5597`; `emit/mod.rs:1480–1530,2041–2083`; `emit/shader.rs:1475–1503`. Device capability input: `crates/larp-gpu/src/host.rs:4627`. |
| Structural evidence versus execution evidence | `emit/buffer_tests/gpu/against_waves.rs`: `generated_programs_are_whole_modules` checks synthetic modules, permits some refused seeds, and validates successful output if the offline validator is available. The neighboring GPU/reference comparison is ignored because first-lane reads remain per-half in this fixture; it is not whole-wave parity coverage. See [RDNA2 model](rdna2-model.md) for what the reference can establish. |

*Source reference checked against train `ae3fb5bef` on 21 December 2026.*
