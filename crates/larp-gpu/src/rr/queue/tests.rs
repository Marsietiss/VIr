use super::*;

const YES: Now = Now {
    turn: true,
    queue: true,
    lost: false,
    refused: false,
    made: false,
    generating: false,
    capture: false,
    frame_graph: false,
    graphics_list: true,
};

#[test]
fn switch_values() {
    for off in ["", "0", " off", "Graphics "] {
        assert_eq!(parse(off), Some(Ask::Graphics), "{off:?}");
    }
    for on in ["compute", "1", " ON\r"] {
        assert_eq!(parse(on), Some(Ask::Compute), "{on:?}");
    }
    assert_eq!(parse("Alt"), Some(Ask::Alt));
    assert_eq!(parse("both"), None);
}

/// On, nothing refuses; each reason alone does, under its own name; off (and `alt`'s other turn)
/// is asked before everything else.
#[test]
fn every_reason_keeps_it_on_the_graphics_queue() {
    assert_eq!(refusal(YES), None);
    let each = [
        (Now { turn: false, ..YES }, Refusal::Turn),
        (Now { queue: false, ..YES }, Refusal::NoQueue),
        (Now { lost: true, ..YES }, Refusal::Lost),
        (Now { refused: true, ..YES }, Refusal::Refused),
        (Now { made: true, ..YES }, Refusal::Made),
        (Now { generating: true, ..YES }, Refusal::FrameGeneration),
        (Now { capture: true, ..YES }, Refusal::Capture),
        (Now { frame_graph: true, ..YES }, Refusal::FrameGraph),
        (Now { graphics_list: false, ..YES }, Refusal::List),
    ];
    for (now, why) in each {
        assert_eq!(refusal(now), Some(why));
        assert_eq!(refusal(Now { turn: false, ..now }), Some(Refusal::Turn));
    }
    for (i, (why, _)) in REFUSALS.iter().enumerate() {
        assert_eq!(*why as usize, i, "its counter is its own");
    }
}

#[test]
fn steps_keep_every_list_once_and_in_order() {
    assert!(steps(&[]).is_empty());
    assert_eq!(steps(&[false; 3]), [Step::Graphics(0..3)]);
    assert_eq!(steps(&[true]), [Step::Evaluate(0..1)]);
    assert_eq!(steps(&[false, false, true, false]), [Step::Graphics(0..2), Step::Evaluate(2..3), Step::Graphics(3..4)]);
}

/// What the two queues are given.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    List(usize),
    Signal(usize, u64),
    Wait(usize, u64),
}

const FORK: usize = 0;
const JOIN: usize = 1;

/// The calls `crate::host::Host::ecl` makes for sends of lists (`true`: an evaluation's), list by
/// list numbered on; `skip` leaves one call out.
fn given(sends: &[Vec<bool>], skip: Option<Call>) -> [Vec<Op>; 2] {
    let mut queues: [Vec<Op>; 2] = Default::default();
    let (mut first, mut value) = (0, 0);
    for send in sends {
        for step in steps(send) {
            match step {
                Step::Graphics(at) => queues[GRAPHICS].extend(at.map(|i| Op::List(first + i))),
                Step::Evaluate(at) => {
                    value += 1;
                    let lists: Vec<Op> = at.map(|i| Op::List(first + i)).collect();
                    calls(|call| {
                        if Some(call) != skip {
                            match call {
                                Call::SignalFork => queues[GRAPHICS].push(Op::Signal(FORK, value)),
                                Call::WaitForkRunSignalJoin => {
                                    queues[COMPUTE].push(Op::Wait(FORK, value));
                                    queues[COMPUTE].extend(&lists);
                                    queues[COMPUTE].push(Op::Signal(JOIN, value));
                                }
                                Call::WaitJoin => queues[GRAPHICS].push(Op::Wait(JOIN, value)),
                            }
                        }
                        Ok::<(), ()>(())
                    })
                    .unwrap();
                }
            }
        }
        first += send.len();
    }
    queues
}

/// For each list, the lists sure to have ended when it starts: those ahead on its own queue, and
/// what a signal it waits for is behind. None if the queues wait for each other for ever.
fn ended_before(queues: &[Vec<Op>; 2], lists: usize) -> Option<Vec<Vec<bool>>> {
    let mut before = vec![vec![false; lists]; lists];
    let mut done = [vec![false; lists], vec![false; lists]];
    let mut signals: Vec<(usize, u64, Vec<bool>)> = Vec::new();
    let mut at = [0; 2];
    loop {
        let mut moved = false;
        for q in 0..2 {
            while let Some(&op) = queues[q].get(at[q]) {
                match op {
                    Op::List(i) => {
                        before[i] = done[q].clone();
                        done[q][i] = true;
                    }
                    Op::Signal(fence, value) => signals.push((fence, value, done[q].clone())),
                    Op::Wait(fence, value) => {
                        let Some((.., seen)) = signals.iter().find(|s| s.0 == fence && s.1 >= value) else { break };
                        done[q].iter_mut().zip(seen).for_each(|(d, s)| *d |= s);
                    }
                }
                at[q] += 1;
                moved = true;
            }
        }
        if !moved {
            return (at[0] == queues[0].len() && at[1] == queues[1].len()).then_some(before);
        }
    }
}

/// The rule for readers of the output and writers of the inputs: a graphics list sent later than an
/// evaluation starts after its end, in this send or a later one; for the inputs' writers sent
/// before: they end before it starts. (Every list of the graphics queue is taken for both.)
fn in_order(sends: &[Vec<bool>], skip: Option<Call>) -> bool {
    let lists = sends.iter().map(Vec::len).sum();
    ended_before(&given(sends, skip), lists).is_some_and(|before| (0..lists).all(|i| (0..i).all(|j| before[i][j])))
}

#[test]
fn readers_of_the_output_and_writers_of_the_inputs_wait() {
    for pattern in 0u32..1 << 8 {
        let ours: Vec<bool> = (0..8).map(|i| pattern >> i & 1 == 1).collect();
        for cut in [0, 3, 5, 8] {
            let sends = [ours[..cut].to_vec(), ours[cut..].to_vec()];
            assert!(in_order(&sends, None), "{sends:?}");
            let evaluations = sends.iter().flat_map(|s| steps(s)).filter(|s| matches!(s, Step::Evaluate(_))).count();
            let waits = given(&sends, None).concat().iter().filter(|o| matches!(o, Op::Wait(..))).count();
            assert_eq!(waits, 2 * evaluations, "two crossings an evaluation");
        }
    }
    // The check sees a missing wait: for the join, and for the fork.
    let frame = [vec![false, true, false], vec![false]];
    assert!(in_order(&frame, None));
    assert!(!in_order(&frame, Some(Call::WaitJoin)));
    let mut queues = given(&frame, None);
    queues[COMPUTE].remove(0);
    let before = ended_before(&queues, 4).unwrap();
    assert!(!before[1][0], "without its wait the evaluation may start ahead of its inputs");
}

/// Off, a send is what it was: one call with every list, on the graphics queue alone.
#[test]
fn without_an_evaluation_nothing_changes() {
    let queues = given(&[vec![false; 4]], None);
    assert_eq!(queues[GRAPHICS], (0..4).map(Op::List).collect::<Vec<_>>());
    assert!(queues[COMPUTE].is_empty());
}

#[test]
fn a_failed_send_leaves_the_graphics_queue_waiting_for_nothing() {
    for bad in [Call::SignalFork, Call::WaitForkRunSignalJoin] {
        let mut made = Vec::new();
        let result = calls(|call| {
            made.push(call);
            if call == bad { Err(()) } else { Ok(()) }
        });
        assert!(result.is_err() && !made.contains(&Call::WaitJoin), "{made:?}");
    }
}

#[test]
fn layouts_of_the_direct_queue_alone_are_left_and_come_back() {
    use crate::barriers::{LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS};
    for of_every_queue in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS] {
        assert!(!direct_only(of_every_queue));
    }
    let Ok(device) = crate::rr::bench::software_device() else { return };
    let rig = crate::rr::bench::Rig::new(device);
    let some = rig.buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    for layout in [5, 18, 19, 20, 21, 22, 23] {
        assert!(direct_only(layout));
        for (write, to) in [(false, LAYOUT_SHADER_RESOURCE), (true, LAYOUT_UNORDERED_ACCESS)] {
            let [there, back] = crate::barriers::to_every_queue(&some, [u32::MAX, 0, 0, 0, 0, 0], layout, write);
            assert_eq!((there.layout, back.layout), ([layout, to], [to, layout]));
            assert_eq!((there.sync[1], there.access[1]), (back.sync[0], back.access[0]));
        }
    }
}

#[test]
fn times_of_an_evaluation() {
    // As it is built: the graphics queue stands from 10 to 16.1; the next frame's work came at 12.
    let t = times([10.0, 10.1, 16.0, 16.1], 4.0, Some(12.0));
    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} {b}");
    near(t.sent_to_fence, 12.0);
    near(t.to_start, 0.1);
    near(t.own, 5.9);
    near(t.to_graphics, 0.1);
    near(t.beside, 0.0);
    near(t.ready, 4.0);
    // Ready before it started: all of it; after its end, or never: none.
    near(times([10.0, 10.1, 16.0, 16.1], 4.0, Some(3.0)).ready, 5.9);
    near(times([10.0, 10.1, 16.0, 16.1], 4.0, Some(17.0)).ready, 0.0);
    near(times([10.0, 10.1, 16.0, 16.1], 4.0, None).ready, 0.0);
    // Graphics work that did run beside it is seen, at either end.
    near(times([11.0, 10.0, 16.0, 14.5], 4.0, None).beside, 2.5);
}

/// The line's first number is the proof `builds\phase.py` goes by: 0 in the graphics blocks.
#[test]
fn the_line_says_whether_it_acted() {
    let text = line(Ask::Alt, 0, &[(60, "asked for there"), (0, "capture")], 0, &Landed::default(), [0; 3]);
    assert!(text.starts_with("RR queue (LARP_RR_QUEUE=alt): 0 evaluations on the compute queue, 60 on the graphics queue (asked for there 60)"), "{text}");
    let landed = Landed { n: 2, sum: Times { own: 11.5, ..Times::default() }, ready_in: 1, lost: 0 };
    let text = line(Ask::Compute, 59, &[(0, "asked for there"), (1, "feature just made")], 3, &landed, [0; 3]);
    assert!(text.contains(": 59 evaluations on the compute queue, 1 on the graphics queue (feature just made 1), 3 frames by"), "{text}");
    assert!(text.contains("of 2 timed, ms each: own 5.750"), "{text}");
}

/// A filter with a history in Ray Reconstruction's place: `draw` writes its input (as the next
/// frame's first lists write the depth), `filter` reads that and its history, `post` reads what it
/// made. Each frame's result depends on every earlier one.
const SHADERS: &str = "
cbuffer C : register(b0) { uint frame; };
RWByteAddressBuffer Input : register(u0);
RWByteAddressBuffer History : register(u1);
RWByteAddressBuffer Output : register(u2);
RWByteAddressBuffer Picture : register(u3);
[numthreads(64, 1, 1)] void draw(uint3 id : SV_DispatchThreadID) {
    uint x = id.x * 2654435761u + frame * 40503u; [loop] for (uint i = 0; i < 40; i++) x = x * 1664525u + 1013904223u;
    Input.Store(id.x * 4, asuint(float(x >> 12) / 1048576.0f));
}
[numthreads(64, 1, 1)] void filter(uint3 id : SV_DispatchThreadID) {
    float sum = 0; [loop] for (uint i = 0; i < 9; i++) sum += asfloat(Input.Load(((id.x + i * 7) & 0xffff) * 4));
    float old = asfloat(History.Load(id.x * 4)); float now = old * 0.9f + sum / 9 * 0.1f;
    History.Store(id.x * 4, asuint(now)); Output.Store(id.x * 4, asuint(now * 1.7f + old));
}
[numthreads(64, 1, 1)] void post(uint3 id : SV_DispatchThreadID) {
    float p = asfloat(Picture.Load(id.x * 4));
    Picture.Store(id.x * 4, asuint(frac(p * 3.1f + asfloat(Output.Load(id.x * 4)))));
}";

/// 16 frames, sent one behind the other with nothing waited for, through [`steps`] and [`calls`]:
/// the filter on the graphics queue (`aside` false), or on the compute queue where `aside` says so.
/// What `post` and the filter's history hold at the end.
fn pictures(device: &ID3D12Device, aside: impl Fn(u32) -> bool) -> Vec<u8> {
    use windows::core::s;
    const FRAMES: u32 = 16;
    const BYTES: u64 = 4 << 16;
    let rig = crate::rr::bench::Rig::new(device.clone());
    // SAFETY (the whole function): plain D3D12 on objects of its own, which live to the last wait.
    unsafe {
        let compute: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .expect("a queue");
        let uav = |n| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, n);
        let root = crate::host::root_signature_from_params(device, &[crate::host::root_param_constants(0, 1), uav(0), uav(1), uav(2), uav(3)])
            .expect("a root signature");
        let made = |entry| {
            let code = crate::host::compile(SHADERS, entry, s!("cs_5_1")).expect("compiles");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState::<ID3D12PipelineState>(&desc).expect("a pipeline")
        };
        let [draw, filter, post] = [made(s!("draw")), made(s!("filter")), made(s!("post"))];
        let buffers: [ID3D12Resource; 4] = std::array::from_fn(|_| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: BYTES,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut b = None;
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b).expect("a buffer");
            b.expect("a buffer")
        });
        let [fork, join]: [ID3D12Fence; 2] = std::array::from_fn(|_| device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"));
        let mut allocators = Vec::new();
        let mut sent = Vec::new();
        let mut list_of = |kind, pipeline: &ID3D12PipelineState, frame: u32| -> Option<ID3D12CommandList> {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).expect("an allocator");
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, pipeline).expect("a list");
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstant(0, frame, 0);
            for (i, b) in buffers.iter().enumerate() {
                list.SetComputeRootUnorderedAccessView(i as u32 + 1, b.GetGPUVirtualAddress());
            }
            list.Dispatch(1024, 1, 1);
            list.Close().expect("closes");
            allocators.push(allocator);
            Some(list.cast().expect("a list"))
        };
        for frame in 0..FRAMES {
            let on_compute = aside(frame);
            let kind = if on_compute { D3D12_COMMAND_LIST_TYPE_COMPUTE } else { D3D12_COMMAND_LIST_TYPE_DIRECT };
            let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let lists = [list_of(direct, &draw, frame), list_of(kind, &filter, frame), list_of(direct, &post, frame)];
            for step in steps(&[false, on_compute, false]) {
                let value = u64::from(frame) + 1;
                match step {
                    // (One call a list: what one leaves written is there for the next call's.)
                    Step::Graphics(at) => lists[at].iter().for_each(|l| rig.queue.ExecuteCommandLists(std::slice::from_ref(l))),
                    Step::Evaluate(at) => calls(|call| match call {
                        Call::SignalFork => rig.queue.Signal(&fork, value),
                        Call::WaitForkRunSignalJoin => {
                            compute.Wait(&fork, value)?;
                            compute.ExecuteCommandLists(&lists[at.clone()]);
                            compute.Signal(&join, value)
                        }
                        Call::WaitJoin => rig.queue.Wait(&join, value),
                    })
                    .expect("sent"),
                }
            }
            sent.push(lists);
        }
        let back = rig.buffer(2 * BYTES, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        rig.run(|list| {
            list.CopyBufferRegion(&back, 0, &buffers[3], 0, BYTES);
            list.CopyBufferRegion(&back, BYTES, &buffers[1], 0, BYTES);
        });
        let mut at = std::ptr::null_mut();
        back.Map(0, None, Some(&mut at)).expect("maps");
        let bytes = std::slice::from_raw_parts(at.cast::<u8>(), 2 * BYTES as usize).to_vec();
        back.Unmap(0, None);
        bytes
    }
}

/// The same bits from the compute queue and in turns as from the graphics queue, with a real second
/// queue and nothing but the fences to order them (the software adapter; the same for Ray
/// Reconstruction itself on the card: `crate::dlss::overlap_bench`).
#[test]
fn a_filter_with_a_history_gives_the_same_bits_on_either_queue() {
    let device = match crate::rr::bench::software_device() {
        Ok(device) => device,
        Err(e) => return eprintln!("no device on the software adapter ({e}): not checked here"),
    };
    let graphics = pictures(&device, |_| false);
    assert!(graphics.chunks_exact(4).any(|b| b != [0; 4]), "a picture was made");
    assert!(graphics == pictures(&device, |_| true), "every frame on the compute queue");
    assert!(graphics == pictures(&device, |frame| frame / 3 % 2 == 1), "in turns, as `alt`");
}

/// An evaluation's list is known by its mark alone; another compute list, or a graphics one, is not.
#[test]
fn an_evaluations_list_is_told_from_others() {
    let Ok(device) = crate::rr::bench::software_device() else { return };
    let made = |kind| {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).expect("an allocator");
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).expect("a list");
            list.Close().expect("closes");
            list
        }
    };
    let [ours, other, graphics] = [D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT].map(made);
    assert!(note(&ours, 7) && note(&graphics, 8));
    let slot = |list: &ID3D12GraphicsCommandList| slot_of(&list.cast().unwrap());
    assert_eq!([slot(&ours), slot(&other), slot(&graphics)], [Some(7), None, None]);
    assert!(note(&ours, 9));
    assert_eq!(slot(&ours), Some(9), "its next evaluation's");
}
