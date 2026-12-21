use super::*;

fn loads(text: &str) -> Vec<Spec> {
    parse(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

#[test]
fn values_name_loads() {
    for off in ["", "0", " off ", "no", "FALSE"] {
        assert_eq!(parse(off), Ok(Vec::new()), "{off:?}");
    }
    let of = |kind, ms, at, serial| Spec { kind, ms, at, serial };
    assert_eq!(loads("t:4@first"), [of(Kind::One, 4.0, Where::First, false)]);
    assert_eq!(
        loads("S:2.5@rr+serial; t:0@2DC364DF"),
        [of(Kind::Chain, 2.5, Where::Rr, true), of(Kind::One, 0.0, Where::Program("2dc364df".into()), false)]
    );
    // What the port answers with is a value it takes.
    for text in ["t:4@first", "s:2.5@rr+serial;t:0@2dc364df01234567"] {
        assert_eq!(said(&loads(text)), text);
    }
    assert_eq!(said(&[]), "off");
}

/// Must fail: nothing half understood runs.
#[test]
fn values_that_name_no_load_are_refused() {
    for bad in [
        "t", "t:4", "4@first", "x:4@first", "t:@first", "t:4@", "t:4@second", "t:4@2dc364d", "t:4@2dc364df0123456789", "t:-1@first",
        "t:nan@first", "t:21@first", "t:inf@first", "t:4@first;", "t:4@first+parallel", "t:1@rr;t:1@rr;t:1@rr;t:1@rr;t:1@rr", "live",
    ] {
        assert!(parse(bad).is_err(), "{bad:?}");
    }
}

/// With the switch unset (as here) nothing is on and nothing is made, whatever is called; and the
/// port cannot turn it on.
#[test]
fn unset_makes_nothing() {
    if std::env::var_os(SWITCH).is_some() {
        return;
    }
    assert!(!armed() && !live() && !programs());
    frame();
    line();
    let (list, _log) = crate::host::pix_test_support::mock_host_list();
    rr(&list, false);
    rr(&list, true);
    reset(&list);
    assert_eq!(list.ballast.load(Relaxed), 0);
    assert!(figures().is_none());
    let refused = set_live("t:4@first").expect_err("the switch is not there");
    assert!(refused.contains(SWITCH), "{refused}");
    assert!(state().is_none(), "no state, so no pipeline, buffer, list or fence");
    assert!(!live());
}

#[test]
fn no_second_lane_is_refused_with_its_reason() {
    assert_eq!(refusal(true), None);
    let why = refusal(false).expect("refused");
    assert!(why.contains("LARP_ASYNC_COMPUTE=1") && why.contains("LARP_ONE_QUEUE=1"), "{why}");
}

/// A card on which a load of `size` takes `fixed` ms and `each` for one of its size, +-2 %, whose
/// runs land `late` runs after they were sent.
fn sized_on(kind: Kind, asked: f64, fixed: f64, each: f64, late: usize) -> (Sizer, u32) {
    let mut sizer = Sizer::new(kind, asked, None);
    let mut under_way = std::collections::VecDeque::new();
    let mut runs = 0;
    while sizer.state == Sized::Not && runs < 1000 {
        runs += 1;
        under_way.push_back(sizer.size);
        if under_way.len() > late {
            let size = under_way.pop_front().unwrap();
            let noise = 1.0 + 0.02 * f64::from(runs % 3) - 0.02;
            sizer.landed(size, (fixed + each * f64::from(size)) * noise);
        }
    }
    (sizer, runs)
}

#[test]
fn a_load_is_sized_to_the_ms_asked() {
    for (kind, each) in [(Kind::One, 0.0004), (Kind::One, 0.005), (Kind::Chain, 0.0017), (Kind::Chain, 0.01)] {
        for asked in [1.0, 2.0, 4.0, 8.0, 20.0] {
            for late in [0, 2, 5] {
                let (sizer, runs) = sized_on(kind, asked, 0.2, each, late);
                let Sized::Done(ms) = sizer.state else { panic!("{kind:?} {asked} {each}: {sizer:?}") };
                let truly = 0.2 + each * f64::from(sizer.size);
                assert!((truly / asked - 1.0).abs() < ENOUGH, "{kind:?} asked {asked}, is {truly}");
                assert!((ms / truly - 1.0).abs() < 0.03, "what it says it takes is what it takes: {ms} {truly}");
                assert!(runs < 100, "{runs} runs: over two seconds of them");
            }
        }
    }
    // Nothing asked is the cuts and marks alone: no load, nothing to size.
    let none = Sizer::new(Kind::One, 0.0, Some(500));
    assert_eq!((none.size, none.state), (0, Sized::Done(0.0)));
}

/// Must fail: a card so fast, or so slow, that no size gives the ms leaves the load out; it never
/// passes for a sized one. And a run of another size counts for nothing.
#[test]
fn a_load_that_cannot_be_sized_says_so() {
    let (fast, _) = sized_on(Kind::Chain, 20.0, 0.0, 0.0001, 2);
    assert!(matches!(fast.state, Sized::Failed(ms) if ms < 3.0), "{fast:?}");
    let (slow, _) = sized_on(Kind::One, 1.0, 5.0, 0.001, 2);
    assert!(matches!(slow.state, Sized::Failed(ms) if ms > 4.0), "{slow:?}");
    let mut sizer = Sizer::new(Kind::One, 4.0, Some(1000));
    (0..50).for_each(|_| sizer.landed(999, 4.0));
    assert_eq!((sizer.state, sizer.size), (Sized::Not, 1000));
}

const FIRST: u32 = 1;

#[test]
fn each_load_starts_once_a_frame_with_its_part() {
    let specs = loads("t:1@first;t:1@2dc364df;s:1@rr");
    let program = 1 << 1;
    assert_eq!(of_program(&specs, "2dc364df01234567"), program);
    assert_eq!(of_program(&specs, "2dc364de01234567"), 0);
    let mut frame = Frame::default();
    assert_eq!(points(&specs, &mut frame, &[]), []);
    assert_eq!(points(&specs, &mut frame, &[0, 0]), [(0, 0)]);
    assert_eq!(points(&specs, &mut frame, &[0, program, program]), [(1, 1)]);
    assert_eq!(points(&specs, &mut frame, &[program, RR, 0]), [(1, 2)]);
    assert_eq!(points(&specs, &mut frame, &[program, RR, 0]), []);
    // The next frame: all of them in one submission, in its order.
    assert_eq!(points(&specs, &mut Frame::default(), &[RR, program]), [(0, 0), (0, 2), (1, 1)]);
}

/// A list's tag counts only for the loads asked for when it was recorded.
#[test]
fn a_tag_of_other_loads_counts_for_nothing() {
    let tag = tagged(tagged(0, 7, 1 << 1), 7, RR);
    assert_eq!(tag_of(tag, 7), 1 << 1 | RR);
    assert_eq!(tag_of(tag, 8), 0);
    assert_eq!(tag_of(tagged(tag, 8, FIRST), 8), FIRST, "what it held of the others is gone");
}

/// What the two queues were given, as they run it: work of so many ms, a signal, a wait.
#[derive(Clone, Copy, Debug)]
enum Op {
    Work(f64),
    Signal(usize, u64),
    Wait(usize, u64),
}

const BEGAN: usize = 0;
const ENDED: usize = 1;

/// Frames of `parts` ms with a load of `load` ms at the start of each one's part 1, on queues given
/// by [`calls`]. A load beside the graphics queue's work slows it by `share` of the time. The ms
/// until the graphics queue is done; none if the queues wait for each other for ever.
fn run_frames(frames: u64, parts: [f64; 3], load: Option<f64>, serial: bool, share: f64) -> Option<f64> {
    let mut queues: [Vec<Op>; 2] = Default::default();
    for frame in 1..=frames {
        for (i, &ms) in parts.iter().enumerate() {
            if let (1, Some(load)) = (i, load) {
                calls(serial, |call| {
                    match call {
                        Call::GraphicsMarksAndSignals => queues[GRAPHICS].push(Op::Signal(BEGAN, frame)),
                        Call::ComputeWaitsRunsAndSignals => {
                            queues[COMPUTE].extend([Op::Wait(BEGAN, frame), Op::Work(load), Op::Signal(ENDED, frame)]);
                        }
                        Call::GraphicsWaits => queues[GRAPHICS].push(Op::Wait(ENDED, frame)),
                    }
                    Ok::<(), ()>(())
                })
                .unwrap();
            }
            queues[GRAPHICS].push(Op::Work(ms));
        }
    }
    let (mut at, mut left, mut fences, mut now, mut done) = ([0; 2], [0.0; 2], [0; 2], 0.0, 0.0);
    loop {
        // Everything that takes no time.
        let mut moved = true;
        while moved {
            moved = false;
            for q in 0..2 {
                if left[q] > 0.0 {
                    continue;
                }
                let Some(&op) = queues[q].get(at[q]) else { continue };
                match op {
                    Op::Work(ms) => left[q] = ms,
                    Op::Signal(fence, value) => fences[fence] = value,
                    Op::Wait(fence, value) if fences[fence] < value => continue,
                    Op::Wait(..) => {}
                }
                (at[q], moved) = (at[q] + 1, true);
            }
        }
        if left == [0.0; 2] {
            return (at[0] == queues[0].len() && at[1] == queues[1].len()).then_some(done);
        }
        let slow = if left[0] > 0.0 && left[1] > 0.0 { 1.0 / (1.0 - share) } else { 1.0 };
        let step = [left[0] * slow, left[1]].into_iter().filter(|&ms| ms > 0.0).fold(f64::MAX, f64::min);
        now += step;
        if left[0] > 0.0 {
            left[0] = if step >= left[0] * slow { 0.0 } else { left[0] - step / slow };
            done = now;
        }
        if left[1] > 0.0 {
            left[1] = (left[1] - step).max(0.0);
        }
    }
}

/// What the measurement reads, rise of the frame by ms of load, on a made-up card: nothing where
/// the load finds room, its share where it takes some, all of it with the graphics queue waiting
/// (the planted serial case).
#[test]
fn the_rise_says_whether_the_load_ran_beside() {
    let parts = [5.0, 9.0, 4.0];
    let rise = |load: f64, serial, share| {
        let with = run_frames(20, parts, Some(load), serial, share).expect("no queue waits for ever");
        (with - run_frames(20, parts, None, serial, share).unwrap()) / 20.0 / load
    };
    for load in [2.0, 4.0, 8.0] {
        assert!(rise(load, false, 0.0).abs() < 1e-9, "hidden whole");
        assert!((rise(load, false, 0.3) - 0.3).abs() < 1e-6, "{}", rise(load, false, 0.3));
        assert!((rise(load, true, 0.0) - 1.0).abs() < 1e-9, "must fail: waited for, it is in the frame whole");
    }
    // Longer than the frame: the loads pile up, and the graphics queue still waits for none.
    assert!(rise(25.0, false, 0.0).abs() < 1e-9);
}

/// Must fail: after a call that failed none is made that could leave a queue waiting for ever.
#[test]
fn a_failed_call_is_the_last() {
    for bad in [Call::GraphicsMarksAndSignals, Call::ComputeWaitsRunsAndSignals] {
        let mut made = Vec::new();
        let result = calls(true, |call| {
            made.push(call);
            if call == bad { Err(()) } else { Ok(()) }
        });
        assert!(result.is_err() && made.last() == Some(&bad), "{made:?}");
    }
    let mut made = Vec::new();
    calls(false, |call| Ok::<(), ()>(made.push(call))).unwrap();
    assert_eq!(made, [Call::GraphicsMarksAndSignals, Call::ComputeWaitsRunsAndSignals], "nobody waits for a load beside");
}

const HZ: u64 = 1_000_000;

fn run(marked: f64, began: f64, ended: f64, behind: &[f64]) -> Landed {
    let t = |ms: f64| (ms * 1000.0) as u64;
    Landed { marked: t(marked), began: t(began), ended: t(ended), behind: behind.iter().map(|&b| t(b)).collect() }
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

#[test]
fn the_counts_hold_what_the_card_did() {
    let mut load = Load::new(loads("t:4@first").remove(0), Some(900));
    let mut all = Counts::default();
    assert!(load.alone(), "run by itself until it is sized");
    for i in 0..3 {
        load.landed(&run(20.0 * f64::from(i), 20.0 * f64::from(i), 20.0 * f64::from(i) + 4.0, &[]), 900, false, HZ, &mut all);
    }
    assert!(!load.alone() && load.sizer.state == Sized::Done(4.0));
    // Two beside the title's work: the second starts late behind the first, which ran on.
    load.landed(&run(100.0, 100.5, 121.0, &[99.0, 104.0]), 900, true, HZ, &mut all);
    load.landed(&run(120.0, 121.0, 126.0, &[]), 900, true, HZ, &mut all);
    assert_eq!((all.acted, all.sizing, all.spilled, all.behind), (2, 3, 1, 2));
    assert!(near(all.alone_ms, 8.0) && near(all.beside_ms, 25.5) && near(all.lag_ms, 1.5), "{all:?}");
    assert!(near(all.held_up_ms, 22.0), "from the first's sending to the load's end: {all:?}");
    assert_eq!(load.counts, all);
    let text = report("t:4@first", Some(4.0), &Counts { frames: 2, ..load.counts });
    for part in ["acted 2 of 2 frames", "4.00 ms alone", "12.75 ms beside", "0.75 ms after its part", "1 ran on", "held up 11.00 ms a frame at most"] {
        assert!(text.contains(part), "no '{part}' in: {text}");
    }
    assert!(!text.contains("NOT SEEN") && !text.contains("waited for it"));
}

/// Must fail: a part that is never there is said aloud, not left to silence.
#[test]
fn a_part_never_seen_is_said() {
    let mut s = State::default();
    s.loads.push(Load::new(loads("t:4@2dc364df").remove(0), None));
    for _ in 0..60 {
        points(&loads("t:4@2dc364df"), &mut s.frame, &[0, RR]);
        s.frame(true);
    }
    assert_eq!((s.counts.frames, s.counts.unseen, s.counts.acted), (60, 60, 0));
    let figures = s.figures(true);
    let (spec, _, alone, counts) = &figures.loads[0];
    let text = report(spec, *alone, counts);
    assert!(text.contains("acted 0 of 60 frames") && text.contains("NOT SEEN in 60 frames"), "{text}");
    // A frame with no submission of the title's, or with the loads off, is no frame of theirs.
    s.frame(true);
    points(&loads("t:4@2dc364df"), &mut s.frame, &[0]);
    s.frame(false);
    assert_eq!(s.counts.frames, 60);
}

/// Must fail: with Ray Reconstruction on the compute queue itself no load starts beside it, and the
/// line says why; a load with another part is none the wiser.
#[test]
fn ray_reconstruction_on_the_compute_queue_leaves_its_load_out() {
    let mut s = State::default();
    s.loads = loads("s:4@rr;t:4@first").into_iter().map(|spec| Load::new(spec, None)).collect();
    points(&loads("s:4@rr;t:4@first"), &mut s.frame, &[0]);
    s.rr_aside();
    s.frame(true);
    let [rr, first] = &s.loads[..] else { panic!() };
    assert_eq!([rr, first].map(|l| (l.counts.unseen, l.counts.aside)), [(1, 1), (0, 0)]);
    assert_eq!((s.counts.unseen, s.counts.aside), (1, 1));
    let text = report("s:4@rr", None, &rr.counts);
    assert!(text.contains("acted 0 of 1 frames") && text.contains("1 with Ray Reconstruction on the compute queue itself"), "{text}");
}

/// On the software device, with lists and buffers as a run makes them: a load's lists are recorded,
/// run in the order of [`calls`], leave their three times and write the load's buffer alone.
#[test]
fn a_load_runs_on_the_software_device() {
    use windows::Win32::Graphics::Direct3D12::*;
    let Ok(device) = crate::rr::bench::software_device() else { return };
    let bench = crate::rr::bench::Rig::new(device.clone());
    let buffer = |heap, state, size| bench.buffer(size, heap, state);
    // SAFETY: plain creation; every list is waited for before its objects go.
    unsafe {
        let queue = |kind| -> ID3D12CommandQueue {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).expect("a queue")
        };
        let queues = [queue(D3D12_COMMAND_LIST_TYPE_DIRECT), queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)];
        let hz = queues[COMPUTE].GetTimestampFrequency().expect("a clock");
        let mut rig = Rig::new(&device, buffer_of_the_load(&device), hz).expect("the pipeline");
        let mut slot = Slot::new(&device, buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 24)).expect("its lists");
        for (kind, size, serial) in [(Kind::Chain, 0, false), (Kind::Chain, 3, false), (Kind::One, 1, true)] {
            slot.record(&rig, kind, size).expect("records");
            rig.value += 1;
            let value = rig.value;
            calls(serial, |call| match call {
                Call::GraphicsMarksAndSignals => {
                    queues[GRAPHICS].ExecuteCommandLists(&[Some(slot.mark.cast()?)]);
                    queues[GRAPHICS].Signal(&rig.began, value)
                }
                Call::ComputeWaitsRunsAndSignals => {
                    queues[COMPUTE].Wait(&rig.began, value)?;
                    queues[COMPUTE].ExecuteCommandLists(&[Some(slot.load.cast()?)]);
                    queues[COMPUTE].Signal(&rig.ended, value)
                }
                Call::GraphicsWaits => queues[GRAPHICS].Wait(&rig.ended, value),
            })
            .expect("sent");
            slot.sent = Some((value, true));
            assert!(slot.over(value - 1).is_none(), "not over before its end is signalled");
            let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while rig.ended.GetCompletedValue() < value {
                assert!(std::time::Instant::now() < until, "the load did not run");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let (run, sized) = slot.over(value).expect("over");
            assert!(sized && slot.sent.is_none());
            assert!(run.ended >= run.began && run.began > 0 && run.marked > 0, "{run:?}");
            assert!(size == 0 || run.ended > run.began, "{kind:?} {size} took no time: {run:?}");
        }
        assert!(device.GetDeviceRemovedReason().is_ok());
    }
}

/// [`Rig::words`] as `Host::uav_buffer` makes it.
fn buffer_of_the_load(device: &ID3D12Device) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: WORDS,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }
        .expect("a buffer");
    made.expect("a buffer")
}
