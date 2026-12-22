//! `front`'s tests that need no card: the stream as it is recorded, who records it, what keeps the
//! copy queue and the compute queue behind it, and the switches.

use super::*;

/// A resource by number: only its address is looked at.
fn of(n: usize) -> Of {
    Of(n as *mut c_void)
}

#[derive(Default)]
struct Notes(Vec<String>);

impl Sink for Notes {
    fn moves(&mut self, moves: &[(Of, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)]) {
        let name = |s: D3D12_RESOURCE_STATES| match s {
            D3D12_RESOURCE_STATE_COPY_DEST => "dest",
            D3D12_RESOURCE_STATE_COPY_SOURCE => "source",
            D3D12_RESOURCE_STATE_COMMON => "common",
            _ => "read",
        };
        let moves: Vec<String> =
            moves.iter().map(|(r, from, to)| format!("{}:{}>{}", r.0 as usize, name(*from), name(*to))).collect();
        self.0.push(format!("moves {}", moves.join(" ")));
    }

    fn copy(&mut self, copy: &Cmd) {
        self.0.push(match *copy {
            Cmd::Level { into, level, from, .. } => format!("level {}.{level} from {}", into.0 as usize, from.0 as usize),
            Cmd::Card { into, level, from, source } => {
                format!("card {}.{level} from {}.{source}", into.0 as usize, from.0 as usize)
            }
            Cmd::Bytes { into, at, from, offset, len } => {
                format!("bytes {}+{at} from {}+{offset} len {len}", into.0 as usize, from.0 as usize)
            }
            Cmd::Move(..) | Cmd::Again | Cmd::Part => unreachable!("no copy"),
        });
    }

    fn again(&mut self) -> windows::core::Result<()> {
        self.0.push("again".into());
        Ok(())
    }
}

fn recorded(cmds: &[Cmd]) -> Vec<String> {
    let mut notes = Notes::default();
    record(cmds, &mut notes).expect("recorded");
    notes.0
}

fn level(into: usize, level: u32) -> Cmd {
    Cmd::Level { into: of(into), level, from: of(90), at: Default::default() }
}

fn bytes(into: usize, at: u64, len: u64) -> Cmd {
    Cmd::Bytes { into: of(into), at, from: of(91), offset: at, len }
}

const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
const DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;

/// Two drains and the buffer uploads in one stream: moves next to each other are one call, but not
/// those of two drains (a texture may be in both); each buffer is taken back once, at the end.
#[test]
fn a_stream_is_recorded_in_order_and_leaves_its_buffers_common() {
    let cmds = [
        Cmd::Move(of(1), READ, DEST),
        Cmd::Move(of(2), READ, DEST),
        level(1, 0),
        level(2, 3),
        Cmd::Move(of(1), DEST, READ),
        Cmd::Move(of(2), DEST, READ),
        Cmd::Part,
        Cmd::Move(of(1), READ, DEST),
        level(1, 1),
        Cmd::Move(of(1), DEST, READ),
        Cmd::Part,
        bytes(7, 0, 16),
        bytes(8, 0, 4),
        Cmd::Again,
        bytes(7, 8, 4),
    ];
    assert_eq!(
        recorded(&cmds),
        [
            "moves 1:read>dest 2:read>dest",
            "level 1.0 from 90",
            "level 2.3 from 90",
            "moves 1:dest>read 2:dest>read",
            "moves 1:read>dest",
            "level 1.1 from 90",
            "moves 1:dest>read",
            "bytes 7+0 from 91+0 len 16",
            "bytes 8+0 from 91+0 len 4",
            "again",
            "bytes 7+8 from 91+8 len 4",
            "moves 7:dest>common 8:dest>common",
        ]
    );
    assert!(recorded(&[]).is_empty());
}

/// Cut anywhere into lists, the parts record what the whole does, but for the buffers taken back at
/// each list's end; no part has more copies than asked, and none is lost.
#[test]
fn a_long_stream_is_cut_between_copies() {
    let cmds: Vec<Cmd> = (0..10usize)
        .flat_map(|t| [Cmd::Move(of(t + 1), READ, DEST), level(t + 1, 0), level(t + 1, 1), Cmd::Move(of(t + 1), DEST, READ)])
        .collect();
    let whole = recorded(&cmds);
    let (mut rest, mut parts, mut lists) = (cmds.as_slice(), Vec::new(), 0);
    while !rest.is_empty() {
        let (head, tail) = rest.split_at(cut(rest, 3));
        assert!(!head.is_empty());
        assert!(head.iter().filter(|c| is_copy(c)).count() <= 3);
        parts.extend(recorded(head));
        (rest, lists) = (tail, lists + 1);
    }
    assert_eq!(lists, 7, "20 copies, 3 a list");
    let copies = |notes: &[String]| notes.iter().filter(|n| n.starts_with("level")).cloned().collect::<Vec<_>>();
    assert_eq!(copies(&parts), copies(&whole));
    let moves = |notes: &[String]| {
        notes.iter().filter_map(|n| n.strip_prefix("moves ")).flat_map(|m| m.split(' ').map(String::from)).collect::<Vec<_>>()
    };
    assert_eq!(moves(&parts), moves(&whole));
}

/// A job is done once, by whoever takes it first: the submitting thread itself where no helper has.
/// One that fails, or panics, says so to the one who waits.
#[test]
fn a_job_is_recorded_once_by_whoever_takes_it() {
    let ran = Arc::new(AtomicU64::new(0));
    let count = |ran: &Arc<AtomicU64>| {
        let ran = ran.clone();
        move || {
            ran.fetch_add(1, Relaxed);
            Ok(())
        }
    };
    let alone = Job::new(count(&ran));
    assert!(alone.run(), "nobody had begun it");
    assert!(!alone.run());
    assert!(alone.wait().is_ok());
    assert_eq!(ran.load(Relaxed), 1);

    let jobs: Vec<_> = (0..64).map(|_| Job::new(count(&ran))).collect();
    for job in &jobs {
        give(job.clone());
    }
    for job in jobs.iter().rev() {
        job.run();
    }
    assert!(jobs.iter().all(|job| job.wait().is_ok()));
    assert_eq!(ran.load(Relaxed), 65, "each once, the helpers' and ours together");

    let handed = Job::new(count(&ran));
    give(handed.clone());
    assert!(handed.wait().is_ok(), "a helper records what the submitting thread leaves");

    let failed = Job::new(|| Err(windows::Win32::Foundation::E_FAIL.into()));
    give(failed.clone());
    assert_eq!(failed.wait().unwrap_err().code(), windows::Win32::Foundation::E_FAIL);
    let broken = Job::new(|| panic!("a test's"));
    broken.run();
    assert_eq!(broken.wait().unwrap_err().code(), windows::Win32::Foundation::E_UNEXPECTED);
}

fn spans(of: &[(usize, u64, u64)]) -> FastMap<usize, Spans> {
    let mut all: FastMap<usize, Spans> = FastMap::default();
    for &(buffer, from, to) in of {
        all.entry(buffer).or_default().add(from, to, &mut Vec::new());
    }
    all
}

/// A copy of the copy queue's goes behind the newest submission in the air that writes one of its
/// bytes; not behind one the card has run, nor for bytes next to them.
#[test]
fn copies_go_behind_the_uploads_they_would_overtake() {
    let mut f = Folded::default();
    f.sent(10, 0, spans(&[(1, 0, 100), (2, 50, 60)]));
    f.sent(12, 1, spans(&[(1, 200, 300)]));
    let meets = |f: &Folded, b: usize, from: u64, to: u64| f.meets([(b, from, to)].into_iter());
    assert_eq!(meets(&f, 1, 90, 110), Some(10));
    assert_eq!(meets(&f, 1, 90, 210), Some(12), "the newest");
    assert_eq!(meets(&f, 1, 100, 200), None, "between them");
    assert_eq!(meets(&f, 2, 0, 50), None);
    assert_eq!(meets(&f, 3, 0, 1000), None);
    f.landed(9);
    assert_eq!(f.flights.len(), 2);
    f.landed(11);
    assert_eq!(meets(&f, 1, 0, 100), None, "run");
    assert_eq!(meets(&f, 1, 299, 300), Some(12));
    f.landed(12);
    assert!(f.flights.is_empty());
}

/// Uploads that made the compute queue wait stay on the copy queue for a while, by their
/// submission's place in the frame; the others go on.
#[test]
fn uploads_that_hold_compute_go_back_to_the_copy_queue_for_a_while() {
    let mut f = Folded::default();
    assert_eq!([f.place(5), f.place(5), f.place(5)], [0, 1, 2]);
    assert_eq!(f.place(6), 0, "a new frame");
    f.sent(20, 2, spans(&[(1, 0, 4)]));
    f.held_compute(6);
    assert!(f.keeps(2, 7) && f.keeps(2, 5 + KEPT_FRAMES));
    assert!(!f.keeps(2, 6 + KEPT_FRAMES));
    assert!(!f.keeps(1, 7) && !f.keeps(3, 7), "the other places");
    for _ in 0..2 * PLACES {
        f.place(8);
    }
    assert_eq!(f.place(8), PLACES - 1, "the last place is all the later ones'");
}

#[test]
fn upload_prelude_reads_its_values() {
    assert_eq!(uploads_kb(None), Ok(0));
    for off in ["", "0", " 0 "] {
        assert_eq!(uploads_kb(Some(off)), Ok(0), "{off:?}");
    }
    assert_eq!(uploads_kb(Some("1")), Ok(UPLOADS_KB_DEFAULT));
    assert_eq!(uploads_kb(Some("2048")), Ok(2048));
    for bad in ["on", "-1", "65537", "1.5"] {
        assert!(uploads_kb(Some(bad)).is_err(), "{bad}");
    }
}

/// The switches as this test's thread reads them.
fn switches(textures: Option<&str>, uploads: Option<&str>) {
    larp_core::switch::set_override(TEXTURES, textures);
    larp_core::switch::set_override(UPLOADS, uploads);
}

/// Off as delivered: nothing goes into the front, so every send is as before. On: textures for any
/// submission; buffer uploads for a graphics one that is not waited for, up to the cap.
#[test]
fn each_switch_opens_its_own_part() {
    use crate::queues::{COMPUTE, GRAPHICS};
    switches(None, None);
    let front = Front::begin(GRAPHICS, true, false);
    assert!(!front.textures());
    assert!(!front.carries(1));

    switches(Some("1"), None);
    for (queue, late) in [(GRAPHICS, true), (GRAPHICS, false), (COMPUTE, true)] {
        let front = Front::begin(queue, late, false);
        assert!(front.textures());
        assert!(!front.carries(1));
    }

    switches(None, Some("4"));
    let front = Front::begin(GRAPHICS, true, false);
    assert!(!front.textures());
    assert_eq!(front.cap, 4096, "the batched copies are on as delivered");
    assert!(front.carries(4096) && !front.carries(4097) && !front.carries(0));
    assert!(!Front::begin(COMPUTE, true, false).carries(1));
    assert!(!Front::begin(GRAPHICS, false, false).carries(1), "waited for: as before");
    assert!(!Front::begin(GRAPHICS, true, true).carries(1), "no list behind them: beside the graphics queue");
}

/// The lines: none while neither switch did anything; the uploads' one as soon as its switch is on,
/// so that a run that folds nothing shows it.
#[test]
fn the_lines_say_what_was_done() {
    let mut c = [0u64; N];
    assert!(said(&c, 0, 10.0, (false, 0), 5, 100).is_empty());
    let idle = said(&c, 0, 10.0, (false, 512), 80, 2_000);
    assert_eq!(idle.len(), 1);
    assert!(idle[0].contains("calls_folded=0.0") && idle[0].contains("copy_signals=8.0") && idle[0].contains("copy_wait_us=200"));
    for (what, n) in [(DRAINS, 30), (COPIES, 1200), (LISTS, 40), (HELPED, 30), (TAKEN, 29), (OWN_CALLS, 1), (WAITED_NS, 5_000_000)] {
        c[what] = n;
    }
    let on = said(&c, 700_000, 10.0, (true, 0), 80, 2_000);
    assert_eq!(on.len(), 1);
    for part in [
        "LARP_TEX_DRAIN_IN_PRELUDE=1",
        "texture drains joined into preludes 3.0",
        "120 copies in 4.0 lists, 3.0 of them recorded by the helpers",
        "2.9 calls took them along, 0.1 calls of their own",
        "waited 0.500 ms, at most 0.70",
    ] {
        assert!(on[0].contains(part), "{part}: {}", on[0]);
    }
}

/// A device of the software adapter: no card.
fn software() -> ID3D12Device {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the software adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("factory");
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("the software adapter");
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).expect("D3D12CreateDevice");
    }
    device.expect("device")
}

/// The stream on real lists (the software adapter's), recorded by the helpers and sent in one call
/// ahead of a list that reads what it wrote: a texture written and at rest, then written again by a
/// second drain and read by a copy of the card's; a buffer whose second run overlaps its first.
#[test]
fn a_stream_and_its_reader_run_in_one_call() {
    let device = software();
    const PITCH: usize = 256;
    const SIDE: u32 = 64;
    const TEXELS: usize = PITCH * SIDE as usize;
    let make = |kind, texture: bool, size: u64, state| {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: if texture { D3D12_RESOURCE_DIMENSION_TEXTURE2D } else { D3D12_RESOURCE_DIMENSION_BUFFER },
            Width: size,
            Height: if texture { SIDE } else { 1 },
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: if texture { DXGI_FORMAT_R32_UINT } else { DXGI_FORMAT_UNKNOWN },
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: if texture { D3D12_TEXTURE_LAYOUT_UNKNOWN } else { D3D12_TEXTURE_LAYOUT_ROW_MAJOR },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("resource");
        made.expect("resource")
    };
    let common = D3D12_RESOURCE_STATE_COMMON;
    let texture = |state| make(D3D12_HEAP_TYPE_DEFAULT, true, u64::from(SIDE), state);
    let (one, two) = (texture(DEST), texture(DEST));
    let buffer = make(D3D12_HEAP_TYPE_DEFAULT, false, 4096, common);
    let up = make(D3D12_HEAP_TYPE_UPLOAD, false, 3 * TEXELS as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
    let back = make(D3D12_HEAP_TYPE_READBACK, false, 3 * TEXELS as u64, DEST);
    let footprint = |offset: usize| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset as u64,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R32_UINT,
            Width: SIDE,
            Height: SIDE,
            Depth: 1,
            RowPitch: PITCH as u32,
        },
    };
    // The word at each place of the upload buffer.
    let word = |at: usize| (at as u32 / 4).wrapping_mul(2_654_435_761) ^ 0x5a5a;
    // SAFETY: the upload buffer's own memory, mapped for its life.
    unsafe {
        let mut data = std::ptr::null_mut();
        up.Map(0, None, Some(&mut data)).expect("map");
        for at in (0..3 * TEXELS).step_by(4) {
            *data.cast::<u8>().add(at).cast::<u32>() = word(at);
        }
    }
    let (t1, t2, b, u) = (Of::new(&one), Of::new(&two), Of::new(&buffer), Of::new(&up));
    let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let bytes = |at, offset, len| Cmd::Bytes { into: b, at, from: u, offset, len };
    let cmds = vec![
        Cmd::Level { into: t1, level: 0, from: u, at: footprint(0) },
        Cmd::Move(t1, DEST, READ),
        Cmd::Part,
        Cmd::Move(t1, READ, DEST),
        Cmd::Level { into: t1, level: 0, from: u, at: footprint(TEXELS) },
        Cmd::Move(t1, DEST, copy_source),
        Cmd::Card { into: t2, level: 0, from: t1, source: 0 },
        Cmd::Move(t1, copy_source, READ),
        Cmd::Move(t2, DEST, READ),
        Cmd::Part,
        bytes(0, 0, 4096),
        Cmd::Again,
        bytes(1024, 8192, 512),
        bytes(3072, 16384, 1024),
    ];
    // SAFETY: objects made here, alive until the fence is waited for; one thread a list at a time.
    unsafe {
        let mut allocators: Vec<ID3D12CommandAllocator> = Vec::new();
        let mut list = || -> ID3D12GraphicsCommandList {
            let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("list");
            allocators.push(allocator);
            list
        };
        // Cut as a burst is, two copies a list.
        let (mut rest, mut jobs) = (cmds.as_slice(), Vec::new());
        while !rest.is_empty() {
            let (head, tail) = rest.split_at(cut(rest, 2));
            let (into, part) = (list(), head.to_vec());
            let recorded = into.clone();
            let job = Job::new(move || record_list(&recorded, &part, true));
            give(job.clone());
            jobs.push((into, job));
            rest = tail;
        }
        assert_eq!(jobs.len(), 3);
        let mut lists = Armed { jobs, uploads: false, drained: false }.join();
        let reader = list();
        for (texture, offset) in [(&one, 0), (&two, TEXELS)] {
            reader.ResourceBarrier(&[transition(texture, READ, copy_source)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint(offset) },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            reader.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        // (The stream left the buffer in the common state: a barrier from any other is an error.)
        reader.ResourceBarrier(&[transition(&buffer, common, copy_source)]);
        reader.CopyBufferRegion(&back, 2 * TEXELS as u64, &buffer, 0, 4096);
        reader.Close().expect("the reader's list");
        lists.push(Some(reader.cast().expect("list")));
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .expect("queue");
        queue.ExecuteCommandLists(&lists);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        fence.SetEventOnCompletion(1, Default::default()).expect("wait");
        device.GetDeviceRemovedReason().expect("the device stands");
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).expect("map");
        let got = |at: usize| *data.cast::<u8>().add(at).cast::<u32>();
        for at in (0..TEXELS).step_by(4) {
            assert_eq!(got(at), word(TEXELS + at), "the texture at {at}: its second drain's");
            assert_eq!(got(TEXELS + at), word(TEXELS + at), "the copy on the card at {at}");
        }
        for at in (0..4096usize).step_by(4) {
            let from = match at {
                1024..1536 => 8192 + at - 1024,
                3072.. => 16384 + at - 3072,
                _ => at,
            };
            assert_eq!(got(2 * TEXELS + at), word(from), "the buffer at {at}");
        }
    }
}
