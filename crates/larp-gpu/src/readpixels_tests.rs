//! Tests of `LARP_READ_PIXELS` (`crate::readpixels`).

use super::*;

#[test]
fn switch_values() {
    let items = parse("441C0B39:5:0x140@0,600,64,32; 9a33a94e:5:0x200@@8,8,16,16;441c0b39:4:0x1020=0x88,0x98,160").expect("three items");
    let first = What::Image { part: [0, 600, 64, 32], before: false };
    assert_eq!(items[0], Item { program: "441c0b39".into(), table: 5, byte: 0x140, what: first });
    assert_eq!(items[1].what, What::Image { part: [8, 8, 16, 16], before: true });
    assert_eq!(items[2].what, What::Words(vec![0x88, 0x98, 0xa0]));
    let buffers = parse("17829ac7:4:0x780#0,0;17829ac7:4:0x780##0x4308,17160").expect("two buffers");
    assert_eq!(buffers[0].what, What::Buffer { part: [0, 0], before: false });
    assert_eq!(buffers[1].what, What::Buffer { part: [17160, 17160], before: true });
    assert_eq!([buffers[0].what.before(), buffers[1].what.before()], [false, true]);
    assert_eq!(parse("rr-hit:0:0@8,8,64,64").expect("what Ray Reconstruction is given")[0].program, RR_HIT);
    assert_eq!(parse(""), Ok(vec![]));
    for bad in [
        "1",
        "441c0b39:5:0x140",
        "441c:5:0x140@0,0,8,8",
        "441c0b3z:5:0x140@0,0,8,8",
        "441c0b39:5:0x141@0,0,8,8",
        "441c0b39:5:0x140@0,0,8",
        "441c0b39:5:0x140@0,0,0,8",
        "441c0b39:5:0x140@0,0,513,8",
        "441c0b39:5:0x140=0x89",
        "441c0b39:5:0x140=",
        "441c0b39:5:0x140:1@0,0,8,8",
        "17829ac7:4:0x780#0",
        "17829ac7:4:0x780#0,262145",
        "17829ac7:4:0x780###0,1",
        "rr-hit:0:0=0",
        "rr-hit:0:0@@0,0,8,8",
        "rr-hit:5:0x40@0,0,8,8",
    ] {
        assert_eq!(parse(bad), Err(bad));
    }
}

#[test]
fn a_buffers_dwords_stay_in_its_view() {
    assert_eq!(dwords_of([0, 0], 137_280), Ok((0, 137_280)));
    assert_eq!(dwords_of([17_160, 8_580], 137_280), Ok((68_640, 34_320)));
    assert_eq!(dwords_of([34_319, 0], 137_280), Ok((137_276, 4)));
    assert_eq!(dwords_of([0, 0], 64 << 20), Ok((0, 1 << 20)), "the whole view is cut");
    for (part, len) in [([34_320, 0], 137_280), ([34_319, 2], 137_280), ([0, 0], 3), ([u32::MAX, 1], 16)] {
        assert!(dwords_of(part, len).is_err(), "{part:?} of {len}");
    }
}

#[test]
fn the_ring_never_covers_a_waiting_record() {
    assert_eq!(place(0, None, 10, 4096), Some(0));
    // Not across the end: from the next round's start, if nothing there waits.
    assert_eq!(place(3584, Some(1024), 1024, 4096), Some(4096));
    assert_eq!(place(3584, Some(512), 1024, 4096), None);
    assert_eq!(place(3584, Some(0), 512, 4096), Some(3584));
    assert_eq!(place(0, None, 4097, 4096), None);
    // Records of any length, the oldest let go when there is no room: never two in one byte.
    let (mut next, mut live, mut seed) = (0u64, VecDeque::<(u64, u64)>::new(), 7u64);
    for _ in 0..10_000 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let len = (seed >> 33) % 3000 + 1;
        let at = loop {
            match place(next, live.front().map(|l| l.0), len, 16384) {
                Some(at) => break at,
                None => drop(live.pop_front().expect("room in an empty ring")),
            }
        };
        let (a, b) = (at % 16384, at % 16384 + len);
        assert!(b <= 16384 && live.iter().all(|&(l, n)| b <= l % 16384 || l % 16384 + n <= a));
        live.push_back((at, len));
        next = at + len.next_multiple_of(HEAD);
    }
}

#[test]
fn the_view_names_level_and_slice() {
    let two = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    let d = |dim: D3D12_UAV_DIMENSION, a, b| {
        let mut d = [0u32; 10];
        (d[1], d[2], d[3]) = (dim.0 as u32, a, b);
        d
    };
    assert_eq!(named(None, two), Some([0, 0, 0]));
    assert_eq!(named(Some(&d(D3D12_UAV_DIMENSION_TEXTURE2D, 2, 0)), two), Some([2, 0, 0]));
    assert_eq!(named(Some(&d(D3D12_UAV_DIMENSION_TEXTURE2DARRAY, 1, 3)), two), Some([1, 3, 0]));
    assert_eq!(named(Some(&d(D3D12_UAV_DIMENSION_TEXTURE3D, 1, 3)), D3D12_RESOURCE_DIMENSION_TEXTURE3D), Some([1, 0, 3]));
    assert_eq!(named(None, D3D12_RESOURCE_DIMENSION_BUFFER), None);
    // The words are the description's own.
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC { ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY, ..Default::default() };
    desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { MipSlice: 4, FirstArraySlice: 5, ArraySize: 1, PlaneSlice: 0 };
    // SAFETY: 40 bytes of plain numbers.
    let words: [u32; 10] = unsafe { std::mem::transmute(desc) };
    assert_eq!(named(Some(&words), two), Some([4, 5, 0]));
}

#[test]
fn a_frame_has_its_records_and_says_what_did_not_run() {
    let items = parse("441c0b39:5:0x140@@0,0,2,2;9a33a94e:5:0x200@0,0,1,1;441c0b39:4:0x1020=0x8").expect("items");
    let image = || Held::Image { row: 2, pitch: 4, rows: 2, about: "a".into() };
    let record = |tag, item, before, held| Record { tag, item, before, at: 0, held };
    let mut waiting: VecDeque<Record> = [
        record(1, 0, true, image()),
        record(2, 0, false, image()),
        record(3, 2, false, Held::Words { at: vec![8], size: 64 }),
        record(4, 1, false, image()),
    ]
    .into();
    // The fourth has not landed: it waits, and its program did not run for this frame.
    let landed = landed_of(&mut waiting, |r| if r.tag == 4 { 0 } else { r.tag });
    assert_eq!((landed.len(), waiting.len(), waiting[0].tag), (3, 1, 4));
    let (lines, files) = frame_of(9, &items, &landed, |r, from, len| match r.item {
        2 => 1.5f32.to_bits().to_le_bytes().to_vec(),
        _ => (from..from + len).map(|k| (k - HEAD as usize) as u8).collect(),
    });
    assert_eq!(
        lines,
        "9 1 441c0b39:5:0x140 before 1 a frame-9-1-441c0b39-140-before-1.bin\n\
         9 1 441c0b39:5:0x140 after 1 a frame-9-1-441c0b39-140-after-1.bin\n\
         9 2 9a33a94e:5:0x200 NOT DISPATCHED\n\
         9 3 441c0b39:4:0x1020 after 1 constants of 64 bytes +0x8=0x3fc00000(1069547520, 1.5)\n"
    );
    // The rows without the bytes between them.
    assert_eq!(files[0], ("frame-9-1-441c0b39-140-before-1.bin".to_owned(), vec![0, 1, 4, 5]));
}

#[test]
fn a_read_view_names_level_and_slice() {
    let two = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    let three = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    // SAFETY: 40 bytes of plain numbers.
    let words = |d: D3D12_SHADER_RESOURCE_VIEW_DESC| -> [u32; 10] { unsafe { std::mem::transmute(d) } };
    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, ..Default::default() };
    d.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: 3, MipLevels: 4, PlaneSlice: 0, ResourceMinLODClamp: 0.0 };
    assert_eq!(named_read(Some(&words(d)), two), Some([3, 0, 0]));
    assert_eq!(named_read(Some(&words(d)), three), None, "a 2D view of a volume");
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: 2, MipLevels: 1, FirstArraySlice: 5, ArraySize: 6, ..Default::default() };
    assert_eq!(named_read(Some(&words(d)), two), Some([2, 5, 0]));
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    assert_eq!(named_read(Some(&words(d)), two), None);
    assert_eq!(named_read(None, two), Some([0, 0, 0]));
    assert_eq!(named_read(None, D3D12_RESOURCE_DIMENSION_BUFFER), None);
}

/// A copy leaves every layout as it was, and asks for none where the layout may be copied from.
#[test]
fn layouts_are_put_back() {
    use crate::barriers::{ACCESS_COPY_SOURCE, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, WHOLE, bracket_known};
    // SAFETY: never called through: the barriers only hold its address.
    let texture = unsafe { std::mem::ManuallyDrop::new(<ID3D12Resource as windows::core::Interface>::from_raw(8 as *mut _)) };
    let of = |layouts: &[([u32; 6], u32)]| bracket_known(&texture, layouts, ACCESS_COPY_SOURCE);
    for free in [crate::barriers::LAYOUT_COMMON, LAYOUT_GENERIC_READ] {
        assert!(of(&[(WHOLE, free)]).0.is_empty(), "layout {free} holds the copy");
    }
    let one = [4, 0, 0, 0, 0, 0];
    let (there, back) = of(&[(one, LAYOUT_SHADER_RESOURCE), ([5, 0, 0, 0, 0, 0], LAYOUT_GENERIC_READ)]);
    assert_eq!((there.len(), back.len()), (1, 1));
    assert_eq!((there[0].sub, there[0].layout), (one, [LAYOUT_SHADER_RESOURCE, 7]));
    assert_eq!((back[0].sub, back[0].layout), (one, [7, LAYOUT_SHADER_RESOURCE]));
}

/// On the card: the part of one level and slice of a written image comes back bit for bit, and the
/// image is again in the layout a dispatch writes it in.
#[test]
fn a_part_of_a_written_image_comes_back() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
    comes_back(device.expect("device"), false);
}

/// The same on the software adapter.
#[test]
fn a_part_comes_back_on_the_software_adapter() {
    comes_back(software(), false);
}

/// The same under the debug layer, which must be silent, and must not be where a layout is named
/// that the image is not in.
#[test]
#[ignore = "turns the debug layer on for the whole process: run by hand, alone (no card)"]
fn the_debug_layer_accepts_the_copies() {
    let mut debug: Option<ID3D12Debug> = None;
    // SAFETY: a plain query and switch, before any device is made.
    unsafe {
        D3D12GetDebugInterface(&mut debug).expect("the debug layer");
        debug.expect("the debug layer").EnableDebugLayer();
    }
    let said = comes_back(software(), false);
    assert!(said.is_empty(), "{said:#?}");
    let said = comes_back(software(), true);
    println!("planted: {said:#?}");
    assert!(!said.is_empty(), "the planted layout was not reported: the silence shows nothing");
}

fn software() -> ID3D12Device {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the software adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("factory");
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("the software adapter");
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).expect("D3D12CreateDevice");
    }
    device.expect("device")
}

/// Copies a part of an image in the layouts of a written and of an only read one; `wrong`: once with a
/// layout it is not in. The errors of the debug layer, where it is on.
fn comes_back(device: ID3D12Device, wrong: bool) -> Vec<String> {
    use crate::barriers::{LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, WHOLE};
    use windows::Win32::Graphics::Dxgi::Common::*;
    let make = |kind, desc: D3D12_RESOURCE_DESC, state| {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("resource");
        made.expect("resource")
    };
    let buffer = |size| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let texture = make(
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 48,
            DepthOrArraySize: 2,
            MipLevels: 2,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let part = part_of(&device, &texture, [1, 1, 0], [5, 7, 9, 3]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((part.sub, part.row, part.footprint.RowPitch), (3, 36, 256));
    assert!(part_of(&device, &texture, [1, 1, 0], [30, 0, 3, 1]).is_err(), "past the level's edge");
    assert!(part_of(&device, &texture, [2, 0, 0], [0, 0, 1, 1]).is_err(), "no such level");
    assert!(part_of(&device, &texture, [0, 2, 0], [0, 0, 1, 1]).is_err(), "no such slice");
    let up = make(D3D12_HEAP_TYPE_UPLOAD, buffer(1 << 16), D3D12_RESOURCE_STATE_GENERIC_READ);
    let back = make(D3D12_HEAP_TYPE_READBACK, buffer(8192), D3D12_RESOURCE_STATE_COPY_DEST);
    // Small integers, and a NaN's bits among them.
    let texel = |x: u32, y: u32| if x == 6 { u32::MAX } else { y * 1000 + x };
    // SAFETY: objects made here; every range inside its resource; the list is waited for.
    unsafe {
        let mut data = std::ptr::null_mut();
        up.Map(0, None, Some(&mut data)).expect("map");
        for (x, y) in (0..24).flat_map(|y| (0..32).map(move |x| (x, y))) {
            *data.cast::<u32>().add((y * 64 + x) as usize) = texel(x, y);
        }
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let whole = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_UINT, Width: 32, Height: 24, Depth: 1, RowPitch: 256 };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&up),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: whole },
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 3 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        let written = crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        list.ResourceBarrier(&[written]);
        // From here on layouts, as the title's textures have them.
        let taken = |from: u32, to: u32| {
            let [mut b, _] = crate::barriers::around(&texture, WHOLE, LAYOUT_COMMON, crate::barriers::ACCESS_COPY_SOURCE);
            (b.sync, b.access, b.layout) = ([b.sync[0]; 2], [b.access[0]; 2], [from, to]);
            crate::barriers::record_textures(&list, &[b]);
        };
        taken(LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS);
        let one = [part.sub, 0, 0, 0, 0, 0];
        copy_part(&list, &texture, &[(one, LAYOUT_UNORDERED_ACCESS)], &part, &back, 512);
        // A second time: the first left the layout as it found it.
        copy_part(&list, &texture, &[(one, LAYOUT_UNORDERED_ACCESS)], &part, &back, 2048);
        // As a program that only reads it finds it: whole in the shaders' layout, twice, then in the
        // one every read may use, where the copy states no layout at all.
        taken(LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE);
        copy_part(&list, &texture, &[(WHOLE, LAYOUT_SHADER_RESOURCE)], &part, &back, 3072);
        copy_part(&list, &texture, &[(WHOLE, if wrong { LAYOUT_UNORDERED_ACCESS } else { LAYOUT_SHADER_RESOURCE })], &part, &back, 4096);
        taken(LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ);
        copy_part(&list, &texture, &[(WHOLE, LAYOUT_GENERIC_READ)], &part, &back, 5120);
        list.Close().expect("close");
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .expect("queue");
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).expect("list"))]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        fence.SetEventOnCompletion(1, Default::default()).expect("wait");
        device.GetDeviceRemovedReason().expect("the device stands");
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).expect("map");
        for at in [512usize, 2048, 3072, 4096, 5120] {
            for (i, j) in (0..3usize).flat_map(|j| (0..9usize).map(move |i| (i, j))) {
                let got = *data.cast::<u8>().add(at + j * 256 + i * 4).cast::<u32>();
                assert_eq!(got, texel(5 + i as u32, 7 + j as u32), "texel {i},{j} of the copy at {at}");
            }
        }
        let Ok(info) = windows::core::Interface::cast::<ID3D12InfoQueue>(&device) else { return Vec::new() };
        (0..info.GetNumStoredMessages())
            .filter_map(|i| {
                let mut len = 0usize;
                let _ = info.GetMessage(i, None, &mut len);
                let mut bytes = vec![0u64; len.div_ceil(8)];
                let m = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
                let bad = info.GetMessage(i, Some(m), &mut len).is_ok()
                    && matches!((*m).Severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION);
                bad.then(|| std::ffi::CStr::from_ptr((*m).pDescription.cast()).to_string_lossy().into_owned())
            })
            .collect()
    }
}
