//! Tests of `LARP_FINITE_COUNT` and `LARP_RR_FINITE` (`crate::rr::finite`), the passes on the software
//! adapter.

use super::*;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::Interface;

const NAN: u16 = 0x7e00;
const SIGNALLING: u16 = 0x7c01;
const INF: u16 = 0x7c00;
const MINUS_INF: u16 = 0xfc00;
const ONE: u16 = 0x3c00;
const MINUS_ONE: u16 = 0xbc00;
const MINUS_ZERO: u16 = 0x8000;
const LEAST: u16 = 0x0001;
const MOST: u16 = 0x7bff;

#[test]
fn switch_values() {
    for off in [None, Some(""), Some("0"), Some(" off "), Some("FALSE"), Some("no")] {
        assert_eq!(parse(off), Ok(None), "{off:?}");
    }
    for on in ["1", "on", "rr", " 1 ", "1;", "RR"] {
        assert_eq!(parse(Some(on)), Ok(Some(vec![])), "{on}");
    }
    let items = parse(Some("34FB51B8:5:0x140; 1 ;2dc364dfaabbccdd:4:64")).unwrap().unwrap();
    assert_eq!(items[0], Item { program: "34fb51b8".into(), table: 5, byte: 0x140, name: "34fb51b8:5:0x140".into() });
    assert_eq!((items.len(), items[1].table, items[1].byte), (2, 4, 64));
    for bad in ["2", "34fb51b8", "34fb51b8:5", "34fb:5:0x140", "34fb51b8:5:0x141", "34fb51b8:5:0x140@0,0,8,8", "rr-hit:0:0", "34fb51b8:5:0x140:1"] {
        assert_eq!(parse(Some(bad)), Err(bad));
    }
}

/// Off (the test process has neither switch): no program's image is looked for, the guard's work is
/// not begun, and neither the passes nor their buffer is made.
#[test]
fn off_records_and_makes_nothing() {
    if std::env::var_os(COUNT).is_some() || std::env::var_os(GUARD).is_some() {
        return;
    }
    assert!(!on() && counted().is_none() && !guards());
    assert!(of("34fb51b8a0312e82").next().is_none());
    assert_eq!(guard_if(guards(), || -> Result<(), String> { panic!("the guard's work with the switch off") }), None);
    assert!(KIT.get().is_none());
    // On, the same call does it; and what it cannot do leaves the title's image.
    assert_eq!(guard_if(true, || Ok(7)), Some(7));
    assert_eq!(guard_if(true, || Err::<(), _>("no".to_owned())), None);
}

#[test]
fn the_view_names_what_is_counted() {
    let two = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    let three = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let uav = |d: D3D12_UNORDERED_ACCESS_VIEW_DESC| -> [u32; 10] {
        // SAFETY: 40 bytes of plain numbers.
        unsafe { std::mem::transmute(d) }
    };
    let srv = |d: D3D12_SHADER_RESOURCE_VIEW_DESC| -> [u32; 10] {
        // SAFETY: as above.
        unsafe { std::mem::transmute(d) }
    };
    let part = |volume, level, first, count| Some(Part { volume, level, first, count });
    assert_eq!(part_of(None, true, two, 3, 4), part(false, 0, 0, 4));
    assert_eq!(part_of(None, true, D3D12_RESOURCE_DIMENSION_BUFFER, 1, 1), None);

    let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC { ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY, ..Default::default() };
    d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { MipSlice: 1, FirstArraySlice: 2, ArraySize: u32::MAX, PlaneSlice: 0 };
    let array = part_of(Some(&uav(d)), true, two, 3, 6).unwrap();
    assert_eq!(Some(array), part(false, 1, 2, 4));
    assert_eq!(subresources(array, 3).collect::<Vec<_>>(), [7, 10, 13, 16]);
    assert_eq!(part_of(Some(&uav(d)), true, two, 1, 6), None, "no such level");
    assert_eq!(part_of(Some(&uav(d)), true, three, 3, 6), None, "a 2D view of a volume");
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
    d.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 1, FirstWSlice: 1, WSize: u32::MAX };
    let volume = part_of(Some(&uav(d)), true, three, 3, 8).unwrap();
    assert_eq!(Some(volume), part(true, 1, 1, 3));
    assert_eq!(subresources(volume, 3).collect::<Vec<_>>(), [1]);

    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY, ..Default::default() };
    d.Anonymous.Texture2DArray =
        D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: 2, MipLevels: 1, FirstArraySlice: 5, ArraySize: 1, ..Default::default() };
    assert_eq!(part_of(Some(&srv(d)), false, two, 3, 6), part(false, 2, 5, 1));
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: 1, MipLevels: 2, ..Default::default() };
    assert_eq!(part_of(Some(&srv(d)), false, two, 3, 6), part(false, 1, 0, 1));
}

#[test]
fn an_image_is_read_as_numbers_with_a_point() {
    let read = |own, view| read_as(own, view, &[]).map(|f| f.0);
    assert_eq!(read(10, 0), Ok(10));
    assert_eq!(read(9, 0), Ok(10), "typeless RGBA16");
    assert_eq!(read(9, 13), Ok(13), "as its view names it");
    assert_eq!(read(39, 0), Ok(41));
    assert_eq!(read(39, 41), Ok(41));
    assert_eq!(read(19, 0), Ok(21), "the depth of depth and stencil");
    assert_eq!(read(26, 42), Ok(26), "a typed texture keeps its own");
    assert_eq!(read_as(42, 26, &[26]).map(|f| f.0), Ok(26), "but for a cast it was made for");
    for (own, view) in [(42, 0), (39, 42), (40, 0), (12, 0), (70, 0)] {
        assert!(read(own, view).is_err(), "{own} viewed as {view}");
    }
    assert!(copy_holds(DXGI_FORMAT_R16G16B16A16_FLOAT) && copy_holds(DXGI_FORMAT_R11G11B10_FLOAT));
    assert!(!copy_holds(DXGI_FORMAT_R32G32B32A32_FLOAT));
}

#[test]
fn a_line_says_what_was_found() {
    let mut t = Tally::new();
    let size = [3440, 1440, 1];
    t.add(Some("all in"), "rr colour", size, 11, [100, 0, 0, 0, 0, 40, 0, 0]);
    t.add(Some("ground"), "rr colour", size, 13, [100, 5, 3, 1, 2, 60, 0, 0]);
    t.add(Some("ground"), "rr colour", size, 12, [100, 9, 3, 1, 1, 80, 0, 0]);
    t.add(Some("ground"), "34fb51b8:5:0x140", [8, 8, 4], 12, [256, 0, 0, 0, 0, 0, 0, 0]);
    t.add(Some("ground"), "rr colour", size, 14, [0; DWORDS]);
    assert!(t.due(Duration::from_secs(3600)).is_empty(), "not yet");
    assert_eq!(
        t.lines(1.0),
        [
            "finite: [all in] 1.0 s: rr colour 3440x1440, 1 passes: not finite 0, negative 0, zero 40 a pass, FIRST NOT FINITE at present 12",
            "finite: [ground] 1.0 s: rr colour 3440x1440, 2 passes: not finite 14 (worst 9, NaN 6, fourth channel alone 2), negative 3 (worst 2), \
             zero 70 a pass, FIRST NOT FINITE at present 12 | 34fb51b8:5:0x140 8x8x4, 1 passes: not finite 0, negative 0, zero 0 a pass",
            "finite: 1 passes whose list did not run, 0 not recorded (no room)",
        ]
    );
    // The sums start anew; the first present stays the run's.
    t.add(None, "rr colour", size, 40, [100, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        t.due(Duration::ZERO)[0].split_once(": ").unwrap().1.split_once(" s: ").unwrap().1,
        "rr colour 3440x1440, 1 passes: not finite 0, negative 0, zero 0 a pass, FIRST NOT FINITE at present 12"
    );
}

struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    /// (the last to go: the device is released in this test's turn)
    _turn: std::sync::MutexGuard<'static, ()>,
}

/// One test at a time: the software adapter's own threads crash at times (an access violation inside
/// `d3d10warp.dll`, 1 run in 4 under a debugger) while several tests make and release devices on it.
fn rig() -> Rig {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = held(&TURN);
    // SAFETY: plain device creation on the software adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("factory");
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().expect("the software adapter");
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).expect("a device");
        let device = device.expect("a device");
        let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("a queue");
        Rig { device, queue, _turn: turn }
    }
}

fn transition(resource: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    crate::host::transition(resource, before, after)
}

const PITCH: u32 = 512;

impl Rig {
    fn made(&self, kind: D3D12_HEAP_TYPE, desc: D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut made = None;
        // SAFETY: plain creation.
        unsafe { self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("a resource");
        made.expect("a resource")
    }

    fn buffer(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        self.made(kind, desc, state)
    }

    fn texture(&self, volume: bool, [w, h, layers]: [u32; 3], levels: u16, format: DXGI_FORMAT, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: if volume { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: layers as u16,
            MipLevels: levels,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        self.made(D3D12_HEAP_TYPE_DEFAULT, desc, state)
    }

    fn run(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: a list and fence of this call's own, waited for (no event: returns once the value is reached).
        unsafe {
            let alloc: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let list: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("a list");
            record(&list);
            list.Close().expect("the list closes");
            self.queue.ExecuteCommandLists(&[Some(list.cast().expect("a list"))]);
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            self.queue.Signal(&fence, 1).expect("a signal");
            fence.SetEventOnCompletion(1, Default::default()).expect("the wait");
            self.device.GetDeviceRemovedReason().expect("the device stands");
        }
    }

    fn place(&self, buffer: &ID3D12Resource, offset: u64, format: DXGI_FORMAT, [w, h, d]: [u32; 3]) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the recording; the resource outlives the list.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: w, Height: h, Depth: d, RowPitch: PITCH },
                },
            },
        }
    }

    fn whole(&self, texture: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        }
    }

    /// A texture whose subresources hold `parts` (each: its number, its size, its texels' dwords in
    /// order, `dwords` a texel), in a layout shaders read.
    fn filled(&self, volume: bool, size: [u32; 3], levels: u16, format: DXGI_FORMAT, dwords: usize, parts: &[(u32, [u32; 3], Vec<u32>)]) -> ID3D12Resource {
        let texture = self.texture(volume, size, levels, format, D3D12_RESOURCE_STATE_COPY_DEST);
        let ups: Vec<_> = parts
            .iter()
            .map(|(_, [w, h, d], texels)| {
                let up = self.buffer(D3D12_HEAP_TYPE_UPLOAD, u64::from(PITCH * h * d), D3D12_RESOURCE_STATE_GENERIC_READ);
                // SAFETY: the buffer's own mapped bytes, written within its size.
                unsafe {
                    let mut at = std::ptr::null_mut();
                    up.Map(0, None, Some(&mut at)).expect("mapped");
                    for (row, texels) in texels.chunks_exact(*w as usize * dwords).enumerate() {
                        let to = at.cast::<u8>().add(row * PITCH as usize).cast::<u32>();
                        to.copy_from_nonoverlapping(texels.as_ptr(), texels.len());
                    }
                    up.Unmap(0, None);
                }
                up
            })
            .collect();
        self.run(|list| {
            for ((sub, size, _), up) in parts.iter().zip(&ups) {
                // SAFETY: an open list, live resources, places inside them.
                unsafe { list.CopyTextureRegion(&self.whole(&texture, *sub), 0, 0, 0, &self.place(up, 0, format, *size), None) };
            }
            let read = transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
            // SAFETY: an open list.
            unsafe { list.ResourceBarrier(&[read]) };
        });
        texture
    }

    /// What the count finds in `part` of `texture`.
    fn count(&self, kit: &Kit, texture: &ID3D12Resource, format: DXGI_FORMAT, part: Part, size: [u32; 2]) -> [u32; 6] {
        let slot = kit.take().expect("a slot");
        // SAFETY: an open list; everything named outlives the run.
        self.run(|list| unsafe { kit.record(&self.device, list, slot, &Work { texture, format, part, size, copy: None }) });
        let found = kit.give_back(slot);
        assert_eq!(found[6..], [0, 0]);
        std::array::from_fn(|k| found[k])
    }

    /// The guard's copy of `texture` (RGBA16F texels, of the whole `size`, 0x1111 where nothing was
    /// stored) and what it counted over `render`.
    fn guarded(&self, kit: &Kit, texture: &ID3D12Resource, format: DXGI_FORMAT, size: [u32; 2], render: [u32; 2]) -> (Vec<[u16; 4]>, [u32; 6]) {
        const OUT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let full = [size[0], size[1], 1];
        let copy = self.filled(false, full, 1, OUT, 2, &[(0, full, vec![0x1111_1111; (size[0] * size[1] * 2) as usize])]);
        let back = self.buffer(D3D12_HEAP_TYPE_READBACK, u64::from(PITCH * size[1]), D3D12_RESOURCE_STATE_COPY_DEST);
        let slot = kit.take().expect("a slot");
        self.run(|list| {
            // The barriers the layer records.
            let [there, back_again] = srv_to_uav_around(&copy);
            record_textures(list, &[there]);
            // SAFETY: an open list; everything named outlives the run.
            unsafe {
                kit.record(&self.device, list, slot, &Work { texture, format, part: WHOLE, size: render, copy: Some(&copy) });
                record_textures(list, &[back_again]);
                let [out, _] = around(&copy, [0; 6], crate::barriers::LAYOUT_SHADER_RESOURCE, crate::barriers::ACCESS_COPY_SOURCE);
                record_textures(list, &[out]);
                list.CopyTextureRegion(&self.place(&back, 0, OUT, full), 0, 0, 0, &self.whole(&copy, 0), None);
            }
        });
        let found = kit.give_back(slot);
        // SAFETY: the buffer's own mapped bytes, read within its size.
        let texels = unsafe {
            let mut at = std::ptr::null_mut();
            back.Map(0, None, Some(&mut at)).expect("mapped");
            let at = at.cast::<u8>().cast_const();
            (0..size[1])
                .flat_map(|y| (0..size[0]).map(move |x| (x, y)))
                .map(|(x, y)| at.add((y * PITCH + x * 8) as usize).cast::<[u16; 4]>().read())
                .collect()
        };
        (texels, std::array::from_fn(|k| found[k]))
    }
}

fn words(texels: &[[u16; 4]]) -> Vec<u32> {
    texels.iter().flat_map(|t| [u32::from(t[0]) | u32::from(t[1]) << 16, u32::from(t[2]) | u32::from(t[3]) << 16]).collect()
}

/// Finite values above 0, every kind of half among them.
fn fine(seed: &mut u64) -> [u16; 4] {
    std::array::from_fn(|_| {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 40) % u64::from(MOST)) as u16 + 1
    })
}

const fn endless_bits(h: u16) -> bool {
    h & 0x7c00 == 0x7c00
}

/// What a count of these texels must give: looked at, not finite, NaN, fourth alone, negative, zero.
fn want<'a>(texels: impl Iterator<Item = &'a [u16; 4]>) -> [u32; 6] {
    let mut n = [0; 6];
    for t in texels {
        n[0] += 1;
        let bad = t.map(endless_bits);
        if bad.contains(&true) {
            n[1] += 1;
            n[2] += u32::from(t.iter().any(|&h| endless_bits(h) && h & 0x3ff != 0));
            n[3] += u32::from(!bad[..3].contains(&true));
        } else if t.iter().any(|&h| h > 0x8000) {
            n[4] += 1;
        } else if t[..3].iter().all(|&h| h & 0x7fff == 0) {
            n[5] += 1;
        }
    }
    n
}

const PLANTED: [[u16; 4]; 12] = [
    [NAN, ONE, ONE, ONE],
    [ONE, SIGNALLING, ONE, ONE],
    [ONE, ONE, INF, ONE],
    [MINUS_INF, ONE, ONE, ONE],
    [ONE, ONE, ONE, NAN],
    [ONE, ONE, ONE, MINUS_INF],
    [MINUS_ONE, ONE, MOST, ONE],
    [MINUS_ONE, NAN, ONE, MINUS_ONE],
    [ONE, ONE, ONE, MINUS_ONE],
    [0, 0, 0, ONE],
    [0, MINUS_ZERO, 0, 0],
    [MINUS_ZERO, LEAST, MOST, MINUS_ZERO],
];

/// An image of `w` by `h` with the planted texels strewn over it, its corners among them.
fn strewn(w: u32, h: u32, seed: &mut u64) -> Vec<[u16; 4]> {
    let n = (w * h) as usize;
    let mut texels: Vec<_> = (0..n).map(|_| fine(seed)).collect();
    for (k, t) in PLANTED.iter().enumerate() {
        texels[k * (n - 1) / (PLANTED.len() - 1)] = *t;
    }
    texels
}

/// A planted NaN, infinity and -1 are each counted, over the part asked for and no other; an image
/// of finite values counts 0; a pass with the wrong test for a finite value is seen.
#[test]
fn planted_values_are_counted() {
    const F: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let rig = rig();
    let kit = Kit::new(&rig.device, SOURCE).expect("the passes");
    let mut seed = 7;

    // (no whole number of groups)
    let (w, h) = (27, 13);
    let image = strewn(w, h, &mut seed);
    let texture = rig.filled(false, [w, h, 1], 1, F, 2, &[(0, [w, h, 1], words(&image))]);
    let whole = want(image.iter());
    assert_eq!(whole, [351, 7, 4, 2, 2, 2], "what was planted");
    assert_eq!(rig.count(&kit, &texture, F, WHOLE, [w, h]), whole);
    let part = want(image.chunks(w as usize).take(9).flat_map(|row| &row[..20]));
    assert_ne!(part[1..], whole[1..]);
    assert_eq!(rig.count(&kit, &texture, F, WHOLE, [20, 9]), part, "the render size alone");

    let plain: Vec<_> = (0..w * h).map(|_| fine(&mut seed)).collect();
    let finite = rig.filled(false, [w, h, 1], 1, F, 2, &[(0, [w, h, 1], words(&plain))]);
    assert_eq!(rig.count(&kit, &finite, F, WHOLE, [w, h]), [w * h, 0, 0, 0, 0, 0]);

    // The planted fault: an infinite value taken for a finite one.
    let wrong = SOURCE.replace("(asuint(c) & 0x7f800000u) == 0x7f800000u", "(asuint(c) & 0x7fffffffu) > 0x7f800000u");
    assert_ne!(wrong, SOURCE);
    let wrong = Kit::new(&rig.device, &wrong).expect("the passes");
    assert_ne!(rig.count(&wrong, &texture, F, WHOLE, [w, h]), whole, "the comparison sees the planted fault");
    assert_eq!(held(&kit.free).len(), SLOTS, "every slot came back");
}

/// Slices of a level, depths of a volume, and a single 32-bit channel.
#[test]
fn slices_volumes_and_one_channel() {
    const F: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let rig = rig();
    let kit = Kit::new(&rig.device, SOURCE).expect("the passes");
    let mut seed = 11;

    // Level 1 of 3 slices of two levels: subresources 1, 3 and 5.
    let slices: Vec<_> = (0..3).map(|_| strewn(16, 8, &mut seed)).collect();
    let parts: Vec<_> = slices.iter().enumerate().map(|(k, s)| (k as u32 * 2 + 1, [16, 8, 1], words(s))).collect();
    let array = rig.filled(false, [32, 16, 3], 2, F, 2, &parts);
    let part = Part { volume: false, level: 1, first: 1, count: 2 };
    assert_eq!(rig.count(&kit, &array, F, part, [16, 8]), want(slices[1..].iter().flatten()));

    let volume = strewn(8, 8 * 4, &mut seed);
    let texture = rig.filled(true, [8, 8, 4], 1, F, 2, &[(0, [8, 8, 4], words(&volume))]);
    for (first, count) in [(0, 4), (1, 2)] {
        let part = Part { volume: true, level: 0, first, count };
        let texels = volume[first as usize * 64..(first + count) as usize * 64].iter();
        assert_eq!(rig.count(&kit, &texture, F, part, [8, 8]), want(texels), "depths from {first}, {count} of them");
    }

    // (the trace's -1 where it sent no ray is negative, not an error)
    let values = [f32::NAN, f32::INFINITY, -1.0, 0.0, 5.0, f32::NEG_INFINITY, f32::MAX, 0.25].map(f32::to_bits);
    let distance = rig.filled(false, [8, 1, 1], 1, DXGI_FORMAT_R32_FLOAT, 1, &[(0, [8, 1, 1], values.to_vec())]);
    assert_eq!(rig.count(&kit, &distance, DXGI_FORMAT_R32_FLOAT, WHOLE, [8, 1]), [8, 3, 1, 0, 1, 1]);
}

/// The guard: bit-equal where every value is finite and not negative; a texel with a value that is no
/// number comes out black, a negative channel 0; outside the render size nothing is stored.
#[test]
fn the_guard_changes_the_planted_texels_alone() {
    const F: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let rig = rig();
    let kit = Kit::new(&rig.device, SOURCE).expect("the passes");
    let mut seed = 5;
    let (w, h) = (27, 13);

    // Every half from 0 to the greatest, in turn over the channels.
    let (fw, fh) = (64, 128);
    let every: Vec<[u16; 4]> = (0..fw * fh).map(|k| std::array::from_fn(|c| ((k * 4 + c as u32) % (u32::from(MOST) + 1)) as u16)).collect();
    let texture = rig.filled(false, [fw, fh, 1], 1, F, 2, &[(0, [fw, fh, 1], words(&every))]);
    let (got, found) = rig.guarded(&kit, &texture, F, [fw, fh], [fw, fh]);
    let other: Vec<_> = got.iter().zip(&every).enumerate().filter(|(_, (g, e))| g != e).take(4).collect();
    assert!(other.is_empty(), "a finite image is the same to the bit: {other:x?}");
    assert_eq!(found[..5], [fw * fh, 0, 0, 0, 0]);

    let safe = |t: &[u16; 4]| {
        let lost = t[..3].iter().any(|&h| endless_bits(h));
        let colour = |h: u16| if lost || h >= 0x8000 { 0 } else { h };
        [colour(t[0]), colour(t[1]), colour(t[2]), if endless_bits(t[3]) { 0 } else { t[3] }]
    };
    let image = strewn(w, h, &mut seed);
    let texture = rig.filled(false, [w, h, 1], 1, F, 2, &[(0, [w, h, 1], words(&image))]);
    let render = [25, 12];
    let expected: Vec<_> = image
        .iter()
        .enumerate()
        .map(|(k, t)| if k as u32 % w < render[0] && k as u32 / w < render[1] { safe(t) } else { [0x1111; 4] })
        .collect();
    assert_eq!(safe(&PLANTED[0]), [0, 0, 0, ONE], "a NaN is 0");
    let (got, found) = rig.guarded(&kit, &texture, F, [w, h], render);
    assert!(got == expected);
    assert!(got != image, "the planted texels were changed");
    let inside = image.iter().enumerate().filter(|(k, _)| *k as u32 % w < render[0] && *k as u32 / w < render[1]).map(|(_, t)| t);
    // (-0 comes out as 0, which changes no value and is not counted)
    let replaced = inside.filter(|t| t[..3].iter().zip(safe(t)).any(|(&h, s)| h != s && h != MINUS_ZERO)).count() as u32;
    assert_eq!(found[1] + found[4], replaced, "the texels put to 0 are those counted");

    // R11G11B10F: every value it has fits the copy.
    let packed: Vec<u32> = (0..w * h).map(|k| (k * 5 % 0x7c0) | (k * 7 % 0x7c0) << 11 | (k * 3 % 0x3e0) << 22).collect();
    let texture = rig.filled(false, [w, h, 1], 1, DXGI_FORMAT_R11G11B10_FLOAT, 1, &[(0, [w, h, 1], packed.clone())]);
    let (got, _) = rig.guarded(&kit, &texture, DXGI_FORMAT_R11G11B10_FLOAT, [w, h], [w, h]);
    let expected: Vec<[u16; 4]> =
        packed.iter().map(|p| [(p & 0x7ff) << 4, (p >> 11 & 0x7ff) << 4, (p >> 22) << 5, u32::from(ONE)].map(|v| v as u16)).collect();
    assert!(got == expected);

    // The planted fault: a guard that lets a NaN through.
    let wrong = SOURCE.replace("lost ? float3(0.0, 0.0, 0.0) : safe", "safe");
    assert_ne!(wrong, SOURCE);
    let wrong = Kit::new(&rig.device, &wrong).expect("the passes");
    let texture = rig.filled(false, [w, h, 1], 1, F, 2, &[(0, [w, h, 1], words(&image))]);
    let (got, _) = rig.guarded(&wrong, &texture, F, [w, h], [w, h]);
    assert!(got != image.iter().map(safe).collect::<Vec<_>>(), "the comparison sees the planted fault");
}
