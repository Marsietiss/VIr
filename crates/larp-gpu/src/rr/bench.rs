//! UPSCALER-TIME: what Ray Reconstruction is given with `LARP_RR_LEAN` against without, texel by
//! texel (on the software adapter in every test run, on the card by name), and what the pass costs
//! on the card.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::Interface;

use super::convert::*;

/// A queue with one list, run and waited for.
pub(crate) struct Rig {
    pub device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    sent: std::cell::Cell<u64>,
}

pub(crate) fn software_device() -> windows::core::Result<ID3D12Device> {
    // SAFETY: plain DXGI and D3D12 calls with valid out pointers.
    unsafe {
        let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?.EnumWarpAdapter()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        Ok(device.expect("a device"))
    }
}

impl Rig {
    pub(crate) fn new(device: ID3D12Device) -> Rig {
        Rig::of(device, D3D12_COMMAND_LIST_TYPE_DIRECT)
    }

    pub(crate) fn of(device: ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> Rig {
        // SAFETY: plain object creation.
        unsafe {
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).expect("a queue");
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).expect("an allocator");
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).expect("a list");
            list.Close().expect("closes");
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            Rig { device, queue, allocator, list, fence, sent: std::cell::Cell::new(0) }
        }
    }

    /// Records with `record`, runs the list and waits for it.
    pub(crate) fn run(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: the list's last run was waited for.
        unsafe {
            self.allocator.Reset().expect("resets");
            self.list.Reset(&self.allocator, None).expect("resets");
            record(&self.list);
            self.list.Close().expect("the list closes");
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().expect("a list"))]);
            let value = self.sent.get() + 1;
            self.sent.set(value);
            self.queue.Signal(&self.fence, value).expect("a signal");
            let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while self.fence.GetCompletedValue() < value {
                assert!(std::time::Instant::now() < until, "the list did not run");
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            self.device.GetDeviceRemovedReason().expect("the device is there");
        }
    }

    pub(crate) fn buffer(&self, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made = None::<ID3D12Resource>;
        let heap = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        // SAFETY: plain object creation.
        unsafe { self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("a buffer");
        made.expect("a buffer")
    }

    /// A texture of `size` with the bytes `texel` writes for each texel, left in `state`.
    pub(crate) fn texture(
        &self,
        size: [u32; 2],
        format: DXGI_FORMAT,
        state: D3D12_RESOURCE_STATES,
        unordered: bool,
        mut texel: impl FnMut(&mut [u8]),
    ) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: if unordered { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut made = None::<ID3D12Resource>;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        // SAFETY: plain object creation.
        unsafe { self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made) }
            .expect("a texture");
        let texture = made.expect("a texture");
        self.fill(&texture, D3D12_RESOURCE_STATE_COPY_DEST, state, &mut texel);
        texture
    }

    pub(crate) fn fill(
        &self,
        texture: &ID3D12Resource,
        from: D3D12_RESOURCE_STATES,
        to: D3D12_RESOURCE_STATES,
        texel: &mut dyn FnMut(&mut [u8]),
    ) {
        let (layout, rows, row_bytes, bytes) = self.layout(texture);
        let upload = self.buffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: a live texture.
        let width = unsafe { texture.GetDesc() }.Width as usize;
        let mut at = std::ptr::null_mut();
        // SAFETY: an upload buffer of `bytes`, written in its bounds and unmapped.
        unsafe {
            upload.Map(0, None, Some(&mut at)).expect("maps");
            for row in 0..rows as usize {
                let row = at.cast::<u8>().add(row * layout.Footprint.RowPitch as usize);
                for t in std::slice::from_raw_parts_mut(row, row_bytes as usize).chunks_exact_mut(row_bytes as usize / width) {
                    texel(t);
                }
            }
            upload.Unmap(0, None);
        }
        self.run(|list| {
            change(list, texture, from, D3D12_RESOURCE_STATE_COPY_DEST);
            copy(list, (texture, None), (&upload, Some(layout)));
            change(list, texture, D3D12_RESOURCE_STATE_COPY_DEST, to);
        });
    }

    fn layout(&self, texture: &ID3D12Resource) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64) {
        let (mut layout, mut rows, mut row_bytes, mut bytes) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0, 0, 0);
        // SAFETY: a live texture and out pointers of ours.
        unsafe {
            let desc = texture.GetDesc();
            self.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut layout), Some(&mut rows), Some(&mut row_bytes), Some(&mut bytes));
        }
        (layout, rows, row_bytes, bytes)
    }

    /// The texels of `texture`, which is in `state` before and after.
    pub(crate) fn read(&self, texture: &ID3D12Resource, state: D3D12_RESOURCE_STATES) -> Vec<u8> {
        let (layout, rows, row_bytes, bytes) = self.layout(texture);
        let back = self.buffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        self.run(|list| {
            change(list, texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
            copy(list, (&back, Some(layout)), (texture, None));
            change(list, texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
        });
        let mut at = std::ptr::null_mut();
        let mut texels = Vec::with_capacity(rows as usize * row_bytes as usize);
        // SAFETY: a read-back buffer of `bytes`, read in its bounds.
        unsafe {
            back.Map(0, None, Some(&mut at)).expect("maps");
            for row in 0..rows as usize {
                let row = at.cast::<u8>().add(row * layout.Footprint.RowPitch as usize);
                texels.extend_from_slice(std::slice::from_raw_parts(row, row_bytes as usize));
            }
            back.Unmap(0, None);
        }
        texels
    }

    /// The milliseconds between `count` timestamps `record` takes in one list, at the places it
    /// asks for with its second argument.
    pub(crate) fn timed(&self, count: u32, record: impl FnOnce(&ID3D12GraphicsCommandList, &dyn Fn(u32))) -> Vec<f64> {
        let back = self.buffer(u64::from(count) * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let mut heap = None::<ID3D12QueryHeap>;
        // SAFETY: plain object creation.
        unsafe {
            let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 };
            self.device.CreateQueryHeap(&desc, &mut heap).expect("a query heap");
        }
        let heap = heap.expect("a query heap");
        self.run(|list| {
            // SAFETY: an open list, our heap and our buffer.
            record(list, &|i| unsafe { list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, i) });
            unsafe { list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count, &back, 0) };
        });
        let mut at = std::ptr::null_mut();
        // SAFETY: a read-back buffer of `count` timestamps.
        let stamps = unsafe {
            back.Map(0, None, Some(&mut at)).expect("maps");
            std::slice::from_raw_parts(at.cast::<u64>(), count as usize).to_vec()
        };
        // SAFETY: a plain query.
        let a_ms = unsafe { self.queue.GetTimestampFrequency() }.expect("a clock") as f64 / 1000.0;
        stamps.windows(2).map(|s| s[1].saturating_sub(s[0]) as f64 / a_ms).collect()
    }
}

fn change(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
    if from == to {
        return;
    }
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: the pointer without a reference of its own; the texture lives through the call.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    };
    // SAFETY: an open list and a live texture in `from`.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

type Place<'a> = (&'a ID3D12Resource, Option<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>);

fn copy(list: &ID3D12GraphicsCommandList, to: Place<'_>, from: Place<'_>) {
    let place = |(resource, layout): Place<'_>| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as in `change`.
        pResource: unsafe { std::mem::transmute_copy(resource) },
        Type: if layout.is_some() { D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT } else { D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX },
        Anonymous: match layout {
            Some(layout) => D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: layout },
            None => D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        },
    };
    // SAFETY: an open list; both are live and in a copy's states.
    unsafe { list.CopyTextureRegion(&place(to), 0, 0, 0, &place(from), None) };
}

/// Numbers in no order that matters, the same in every run.
pub(crate) fn noise(seed: u64) -> impl FnMut() -> u32 {
    let mut x = seed | 1;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 24) as u32
    }
}

const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;

/// Inputs as the title hands them (its formats), of noise: every bit pattern a half can have in the
/// colour, -1, 0 and no number among the distances, texels the G-buffer never wrote.
struct Inputs {
    albedo: ID3D12Resource,
    normals: ID3D12Resource,
    specular: ID3D12Resource,
    hit: ID3D12Resource,
    /// The panes' distances, and the words that say where panes are.
    glass: [ID3D12Resource; 2],
    color: ID3D12Resource,
}

impl Inputs {
    fn new(rig: &Rig, size: [u32; 2]) -> Inputs {
        let unwritten = |i: u32| i % 11 == 3;
        let bytes = |seed: u64| {
            let (mut next, mut i) = (noise(seed), 0);
            move |t: &mut [u8]| {
                i += 1;
                t.copy_from_slice(&(if unwritten(i) { 0 } else { next() }).to_le_bytes());
            }
        };
        let halves = |seed: u64, some: &'static [u16]| {
            let mut next = noise(seed);
            move |t: &mut [u8]| {
                for h in t.chunks_exact_mut(2) {
                    let n = next();
                    let half = some.get((n >> 16) as usize % 16).copied().unwrap_or(n as u16);
                    h.copy_from_slice(&half.to_le_bytes());
                }
            }
        };
        Inputs {
            albedo: rig.texture(size, DXGI_FORMAT_R8G8B8A8_TYPELESS, READ, false, bytes(1)),
            normals: rig.texture(size, DXGI_FORMAT_R8G8B8A8_UNORM, READ, false, bytes(2)),
            specular: rig.texture(size, DXGI_FORMAT_R8G8B8A8_UNORM, READ, false, bytes(3)),
            hit: rig.texture(size.map(|s| s / 2), DXGI_FORMAT_R16G16_FLOAT, READ, false, halves(4, &[0xbc00, 0, 0x7e00, 0x7c00])),
            glass: [
                rig.texture(size.map(|s| s / 2), DXGI_FORMAT_R16G16_FLOAT, READ, false, halves(6, &[0xbc00, 0, 0x7e00, 0x7c00])),
                rig.texture(size.map(|s| s / 2), DXGI_FORMAT_R32_UINT, READ, false, {
                    let mut next = noise(7);
                    move |t: &mut [u8]| {
                        let n = next();
                        t.copy_from_slice(&(if n % 3 == 0 { u32::MAX } else { n }).to_le_bytes());
                    }
                }),
            ],
            color: rig.texture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, READ, false, halves(5, &[0x4400, 0x4c00, 0x3c00])),
        }
    }

    fn of(&self) -> [Input<'_>; 4] {
        [
            Input { texture: &self.albedo, view_format: 29 },
            Input { texture: &self.normals, view_format: 28 },
            Input { texture: &self.normals, view_format: 28 },
            Input { texture: &self.specular, view_format: 28 },
        ]
    }
}

fn kinds() -> Kinds {
    Kinds::of(&super::Map::parse(super::BUILT_IN).unwrap())
}

fn camera() -> super::View {
    let (s, c) = 0.7f32.sin_cos();
    let world_to_view = [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let view_to_world = std::array::from_fn(|r| std::array::from_fn(|k| world_to_view[k][r]));
    super::View { world_to_view, view_to_world, position: [0.0; 3], scale: [0.8, 1.9], projection: None, jitter: [0.0; 2] }
}

/// What a texel of an output holds before the pass: no value the pass writes by chance everywhere.
const BEFORE: u8 = 0x5a;

/// The outputs of `made` over `inputs`, each first filled with [`BEFORE`].
fn made_by(rig: &Rig, made: &Made, inputs: &Inputs, size: [u32; 2], words: &[u32; 16], [hit, glass, color]: [bool; 3]) -> [Vec<u8>; 5] {
    const WRITE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let formats = [DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R8_UNORM];
    let outputs = formats.map(|f| rig.texture(size, f, WRITE, true, |t| t.fill(BEFORE)));
    let heap = make_heap(&rig.device).expect("a heap");
    write_views(&rig.device, &heap, &inputs.of(), hit.then_some(&inputs.hit), glass.then_some(&inputs.glass), color.then_some(&inputs.color), None, &outputs);
    rig.run(|list| dispatch(list, made, &heap, words));
    outputs.each_ref().map(|o| rig.read(o, WRITE))
}

/// In every mix of what a frame has (hit distance, bias mask, camera, the trace's own distances),
/// the lean pass gives each guide Ray Reconstruction is handed the bytes the pass gives it, and
/// leaves the hit distance texture alone where none is handed. Must fail: a lean pass with another
/// roughness, and one that forgets the panes' distance. The number of mixes compared.
fn lean_gives_the_same(device: ID3D12Device, size: [u32; 2]) -> u32 {
    let rig = Rig::new(device);
    let inputs = Inputs::new(&rig, size);
    let plain = Made::new(&rig.device, kinds()).unwrap();
    let lean = [true, false].map(|one| Made::of(&rig.device, kinds(), &lean_source(one)).unwrap());
    let wrong = lean_source(true).replace("roughness = 1.0 - roughness;", "roughness = 1.0 - roughness * 0.998;");
    let wrong = Made::of(&rig.device, kinds(), &wrong).unwrap();
    let no_panes = Made::of(&rig.device, kinds(), &lean_source(true).replace("flags & 9u", "flags & 1u")).unwrap();
    let mut compared = 0;
    for mix in 0..32u32 {
        let [hit, color, seen, trace, glass] = [1, 2, 4, 8, 16].map(|bit| mix & bit != 0);
        let given = hit || glass;
        if trace && !given {
            continue;
        }
        let mut words = constants(size, seen.then(camera), hit, color);
        words[15] |= u32::from(trace) << 2 | u32::from(glass) << 3;
        let of = |made: &Made| made_by(&rig, made, &inputs, size, &words, [hit, glass, color]);
        let want = of(&plain);
        // The pass did its work: no output that is handed over is as it was before.
        for (i, w) in want.iter().enumerate() {
            if i != 4 || color {
                assert!(w.iter().filter(|b| **b == BEFORE).count() < w.len() / 8, "mix {mix}: output {i} was not written");
            }
        }
        for (one, lean) in [true, false].iter().zip(&lean) {
            let got = of(lean);
            for i in 0..5 {
                if i == 3 && !given {
                    assert!(want[i].iter().all(|b| *b == 0), "mix {mix}: the pass clears a distance nobody is given");
                    assert!(got[i].iter().all(|b| *b == BEFORE), "mix {mix}: the lean pass leaves it alone");
                } else {
                    let off = got[i].iter().zip(&want[i]).filter(|(a, b)| a != b).count();
                    assert_eq!(off, 0, "mix {mix}, one texture {one}: output {i} has {off} other bytes");
                }
            }
        }
        assert_ne!(of(&wrong)[2], want[2], "mix {mix}: the comparison sees a roughness off by 0.2 %");
        if glass && !hit {
            assert_ne!(of(&no_panes)[3], want[3], "mix {mix}: the comparison sees panes without their distance");
        }
        compared += 1;
    }
    compared
}

#[test]
fn the_lean_pass_gives_the_same_guides() {
    match software_device() {
        Ok(device) => assert_eq!(lean_gives_the_same(device, [200, 120]), 28),
        Err(e) => eprintln!("no device on the software adapter ({e}): not checked here"),
    }
}

/// The same on the card at the render size of quality at 3440x1440, and the card's time for the
/// pass with the barriers the layer records, with and without `LARP_RR_LEAN` in turn.
/// `<larp-gpu test binary> --ignored --exact --nocapture rr::bench::the_lean_pass_on_the_card`,
/// with no game running.
#[test]
#[ignore = "requires a hardware D3D12 adapter; a measurement"]
fn the_lean_pass_on_the_card() {
    const SIZE: [u32; 2] = [2288, 960];
    const ROUNDS: usize = 200;
    let mut device = None::<ID3D12Device>;
    // SAFETY: plain device creation on the first adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("a D3D12 device");
    let device = device.expect("a D3D12 device");
    assert_eq!(lean_gives_the_same(device.clone(), SIZE), 28);
    println!("the lean pass gives the same guides on the card at {SIZE:?} in 28 mixes");
    let rig = Rig::new(device);
    let inputs = Inputs::new(&rig, SIZE);
    let passes = [Made::new(&rig.device, kinds()).unwrap(), Made::of(&rig.device, kinds(), &lean_source(true)).unwrap()];
    let outputs = targets(&rig.device, SIZE).unwrap();
    for (hit, glass, color) in [(true, true, true), (true, false, true), (false, false, true), (false, false, false)] {
        let heap = make_heap(&rig.device).unwrap();
        write_views(&rig.device, &heap, &inputs.of(), hit.then_some(&inputs.hit), glass.then_some(&inputs.glass), color.then_some(&inputs.color), None, &outputs);
        let mut words = constants(SIZE, Some(camera()), hit, color);
        words[15] |= u32::from(hit) << 2 | u32::from(glass) << 3;
        let (to_uav, to_srv) = barriers_for(&outputs);
        let took = rig.timed(2 * ROUNDS as u32 + 1, |list, stamp| {
            stamp(0);
            for i in 0..2 * ROUNDS {
                let written = if i % 2 == 1 { written(hit || glass, color) } else { [true; 5] };
                crate::barriers::record_textures(list, &picked(&to_uav, written));
                dispatch(list, &passes[i % 2], &heap, &words);
                crate::barriers::record_textures(list, &picked(&to_srv, written));
                stamp(i as u32 + 1);
            }
        });
        let median = |turn: usize| {
            let mut t: Vec<f64> = took.iter().skip(turn).step_by(2).copied().collect();
            t.sort_by(f64::total_cmp);
            (t[t.len() / 2], t[t.len() / 10], t[t.len() * 9 / 10])
        };
        println!("hit distance {hit}, the panes' {glass}, bias mask {color}: ms (median, 10 %, 90 %): the pass {:.4?}, lean {:.4?}", median(0), median(1));
    }
}
