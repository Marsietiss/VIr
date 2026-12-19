//! The cull count proven: on made-up triangles with known answers, and on random ones against what
//! a rasterizer really covers (an occlusion query a triangle). On WARP, so no card is needed;
//! `LARP_CULLCOUNT_CARD=1` runs them on the first hardware adapter.

use super::*;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::Interface;

type Corner = [f32; 4];
#[derive(Clone, Copy)]
struct Tri {
    at: [Corner; 3],
    clip: [f32; 3],
    /// Its own three corners, or these indices of its group.
    index: Option<[u32; 3]>,
}

const DROPPED: u32 = 1;
const HOLE: u32 = 2;
const BACKFACE: u32 = 3;
const OFFSCREEN: u32 = 4;
const ZERO_AREA: u32 = 5;
const NO_SAMPLE: u32 = 6;
const SURVIVES: u32 = 7;
const BEHIND: u32 = 8;
const UNEXAMINED: u32 = 9;

/// Triangles a group of the made-up records, each with corners of its own.
const EACH: usize = 42;
const VERTEX: usize = 8;
const PRIMS: usize = 4 + EACH * 3 * VERTEX;
const PAGES: usize = (PRIMS + EACH).div_ceil(PREPASS_PAGE_DWORDS as usize);
const SLOT: u32 = 5;

struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    turn: std::cell::Cell<u64>,
}

fn rig() -> Rig {
    // SAFETY: plain device setup.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).expect("factory");
        let adapter: IDXGIAdapter = if std::env::var("LARP_CULLCOUNT_CARD").is_ok_and(|v| v == "1") {
            factory.EnumAdapters1(0).expect("adapter").cast().expect("adapter")
        } else {
            factory.EnumWarpAdapter().expect("WARP")
        };
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).expect("device");
        let device = device.expect("device");
        let queue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .expect("queue");
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        Rig { device, queue, alloc, list, fence, turn: std::cell::Cell::new(0) }
    }
}

impl Rig {
    /// The list run and waited for, and open again.
    fn submit(&self) {
        // SAFETY: our own list, idle after the wait.
        unsafe {
            self.list.Close().expect("close");
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().expect("list"))]);
            self.turn.set(self.turn.get() + 1);
            self.queue.Signal(&self.fence, self.turn.get()).expect("signal");
            while self.fence.GetCompletedValue() < self.turn.get() {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            self.device.GetDeviceRemovedReason().expect("the device was lost");
            self.alloc.Reset().expect("reset");
            self.list.Reset(&self.alloc, None).expect("reset");
        }
    }

    fn buffer(&self, kind: D3D12_HEAP_TYPE, bytes: usize) -> ID3D12Resource {
        let card = kind == D3D12_HEAP_TYPE_DEFAULT;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if card { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let state = match kind {
            D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
            _ => D3D12_RESOURCE_STATE_COMMON,
        };
        let mut made = None;
        // SAFETY: a plain committed buffer.
        unsafe {
            self.device
                .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
                .expect("buffer");
        }
        made.expect("buffer")
    }

    fn uploaded(&self, at: usize, words: &[u32], bytes: usize) -> ID3D12Resource {
        let b = self.buffer(D3D12_HEAP_TYPE_UPLOAD, bytes);
        // SAFETY: mapped, `at + words` inside it.
        unsafe {
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).expect("map");
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), p.cast::<u8>().add(at), words.len() * 4);
            b.Unmap(0, None);
        }
        b
    }

    fn read<T: Copy>(&self, b: &ID3D12Resource, n: usize) -> Vec<T> {
        // SAFETY: a readback buffer of at least `n` values the card is done with.
        unsafe {
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).expect("map");
            let v = std::slice::from_raw_parts(p.cast::<T>(), n).to_vec();
            b.Unmap(0, None);
            v
        }
    }
}

/// The state triangles are drawn and counted with.
#[derive(Clone, Copy, Debug)]
struct Drawn {
    cull: D3D12_CULL_MODE,
    ccw: bool,
    samples: u32,
    view: [f32; 4],
    scissor: [i32; 4],
}
const PLAIN: Drawn = Drawn { cull: D3D12_CULL_MODE_BACK, ccw: false, samples: 1, view: [0.0, 0.0, 64.0, 48.0], scissor: [0, 0, 64, 48] };

impl Drawn {
    fn raster(&self) -> D3D12_RASTERIZER_DESC {
        D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: self.cull,
            FrontCounterClockwise: self.ccw.into(),
            DepthClipEnable: true.into(),
            MultisampleEnable: (self.samples > 1).into(),
            ..Default::default()
        }
    }

    fn viewport(&self) -> D3D12_VIEWPORT {
        let [x, y, w, h] = self.view;
        D3D12_VIEWPORT { TopLeftX: x, TopLeftY: y, Width: w, Height: h, MinDepth: 0.0, MaxDepth: 1.0 }
    }

    fn rect(&self) -> RECT {
        let [left, top, right, bottom] = self.scissor;
        RECT { left, top, right, bottom }
    }

    fn params(&self) -> Params {
        let cull = match self.cull {
            D3D12_CULL_MODE_FRONT => CULL_FRONT,
            D3D12_CULL_MODE_BACK => CULL_BACK,
            _ => 0,
        };
        Params {
            slot: SLOT,
            vertex_dwords: VERTEX as u32,
            position_at: 4,
            clip_at: 0,
            prim_base: PRIMS as u32,
            prim_dwords: 1,
            max_vertices: 126,
            max_primitives: EACH as u32,
            cell: (CELL * 4) as u32,
            flags: cull | DEPTH_CLIP | EXAMINED | if self.ccw { FRONT_CCW } else { 0 },
            samples: self.samples,
            unused: 0,
            view: self.view,
            scissor: self.scissor,
        }
    }
}

/// Each triangle's class and the cell's counters, for one draw of `tris`.
fn count(rig: &Rig, kit: &Kit, tris: &[Tri], drawn: &Drawn) -> (Vec<u32>, Vec<u32>) {
    let groups = tris.len().div_ceil(EACH).max(1);
    let page = PREPASS_PAGE_DWORDS as usize;
    // (from the draw's own table on: the buffer's first bytes are not read)
    let table = PREPASS_TABLE_AT as usize / 4 + SLOT as usize * PREPASS_GROUPS as usize;
    let first = PREPASS_RECORDS_AT as usize / 4;
    let mut words = vec![0u32; first + (groups + 1) * PAGES * page - table];
    for g in 0..groups {
        // (records in another order than the groups)
        let record = (groups - g) * PAGES;
        words[g] = record as u32;
        let r = first + record * page - table;
        let mine = tris.get(g * EACH..).map_or(&[][..], |t| &t[..t.len().min(EACH)]);
        words[r] = mine.len() as u32 * 3;
        words[r + 1] = mine.len() as u32;
        for (k, t) in mine.iter().enumerate() {
            for c in 0..3 {
                let v = r + 4 + (k * 3 + c) * VERTEX;
                words[v] = t.clip[c].to_bits();
                for (d, x) in t.at[c].iter().enumerate() {
                    words[v + 4 + d] = x.to_bits();
                }
            }
            let i = t.index.unwrap_or([k as u32 * 3, k as u32 * 3 + 1, k as u32 * 3 + 2]);
            words[r + PRIMS + k] = i[0] | i[1] << 8 | i[2] << 16;
        }
    }
    let records = rig.uploaded(table * 4, &words, (table + words.len()) * 4);
    let bytes = BYTES + groups * 128 * 4;
    let (counts, back) = (rig.buffer(D3D12_HEAP_TYPE_DEFAULT, bytes), rig.buffer(D3D12_HEAP_TYPE_READBACK, bytes));
    // SAFETY: an open list; the buffers outlive `submit`.
    unsafe {
        kit.record(&rig.list, &drawn.params(), records.GetGPUVirtualAddress(), counts.GetGPUVirtualAddress(), || {
            rig.list.Dispatch(groups as u32, 1, 1);
        });
        rig.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&counts),
                    Subresource: 0,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
            ..Default::default()
        }]);
        rig.list.CopyResource(&back, &counts);
    }
    rig.submit();
    let all: Vec<u32> = rig.read(&back, bytes / 4);
    let each = (0..tris.len()).map(|k| all[BYTES / 4 + k / EACH * 128 + k % EACH]).collect();
    assert_eq!(all[LIVE_AT / 4 + SLOT as usize], 0, "the draw's survivors are not set back");
    (each, all[CELL..CELL * 2].to_vec())
}

fn kit(rig: &Rig, plant: bool) -> Kit {
    let more = format!("#define EACH_AT {BYTES}\n{}", if plant { "#define PLANT 1" } else { "" });
    Kit::new(&rig.device, &more).expect("kit")
}

/// A corner at pixel (`x`, `y`) of `view`.
fn corner(view: [f32; 4], x: f32, y: f32, z: f32, w: f32) -> Corner {
    [((x - view[0]) / view[2] * 2.0 - 1.0) * w, (1.0 - (y - view[1]) / view[3] * 2.0) * w, z * w, w]
}

fn tri(p: [[f32; 2]; 3]) -> Tri {
    Tri { at: p.map(|[x, y]| corner(PLAIN.view, x, y, 0.5, 1.0)), clip: [1.0; 3], index: None }
}

/// Triangles whose class is known, drawn as [`PLAIN`] (clockwise on the screen = front).
fn known() -> Vec<(&'static str, Tri, u32)> {
    let front = tri([[10.0, 10.0], [20.0, 10.0], [10.0, 20.0]]);
    let turned = |mut t: Tri| {
        t.at.swap(1, 2);
        t
    };
    let with = |mut t: Tri, f: &dyn Fn(&mut Tri)| {
        f(&mut t);
        t
    };
    let scaled = |t: Tri, w: f32| with(t, &|t| t.at = t.at.map(|c| c.map(|x| x * w)));
    vec![
        ("front, ten pixels", front, SURVIVES),
        ("the same from the back", turned(front), BACKFACE),
        ("from the back, w 7.5", turned(scaled(front, 7.5)), BACKFACE),
        ("front, w 0.01", scaled(front, 0.01), SURVIVES),
        ("front, over 256 pixels", tri([[2.0, 2.0], [60.0, 2.0], [2.0, 46.0]]), UNEXAMINED),
        ("right of the view", tri([[70.0, 10.0], [80.0, 10.0], [70.0, 20.0]]), OFFSCREEN),
        ("above the view", tri([[10.0, -20.0], [20.0, -20.0], [10.0, -10.0]]), OFFSCREEN),
        ("past a corner of the view, beside no one plane", tri([[20.0, -30.0], [-30.0, 20.0], [-30.0, -30.0]]), UNEXAMINED),
        ("right of the view and from the back", turned(tri([[70.0, 10.0], [80.0, 10.0], [70.0, 20.0]])), BACKFACE),
        ("before the near plane", with(front, &|t| t.at.iter_mut().for_each(|c| c[2] = -0.1)), OFFSCREEN),
        ("past the far plane", with(front, &|t| t.at.iter_mut().for_each(|c| c[2] = 1.1)), OFFSCREEN),
        ("one corner before the near plane", with(front, &|t| t.at[0][2] = -0.1), SURVIVES),
        ("one corner behind the eye", with(front, &|t| t.at[0][3] = -1.0), BEHIND),
        ("all behind the eye, and from the back", turned(scaled(front, -1.0)), BEHIND),
        ("a corner at w 0", with(front, &|t| t.at[2][3] = 0.0), BEHIND),
        ("a corner that is no number", with(front, &|t| t.at[1][0] = f32::NAN), BEHIND),
        ("an infinite corner", with(front, &|t| t.at[1][1] = f32::INFINITY), BEHIND),
        ("two equal corners", with(front, &|t| t.at[1] = t.at[0]), ZERO_AREA),
        ("three corners in a row between the samples", tri([[5.0, 10.25], [7.0, 10.25], [9.0, 10.25]]), ZERO_AREA),
        ("three corners in a row through samples: in doubt", tri([[5.0, 10.5], [7.0, 10.5], [9.0, 10.5]]), SURVIVES),
        ("small, between the samples", tri([[10.6, 10.6], [10.9, 10.6], [10.6, 10.9]]), NO_SAMPLE),
        ("small, about a sample", tri([[10.4, 10.4], [10.8, 10.4], [10.4, 10.8]]), SURVIVES),
        ("a sliver between two rows", tri([[5.0, 10.7], [25.0, 10.8], [5.0, 10.9]]), NO_SAMPLE),
        ("a sliver over a row", tri([[5.0, 10.4], [25.0, 10.5], [5.0, 10.6]]), SURVIVES),
        ("in a hole", with(front, &|t| t.clip = [-1.0; 3]), HOLE),
        ("at the rim of a hole", with(front, &|t| t.clip = [-1.0, 0.0, 0.0]), SURVIVES),
        ("culled by the program", with(front, &|t| t.index = Some([0, 0, 0])), DROPPED),
        ("a corner past the group's vertices", with(front, &|t| t.index = Some([0, 1, 127])), DROPPED),
    ]
}

/// The names of the known triangles whose class is not the one asked for.
fn wrong(known: &[(&'static str, Tri, u32)], each: &[u32]) -> Vec<&'static str> {
    known.iter().zip(each).filter(|((_, _, want), got)| want != *got).map(|((name, ..), _)| *name).collect()
}

#[test]
fn made_up_triangles_fall_in_their_classes_and_plants_are_caught() {
    let rig = rig();
    let mut k = known();
    let tris: Vec<Tri> = k.iter().map(|t| t.1).collect();
    let (each, n) = count(&rig, &kit(&rig, false), &tris, &PLAIN);
    for ((name, _, want), got) in k.iter().zip(&each) {
        println!("{name}: class {got}, want {want}");
    }
    assert_eq!(wrong(&k, &each), Vec::<&str>::new());
    // The counters: every class as often as it is above, the written ones adding up.
    for class in 1..=9u32 {
        assert_eq!(n[class as usize] as usize, k.iter().filter(|t| t.2 == class).count(), "counter {class}");
    }
    assert_eq!(n[0], n[2..=9].iter().sum::<u32>(), "the classes do not add up");
    assert_eq!((n[0] + n[1]) as usize, k.len());
    assert_eq!(n[10..=15], [1, 0, 0, 1, 0, 0], "one group and one draw, both with survivors");
    // Plants: an answer written wrong, and a pass that takes the front for the back.
    k[1].2 = SURVIVES;
    assert_eq!(wrong(&k, &each), ["the same from the back"], "the wrong answer is not caught");
    k[1].2 = BACKFACE;
    let (each, _) = count(&rig, &kit(&rig, true), &tris, &PLAIN);
    assert!(wrong(&k, &each).len() >= 4, "the planted facing is not caught: {:?}", wrong(&k, &each));
}

#[test]
fn groups_and_draws_without_a_survivor_are_counted() {
    let (rig, known) = (rig(), known());
    let kit = kit(&rig, false);
    let dead: Vec<Tri> = known.iter().filter(|t| (BACKFACE..=NO_SAMPLE).contains(&t.2)).map(|t| t.1).collect();
    let dropped: Vec<Tri> = known.iter().filter(|t| t.2 == DROPPED).map(|t| t.1).collect();
    let many = |t: &[Tri], n: usize| t.iter().copied().cycle().take(n).collect::<Vec<_>>();
    // (groups, empty, dead; draws, empty, dead)
    let of = |tris: &[Tri]| count(&rig, &kit, tris, &PLAIN).1[10..=15].to_vec();
    assert_eq!(of(&many(&dead, EACH * 3)), [3, 0, 3, 1, 0, 1], "a draw with nothing left");
    assert_eq!(of(&many(&dropped, EACH * 2)), [2, 2, 0, 1, 1, 0], "a draw the program emptied itself");
    assert_eq!(of(&[]), [1, 1, 0, 1, 1, 0], "a draw of nothing");
    let mut one = many(&dead, EACH * 3);
    one[EACH + 7] = known[0].1;
    assert_eq!(of(&one), [3, 0, 2, 1, 0, 0], "one survivor keeps its group and its draw");
}

/// Random triangles of every kind the count tells apart, in `view`.
fn random(view: [f32; 4], n: usize) -> Vec<Tri> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n)
        .map(|k| {
            let (cx, cy) = (view[0] + (next() * 1.4 - 0.2) * view[2], view[1] + (next() * 1.4 - 0.2) * view[3]);
            let size = [0.05, 0.3, 1.0, 3.0, 12.0, 60.0][k % 6];
            let flat = [1.0, 1.0, 0.02][k / 6 % 3];
            // (a third of them on the card's own grid of 1/256 pixel, or of 1/2)
            let grid = [0.0, 256.0, 2.0][k / 18 % 3];
            let turn = next() * std::f32::consts::TAU;
            let at = [0; 3].map(|_| {
                let (a, b) = ((next() - 0.5) * size, (next() - 0.5) * size * flat);
                let (x, y) = (cx + a * turn.cos() - b * turn.sin(), cy + a * turn.sin() + b * turn.cos());
                let on = |v: f32| if grid > 0.0 { (v * grid).round() / grid } else { v };
                let w = if k % 5 == 0 { 0.05 + next() * 40.0 } else { 1.0 };
                let z = if k % 11 == 0 { next() * 2.0 - 0.5 } else { 0.5 };
                corner(view, on(x), on(y), z, if k % 97 == 0 { -w } else { w })
            });
            Tri { at, clip: [1.0; 3], index: None }
        })
        .collect()
}

/// The samples a rasterizer covers of each triangle (an occlusion query each).
fn covered(rig: &Rig, tris: &[Tri], drawn: &Drawn) -> Vec<u64> {
    const DRAW: &str = "ByteAddressBuffer v : register(t0); cbuffer C : register(b0) { uint first; };\n\
        float4 vs(uint i : SV_VertexID) : SV_Position { return asfloat(v.Load4((first + i) * 16)); }\n\
        float4 ps() : SV_Target { return 1; }";
    let words: Vec<u32> = tris.iter().flat_map(|t| t.at).flatten().map(f32::to_bits).collect();
    let corners = rig.uploaded(0, &words, words.len() * 4);
    let d = &rig.device;
    // SAFETY: every object lives until `submit` has waited for the card.
    unsafe {
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 1 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), ..Default::default() };
        let mut blob = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).expect("root");
        let blob = blob.expect("root");
        let root: ID3D12RootSignature = d
            .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()))
            .expect("root");
        let vs = crate::host::compile(DRAW, windows::core::s!("vs"), windows::core::s!("vs_5_1")).expect("vs");
        let ps = crate::host::compile(DRAW, windows::core::s!("ps"), windows::core::s!("ps_5_1")).expect("ps");
        let code = |c: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: c.as_ptr().cast(), BytecodeLength: c.len() };
        let sampled = DXGI_SAMPLE_DESC { Count: drawn.samples, Quality: 0 };
        let mut pso = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(&vs),
            PS: code(&ps),
            SampleMask: u32::MAX,
            RasterizerState: drawn.raster(),
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: sampled,
            ..Default::default()
        };
        pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        pso.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let pso: ID3D12PipelineState = d.CreateGraphicsPipelineState(&pso).expect("pipeline");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 128,
            Height: 128,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: sampled,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut target: Option<ID3D12Resource> = None;
        d.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
            &mut target,
        )
        .expect("target");
        let views: ID3D12DescriptorHeap = d
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .expect("views");
        let view = views.GetCPUDescriptorHandleForHeapStart();
        d.CreateRenderTargetView(target.as_ref(), None, view);
        let mut queries: Option<ID3D12QueryHeap> = None;
        d.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: tris.len() as u32, NodeMask: 0 }, &mut queries)
            .expect("queries");
        let queries = queries.expect("queries");
        let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, tris.len() * 8);
        let l = &rig.list;
        l.SetGraphicsRootSignature(&root);
        l.SetPipelineState(&pso);
        l.SetGraphicsRootShaderResourceView(1, corners.GetGPUVirtualAddress());
        l.OMSetRenderTargets(1, Some(&view), false, None);
        l.RSSetViewports(&[drawn.viewport()]);
        l.RSSetScissorRects(&[drawn.rect()]);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        for k in 0..tris.len() as u32 {
            l.SetGraphicsRoot32BitConstant(0, k * 3, 0);
            l.BeginQuery(&queries, D3D12_QUERY_TYPE_OCCLUSION, k);
            l.DrawInstanced(3, 1, 0, 0);
            l.EndQuery(&queries, D3D12_QUERY_TYPE_OCCLUSION, k);
        }
        l.ResolveQueryData(&queries, D3D12_QUERY_TYPE_OCCLUSION, 0, tris.len() as u32, &back, 0);
        rig.submit();
        rig.read(&back, tris.len())
    }
}

#[test]
fn nothing_a_rasterizer_covers_is_called_cullable() {
    let rig = rig();
    let (right, planted) = (kit(&rig, false), kit(&rig, true));
    let fractional = [3.3, 1.7, 57.4, 41.9];
    let mut seen = [0usize; 10];
    let (mut missed, mut uncovered, mut caught) = (0usize, 0usize, 0usize);
    for (cull, ccw, samples, view, scissor) in [
        (D3D12_CULL_MODE_BACK, false, 1, PLAIN.view, PLAIN.scissor),
        (D3D12_CULL_MODE_BACK, true, 1, fractional, [0, 0, 128, 128]),
        (D3D12_CULL_MODE_FRONT, false, 1, fractional, [7, 9, 40, 33]),
        (D3D12_CULL_MODE_NONE, false, 1, PLAIN.view, PLAIN.scissor),
        (D3D12_CULL_MODE_NONE, false, 4, fractional, [0, 0, 128, 128]),
        (D3D12_CULL_MODE_BACK, false, 4, PLAIN.view, PLAIN.scissor),
        (D3D12_CULL_MODE_BACK, false, 8, PLAIN.view, PLAIN.scissor),
    ] {
        let drawn = Drawn { cull, ccw, samples, view, scissor };
        let tris = random(view, 6000);
        let truth = covered(&rig, &tris, &drawn);
        let (each, n) = count(&rig, &right, &tris, &drawn);
        assert_eq!(n[0] as usize, tris.len(), "{drawn:?}");
        let cullable = |c: u32| (BACKFACE..=NO_SAMPLE).contains(&c);
        for (k, (&class, &samples)) in each.iter().zip(&truth).enumerate() {
            seen[class as usize] += 1;
            assert!(!cullable(class) || samples == 0, "{drawn:?}: triangle {k} covers {samples} samples, class {class}: {:?}", tris[k].at);
            if samples == 0 {
                uncovered += 1;
                missed += usize::from(!cullable(class));
            }
        }
        let (each, _) = count(&rig, &planted, &tris, &drawn);
        let found = each.iter().zip(&truth).filter(|(c, s)| cullable(**c) && **s > 0).count();
        if cull != D3D12_CULL_MODE_NONE {
            assert!(found > 100, "{drawn:?}: the planted facing is caught only {found} times");
        }
        caught += found;
    }
    println!(
        "classes {seen:?}; of {uncovered} triangles that cover no sample {missed} are said to survive ({:.1} %); the planted facing caught {caught} times",
        missed as f64 * 100.0 / uncovered as f64
    );
    for class in BACKFACE..=UNEXAMINED {
        assert!(seen[class as usize] >= 20, "class {class} seen {} times", seen[class as usize]);
    }
}

#[test]
fn the_switch_counts_only_when_asked() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("cull"), Some("on")] {
        assert!(!asked(off), "{off:?}");
    }
    assert!(asked(Some("count")) && asked(Some(" 1 ")));
}
