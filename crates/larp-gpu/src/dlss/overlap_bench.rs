//! RR-OVERLAP-1: Ray Reconstruction on a compute queue beside a load on the graphics queue, against
//! both one after the other, outside the game; and whether its picture is the same there.

use std::mem::ManuallyDrop;

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use super::bench::half;
use super::*;
use crate::rr::bench::{Rig, noise};

const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;

/// The loads: `geometry` is depth alone, many small triangles; `pixels` fills three targets from
/// large ones; `compute` is many small dispatches with a barrier behind each.
const SHADERS: &str = "
cbuffer C : register(b0) { uint work; uint grid; uint pad0; uint pad1; };
RWByteAddressBuffer Out : register(u0);
float spin(float x, uint n) { [loop] for (uint i = 0; i < n; i++) x = mad(x, 1.0001f, frac(x) * 0.37f + 0.11f) - floor(x); return x; }
float4 small(uint v : SV_VertexID, uint i : SV_InstanceID) : SV_Position {
    uint t = v / 3; uint2 cell = uint2(t % grid, t / grid);
    float2 at = (float2(cell) + float2(v % 3 == 1, v % 3 == 2)) / float(grid);
    return float4(at * 2 - 1, frac(spin(at.x + i, work)) * 0.5f + 0.25f, 1);
}
float4 large(uint v : SV_VertexID, uint i : SV_InstanceID) : SV_Position {
    return float4(v == 1 ? 3 : -1, v == 2 ? -3 : 1, 0.5f, 1);
}
struct To { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; };
To shade(float4 p : SV_Position) { To o; float x = spin(p.x * 0.01f + p.y, work); o.a = x; o.b = x * 2; o.c = x * 3; return o; }
[numthreads(64, 1, 1)] void jobs(uint3 id : SV_DispatchThreadID) {
    uint at = (id.x * 4) & 0xfffff;
    Out.Store(at, asuint(spin(asfloat(Out.Load(at)) + id.x, work)));
}";

// (The `windows` crate has it behind a feature nothing else here needs.)
#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceFrequency(a_second: *mut i64) -> i32;
}

/// A queue of `kind` with one list and two timestamps around what it records.
struct Lane {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    stamps: ID3D12QueryHeap,
    back: ID3D12Resource,
    fence: ID3D12Fence,
}

impl Lane {
    /// On `queue`, or one made for it.
    fn new(rig: &Rig, kind: D3D12_COMMAND_LIST_TYPE, queue: Option<ID3D12CommandQueue>) -> Lane {
        // SAFETY: plain object creation.
        unsafe {
            let d = &rig.device;
            let queue = queue.unwrap_or_else(|| {
                d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).expect("a queue")
            });
            let allocator: ID3D12CommandAllocator = d.CreateCommandAllocator(kind).expect("an allocator");
            let list: ID3D12GraphicsCommandList = d.CreateCommandList(0, kind, &allocator, None).expect("a list");
            list.Close().expect("closes");
            let mut stamps = None;
            d.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)
                .expect("a query heap");
            let back = rig.buffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            Lane { queue, allocator, list, stamps: stamps.expect("a query heap"), back, fence }
        }
    }

    fn record(&self, work: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: the list's last run was waited for ([`run`]); our heap and buffer.
        unsafe {
            self.allocator.Reset().expect("resets");
            self.list.Reset(&self.allocator, None).expect("resets");
            self.list.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            work(&self.list);
            self.list.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            self.list.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
            self.list.Close().expect("the list closes");
        }
    }

    /// Where the last run began and ended, in ms of the processor's clock.
    fn span(&self) -> [f64; 2] {
        let (mut gpu, mut cpu, mut a_second, mut at) = (0, 0, 0i64, std::ptr::null_mut());
        // SAFETY: out pointers of ours; two timestamps read back from a run that ended.
        unsafe {
            self.queue.GetClockCalibration(&mut gpu, &mut cpu).expect("a clock");
            assert!(QueryPerformanceFrequency(&mut a_second) != 0);
            let rate = self.queue.GetTimestampFrequency().expect("a clock") as f64 / 1000.0;
            self.back.Map(0, None, Some(&mut at)).expect("maps");
            let stamps = at.cast::<[u64; 2]>().read();
            self.back.Unmap(0, None);
            stamps.map(|s| cpu as f64 / (a_second as f64 / 1000.0) - (gpu as f64 - s as f64) / rate)
        }
    }
}

/// Runs the recorded lists of `lanes`, let go together; the ms from the first's start to the last's
/// end, each one's own, and those in which all of them ran.
fn run(gate: &ID3D12Fence, value: &mut u64, lanes: &[&Lane]) -> (f64, Vec<f64>, f64) {
    *value += 1;
    // SAFETY: closed lists on their own queues, and our fences.
    unsafe {
        for l in lanes {
            l.queue.Wait(gate, *value).expect("a wait");
            l.queue.ExecuteCommandLists(&[Some(l.list.cast().expect("a list"))]);
            l.queue.Signal(&l.fence, *value).expect("a signal");
        }
        std::thread::sleep(std::time::Duration::from_micros(300));
        gate.Signal(*value).expect("a signal");
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while lanes.iter().any(|l| l.fence.GetCompletedValue() < *value) {
            assert!(std::time::Instant::now() < until, "a list did not run");
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
    let spans: Vec<[f64; 2]> = lanes.iter().map(|l| l.span()).collect();
    let from = spans.iter().map(|s| s[0]).fold(f64::MAX, f64::min);
    let to = spans.iter().map(|s| s[1]).fold(f64::MIN, f64::max);
    // (Of two: how long both stood between their own two timestamps.)
    let both = spans.iter().map(|s| s[1]).fold(f64::MAX, f64::min) - spans.iter().map(|s| s[0]).fold(f64::MIN, f64::max);
    (to - from, spans.iter().map(|s| s[1] - s[0]).collect(), both.max(0.0))
}

/// What Ray Reconstruction is given, of noise.
struct Given {
    render: [u32; 2],
    color: ID3D12Resource,
    albedo: ID3D12Resource,
    specular: ID3D12Resource,
    normals: ID3D12Resource,
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    hit: ID3D12Resource,
    identity: [[f32; 4]; 4],
    projection: Option<[[f32; 4]; 4]>,
}

impl Given {
    fn new(rig: &Rig, render: [u32; 2]) -> Given {
        let halves = |seed, from: f32, to: f32| {
            let mut next = noise(seed);
            rig.texture(render, DXGI_FORMAT_R16G16B16A16_FLOAT, READ, true, move |t| {
                for (i, h) in t.chunks_exact_mut(2).enumerate() {
                    let v = from + (to - from) * (next() & 0xff) as f32 / 255.0;
                    h.copy_from_slice(&half(if i == 3 { 1.0 } else { v }).to_le_bytes());
                }
            })
        };
        let mut next = noise(4);
        Given {
            render,
            color: halves(1, 0.0, 6.0),
            albedo: halves(2, 0.0, 1.0),
            specular: halves(3, 0.0, 0.2),
            normals: rig.texture(render, DXGI_FORMAT_R16G16B16A16_FLOAT, READ, true, |t| {
                for (h, v) in t.chunks_exact_mut(2).zip([0.0, 0.6, 0.8, 0.4]) {
                    h.copy_from_slice(&half(v).to_le_bytes());
                }
            }),
            depth: rig.texture(render, DXGI_FORMAT_R32_FLOAT, READ, false, move |t| {
                t.copy_from_slice(&(0.01 + (next() & 0xff) as f32 / 1024.0).to_le_bytes());
            }),
            vectors: rig.texture(render, DXGI_FORMAT_R16G16_FLOAT, READ, false, |t| t.fill(0)),
            hit: rig.texture(render, DXGI_FORMAT_R16_FLOAT, READ, true, |t| t.copy_from_slice(&half(5.0).to_le_bytes())),
            identity: std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c)))),
            projection: view_to_clip([0.1, 5000.0], 0.8, render[0] as f32 / render[1] as f32, true),
        }
    }

    fn evaluate(&self, ngx: &Ngx, feature: &Feature, list: &ID3D12GraphicsCommandList, out: &ID3D12Resource, frame: i32) {
        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
        let jitter = [halton(frame % 32 + 1, 2) - 0.5, halton(frame % 32 + 1, 3) - 0.5];
        let [color, out, depth, vectors] = [&self.color, out, &self.depth, &self.vectors].map(Interface::as_raw);
        set_eval_common(&map, color, out, depth, vectors, None, jitter, [1.0; 2], self.render, 20.0, 1.0, frame == 0);
        map.set_resource(c"DLSS.Input.DiffuseAlbedo", self.albedo.as_raw());
        map.set_resource(c"DLSS.Input.SpecularAlbedo", self.specular.as_raw());
        map.set_resource(c"GBuffer.Normals", self.normals.as_raw());
        map.set_resource(c"GBuffer.Roughness", std::ptr::null_mut());
        map.set_resource(c"DLSSD.SpecularHitDistance", self.hit.as_raw());
        map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", std::ptr::null_mut());
        map.set_pointer(c"WorldToViewMatrix", self.identity.as_ptr().cast());
        map.set_pointer(c"ViewToClipMatrix", self.projection.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()));
        // SAFETY: an open list, a live feature and its map; every texture lives on.
        let result = unsafe { (ngx.evaluate)(list.as_raw(), feature.handle as *const c_void, map.params, std::ptr::null()) };
        assert!(succeeded(result), "{}", result_text(result));
    }
}

struct Loads {
    root: ID3D12RootSignature,
    geometry: ID3D12PipelineState,
    pixels: ID3D12PipelineState,
    compute: ID3D12PipelineState,
    /// Keep the views' textures alive.
    _targets: [ID3D12Resource; 3],
    _depth: ID3D12Resource,
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
    words: ID3D12Resource,
    size: [u32; 2],
}

const LOADS: [&str; 3] = ["geometry", "pixels", "compute"];

impl Loads {
    fn new(rig: &Rig, size: [u32; 2]) -> Loads {
        let d = &rig.device;
        let root = crate::host::root_signature_from_params(
            d,
            &[crate::host::root_param_constants(0, 4), crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
        )
        .expect("a root signature");
        let code = |entry, target| crate::host::compile(SHADERS, entry, target).expect("compiles");
        let (small, large, shade, jobs) =
            (code(s!("small"), s!("vs_5_1")), code(s!("large"), s!("vs_5_1")), code(s!("shade"), s!("ps_5_1")), code(s!("jobs"), s!("cs_5_1")));
        let bytes = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        let made = |format, flags, state| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut t = None::<ID3D12Resource>;
            // SAFETY: plain object creation.
            unsafe { d.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut t) }.expect("a texture");
            t.expect("a texture")
        };
        let targets = std::array::from_fn(|_| {
            made(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET)
        });
        let depth = made(DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        // SAFETY: plain object creation from live code and textures.
        unsafe {
            let heap = |kind, n| {
                d.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: n, ..Default::default() })
                    .expect("a heap")
            };
            let (rtvs, dsvs) = (heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 3), heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1));
            let step = d.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            for (i, t) in targets.iter().enumerate() {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtvs.GetCPUDescriptorHandleForHeapStart().ptr + i * step };
                d.CreateRenderTargetView(t, None, at);
            }
            d.CreateDepthStencilView(&depth, None, dsvs.GetCPUDescriptorHandleForHeapStart());
            let graphics = |vs: &[u8], ps: Option<&[u8]>, colours: u32, deep: bool| {
                let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: bytes(vs),
                    PS: ps.map(bytes).unwrap_or_default(),
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: colours,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                for i in 0..colours as usize {
                    desc.RTVFormats[i] = DXGI_FORMAT_R16G16B16A16_FLOAT;
                    desc.BlendState.RenderTarget[i].RenderTargetWriteMask = 15;
                }
                if deep {
                    desc.DSVFormat = DXGI_FORMAT_D32_FLOAT;
                    desc.DepthStencilState.DepthEnable = true.into();
                    desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
                    desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                }
                d.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc).expect("a pipeline")
            };
            let geometry = graphics(&small, None, 0, true);
            let pixels = graphics(&large, Some(&shade), 3, false);
            let compute = d
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: bytes(&jobs),
                    ..Default::default()
                })
                .expect("a pipeline");
            // (A buffer in the PC's memory cannot be written by the card: its own heap.)
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1 << 20,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut words = None::<ID3D12Resource>;
            d.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut words).expect("a buffer");
            Loads { root, geometry, pixels, compute, _targets: targets, _depth: depth, rtvs, dsvs, words: words.expect("a buffer"), size }
        }
    }

    /// `count` of load `which` (a place in [`LOADS`]).
    fn record(&self, list: &ID3D12GraphicsCommandList, which: usize, count: u32) {
        const GRID: u32 = 512;
        let set = |constants: [u32; 4], compute: bool| {
            // SAFETY: an open list with our root signature set.
            unsafe {
                if compute {
                    list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                } else {
                    list.SetGraphicsRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                }
            }
        };
        // SAFETY: an open list; our live pipelines, targets and buffer, in the states they are made in.
        unsafe {
            if which == 2 {
                list.SetComputeRootSignature(&self.root);
                list.SetPipelineState(&self.compute);
                list.SetComputeRootUnorderedAccessView(1, self.words.GetGPUVirtualAddress());
                set([60, 0, 0, 0], true);
                for _ in 0..count {
                    list.Dispatch(256, 1, 1);
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::transmute_copy(&self.words) }),
                        },
                    }]);
                }
                return;
            }
            list.SetGraphicsRootSignature(&self.root);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            let [w, h] = self.size;
            list.RSSetViewports(&[D3D12_VIEWPORT { Width: w as f32, Height: h as f32, MaxDepth: 1.0, ..Default::default() }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 }]);
            if which == 0 {
                let dsv = self.dsvs.GetCPUDescriptorHandleForHeapStart();
                list.OMSetRenderTargets(0, None, false, Some(&dsv));
                list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                list.SetPipelineState(&self.geometry);
                set([24, GRID, 0, 0], false);
                list.DrawInstanced(GRID * GRID * 3, count, 0, 0);
            } else {
                let first = self.rtvs.GetCPUDescriptorHandleForHeapStart();
                list.OMSetRenderTargets(3, Some(&first), true, None);
                list.SetPipelineState(&self.pixels);
                set([40, 0, 0, 0], false);
                list.DrawInstanced(3, count, 0, 0);
            }
        }
    }
}

/// A barrier for every unordered write before it: what follows starts once they have ended.
fn all_done(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }) },
    };
    // SAFETY: an open list.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn middle(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `LARP_ASYNC_COMPUTE=1 LARP_DLSS_PATH=<bin\dlss> <larp-gpu test binary> --ignored --exact --nocapture
/// dlss::overlap_bench::ray_reconstruction_beside_a_load`, with nothing else on the card. Per
/// render size: the same picture from a compute list as from a direct one (and from a second direct
/// feature: the control), then per load the ms of both in one direct list (twice: the control)
/// and of Ray Reconstruction on the compute queue beside the load on the graphics queue.
///
/// The queues matter: on the host's own two a plain compute load beside `geometry` saves 5.4 of 11.5 ms
/// (the positive control), on two more queues made in the same process everything runs in sequence,
/// the control too. Read no number of a pair whose control shows no overlap.
#[test]
#[ignore = "requires an NVIDIA card and LARP_DLSS_PATH; a measurement"]
fn ray_reconstruction_beside_a_load() {
    println!("{}", prepare().expect("NGX"));
    let ngx = NGX.get().unwrap();
    let host = crate::host::host().expect("the host device");
    let rig = Rig::new(host.device.clone().into());
    const OUTPUT: [u32; 2] = [3440, 1440];
    assert!(crate::queues::async_compute(), "LARP_ASYNC_COMPUTE=1, as the game runs");
    let of_the_game = host.both_queues();
    // SAFETY: plain object creation.
    let gate: ID3D12Fence = unsafe { rig.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
    let mut value = 0;
    let loads = Loads::new(&rig, OUTPUT);
    for (pair, render) in [(true, OUTPUT), (true, [1720, 720]), (false, OUTPUT)] {
        let [direct_queue, compute_queue] = if pair { of_the_game.clone().map(Some) } else { [None, None] };
        println!("--- {}", if pair { "the host's own two queues, as in the game" } else { "two more queues made here" });
        let graphics = Lane::new(&rig, D3D12_COMMAND_LIST_TYPE_DIRECT, direct_queue);
        let compute = Lane::new(&rig, D3D12_COMMAND_LIST_TYPE_COMPUTE, compute_queue);
        // A second list on the graphics queue, behind the first.
        let behind = Lane::new(&rig, D3D12_COMMAND_LIST_TYPE_DIRECT, Some(graphics.queue.clone()));
        let given = Given::new(&rig, render);
        let ctx = Context {
            flags: FFX_HDR | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE,
            max_render: render,
            max_upscale: OUTPUT,
            feature: Mutex::new(None),
            dispatches: AtomicU64::new(0),
            refused: Mutex::new(None),
            rr_feature: Mutex::new(None),
            rr_refused: Mutex::new(None),
            fsr: None,
        };
        // Two features made and run on direct lists, one on compute lists, each with its picture.
        let of = |lane: &Lane, value: &mut u64| {
            let mut made = None;
            lane.record(|list| made = make_feature(ngx, &ctx, list.as_raw(), render, OUTPUT, true, Some(true)));
            run(&gate, value, &[lane]);
            let out = rig.texture(OUTPUT, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, |t| t.fill(0));
            (made.expect("a feature"), out)
        };
        let direct = of(&graphics, &mut value);
        let again = of(&graphics, &mut value);
        let beside = of(&compute, &mut value);
        let mut frame = 0;
        let mut differs = [0usize; 2];
        for _ in 0..12 {
            for (lane, (feature, out)) in [(&graphics, &direct), (&graphics, &again), (&compute, &beside)] {
                lane.record(|list| given.evaluate(ngx, feature, list, out, frame));
                run(&gate, &mut value, &[lane]);
            }
            frame += 1;
            let pictures = [&direct.1, &again.1, &beside.1].map(|o| rig.read(o, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            assert!(pictures[0].iter().any(|&b| b != 0), "a picture was written");
            for (d, p) in differs.iter_mut().zip(&pictures[1..]) {
                *d += p.chunks_exact(8).zip(pictures[0].chunks_exact(8)).filter(|(a, b)| a != b).count();
            }
        }
        println!(
            "{}x{}: texels of 12 frames that differ from the direct queue's: a second direct feature {}, the compute queue's {}",
            render[0], render[1], differs[0], differs[1]
        );
        let alone = |lane: &Lane, (feature, out): &(Feature, ID3D12Resource), frame: &mut i32, value: &mut u64| {
            lane.record(|list| given.evaluate(ngx, feature, list, out, *frame));
            *frame += 1;
            run(&gate, value, &[lane]).0
        };
        let (mut on_direct, mut on_compute) = (Vec::new(), Vec::new());
        for i in 0..40 {
            let t = [alone(&graphics, &direct, &mut frame, &mut value), alone(&compute, &beside, &mut frame, &mut value)];
            if i >= 10 {
                on_direct.push(t[0]);
                on_compute.push(t[1]);
            }
        }
        let rr = middle(on_direct);
        println!("{}x{}: RR alone, direct queue {rr:.3} ms, compute queue {:.3}", render[0], render[1], middle(on_compute));
        for (which, name) in LOADS.into_iter().enumerate() {
            // As long as RR alone, by one trial of a guess and one of its correction.
            let mut count = 8;
            for _ in 0..4 {
                let mut took = 0.0;
                for _ in 0..4 {
                    graphics.record(|list| loads.record(list, which, count));
                    took = run(&gate, &mut value, &[&graphics]).0;
                }
                count = ((f64::from(count) * rr / took.max(0.001)) as u32).clamp(1, 20_000);
            }
            let mut took: [Vec<f64>; 6] = Default::default();
            for i in 0..50 {
                let mut now = [0.0; 6];
                graphics.record(|list| loads.record(list, which, count));
                now[0] = run(&gate, &mut value, &[&graphics]).0;
                for at in [1, 2] {
                    graphics.record(|list| {
                        given.evaluate(ngx, &direct.0, list, &direct.1, frame);
                        loads.record(list, which, count);
                    });
                    now[at] = run(&gate, &mut value, &[&graphics]).0;
                    frame += 1;
                }
                compute.record(|list| given.evaluate(ngx, &beside.0, list, &beside.1, frame));
                graphics.record(|list| loads.record(list, which, count));
                frame += 1;
                let (both, own, _) = run(&gate, &mut value, &[&compute, &graphics]);
                (now[3], now[4], now[5]) = (both, own[0], own[1]);
                if i >= 10 {
                    took.iter_mut().zip(now).for_each(|(t, n)| t.push(n));
                }
            }
            let [load, one, same, both, rr_beside, load_beside] = took.map(middle);
            println!(
                "{}x{} beside {name} (x{count}, {load:.3} ms alone): one after the other {one:.3} ms, again {same:.3}; \
                 on two queues {both:.3} (RR {rr_beside:.3}, load {load_beside:.3}): saves {:.3} ms",
                render[0],
                render[1],
                one - both
            );
            // What the numbers above rest on. The bench sees an overlap where the card makes one: a
            // plain compute load on the compute queue beside this load, against both in one list. And
            // what one list alone overlaps: the load ahead of RR, the load twice.
            let mut took: [Vec<f64>; 7] = Default::default();
            let jobs = (3501.0 * rr / 5.736) as u32;
            for i in 0..30 {
                let mut now = [0.0; 7];
                graphics.record(|list| {
                    loads.record(list, 2, jobs);
                    loads.record(list, which, count);
                });
                now[0] = run(&gate, &mut value, &[&graphics]).0;
                compute.record(|list| loads.record(list, 2, jobs));
                graphics.record(|list| loads.record(list, which, count));
                let (both, own, _) = run(&gate, &mut value, &[&compute, &graphics]);
                (now[1], now[5], now[6]) = (both, own[0], own[1]);
                graphics.record(|list| {
                    loads.record(list, which, count);
                    given.evaluate(ngx, &direct.0, list, &direct.1, frame);
                });
                now[2] = run(&gate, &mut value, &[&graphics]).0;
                frame += 1;
                graphics.record(|list| {
                    loads.record(list, which, count);
                    loads.record(list, which, count);
                });
                now[3] = run(&gate, &mut value, &[&graphics]).0;
                graphics.record(|list| {
                    given.evaluate(ngx, &direct.0, list, &direct.1, frame);
                    all_done(list);
                    loads.record(list, which, count);
                });
                now[4] = run(&gate, &mut value, &[&graphics]).0;
                frame += 1;
                if i >= 8 {
                    took.iter_mut().zip(now).for_each(|(t, n)| t.push(n));
                }
            }
            let [jobs_one, jobs_both, load_first, twice, drained, jobs_own, beside_own] = took.map(middle);
            println!(
                "    control, plain compute in RR's place: one after the other {jobs_one:.3} ms, on two queues {jobs_both:.3} (compute {jobs_own:.3}, load {beside_own:.3}): \
                 saves {:.3}; one list: the load ahead of RR {load_first:.3}, the load twice {twice:.3}, \
                 RR, a barrier, the load {drained:.3}",
                jobs_one - jobs_both
            );
            // RR and the load as two lists of one queue, each with its own time; then loads as short
            // as the work the next frame could lend (a tenth and a quarter of RR).
            let mut took: [Vec<f64>; 6] = Default::default();
            for i in 0..30 {
                let mut now = [0.0; 6];
                graphics.record(|list| given.evaluate(ngx, &direct.0, list, &direct.1, frame));
                behind.record(|list| loads.record(list, which, count));
                frame += 1;
                let (_, own, _) = run(&gate, &mut value, &[&graphics, &behind]);
                (now[0], now[1]) = (own[0], own[1]);
                for (at, part) in [(2, 10), (4, 4)] {
                    let few = (count / part).max(1);
                    graphics.record(|list| {
                        given.evaluate(ngx, &direct.0, list, &direct.1, frame);
                        loads.record(list, which, few);
                    });
                    now[at] = run(&gate, &mut value, &[&graphics]).0;
                    frame += 1;
                    compute.record(|list| given.evaluate(ngx, &beside.0, list, &beside.1, frame));
                    graphics.record(|list| loads.record(list, which, few));
                    now[at + 1] = run(&gate, &mut value, &[&compute, &graphics]).0;
                    frame += 1;
                }
                if i >= 8 {
                    took.iter_mut().zip(now).for_each(|(t, n)| t.push(n));
                }
            }
            let [first, second, tenth, tenth_both, quarter, quarter_both] = took.map(middle);
            println!(
                "    two lists of one queue: RR {first:.3}, the load behind it {second:.3}; a tenth of the load: one list \
                 {tenth:.3}, two queues {tenth_both:.3}, saves {:.3}; a quarter: {quarter:.3}, {quarter_both:.3}, saves {:.3}",
                tenth - tenth_both,
                quarter - quarter_both
            );
        }
    }
}

/// `LARP_RR_QUEUE`'s claim, for the one thing the software adapter cannot show: ONE feature, made
/// on a direct list as the game makes it, evaluated on the host's graphics and compute queues in
/// turn (and on the compute queue alone), gives every texel a feature that never leaves the graphics
/// queue gives, over 24 frames of its history.
///
/// `LARP_ASYNC_COMPUTE=1 LARP_DLSS_PATH=<bin\dlss> <larp-gpu test binary> --ignored --exact --nocapture
/// dlss::overlap_bench::one_feature_on_either_queue_gives_the_same_picture`, no game running; seconds.
#[test]
#[ignore = "requires an NVIDIA card and LARP_DLSS_PATH"]
fn one_feature_on_either_queue_gives_the_same_picture() {
    println!("{}", prepare().expect("NGX"));
    let ngx = NGX.get().unwrap();
    let host = crate::host::host().expect("the host device");
    let rig = Rig::new(host.device.clone().into());
    const OUTPUT: [u32; 2] = [3440, 1440];
    assert!(crate::queues::async_compute(), "LARP_ASYNC_COMPUTE=1, as the game runs");
    let [direct_queue, compute_queue] = host.both_queues();
    // SAFETY: plain object creation.
    let gate: ID3D12Fence = unsafe { rig.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence");
    let mut value = 0;
    let graphics = Lane::new(&rig, D3D12_COMMAND_LIST_TYPE_DIRECT, Some(direct_queue));
    let compute = Lane::new(&rig, D3D12_COMMAND_LIST_TYPE_COMPUTE, Some(compute_queue));
    for render in [OUTPUT, [1720, 720]] {
        let given = Given::new(&rig, render);
        let ctx = Context {
            flags: FFX_HDR | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE,
            max_render: render,
            max_upscale: OUTPUT,
            feature: Mutex::new(None),
            dispatches: AtomicU64::new(0),
            refused: Mutex::new(None),
            rr_feature: Mutex::new(None),
            rr_refused: Mutex::new(None),
            fsr: None,
        };
        let made: [(Feature, ID3D12Resource); 4] = std::array::from_fn(|_| {
            let mut made = None;
            graphics.record(|list| made = make_feature(ngx, &ctx, list.as_raw(), render, OUTPUT, true, Some(true)));
            run(&gate, &mut value, &[&graphics]);
            let out = rig.texture(OUTPUT, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, |t| t.fill(0));
            (made.expect("a feature"), out)
        });
        let mut differs = [0usize; 3];
        for frame in 0..24 {
            // The graphics queue twice (the second is the control), the compute queue behind a first
            // frame on the graphics queue, as the game goes, and turns of three frames.
            let aside = [false, false, frame > 0, frame / 3 % 2 == 1];
            for ((feature, out), aside) in made.iter().zip(aside) {
                let lane = if aside { &compute } else { &graphics };
                lane.record(|list| given.evaluate(ngx, feature, list, out, frame));
                run(&gate, &mut value, &[lane]);
            }
            let pictures = [0, 1, 2, 3].map(|i| rig.read(&made[i].1, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            assert!(pictures[0].iter().any(|&b| b != 0), "a picture was written");
            for (d, p) in differs.iter_mut().zip(&pictures[1..]) {
                *d += p.chunks_exact(8).zip(pictures[0].chunks_exact(8)).filter(|(a, b)| a != b).count();
            }
        }
        println!(
            "{}x{}: texels of 24 frames that differ from the graphics queue's: a second feature there {}, on the compute queue {}, in turns {}",
            render[0], render[1], differs[0], differs[1], differs[2]
        );
        assert_eq!(differs, [0; 3]);
    }
}
