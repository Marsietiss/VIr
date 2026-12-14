//! The card's side of `the_card_reads_point_and_linear_as_the_title_means_them`: one compute
//! dispatch that reads a small texture through the samplers given.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::core::{Interface, PCSTR, s};

/// The levels, rows of four, two and one texel, every row the same.
const LEVELS: [&[f32]; 3] = [&[0.0, 0.0, 1.0, 1.0], &[10.0, 12.0], &[20.0]];
/// A row's bytes in the upload, and a level's.
const PITCH: usize = 256;
const LEVEL: usize = 4 * PITCH;

/// What each of the first `n` samplers reads (four reads), and the `n` behind them as comparison
/// samplers (the fifth).
pub(super) fn reads(samplers: &[D3D12_SAMPLER_DESC], n: usize) -> Vec<[f32; 5]> {
    assert_eq!(samplers.len(), 2 * n);
    let source = format!(
        "Texture2D<float> t : register(t0); RWByteAddressBuffer o : register(u0);\n\
         SamplerState p[{n}] : register(s0); SamplerComparisonState c[{n}] : register(s{n});\n\
         [numthreads(1,1,1)] void main() {{ [unroll] for (uint k = 0; k < {n}; k++) {{\n\
         o.Store4(k*32, asuint(float4(t.SampleLevel(p[k], float2(.48,.5), 0), t.SampleLevel(p[k], float2(.48,.5), 1),\n\
         t.SampleLevel(p[k], float2(.1,.5), .4), t.SampleLevel(p[k], float2(.1,.5), 2))));\n\
         o.Store(k*32+16, asuint(t.SampleCmpLevelZero(c[k], float2(.48,.5), .5))); }} }}\n"
    );
    // SAFETY: D3D12 calls on live objects with valid descriptions, recorded, run and waited for
    // here; every pointer is to a local that outlives its call.
    unsafe {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let made = D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        );
        if let Err(e) = made {
            let text = errors.map(|b| {
                let bytes = std::slice::from_raw_parts(
                    b.GetBufferPointer().cast::<u8>(),
                    b.GetBufferSize(),
                );
                String::from_utf8_lossy(bytes).into_owned()
            });
            panic!("the program: {e} {text:?}\n{source}");
        }
        let code = code.expect("the program");

        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
        let device = device.expect("a device");
        let range = |kind, count: usize| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count as u32,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 2 * n),
        ];
        let table = |r: &D3D12_DESCRIPTOR_RANGE| D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: r,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let output = crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0);
        let root = crate::host::root_signature_from_params(
            &device,
            &[table(&ranges[0]), table(&ranges[1]), output],
        )
        .expect("a root signature");
        let pipeline: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a pipeline");

        let resource = |heap, texture: bool, state, flags| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: if texture {
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D
                } else {
                    D3D12_RESOURCE_DIMENSION_BUFFER
                },
                Width: if texture { 4 } else { 1 << 16 },
                Height: if texture { 4 } else { 1 },
                DepthOrArraySize: 1,
                MipLevels: if texture { LEVELS.len() as u16 } else { 1 },
                Format: if texture {
                    DXGI_FORMAT_R32_FLOAT
                } else {
                    DXGI_FORMAT_UNKNOWN
                },
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: if texture {
                    D3D12_TEXTURE_LAYOUT_UNKNOWN
                } else {
                    D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                },
                Flags: flags,
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut made,
                )
                .expect("a resource");
            made.expect("a resource")
        };
        let none = D3D12_RESOURCE_FLAG_NONE;
        let up = resource(
            D3D12_HEAP_TYPE_UPLOAD,
            false,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            none,
        );
        let back = resource(
            D3D12_HEAP_TYPE_READBACK,
            false,
            D3D12_RESOURCE_STATE_COPY_DEST,
            none,
        );
        let out = resource(
            D3D12_HEAP_TYPE_DEFAULT,
            false,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let texture = resource(
            D3D12_HEAP_TYPE_DEFAULT,
            true,
            D3D12_RESOURCE_STATE_COPY_DEST,
            none,
        );
        let mut at = std::ptr::null_mut();
        up.Map(0, None, Some(&mut at)).expect("the upload");
        for (level, row) in LEVELS.iter().enumerate() {
            for y in 0..row.len() {
                let to = at.cast::<u8>().add(level * LEVEL + y * PITCH);
                std::ptr::copy_nonoverlapping(row.as_ptr().cast::<u8>(), to, 4 * row.len());
            }
        }
        up.Unmap(0, None);

        let heap = |kind, count: usize| -> ID3D12DescriptorHeap {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("a heap")
        };
        let views = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1);
        device.CreateShaderResourceView(&texture, None, views.GetCPUDescriptorHandleForHeapStart());
        let filters = heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 2 * n);
        let step =
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        for (k, desc) in samplers.iter().enumerate() {
            let first = filters.GetCPUDescriptorHandleForHeapStart();
            device.CreateSampler(
                desc,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: first.ptr + k * step,
                },
            );
        }

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("a queue");
        let store: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &store, &pipeline)
            .expect("a list");
        let becomes = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // (a borrowed pointer: the barrier never releases it)
                    pResource: std::mem::transmute_copy(r),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        for (level, row) in LEVELS.iter().enumerate() {
            let side = row.len() as u32;
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: level as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: (level * LEVEL) as u64,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32_FLOAT,
                            Width: side,
                            Height: side,
                            Depth: 1,
                            RowPitch: PITCH as u32,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        list.ResourceBarrier(&[
            becomes(&texture, D3D12_RESOURCE_STATE_COPY_DEST, read),
            becomes(
                &out,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ]);
        list.SetDescriptorHeaps(&[Some(views.clone()), Some(filters.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
        list.SetComputeRootDescriptorTable(1, filters.GetGPUDescriptorHandleForHeapStart());
        list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[becomes(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&back, 0, &out, 0, (32 * n) as u64);
        list.Close().expect("the list");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("a signal");
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().expect("the device");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        device.GetDeviceRemovedReason().expect("the device");
        let mut at = std::ptr::null_mut();
        back.Map(0, None, Some(&mut at)).expect("the results");
        let all = std::slice::from_raw_parts(at.cast::<f32>(), 8 * n);
        (0..n)
            .map(|k| std::array::from_fn(|r| all[8 * k + r]))
            .collect()
    }
}
