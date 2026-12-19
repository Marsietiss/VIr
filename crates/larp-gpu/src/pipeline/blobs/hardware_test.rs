use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter3,
    IDXGIFactory4,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

use super::{RETAINED_MB_DEFAULT, Scope, Store, cached_blob, end, name, path_of, pipeline_in};
use crate::host;

const WORDS: usize = 64;
const BYTES: u64 = size_of::<[u32; WORDS]>() as u64;
const SHADER: &str = "
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    output.Store(4 * id.x, 3 * id.x + 1);
}
";

fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let mut resource = None;
    // SAFETY: the descriptors and the out pointer are live through creation.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            None,
            &mut resource,
        )
    }
    .unwrap();
    resource.unwrap()
}

fn compute_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    code: &[u8],
    store: &Store,
    name: &str,
) -> (ID3D12PipelineState, Vec<bool>) {
    let attempts = RefCell::new(Vec::new());
    let pipeline = pipeline_in(
        Some(store),
        name,
        "compute",
        |cached| {
            attempts.borrow_mut().push(cached.is_some());
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                CachedPSO: cached.map_or_else(D3D12_CACHED_PIPELINE_STATE::default, |bytes| {
                    D3D12_CACHED_PIPELINE_STATE {
                        pCachedBlob: bytes.as_ptr().cast(),
                        CachedBlobSizeInBytes: bytes.len(),
                    }
                }),
                ..Default::default()
            };
            // SAFETY: the root signature, shader and optional blob stay live through the call.
            let result = unsafe { device.CreateComputePipelineState(&desc) };
            drop(ManuallyDrop::into_inner(desc.pRootSignature));
            result
        },
        cached_blob,
    )
    .expect("create test compute PSO");
    (pipeline, attempts.into_inner())
}

fn dispatch(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pipeline: &ID3D12PipelineState,
    output: &ID3D12Resource,
) -> [u32; WORDS] {
    let readback = buffer(
        device,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let list_type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    // SAFETY: the queue, allocator, list, PSO and each referenced resource
    // stay live until the fence completes. CPU reads only the mapped range.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: list_type,
                ..Default::default()
            })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type).unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, list_type, &allocator, pipeline)
            .unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        list.SetComputeRootSignature(root);
        list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[host::transition(
            output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, output, 0, BYTES);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let registered = fence.SetEventOnCompletion(1, event);
        let waited = registered.map(|()| WaitForSingleObject(event, 10_000));
        CloseHandle(event).unwrap();
        assert_eq!(
            waited.unwrap(),
            WAIT_OBJECT_0,
            "compute readback fence wait"
        );
        device.GetDeviceRemovedReason().unwrap();
        assert_eq!(fence.GetCompletedValue(), 1);

        let mut mapped = std::ptr::null_mut();
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: BYTES as usize,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        let words = mapped.cast::<[u32; WORDS]>().read_unaligned();
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        words
    }
}

#[test]
#[ignore = "requires a native Windows D3D12 hardware adapter with persistent identity"]
fn native_windows_compute_blob_dispatch() {
    assert!(!host::on_wine(), "this test requires native Windows");
    // SAFETY: the default adapter selection matches the host, and the DXGI
    // lookup uses the LUID of that device.
    let (device, adapter, desc) = unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap();
        let desc = adapter.GetDesc1().unwrap();
        (device, adapter, desc)
    };
    assert_eq!(
        desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
        0,
        "the selected adapter must be hardware"
    );
    let description = String::from_utf16_lossy(&desc.Description);
    eprintln!("D3D12 adapter: {}", description.trim_end_matches('\0'));
    let identity = host::windows_pipeline_identity(&adapter, false)
        .expect("hardware adapter and driver identity");
    eprintln!("D3D12 driver version: {:016x}", identity.driver);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("pso-dispatch-{}-{stamp}", std::process::id()));
    let store = Store::new(&dir, Scope::NativeWindows(Some(identity)), RETAINED_MB_DEFAULT << 20);
    let root = host::root_signature_from_params(
        &device,
        &[host::root_param_descriptor(
            D3D12_ROOT_PARAMETER_TYPE_UAV,
            0,
        )],
    )
    .unwrap();
    let code = host::compile(SHADER, s!("main"), s!("cs_5_1")).unwrap();
    let name = name("compute", b"u0", &[&code], "");
    let output = || {
        buffer(
            &device,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
    };
    let cold_output = output();
    let warm_output = output();
    let expected = std::array::from_fn(|i| 3 * i as u32 + 1);

    let (cold, cold_attempts) = compute_pipeline(&device, &root, &code, &store, &name);
    assert_eq!(
        cold_attempts,
        [false],
        "cold PSO creation attempts with a blob"
    );
    assert_eq!(
        dispatch(&device, &root, &cold, &cold_output),
        expected,
        "cold readback"
    );
    drop(cold);
    end();
    let entry = path_of(store.entries.as_ref().unwrap(), &name);
    assert!(
        entry.is_file(),
        "the driver's cached blob was published on disk"
    );
    drop(store);

    let store = Store::new(&dir, Scope::NativeWindows(Some(identity)), RETAINED_MB_DEFAULT << 20);
    let (warm, warm_attempts) = compute_pipeline(&device, &root, &code, &store, &name);
    assert_eq!(
        warm_attempts,
        [true],
        "warm PSO must succeed with its disk blob on the first attempt"
    );
    assert_eq!(
        dispatch(&device, &root, &warm, &warm_output),
        expected,
        "warm readback"
    );
    eprintln!(
        "Cold and warm readbacks: all {WORDS} words matched (1, 4, …, 190); warm PSO accepted the disk blob"
    );

    std::fs::remove_file(&entry).unwrap();
    std::fs::remove_dir(entry.parent().unwrap()).unwrap();
    std::fs::remove_dir(store.entries.as_ref().unwrap()).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

/// Hardware memory probe (MEMORY-1): isolates WHY NVIDIA's D3D12 driver
/// retains private memory after `ID3D12PipelineState` destruction.
/// Measures OS WorkingSet & PrivateUsage (MB) across:
///   1) Cold compile of N distinct compute/graphics PSOs + GetCachedBlob
///   2) Dropping ALL compiled PSOs (tests nvgpucomp64/nvwgf2umx release)
///   3) Creating N PSOs from cached blobs (warm path)
///   4) Prebind (`SetPipelineState` on closed unexecuted list) + drop list
///   5) Dropping 80% INTERLEAVED (slab fragmentation test)
///   6) Dropping remaining 20% (0 live: driver cache vs allocator test)
///   7) Creating N from blobs + dropping 80% CONTIGUOUS (order-separation test)
///   8) Loading N from `ID3D12PipelineLibrary` + dropping PSOs & library
#[test]
#[ignore = "hardware memory probe"]
fn nvidia_pso_retention_probe() {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mem_mb = || -> (f64, f64) {
        let mut p: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(),
                p.cb,
            );
        }
        (p.WorkingSetSize as f64 / 1048576.0, p.PrivateUsage as f64 / 1048576.0)
    };
    let report = |step: &str, base: (f64, f64)| {
        let now = mem_mb();
        eprintln!(
            "PROBE {step:<34} | WS={:7.1} MB ({:+6.1}) | PRIV={:7.1} MB ({:+6.1})",
            now.0,
            now.0 - base.0,
            now.1,
            now.1 - base.1
        );
    };

    assert!(!host::on_wine(), "native Windows required");
    let (device, desc) = unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap();
        (device, adapter.GetDesc1().unwrap())
    };
    assert_eq!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    let device1: ID3D12Device1 = device.cast().unwrap();
    let root = host::root_signature_from_params(
        &device,
        &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
    )
    .unwrap();

    // Generate N distinct medium-sized HLSL compute shaders (~300+ ops each)
    // so the driver generates real non-trivial ISA and PSO blobs.
    const N: usize = 300;
    let mut bytecodes: Vec<Vec<u8>> = Vec::with_capacity(N);
    for i in 0..N {
        let mut body = String::from(
            "RWByteAddressBuffer o : register(u0);\n\
             [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {\n\
               float4 a = float4(id.x, id.y, id.z, 1.0);\n\
               float4 b = float4(0.13, 0.27, 0.41, 0.59);\n",
        );
        for k in 0..48u32 {
            let c1 = ((i as u32).wrapping_mul(37).wrapping_add(k * 13) % 997) as f32 * 0.001 + 0.1;
            let c2 = ((i as u32).wrapping_mul(53).wrapping_add(k * 29) % 991) as f32 * 0.001 + 0.2;
            body.push_str(&format!(
                "  a = sin(a * {c1:.5} + b) * {c2:.5} + cos(b.yzwx * {c2:.5});\n\
                   b = sqrt(abs(a.zwxy * b + float4({c1:.5}, {c2:.5}, 0.3, 0.7)));\n"
            ));
        }
        body.push_str("  o.Store4(id.x * 16, asuint(a + b));\n}\n");
        bytecodes.push(host::compile(&body, s!("main"), s!("cs_5_1")).unwrap());
    }

    let make_pso = |code: &[u8], cached: Option<&[u8]>| -> ID3D12PipelineState {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            CachedPSO: cached.map_or_else(D3D12_CACHED_PIPELINE_STATE::default, |bytes| {
                D3D12_CACHED_PIPELINE_STATE { pCachedBlob: bytes.as_ptr().cast(), CachedBlobSizeInBytes: bytes.len() }
            }),
            ..Default::default()
        };
        let pso = unsafe { device.CreateComputePipelineState(&desc) }.unwrap();
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        pso
    };

    let base = mem_mb();
    report("0_baseline_after_hlsl_compile", base);

    // 1. Cold compile N PSOs + extract cached blobs
    let mut psos: Vec<ID3D12PipelineState> = Vec::with_capacity(N);
    let mut blobs: Vec<Vec<u8>> = Vec::with_capacity(N);
    for code in &bytecodes {
        let pso = make_pso(code, None);
        let blob = cached_blob(&pso).unwrap();
        blobs.push(blob.to_vec());
        psos.push(pso);
    }
    let blob_mb: f64 = blobs.iter().map(|b| b.len()).sum::<usize>() as f64 / 1048576.0;
    eprintln!("PROBE info: {N} PSO blobs total = {blob_mb:.2} MB (avg {:.1} KB)", blob_mb * 1024.0 / N as f64);
    report("1_cold_compile_300_and_getblob", base);

    // 2. Drop ALL cold-compiled PSOs
    psos.clear();
    report("2_after_drop_all_300_cold", base);

    // 3. Recreate ALL N from cached blobs (warm path)
    let base_warm = mem_mb();
    for (code, blob) in bytecodes.iter().zip(&blobs) {
        psos.push(make_pso(code, Some(blob)));
    }
    report("3_warm_load_300_from_blobs", base_warm);

    // 4. Prebind all N on a closed unexecuted command list, then drop list + alloc
    unsafe {
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        for pso in &psos {
            list.SetPipelineState(pso);
        }
        list.Close().unwrap();
        drop(list);
        drop(alloc);
    }
    report("4_after_prebind_and_drop_list", base_warm);

    // 5. Drop 80% INTERLEAVED (keep every 5th)
    let mut keep = Vec::new();
    for (i, pso) in psos.drain(..).enumerate() {
        if i % 5 == 0 {
            keep.push(pso);
        }
    }
    report("5_after_drop_80pct_interleaved", base_warm);

    // 6. Drop remaining 20% (0 live!)
    keep.clear();
    report("6_after_drop_remaining_0_live", base_warm);

    // 7. Recreate ALL N from blobs, drop 80% CONTIGUOUS (keep first 20%, drop last 80%)
    for (code, blob) in bytecodes.iter().zip(&blobs) {
        psos.push(make_pso(code, Some(blob)));
    }
    report("7a_warm_load_300_again", base_warm);
    psos.truncate(N / 5);
    report("7b_after_drop_80pct_contiguous", base_warm);
    psos.clear();
    report("7c_after_drop_all_0_live", base_warm);

    // 8. Test ID3D12PipelineLibrary
    let lib: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&[]) }.unwrap();
    for (i, (code, blob)) in bytecodes.iter().zip(&blobs).enumerate() {
        let pso = make_pso(code, Some(blob));
        let wname: Vec<u16> = format!("p{i}\0").encode_utf16().collect();
        unsafe { lib.StorePipeline(windows::core::PCWSTR(wname.as_ptr()), &pso) }.unwrap();
    }
    report("8a_library_stored_300_psos_dropped", base_warm);
    let mut lib_bytes = vec![0u8; unsafe { lib.GetSerializedSize() }];
    unsafe { lib.Serialize(&mut lib_bytes) }.unwrap();
    drop(lib);
    eprintln!("PROBE info: PipelineLibrary serialized = {:.2} MB", lib_bytes.len() as f64 / 1048576.0);
    report("8b_after_drop_library_1", base_warm);

    let lib2: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&lib_bytes) }.unwrap();
    report("8c_library_loaded_from_bytes", base_warm);
    for (i, code) in bytecodes.iter().enumerate() {
        let wname: Vec<u16> = format!("p{i}\0").encode_utf16().collect();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState =
            unsafe { lib2.LoadComputePipeline(windows::core::PCWSTR(wname.as_ptr()), &desc) }.unwrap();
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        psos.push(pso);
    }
    report("8d_library_loaded_300_psos", base_warm);
    psos.clear();
    report("8e_library_psos_dropped_lib_alive", base_warm);
    drop(lib2);
    report("8f_after_drop_library_2", base_warm);
}

/// Follow-up hardware probe (MEMORY-1): tests Step 8f's 71.5 MB release mechanism:
/// - H1: Does creating & dropping an EMPTY `ID3D12PipelineLibrary` flush retained
///   standalone PSO memory?
/// - H2: Do two independent `ID3D12PipelineLibrary` generations (A = must-warm,
///   B = speculative) isolate their driver pools so dropping `psos_b` + `lib_b`
///   frees B's pool while keeping A's PSOs live and dispatchable (verified by GPU
///   readback)?
/// - H3: Does dropping a 1-PSO `lib_c` loaded from bytes flush standalone retained
///   memory from 150 separate `CreateComputePipelineState` calls?
/// - H4: Does `lib_b` still free its pool after one of `psos_b` was actually
///   executed on the GPU command queue?
#[test]
#[ignore = "hardware memory probe"]
fn nvidia_pipeline_library_release_probe() {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mem_mb = || -> (f64, f64) {
        let mut p: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(),
                p.cb,
            );
        }
        (p.WorkingSetSize as f64 / 1048576.0, p.PrivateUsage as f64 / 1048576.0)
    };
    let report = |step: &str, base: (f64, f64)| {
        let now = mem_mb();
        eprintln!(
            "LIBPROBE {step:<36} | WS={:7.1} MB ({:+6.1}) | PRIV={:7.1} MB ({:+6.1})",
            now.0,
            now.0 - base.0,
            now.1,
            now.1 - base.1
        );
    };

    assert!(!host::on_wine(), "native Windows required");
    let (device, desc) = unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap();
        (device, adapter.GetDesc1().unwrap())
    };
    assert_eq!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    let device1: ID3D12Device1 = device.cast().unwrap();
    let root = host::root_signature_from_params(
        &device,
        &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
    )
    .unwrap();

    const HALF: usize = 150;
    const N: usize = HALF * 2;
    let mut bytecodes: Vec<Vec<u8>> = Vec::with_capacity(N);
    for i in 0..N {
        let mut body = String::from(
            "RWByteAddressBuffer o : register(u0);\n\
             [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {\n\
               float4 a = float4(id.x, id.y, id.z, 1.0);\n\
               float4 b = float4(0.13, 0.27, 0.41, 0.59);\n",
        );
        for k in 0..48u32 {
            let c1 = ((i as u32).wrapping_mul(37).wrapping_add(k * 13) % 997) as f32 * 0.001 + 0.1;
            let c2 = ((i as u32).wrapping_mul(53).wrapping_add(k * 29) % 991) as f32 * 0.001 + 0.2;
            body.push_str(&format!(
                "  a = sin(a * {c1:.5} + b) * {c2:.5} + cos(b.yzwx * {c2:.5});\n\
                   b = sqrt(abs(a.zwxy * b + float4({c1:.5}, {c2:.5}, 0.3, 0.7)));\n"
            ));
        }
        body.push_str(&format!(
            "  if (id.x < {WORDS}u) {{ o.Store(id.x * 4, id.x * 3u + 1u + {}u); }}\n\
               else {{ o.Store4(0, asuint(a + b)); }}\n}}\n",
            i as u32
        ));
        bytecodes.push(host::compile(&body, s!("main"), s!("cs_5_1")).unwrap());
    }

    let make_pso = |code: &[u8], cached: Option<&[u8]>| -> ID3D12PipelineState {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            CachedPSO: cached.map_or_else(D3D12_CACHED_PIPELINE_STATE::default, |bytes| {
                D3D12_CACHED_PIPELINE_STATE { pCachedBlob: bytes.as_ptr().cast(), CachedBlobSizeInBytes: bytes.len() }
            }),
            ..Default::default()
        };
        let pso = unsafe { device.CreateComputePipelineState(&desc) }.unwrap();
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        pso
    };
    let load_from_lib = |lib: &ID3D12PipelineLibrary, name: &str, code: &[u8]| -> ID3D12PipelineState {
        let wname: Vec<u16> = format!("{name}\0").encode_utf16().collect();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        let pso = unsafe { lib.LoadComputePipeline(windows::core::PCWSTR(wname.as_ptr()), &desc) }.unwrap();
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        pso
    };
    let serialize_group = |start: usize, end: usize, blobs: &[Vec<u8>]| -> Vec<u8> {
        let lib: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&[]) }.unwrap();
        for i in start..end {
            let pso = make_pso(&bytecodes[i], Some(&blobs[i]));
            let wname: Vec<u16> = format!("p{i}\0").encode_utf16().collect();
            unsafe { lib.StorePipeline(windows::core::PCWSTR(wname.as_ptr()), &pso) }.unwrap();
        }
        let mut bytes = vec![0u8; unsafe { lib.GetSerializedSize() }];
        unsafe { lib.Serialize(&mut bytes) }.unwrap();
        drop(lib);
        bytes
    };
    let prebind = |psos: &[ID3D12PipelineState]| unsafe {
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        for pso in psos {
            list.SetPipelineState(pso);
        }
        list.Close().unwrap();
    };

    // Cold compile once to generate cached blobs and serialized libraries A (0..150), B (150..300), C (0..1).
    let mut blobs = Vec::with_capacity(N);
    for code in &bytecodes {
        let pso = make_pso(code, None);
        blobs.push(cached_blob(&pso).unwrap().to_vec());
    }
    let lib_a_bytes = serialize_group(0, HALF, &blobs);
    let lib_b_bytes = serialize_group(HALF, N, &blobs);
    let lib_c_bytes = serialize_group(0, 1, &blobs);

    // Flush once via a loaded library drop so we start from a clean post-cold baseline.
    {
        let flush: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&lib_c_bytes) }.unwrap();
        let _p = load_from_lib(&flush, "p0", &bytecodes[0]);
    }
    let base = mem_mb();
    report("0_clean_post_cold_baseline", base);

    // === H1: Standalone warm load 300 -> drop all -> drop EMPTY library ===
    {
        let mut standalone: Vec<ID3D12PipelineState> = bytecodes.iter().zip(&blobs).map(|(c, b)| make_pso(c, Some(b))).collect();
        prebind(&standalone);
        report("H1a_standalone_300_loaded_prebound", base);
        standalone.clear();
        report("H1b_standalone_300_dropped_0_live", base);
        let empty_lib: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&[]) }.unwrap();
        drop(empty_lib);
        report("H1c_after_drop_empty_library", base);
    }

    // === H3: Drop 1-PSO lib_c loaded from bytes while standalone retained pool exists ===
    {
        let lib_c: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&lib_c_bytes) }.unwrap();
        let p0 = load_from_lib(&lib_c, "p0", &bytecodes[0]);
        drop(p0);
        report("H3a_before_drop_1pso_lib_c", base);
        drop(lib_c);
        report("H3b_after_drop_1pso_lib_c", base);
    }

    // === H2 + H4: Generation libraries A (must-warm, kept alive) + B (speculative, executed & dropped) ===
    let base_gen = mem_mb();
    report("H2_0_gen_baseline", base_gen);
    let lib_a: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&lib_a_bytes) }.unwrap();
    let psos_a: Vec<ID3D12PipelineState> = (0..HALF).map(|i| load_from_lib(&lib_a, &format!("p{i}"), &bytecodes[i])).collect();
    prebind(&psos_a);
    report("H2_1_lib_a_150_loaded_prebound", base_gen);

    let lib_b: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&lib_b_bytes) }.unwrap();
    let mut psos_b: Vec<ID3D12PipelineState> = (HALF..N).map(|i| load_from_lib(&lib_b, &format!("p{i}"), &bytecodes[i])).collect();
    prebind(&psos_b);
    // H4: actually execute psos_b[0] (shader HALF) on GPU and check readback before dropping!
    let out_b = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let got_b = dispatch(&device, &root, &psos_b[0], &out_b);
    let exp_b = std::array::from_fn(|j| 3 * j as u32 + 1 + HALF as u32);
    assert_eq!(got_b, exp_b, "psos_b[0] GPU dispatch readback");
    drop(out_b);
    report("H2_2_lib_b_150_loaded_and_dispatched", base_gen);

    psos_b.clear();
    report("H2_3_psos_b_dropped_lib_b_alive", base_gen);
    drop(lib_b);
    report("H2_4_lib_b_dropped_lib_a_alive", base_gen);

    // Verify psos_a[0] is still valid & produces exact GPU readback after lib_b dropped!
    let out_a = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let got_a = dispatch(&device, &root, &psos_a[0], &out_a);
    let exp_a = std::array::from_fn(|j| 3 * j as u32 + 1);
    assert_eq!(got_a, exp_a, "psos_a[0] GPU dispatch after lib_b drop");
    drop(out_a);
    report("H2_5_after_dispatch_psos_a_valid", base_gen);

    // What if we drop lib_a while psos_a are STILL alive, then drop psos_a?
    drop(lib_a);
    report("H2_6_lib_a_dropped_psos_a_alive", base_gen);
    let out_a2 = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let got_a2 = dispatch(&device, &root, &psos_a[1], &out_a2);
    let exp_a2 = std::array::from_fn(|j| 3 * j as u32 + 2);
    assert_eq!(got_a2, exp_a2, "psos_a[1] GPU dispatch after lib_a drop");
    drop(out_a2);
    drop(psos_a);
    report("H2_7_psos_a_dropped_0_live", base_gen);
}

/// Follow-up probe 3 (MEMORY-1): does the driver give PSO memory back only after the queue
/// moves on? Probe 2 saw private fall 87-97 MB right after a GPU submission, which probe 1
/// never made after its drops. One process per mode (`LIBPROBE_MODE`), one persistent queue
/// (as in the game), blobs and a library written by `prep` to `LIBPROBE_DIR` so no mode pays
/// another's cold compiles:
/// - `prep`: cold-compiles the 300, writes `b<i>.bin` and `lib.bin`.
/// - `cold`: cold-compiles 300, runs each once, drops all, then submits twice.
/// - `standalone`: 300 from their blobs, runs each once, drops all, then submits twice.
/// - `library`: 300 from `lib.bin`, runs each once, drops them (library alive), submits,
///   drops the library, submits.
#[test]
#[ignore = "hardware memory probe"]
fn nvidia_pso_release_after_submit_probe() {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mode = std::env::var("LIBPROBE_MODE").unwrap_or_default();
    let dir = std::path::PathBuf::from(std::env::var("LIBPROBE_DIR").expect("LIBPROBE_DIR"));
    let mem_mb = || -> (f64, f64) {
        let mut p: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        unsafe {
            K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(), p.cb);
        }
        (p.WorkingSetSize as f64 / 1048576.0, p.PrivateUsage as f64 / 1048576.0)
    };
    let base = std::cell::Cell::new((0.0, 0.0));
    let report = |step: &str| {
        let now = mem_mb();
        let b = base.get();
        eprintln!(
            "SUBMITPROBE {mode:<10} {step:<34} | WS={:7.1} MB ({:+6.1}) | PRIV={:7.1} MB ({:+6.1})",
            now.0,
            now.0 - b.0,
            now.1,
            now.1 - b.1
        );
    };

    assert!(!host::on_wine(), "native Windows required");
    let device = unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        device.unwrap()
    };
    let device1: ID3D12Device1 = device.cast().unwrap();
    let root = host::root_signature_from_params(
        &device,
        &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
    )
    .unwrap();
    const N: usize = 300;
    let bytecodes: Vec<Vec<u8>> = (0..N)
        .map(|i| {
            let mut body = String::from(
                "RWByteAddressBuffer o : register(u0);\n\
                 [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) {\n\
                   float4 a = float4(id.x, id.y, id.z, 1.0);\n\
                   float4 b = float4(0.13, 0.27, 0.41, 0.59);\n",
            );
            for k in 0..48u32 {
                let c1 = ((i as u32).wrapping_mul(37).wrapping_add(k * 13) % 997) as f32 * 0.001 + 0.1;
                let c2 = ((i as u32).wrapping_mul(53).wrapping_add(k * 29) % 991) as f32 * 0.001 + 0.2;
                body.push_str(&format!(
                    "  a = sin(a * {c1:.5} + b) * {c2:.5} + cos(b.yzwx * {c2:.5});\n\
                       b = sqrt(abs(a.zwxy * b + float4({c1:.5}, {c2:.5}, 0.3, 0.7)));\n"
                ));
            }
            body.push_str(&format!(
                "  if (id.x < {WORDS}u) {{ o.Store(id.x * 4, id.x * 3u + 1u + {}u); }}\n\
                   else {{ o.Store4(0, asuint(a + b)); }}\n}}\n",
                i as u32
            ));
            host::compile(&body, s!("main"), s!("cs_5_1")).unwrap()
        })
        .collect();
    let make_pso = |code: &[u8], cached: Option<&[u8]>| -> ID3D12PipelineState {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            CachedPSO: cached.map_or_else(D3D12_CACHED_PIPELINE_STATE::default, |bytes| {
                D3D12_CACHED_PIPELINE_STATE { pCachedBlob: bytes.as_ptr().cast(), CachedBlobSizeInBytes: bytes.len() }
            }),
            ..Default::default()
        };
        let pso = unsafe { device.CreateComputePipelineState(&desc) }.unwrap();
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        pso
    };
    let wname = |i: usize| -> Vec<u16> { format!("p{i}\0").encode_utf16().collect() };

    if mode == "prep" {
        std::fs::create_dir_all(&dir).unwrap();
        let lib: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&[]) }.unwrap();
        for (i, code) in bytecodes.iter().enumerate() {
            let pso = make_pso(code, None);
            std::fs::write(dir.join(format!("b{i}.bin")), cached_blob(&pso).unwrap()).unwrap();
            let n = wname(i);
            unsafe { lib.StorePipeline(windows::core::PCWSTR(n.as_ptr()), &pso) }.unwrap();
        }
        let mut bytes = vec![0u8; unsafe { lib.GetSerializedSize() }];
        unsafe { lib.Serialize(&mut bytes) }.unwrap();
        std::fs::write(dir.join("lib.bin"), &bytes).unwrap();
        eprintln!("SUBMITPROBE prep wrote {N} blobs and lib.bin ({} bytes)", bytes.len());
        return;
    }

    // One persistent queue, an anchor pipeline and one output buffer, made before the baseline.
    let list_type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue =
        unsafe { device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: list_type, ..Default::default() }) }.unwrap();
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let fence_value = std::cell::Cell::new(0u64);
    let output = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let anchor_code = host::compile(SHADER, s!("main"), s!("cs_5_1")).unwrap();
    let anchor = make_pso(&anchor_code, None);
    // Records one dispatch per pipeline on a fresh allocator + list, runs it, waits.
    let run = |psos: &[&ID3D12PipelineState]| unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, list_type, &allocator, None).unwrap();
        list.SetComputeRootSignature(&root);
        list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
        for pso in psos {
            list.SetPipelineState(*pso);
            list.Dispatch(1, 1, 1);
        }
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let v = fence_value.get() + 1;
        fence_value.set(v);
        queue.Signal(&fence, v).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(v, event).unwrap();
        assert_eq!(WaitForSingleObject(event, 10_000), WAIT_OBJECT_0);
        CloseHandle(event).unwrap();
        device.GetDeviceRemovedReason().unwrap();
    };
    run(&[&anchor]);
    run(&[&anchor]);
    base.set(mem_mb());
    report("0_baseline");
    let after_submits = |tag: &str| {
        run(&[&anchor]);
        report(&format!("{tag}_submit1"));
        for (wait, label) in [(1, "1s"), (2, "3s"), (3, "6s")] {
            std::thread::sleep(std::time::Duration::from_secs(wait));
            run(&[&anchor]);
            report(&format!("{tag}_submit_{label}"));
        }
    };

    match mode.as_str() {
        "cold" | "standalone" => {
            let blobs: Vec<Vec<u8>> = if mode == "standalone" {
                (0..N).map(|i| std::fs::read(dir.join(format!("b{i}.bin"))).unwrap()).collect()
            } else {
                Vec::new()
            };
            let psos: Vec<ID3D12PipelineState> =
                (0..N).map(|i| make_pso(&bytecodes[i], blobs.get(i).map(Vec::as_slice))).collect();
            report("1_made_300");
            run(&psos.iter().collect::<Vec<_>>());
            report("2_ran_300");
            after_submits("2s");
            drop(psos);
            report("3_dropped_300_no_submit");
            after_submits("4");
        }
        "library" => {
            let bytes = std::fs::read(dir.join("lib.bin")).unwrap();
            let lib: ID3D12PipelineLibrary = unsafe { device1.CreatePipelineLibrary(&bytes) }.unwrap();
            report("1_library_loaded");
            let psos: Vec<ID3D12PipelineState> = (0..N)
                .map(|i| {
                    let n = wname(i);
                    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: ManuallyDrop::new(Some(root.clone())),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytecodes[i].as_ptr().cast(),
                            BytecodeLength: bytecodes[i].len(),
                        },
                        ..Default::default()
                    };
                    let pso = unsafe { lib.LoadComputePipeline(windows::core::PCWSTR(n.as_ptr()), &desc) }.unwrap();
                    drop(ManuallyDrop::into_inner(desc.pRootSignature));
                    pso
                })
                .collect();
            report("2_loaded_300");
            run(&psos.iter().collect::<Vec<_>>());
            report("3_ran_300");
            after_submits("3s");
            drop(psos);
            report("4_dropped_300_lib_alive");
            after_submits("5");
            drop(lib);
            report("6_dropped_library_no_submit");
            after_submits("7");
        }
        other => panic!("LIBPROBE_MODE={other:?}: prep, cold, standalone or library"),
    }
}
