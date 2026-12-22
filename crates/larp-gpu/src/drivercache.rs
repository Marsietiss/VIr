//! Trims cold NVIDIA DXCache mappings from the Windows working set.

use std::sync::Mutex;
const PAGE: usize = 4096;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Memory::WIN32_MEMORY_REGION_INFORMATION;

/// What one `VirtualUnlock` takes out of the working set without `LARP_RAM_GIVE_SPREAD`. The process's
/// address space is locked for all of it (4 to 11 ms in r144): whoever reserves, frees or maps memory
/// waits that long, and so does what comes after such a one, as a slice of the RAM count's give-back
/// (`crate::cardonly`).
const PIECE: usize = 64 << 20;
/// With it, the range is asked after this often: what goes out in one or two short runs.
const SPREAD_PIECE: usize = 4 << 20;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_MAPPED_MB: AtomicU64 = AtomicU64::new(0);
pub(crate) fn last_mapped_mb() -> u64 {
    LAST_MAPPED_MB.load(Ordering::Relaxed)
}
fn is_driver_cache(path: &str) -> bool {
    path.to_ascii_lowercase().contains("\\nvidia\\dxcache\\")
}
#[derive(Clone, PartialEq, Eq)]
struct CacheView {
    base: usize,
    len: usize,
    path: String,
}

// Serialize scans and trims so a stale snapshot cannot forget a mapping the
// other thread just trimmed. Never hold this lock across a driver compile.
static DONE: Mutex<Vec<CacheView>> = Mutex::new(Vec::new());

fn needs_probe(views: &[CacheView]) -> bool {
    !views.iter().any(|v| v.len >= 1 << 30)
}

fn trim_views(
    done: &mut Vec<CacheView>,
    fresh: &[&CacheView],
    retrim: bool,
    mut trim: impl FnMut(&CacheView) -> u64,
) -> u64 {
    let earlier = done.len();
    let mut skipped = 0;
    for &view in fresh {
        let missed = trim(view);
        skipped += missed;
        if missed == 0 {
            done.push(view.clone());
        }
    }
    if retrim {
        for view in &done[..earlier] {
            skipped += trim(view);
        }
    }
    skipped
}

/// An internal, never dispatched PSO. Its literal changes on every launch
/// and survives optimization because the shader writes it to the UAV.
fn compile_probe() -> windows::core::Result<()> {
    use crate::host;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_PARAMETER_TYPE_UAV,
        D3D12_SHADER_BYTECODE, ID3D12PipelineState,
    };
    use windows::core::s;

    let device = &host::host().ok_or_else(windows::core::Error::empty)?.device;
    let literal = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_millis() as u32;
    let source = format!(
        "RWByteAddressBuffer u : register(u0); [numthreads(1,1,1)] void main() {{ u.Store(0, {literal}u); }}"
    );
    let code = host::compile(&source, s!("main"), s!("cs_5_1"))?;
    let params = [host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)];
    let root = host::root_signature_from_params(device, &params)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    // SAFETY: the signature and shader bytes live through creation.
    let result = unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
    result.map(drop)
}

fn probe() -> &'static str {
    use std::sync::mpsc::{RecvTimeoutError, channel};
    let (send, recv) = channel();
    let worker = std::thread::Builder::new().name("larp-cache-probe".into()).spawn(move || {
        let _ = send.send(compile_probe().is_ok());
    });
    if worker.is_err() {
        return "spawn failed";
    }
    // A driver call cannot be cancelled. The thread owns all its resources
    // and can safely finish after the startup hold has ended.
    match recv.recv_timeout(Duration::from_secs(15)) {
        Ok(true) => "compiled",
        Ok(false) => "compile failed",
        Err(RecvTimeoutError::Timeout) => "timed out",
        Err(RecvTimeoutError::Disconnected) => "thread exited",
    }
}

/// What took the views out of the working set.
#[derive(Default)]
struct Trimmed {
    /// In short runs ([`crate::cardonly::spread`]), or a [`PIECE`] a call.
    spread: bool,
    given: crate::cardonly::Given,
}

impl Trimmed {
    fn new(spread: bool) -> Trimmed {
        Trimmed { spread, ..Default::default() }
    }

    /// `[at, at + len)` goes, and a sleep behind it.
    fn take(&mut self, at: usize, len: usize) {
        let given = if self.spread {
            // (Until now: the shortest sleeps. A run begins behind a sleep of its own.)
            crate::cardonly::give_back_spread(&[(at, at + len)], len, Instant::now(), std::thread::sleep)
        } else {
            let given = crate::cardonly::give_back(&[(at, at + len)], len);
            std::thread::sleep(Duration::from_millis(2));
            given
        };
        self.given.add(given);
    }

    fn text(&self) -> String {
        let g = &self.given;
        format!(
            "{} MB taken out of the working set in {} runs{}, the longest hold of the address space {} us ({} on a core); {} put off for page faults",
            g.bytes >> 20,
            g.runs,
            if self.spread { " (LARP_RAM_GIVE_SPREAD)" } else { "" },
            g.longest_run_us,
            g.longest_run_on_core_us,
            g.put_off,
        )
    }
}

pub(crate) fn warm_at_startup() {
    if !enabled(std::env::var("LARP_DXCACHE_WARM").ok().as_deref(),
        larp_shader::emit::host_nvidia(), crate::host::on_wine()) { return; }
    let started = Instant::now();
    let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut views = find();
    let forced = needs_probe(&views);
    let mut status = "already mapped";
    if forced {
        drop(done);
        status = probe();
        done = DONE.lock().unwrap_or_else(|e| e.into_inner());
        views = find();
    }
    drop(done);
    let mapped_ms = started.elapsed().as_millis() as u64;
    let trim = move |spread: bool| {
        let from = Instant::now();
        let mut trimmed = Trimmed::new(spread);
        let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
        done.retain(|view| views.contains(view));
        let fresh: Vec<_> = views.iter().filter(|v| !done.contains(v)).collect();
        let skipped = trim_views(&mut done, &fresh, false, |view| take_out(view, &mut trimmed));
        let mapped = !needs_probe(&done);
        ACTIVE.store(true, Ordering::Release);
        tracing::info!(
            forced, status, views = views.len(), mapped_mb = last_mapped_mb(), warm_mapped = mapped,
            skipped, elapsed_ms = mapped_ms + from.elapsed().as_millis() as u64, trim_ms = from.elapsed().as_millis() as u64,
            trimmed = trimmed.text(),
            "driver shader cache: startup warm-map"
        );
    };
    // In short runs it takes some seconds: on a thread of its own, as the load's pipelines wait for this one.
    // (Without one the views stay in the working set until the next look finds them, as before a first look.)
    if !crate::cardonly::spread() {
        trim(false);
    } else if let Err(e) = std::thread::Builder::new().name("vir-dxcache-trim".into()).spawn(move || trim(true)) {
        tracing::warn!("driver shader cache: no thread to take it out of the working set, it stays: {e}");
    }
}

fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

fn mapped_path(at: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 1024];
    // SAFETY: queries a mapping in this process and writes at most name.len() words.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            at as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    (n > 0 && (n as usize) < name.len()).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// Query the whole allocation containing `at`, even across protection changes.
/// Cache only the API address. The mapping can change between pieces.
fn allocation_info(at: usize) -> Option<WIN32_MEMORY_REGION_INFORMATION> {
    use std::ffi::c_void;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::MemoryRegionInfo;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type Query = unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;
    static API: std::sync::OnceLock<Option<Query>> = std::sync::OnceLock::new();
    let query = API.get_or_init(|| {
        if crate::host::on_wine() {
            return None;
        }
        // SAFETY: the memory API set resolves to an already loaded system
        // module. The signature matches QueryVirtualMemoryInformation.
        unsafe {
            let module = GetModuleHandleA(c"api-ms-win-core-memory-l1-1-4.dll".as_ptr().cast());
            if module.is_null() {
                return None;
            }
            let proc = GetProcAddress(module, c"QueryVirtualMemoryInformation".as_ptr().cast())?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, Query>(proc))
        }
    });
    let query = query.as_ref()?;

    let mut info = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: the query inspects our own address space and fills the
    // supplied structure. The allocation can disappear between queries.
    let ok = unsafe {
        query(
            GetCurrentProcess(),
            at as *const _,
            MemoryRegionInfo,
            std::ptr::from_mut(&mut info).cast(),
            size_of_val(&info),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(info)
}

fn allocation_end(base: usize, from: usize) -> Option<usize> {
    let info = allocation_info(base)?;
    let end = base.checked_add(info.RegionSize)?;
    (info.AllocationBase as usize == base && end >= from && end.is_multiple_of(PAGE)).then_some(end)
}

/// Skip the allocation in one query where possible, falling back to
/// galloping and binary search with `VirtualQuery` from `from`.
/// Avoids walking tens of thousands of 4KB/64KB sub-regions inside fragmented
/// `MEM_PRIVATE` game arenas or 16 GB DXCache `MEM_MAPPED` views (cut `find()`
/// from ~80,000 ms / 35% kernel CPU down to <50 ms).
fn skip_allocation(alloc_base: usize, from: usize) -> usize {
    allocation_end(alloc_base, from).unwrap_or_else(|| walk_allocation(alloc_base, from))
}

fn walk_allocation(alloc_base: usize, from: usize) -> usize {
    let mut lo = from;
    let mut step = 64usize << 10; // start at 64 KiB
    let mut hi: Option<usize> = None;
    while let Some(probe) = lo.checked_add(step) {
        if let Some(m) = query(probe)
            && m.AllocationBase as usize == alloc_base
        {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            step = step.saturating_mul(2).min(1usize << 30);
        } else {
            hi = Some(probe);
            break;
        }
    }
    let Some(mut hi) = hi else {
        return lo;
    };
    while lo < hi {
        let mid = lo + ((hi - lo) / 2);
        let aligned = mid & !(PAGE - 1);
        if aligned <= lo {
            if let Some(m) = query(lo)
                && m.AllocationBase as usize == alloc_base
            {
                lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            }
            break;
        }
        if let Some(m) = query(aligned)
            && m.AllocationBase as usize == alloc_base
        {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        } else {
            hi = aligned;
        }
    }
    lo
}

// memoryapi.h: MappedDataFile is the second bit, independent of other attributes.
const MAPPED_DATA_FILE: u32 = 1 << 1;

/// At an allocation boundary the region query gives us its complete extent
/// without first walking the page table of a potentially multi-GiB region.
/// A hole, an interior address after a concurrent remap, or unavailable
/// metadata goes through the original VirtualQuery walk.
fn allocation_span(at: usize, info: &WIN32_MEMORY_REGION_INFORMATION) -> Option<(usize, bool)> {
    let end = at.checked_add(info.RegionSize)?;
    if at == 0 || info.AllocationBase as usize != at || end <= at || !end.is_multiple_of(PAGE) {
        return None;
    }
    // SAFETY: the query initializes this union. All bit patterns are valid u32s.
    let flags = unsafe { info.Anonymous.Flags };
    Some((end, flags & MAPPED_DATA_FILE != 0))
}

fn scan_region(at: usize) -> Option<(usize, bool)> {
    use windows_sys::Win32::System::Memory::MEM_MAPPED;
    if let Some(span) = allocation_info(at).and_then(|info| allocation_span(at, &info)) {
        return Some(span);
    }
    let m = query(at)?;
    let base = m.BaseAddress as usize;
    let alloc = m.AllocationBase as usize;
    let next = base.checked_add(m.RegionSize)?;
    if alloc == 0 {
        return Some((next, false));
    }
    if m.Type == MEM_MAPPED && alloc == base && base == at {
        let len = view_len(base);
        return if len == 0 { Some((next, false)) } else { Some((base.checked_add(len)?, true)) };
    }
    Some((skip_allocation(alloc, next), false))
}

/// The views of the driver's shader cache in the process.
fn find() -> Vec<CacheView> {
    const MIN_CACHE_REGION: usize = 4 << 20;
    let mut views = Vec::new();
    let mut at = 0usize;
    let mut steps = 0u32;
    while let Some((end, file)) = scan_region(at) {
        if end <= at {
            break;
        }
        let len = end - at;
        if file && len >= MIN_CACHE_REGION
            && let Some(path) = mapped_path(at).filter(|p| is_driver_cache(p))
        {
            views.push(CacheView { base: at, len, path });
        }
        at = end;
        steps = steps.wrapping_add(1);
        if steps.is_multiple_of(128) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mapped: u64 = views.iter().map(|v| v.len as u64).sum();
    LAST_MAPPED_MB.store(mapped >> 20, Ordering::Relaxed);
    views
}

/// The length of the view at `base`: its regions while they share it as
/// their allocation base (O(log N) via [`skip_allocation`]).
fn view_len(base: usize) -> usize {
    let Some(m) = query(base) else {
        return 0;
    };
    if m.AllocationBase as usize != base {
        return 0;
    }
    let end = skip_allocation(base, (m.BaseAddress as usize).saturating_add(m.RegionSize));
    end.saturating_sub(base)
}

/// A single allocation snapshot must cover both endpoints of `[at, last]`.
fn covers_piece(
    view: &CacheView,
    at: usize,
    last: usize,
    info: &WIN32_MEMORY_REGION_INFORMATION,
) -> bool {
    // SAFETY: the query initialized the union; all bit patterns are valid u32s.
    let flags = unsafe { info.Anonymous.Flags };
    flags & MAPPED_DATA_FILE != 0
        && info.AllocationBase as usize == view.base
        && info.RegionSize == view.len
        && view.base <= at
        && at <= last
        && view
            .base
            .checked_add(info.RegionSize)
            .is_some_and(|end| last < end)
}

fn still_view(view: &CacheView, at: usize, last: usize) -> bool {
    // VirtualQuery can scan the whole remaining run of identical pages
    // at each endpoint, repeatedly walking the tail of a multi-GiB view.
    if let Some(info) = allocation_info(at) {
        return covers_piece(view, at, last, &info);
    }
    // Wine, older Windows, or a failed query. Never retry a known mismatch.
    [at, last].into_iter().all(|addr| {
        query(addr).is_some_and(|m| {
            m.Type == windows_sys::Win32::System::Memory::MEM_MAPPED
                && m.AllocationBase as usize == view.base
        })
    })
}
/// Takes `[base, base + len)` out of the working set, [`PIECE`] bytes at a
/// time with 2 ms between ([`SPREAD_PIECE`] in short runs), each piece only
/// while the range is still that view: on memory that is not locked
/// `VirtualUnlock` fails with ERROR_NOT_LOCKED and has taken the pages out
/// of the working set. Returns the pieces skipped (must be 0).
fn take_out(view: &CacheView, trimmed: &mut Trimmed) -> u64 {
    let piece = if trimmed.spread { SPREAD_PIECE } else { PIECE };
    let mut at = view.base;
    let Some(end) = view.base.checked_add(view.len) else {
        return view.len.div_ceil(piece) as u64;
    };
    let mut skipped = 0;
    while at < end {
        let n = piece.min(end - at);
        if !still_view(view, at, at + n - 1)
            || mapped_path(at).as_deref() != Some(view.path.as_str())
        {
            skipped += (end - at).div_ceil(piece) as u64;
            break;
        }
        trimmed.take(at, n);
        at += n;
    }
    skipped
}

fn enabled(value: Option<&str>, nvidia: bool, wine: bool) -> bool {
    // On by default since 21 Dec (SWITCH-CLEANUP-2) where it applies; `0` turns it off.
    value.map_or(true, |v| v.trim() == "1") && nvidia && !wine
}

#[test]
fn startup_gate_and_trim_result() {
    assert!(enabled(None, true, false));
    assert!(!enabled(Some("0"), true, false));
    assert!(!enabled(None, false, false));
    assert!(!enabled(Some("1"), false, false));
    assert!(!enabled(Some("1"), true, true));
    assert!(enabled(Some("1"), true, false));
    let view = CacheView { base: 4096, len: 1 << 30, path: String::new() };
    let mut done = Vec::new();
    assert_eq!(trim_views(&mut done, &[&view], false, |_| 1), 1);
    assert!(needs_probe(&done));
    assert_eq!(trim_views(&mut done, &[&view], false, |_| 0), 0);
    assert!(!needs_probe(&done));
}

/// Keep the mapping scan and VirtualUnlock off the blocked draw thread.
pub(crate) fn long_wait() {
    static BUSY: AtomicBool = AtomicBool::new(false);
    if !ACTIVE.load(Ordering::Acquire) || BUSY.swap(true, Ordering::AcqRel) { return; }
    if std::thread::Builder::new().name("vir-dxcache-retrim".into()).spawn(|| {
        let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
        let views = find();
        done.retain(|view| views.contains(view));
        let fresh: Vec<_> = views.iter().filter(|v| !done.contains(v)).collect();
        let mut trimmed = Trimmed::new(crate::cardonly::spread());
        let skipped = trim_views(&mut done, &fresh, true, |view| take_out(view, &mut trimmed));
        tracing::info!(skipped, mapped_mb = last_mapped_mb(), trimmed = trimmed.text(), "DXCache long wait retrim");
        BUSY.store(false, Ordering::Release);
    }).is_err() { BUSY.store(false, Ordering::Release); }
}

#[cfg(test)]
mod trim_tests {
    use super::*;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
    };

    /// A file of ours mapped as the driver maps its cache, every page of it touched.
    struct Mapped {
        view: CacheView,
        path: std::path::PathBuf,
    }

    impl Mapped {
        fn new(len: usize) -> Mapped {
            use std::os::windows::io::AsRawHandle;
            static NUMBER: AtomicU64 = AtomicU64::new(0);
            let number = NUMBER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("larp-drivercache-test-{}-{number}.bin", std::process::id()));
            let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).expect("a file");
            file.set_len(len as u64).expect("its length");
            // SAFETY: a file of ours; a read-only view of all of it, which outlives both handles.
            let base = unsafe {
                let mapping = CreateFileMappingW(file.as_raw_handle() as _, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null());
                assert!(!mapping.is_null());
                let base = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0).Value as usize;
                CloseHandle(mapping);
                base
            };
            assert_ne!(base, 0);
            let mapped = Mapped { view: CacheView { base, len, path: mapped_path(base).expect("a file's view") }, path };
            mapped.touch();
            mapped
        }

        fn touch(&self) {
            for at in (self.view.base..self.view.base + self.view.len).step_by(PAGE) {
                // SAFETY: inside the view.
                unsafe { std::ptr::read_volatile(at as *const u8) };
            }
        }

        fn resident(&self) -> usize {
            crate::ramcut::resident_ex(self.view.base, self.view.len / PAGE).iter().filter(|&&r| r).count()
        }
    }

    impl Drop for Mapped {
        fn drop(&mut self) {
            // SAFETY: the view mapped above, once.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view.base as *mut _ }) };
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// The switch changes how long the address space is held at a time, not what goes. Must fail: with it
    /// on, a call for a whole piece.
    #[test]
    fn a_view_goes_a_piece_a_call_or_in_short_runs() {
        const LEN: usize = 96 << 20;
        let file = Mapped::new(LEN);
        assert_eq!(file.resident(), LEN / PAGE);
        let mut off = Trimmed::new(false);
        assert_eq!(take_out(&file.view, &mut off), 0);
        assert_eq!(file.resident(), 0);
        assert_eq!((off.given.bytes, off.given.slices, off.given.runs), (LEN as u64, 2, 2));
        file.touch();
        let mut on = Trimmed::new(true);
        assert_eq!(take_out(&file.view, &mut on), 0);
        assert_eq!(file.resident(), 0);
        assert_eq!((on.given.bytes, on.given.slices), (LEN as u64, (LEN / (256 << 10)) as u64));
        assert!(on.given.runs >= (LEN / SPREAD_PIECE) as u64, "{:?}", on.given);
        assert!(off.text().contains("in 2 runs, ") && on.text().contains("(LARP_RAM_GIVE_SPREAD)"), "{}", on.text());
    }

    /// Either way nothing goes out of a range that is another file's by now.
    #[test]
    fn a_range_that_is_another_view_by_now_is_left_alone() {
        const LEN: usize = 8 << 20;
        let file = Mapped::new(LEN);
        let other = CacheView { path: "another".into(), ..file.view.clone() };
        let gone = CacheView { len: LEN + PAGE, ..file.view.clone() };
        for (spread, pieces) in [(false, 1), (true, 2)] {
            let mut trimmed = Trimmed::new(spread);
            assert_eq!(take_out(&other, &mut trimmed), pieces);
            assert!(take_out(&gone, &mut trimmed) > 0, "a view of another length");
            assert_eq!((trimmed.given.bytes, file.resident()), (0, LEN / PAGE));
        }
    }

    /// The thing itself, on this PC (a measurement: run by hand): a slice of the RAM count's give-back,
    /// and a thread that reserves memory and frees it again, while a view of 1 GB goes out of the working
    /// set beside them. With no thread that reserves, the slices do not wait for the trim: both hold the
    /// address space together. One that reserves wants it alone, waits for the trim's call to end, and
    /// what comes after it, the slice, waits behind it.
    #[test]
    #[ignore = "a measurement of this PC's own times"]
    fn a_slice_beside_the_trim_waits_for_a_piece_and_not_for_a_run() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        const VIEW: usize = 1 << 30;
        const OURS: usize = 64 << 20;
        let file = Mapped::new(VIEW);
        // SAFETY: fresh memory of ours, freed at the end.
        let ours = unsafe { VirtualAlloc(std::ptr::null(), OURS, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(ours, 0);
        let run = |spread: bool, reserves: bool| {
            file.touch();
            // SAFETY: ours, committed.
            (ours..ours + OURS).step_by(PAGE).for_each(|at| unsafe { (at as *mut u8).write_volatile(1) });
            let (stop, reserved) = (AtomicBool::new(false), AtomicU64::new(0));
            let (mut slice, mut trimmed) = (0, Trimmed::new(spread));
            std::thread::scope(|s| {
                s.spawn(|| {
                    // SAFETY: a plain call on this thread: what is timed is the wait for the lock, not for a core.
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
                    while reserves && !stop.load(Relaxed) {
                        let from = Instant::now();
                        // SAFETY: a reservation of ours, released at once.
                        unsafe { VirtualFree(VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE, PAGE_READWRITE), 0, MEM_RELEASE) };
                        reserved.fetch_max(from.elapsed().as_micros() as u64, Relaxed);
                    }
                });
                let gives = s.spawn(|| {
                    let mut most = 0;
                    while !stop.load(Relaxed) {
                        let r = [(ours, ours + OURS)];
                        let given = crate::cardonly::give_back_spread(&r, PIECE, Instant::now(), std::thread::sleep);
                        most = most.max(given.slowest_us);
                    }
                    most
                });
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(take_out(&file.view, &mut trimmed), 0);
                stop.store(true, Relaxed);
                slice = gives.join().expect("it gives back");
            });
            let reserved = reserved.into_inner();
            eprintln!("spread {spread}, a thread that reserves {reserves}: a slice took at most {slice} us, a reservation {reserved}; {}", trimmed.text());
            [slice, reserved]
        };
        let arms = [(false, false), (false, true), (true, true)];
        let mut most = [[(); 2]; 3].map(|a| a.map(|()| Vec::new()));
        for _ in 0..5 {
            for (arm, &(spread, reserves)) in most.iter_mut().zip(&arms) {
                arm.iter_mut().zip(run(spread, reserves)).for_each(|(all, us)| all.push(us));
            }
        }
        let [alone, off, on] = most.map(|arm| {
            arm.map(|mut all| {
                all.sort_unstable();
                all[2]
            })
        });
        eprintln!("medians of five, [slice, reservation] in us: alone {alone:?}, off {off:?}, on {on:?}");
        assert!(off[1] > 2_000 && on.iter().all(|&us| us < 1_000), "off {off:?}, on {on:?}");
        // SAFETY: ours.
        unsafe { VirtualFree(ours as *mut _, 0, MEM_RELEASE) };
    }
}
