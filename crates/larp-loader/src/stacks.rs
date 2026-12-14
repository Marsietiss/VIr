//! Where every thread is: `LARP_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread,
    ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, locate, unwind_copy};

/// The most of a stack copied for a walk ([`frames_of`]), and the zeros after.
const COPY_BYTES: usize = 512 << 10;
const COPY_SLACK: usize = 64 << 10;

thread_local! {
    /// A walking thread's copy of the stack it walks, made before any suspend.
    static COPY: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; COPY_BYTES + COPY_SLACK]);
}

/// Reads `LARP_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("LARP_STACKS") else {
        return;
    };
    let times = parse_times(&list);
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for at in times {
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

/// Parses the comma-separated seconds of `LARP_STACKS` into sorted
/// durations. Non-finite or overflowing values saturate to
/// [`std::time::Duration::MAX`] instead of panicking (which would kill the
/// dump thread and print no stacks at all); finite negatives clamp to
/// zero, as before (non-finite values, including `-inf`, saturate to MAX).
fn parse_times(list: &str) -> Vec<std::time::Duration> {
    let mut times: Vec<std::time::Duration> = list
        .split(',')
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .map(|t| {
            if !t.is_finite() {
                std::time::Duration::MAX
            } else if t <= 0.0 {
                std::time::Duration::ZERO
            } else if t >= u64::MAX as f64 {
                std::time::Duration::MAX
            } else {
                std::time::Duration::from_secs_f64(t)
            }
        })
        .collect();
    times.sort();
    times
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Prints every other thread's stack to stderr. Each thread is suspended
/// only while its context is read and unwound into a buffer allocated
/// beforehand (it may hold the heap lock).
pub fn dump_stacks() {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return;
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    eprintln!("larp: stacks of {} threads", ids.len());
    for id in ids {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if thread.is_null() {
            continue;
        }
        let (frames, (priority, base)) = frames_of(thread);
        eprintln!(
            "  thread {id} \"{}\" start {} priority {priority} (base {base})",
            name_of(thread),
            locate(start_of(thread))
        );
        for (i, pc) in frames.into_iter().enumerate() {
            eprintln!("    #{i:<2} {}", locate(pc as usize));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
}

/// Reads `(StackBase, StackLimit)` from a thread's `NT_TIB` (`teb + 8`,
/// `teb + 0x10`) through `ReadProcessMemory`, so an unmapped TEB of an
/// exiting thread fails cleanly instead of faulting inside the stack dumper.
fn read_stack_bounds(teb: *const usize) -> Option<(usize, usize)> {
    if teb.is_null() {
        return None;
    }
    let base_ptr = (teb as usize).checked_add(size_of::<usize>())?;
    let mut bounds = [0usize; 2];
    let mut read = 0usize;
    // SAFETY: reads our own process through the kernel into a stack buffer;
    // fails cleanly with 0 if `teb` was unmapped as the thread exited.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            base_ptr as *const c_void,
            bounds.as_mut_ptr().cast(),
            size_of::<[usize; 2]>(),
            &mut read,
        )
    } != 0;
    (ok && read == size_of::<[usize; 2]>()).then_some((bounds[0], bounds[1]))
}

/// The thread's frames and its current and base scheduling priority (0-31).
fn frames_of(thread: HANDLE) -> (Vec<u64>, (i32, i32)) {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    // The copy's buffer is made now, before the suspend below (a suspended
    // thread may hold the heap's lock).
    COPY.with(|_| ());
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        return (frames, (0, 0));
    }
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    // The stack is copied while the thread is suspended and unwound after
    // the resume, in the copy (`unwind_copy`): unwinding the live stack can
    // read pages the thread never committed and fault. The read goes through
    // the kernel, which fails where memory is missing instead of faulting;
    // the buffer was made before the suspend.
    COPY.with(|copy| {
        let mut copy = copy.borrow_mut();
        let mut got = None;
        // SAFETY: suspends, reads and resumes a thread that is not this one;
        // nothing between suspend and resume allocates or takes a lock the
        // thread could hold.
        unsafe {
            if SuspendThread(thread) == u32::MAX {
                return;
            }
            if GetThreadContext(thread, &mut context.0) != 0
                && let Some((high, low)) = read_stack_bounds(info.teb)
            {
                let rsp = context.0.Rsp as usize;
                let want = high.saturating_sub(rsp).min(COPY_BYTES);
                let mut read = 0usize;
                let ok = rsp >= low
                    && want > 0
                    && ReadProcessMemory(
                        GetCurrentProcess(),
                        rsp as *const c_void,
                        copy.as_mut_ptr().cast(),
                        want,
                        &mut read,
                    ) != 0;
                got = Some(if ok { want } else { read });
            }
            ResumeThread(thread);
        }
        if let Some(len) = got {
            copy[len..].fill(0);
            unwind_copy(context.0, &copy, len, &mut frames);
        }
    });
    (frames, (info.priority, info.base_priority))
}

fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CloseHandle, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
        THREAD_SUSPEND_RESUME, frames_of, parse_times, read_stack_bounds,
    };
    use std::sync::{Arc, Condvar, Mutex, mpsc};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;

    /// Valid inputs are unchanged by the clamp: sorted, exact durations.
    #[test]
    fn parse_times_keeps_valid_values() {
        assert_eq!(
            parse_times("5,2.5"),
            vec![
                std::time::Duration::from_secs_f64(2.5),
                std::time::Duration::from_secs_f64(5.0)
            ]
        );
    }

    /// Non-finite or overflowing values saturate instead of panicking:
    /// pre-fix, `Duration::from_secs_f64(inf)` panicked and killed the dump
    /// thread, so no stacks were ever printed.
    #[test]
    fn parse_times_saturates_non_finite() {
        assert_eq!(
            parse_times("inf,1e30"),
            vec![std::time::Duration::MAX, std::time::Duration::MAX]
        );
    }

    #[test]
    fn read_stack_bounds_reads_valid_tib_and_rejects_null() {
        assert_eq!(read_stack_bounds(std::ptr::null()), None);
        assert_eq!(read_stack_bounds(usize::MAX as *const usize), None);

        let tib: [usize; 3] = [0x1111, 0x7fff_0000, 0x7ffe_0000];
        assert_eq!(
            read_stack_bounds(tib.as_ptr()),
            Some((0x7fff_0000, 0x7ffe_0000))
        );
    }

    #[test]
    fn read_stack_bounds_returns_none_for_unmapped_teb() {
        // SAFETY: reserves and commits one inaccessible page for this test,
        // then frees it before returning.
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_NOACCESS,
            )
        };
        assert!(!page.is_null());
        assert_eq!(read_stack_bounds(page.cast()), None);
        // SAFETY: `page` was returned by `VirtualAlloc` above.
        assert_ne!(unsafe { VirtualFree(page, 0, MEM_RELEASE) }, 0);
    }

    #[inline(never)]
    fn grow_stack_and_wait(
        depth: usize,
        tid_tx: &mpsc::Sender<u32>,
        gate: &(Mutex<bool>, Condvar),
    ) {
        let mut buf = [0u8; 4096];
        std::hint::black_box(&mut buf);
        if depth > 0 {
            grow_stack_and_wait(depth - 1, tid_tx, gate);
            return;
        }
        // SAFETY: plain query of the calling thread's id.
        let tid = unsafe { GetCurrentThreadId() };
        tid_tx.send(tid).unwrap();
        let (lock, cv) = gate;
        let mut ready = lock.lock().unwrap();
        while !*ready {
            ready = cv.wait(ready).unwrap();
        }
    }

    #[test]
    fn frames_of_unwinds_live_worker_after_stack_growth_and_survives_exited_thread() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (tid_tx, tid_rx) = mpsc::channel();
        let worker_gate = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            grow_stack_and_wait(6, &tid_tx, &worker_gate);
        });

        let tid = tid_rx.recv().unwrap();
        // SAFETY: opens a live worker thread owned by this test.
        let handle = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                tid,
            )
        };
        assert!(!handle.is_null());

        let (frames, _) = frames_of(handle);
        assert!(
            frames.len() >= 2,
            "expected multi-frame unwind after stack growth, got {}",
            frames.len()
        );

        {
            let (lock, cv) = &*gate;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
        worker.join().unwrap();

        let (after_exit, _) = frames_of(handle);
        assert!(after_exit.is_empty());
        // SAFETY: `handle` was opened above.
        unsafe { CloseHandle(handle) };
    }
}

// ---------------------------------------------------------------------------
// The stall-watch dumper (LARP_STALL_WATCH): symbolized, to a file, with each
// thread state. Reuses frames_of / unwind_copy above; adds dbghelp names for
// our own exe frames (the pdb beside it) and keeps the title frames image+rva.
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows_sys::Wdk::System::SystemInformation::NtQuerySystemInformation;
use windows_sys::Win32::System::Diagnostics::Debug::{
    SymFromAddr, SymInitializeW, SymSetOptions, SYMBOL_INFO, SYMOPT_DEFERRED_LOADS, SYMOPT_LOAD_LINES,
    SYMOPT_UNDNAME,
};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleExW, GetModuleHandleW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
};
use windows_sys::Win32::System::Threading::GetCurrentThread;

/// dbghelp is single-threaded: one symbolizer, used only by the dump thread
/// and the rare long-hold/long-wait line, under this lock.
static SYM: OnceLock<Mutex<Option<Sym>>> = OnceLock::new();

struct Sym {
    exe: isize,
}

fn sym() -> &'static Mutex<Option<Sym>> {
    SYM.get_or_init(|| {
        // SAFETY: the exe module handle (null name = this process exe).
        let exe = unsafe { GetModuleHandleW(std::ptr::null()) } as isize;
        let dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_default();
        let wide: Vec<u16> = dir.encode_utf16().chain([0]).collect();
        // SAFETY: a process pseudo-handle and a null-terminated search path;
        // invade loads every module symbols (deferred until first use).
        let ok = unsafe { SymInitializeW(GetCurrentProcess(), wide.as_ptr(), 1) } != 0;
        if ok {
            // SAFETY: a plain options set.
            unsafe { SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_UNDNAME | SYMOPT_LOAD_LINES) };
        }
        Mutex::new(ok.then_some(Sym { exe }))
    })
}

/// `address` named from our exe pdb when it is ours (`exe!symbol+0x..`),
/// else the module+offset the title frames keep ([`locate`]).
fn symbolize(address: usize) -> String {
    let guard = sym().lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = guard.as_ref() else { return locate(address) };
    // SAFETY: looks up the module containing address; no reference taken.
    let mut module: windows_sys::Win32::Foundation::HMODULE = std::ptr::null_mut();
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 || module as isize != s.exe {
        return locate(address);
    }
    const NAME: usize = 512;
    let mut buf = vec![0u8; size_of::<SYMBOL_INFO>() + NAME];
    let info = buf.as_mut_ptr().cast::<SYMBOL_INFO>();
    // SAFETY: buf holds a SYMBOL_INFO with room for NAME chars; the fields
    // are set before the call, displacement is written by it.
    unsafe {
        (*info).SizeOfStruct = size_of::<SYMBOL_INFO>() as u32;
        (*info).MaxNameLen = NAME as u32;
        let mut disp = 0u64;
        if SymFromAddr(GetCurrentProcess(), address as u64, &mut disp, info) != 0 {
            let len = (*info).NameLen as usize;
            let name = std::slice::from_raw_parts((*info).Name.as_ptr().cast::<u8>(), len.min(NAME));
            let name = String::from_utf8_lossy(name);
            return format!("{}!{}+{:#x}", exe_name(), name, disp);
        }
    }
    locate(address)
}

fn exe_name() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "larp.exe".into())
}

/// `SYSTEM_PROCESS_INFORMATION` / `SYSTEM_THREAD_INFORMATION` are not in
/// windows-sys; their x64 layout is parsed at these offsets (ntddk).
const SPI_NEXT: usize = 0;
const SPI_NTHREADS: usize = 4;
const SPI_HARDFAULTS: usize = 16;
const SPI_PID: usize = 72;
const SPI_THREADS: usize = 248;
const STI_TID: usize = 48;
const STI_PRIORITY: usize = 56;
const STI_BASE: usize = 60;
const STI_STATE: usize = 68;
const STI_WAIT: usize = 72;
const STI_SIZE: usize = 80;

/// One `SystemProcessInformation` snapshot of this process: its hard-fault
/// count and every thread (state, wait reason). Raw-buffer parse.
fn process_snapshot() -> (u64, HashMap<u32, (u32, u32)>) {
    let mut out = HashMap::new();
    let pid = unsafe { GetCurrentProcessId() } as usize;
    let mut buf = vec![0u8; 1 << 20];
    let mut need = 0u32;
    // SAFETY: NtQuerySystemInformation with a sized buffer; retry on mismatch.
    let status = unsafe { NtQuerySystemInformation(5, buf.as_mut_ptr().cast(), buf.len() as u32, &mut need) };
    if status == 0xC0000004u32 as i32 && need > 0 {
        buf.resize(need as usize + 4096, 0);
        // SAFETY: as above, with the returned length.
        let _ = unsafe { NtQuerySystemInformation(5, buf.as_mut_ptr().cast(), buf.len() as u32, &mut need) };
    }
    let rd32 = |b: &[u8], at: usize| -> u32 { u32::from_le_bytes(b[at..at + 4].try_into().unwrap_or([0; 4])) };
    let rdptr = |b: &[u8], at: usize| -> usize { usize::from_le_bytes(b[at..at + 8].try_into().unwrap_or([0; 8])) };
    let mut off = 0usize;
    let mut hard = 0u64;
    loop {
        if off + SPI_THREADS > buf.len() {
            break;
        }
        let entry = &buf[off..];
        if rdptr(entry, SPI_PID) == pid {
            hard = rd32(entry, SPI_HARDFAULTS) as u64;
            let n = rd32(entry, SPI_NTHREADS) as usize;
            for i in 0..n {
                let t = SPI_THREADS + i * STI_SIZE;
                if t + STI_SIZE > entry.len() {
                    break;
                }
                let tid = rdptr(entry, t + STI_TID) as u32;
                out.insert(tid, (rd32(entry, t + STI_STATE), rd32(entry, t + STI_WAIT)));
            }
            break;
        }
        let next = rd32(entry, SPI_NEXT) as usize;
        if next == 0 {
            break;
        }
        off += next;
    }
    (hard, out)
}

/// This process hard-fault count (cumulative; the watch takes the delta).
pub fn process_hard_faults() -> u64 {
    process_snapshot().0
}

/// A thread state as a word (`KTHREAD_STATE`) and its wait reason.
fn state_word(state: u32, wait: u32) -> String {
    let s = match state {
        0 => "initialized",
        1 => "ready",
        2 => "running",
        3 => "standby",
        4 => "terminated",
        5 => "waiting",
        6 => "transition",
        7 => "deferred-ready",
        _ => "unknown",
    };
    if state == 5 {
        let r = match wait {
            0 => "Executive",
            4 => "DelayExecution",
            5 => "Suspended",
            6 => "UserRequest",
            11 => "WrDelayExecution",
            12 => "WrSuspended",
            13 => "WrUserRequest",
            15 => "WrQueue",
            27 => "WrResource",
            28 => "WrPushLock",
            29 => "WrMutex",
            31 => "WrDispatchInt",
            32 => "WrPreempted",
            34 => "WrFastMutex",
            35 => "WrGuardedMutex",
            37 => "WrAlertByThreadId",
            _ => return format!("{s} (wait reason {wait})"),
        };
        format!("{s} ({r})")
    } else {
        s.to_owned()
    }
}

/// A thread current and base scheduling priority (0-31), by id.
pub fn thread_priority(tid: u32) -> (i32, i32) {
    // SAFETY: opens a thread of our own process for a query.
    let thread = unsafe { OpenThread(THREAD_QUERY_INFORMATION, 0, tid) };
    if thread.is_null() {
        return (0, 0);
    }
    let mut info: BasicInfo = unsafe { std::mem::zeroed() };
    // SAFETY: writes info, whose layout and size are the system.
    let status = unsafe {
        NtQueryInformationThread(thread, ThreadBasicInformation, (&raw mut info).cast(), size_of::<BasicInfo>() as u32, std::ptr::null_mut())
    };
    // SAFETY: we opened it.
    unsafe { CloseHandle(thread) };
    if status != 0 { (0, 0) } else { (info.priority, info.base_priority) }
}

/// The file a stall dump goes to: `logs\stall-<UTC>.txt` beside the working
/// directory (the launcher logs folder), or `LARP_DATA_DIR` when there is none.
fn stall_path() -> std::path::PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let name = format!("stall-{stamp}.txt");
    let logs = std::env::current_dir().map(|d| d.join("logs")).unwrap_or_else(|_| std::path::PathBuf::from("logs"));
    if std::fs::create_dir_all(&logs).is_ok() {
        return logs.join(name);
    }
    if let Some(dir) = std::env::var_os("LARP_DATA_DIR") {
        return std::path::Path::new(&dir).join(name);
    }
    std::path::PathBuf::from(name)
}

/// Dumps every thread stack, symbolized, with name, priority and state, into
/// `logs\stall-<time>.txt`; returns the path. `why` is the header (the watch
/// puts the present gap and the memory ring there).
pub fn dump_stacks_to_file(why: &str) -> String {
    let path = stall_path();
    let mut text = String::new();
    text.push_str(&format!("stall dump: {why}\n"));
    let (_, states) = process_snapshot();
    // SAFETY: a snapshot of this process threads.
    let (me, process, snapshot) = unsafe { (GetCurrentThreadId(), GetCurrentProcessId(), CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)) };
    if snapshot == INVALID_HANDLE_VALUE {
        let _ = std::fs::write(&path, &text);
        return path.to_string_lossy().into_owned();
    }
    let mut ids = Vec::new();
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: snapshot open, entry sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    text.push_str(&format!("process {process}, {} threads (the dumper own omitted)\n", ids.len()));
    for id in ids {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
        if thread.is_null() {
            continue;
        }
        let (frames, (priority, base)) = frames_of(thread);
        let state = states.get(&id).map(|&(s, w)| state_word(s, w)).unwrap_or_else(|| "unknown".into());
        text.push_str(&format!(
            "\nthread {id} \"{}\" state {state} priority {priority} (base {base}) start {}\n",
            name_of(thread),
            locate(start_of(thread))
        ));
        for (i, pc) in frames.into_iter().enumerate() {
            text.push_str(&format!("  #{i:<2} {}\n", symbolize(pc as usize)));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
    let _ = std::fs::write(&path, &text);
    path.to_string_lossy().into_owned()
}

/// One thread symbolized stack (name, priority, state, frames): the call a
/// long hold holder or a long wait waiter is in. This thread is not suspended
/// (its context is read live); another is, briefly, as `frames_of`.
pub fn dump_thread_symbolized(tid: u32) -> String {
    let (_, states) = process_snapshot();
    let state = states.get(&tid).map(|&(s, w)| state_word(s, w)).unwrap_or_else(|| "unknown".into());
    let (priority, base) = thread_priority(tid);
    let frames = if tid == unsafe { GetCurrentThreadId() } {
        frames_of_self()
    } else {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid) };
        if thread.is_null() {
            return format!("thread {tid}: cannot open");
        }
        let (f, _) = frames_of(thread);
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
        f
    };
    let mut text = format!("thread {tid} state {state} priority {priority} (base {base})\n");
    for (i, pc) in frames.into_iter().enumerate() {
        text.push_str(&format!("  #{i:<2} {}\n", symbolize(pc as usize)));
    }
    text
}

/// This thread own frames, without suspending (it is running): its context is
/// read live and its stack copied, then unwound in the copy as `frames_of`.
fn frames_of_self() -> Vec<u64> {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    COPY.with(|_| ());
    let mut info: BasicInfo = BasicInfo { exit_status: 0, teb: std::ptr::null(), client_id: [0; 2], affinity: 0, priority: 0, base_priority: 0 };
    // SAFETY: the current thread pseudo-handle; writes info.
    let status = unsafe {
        NtQueryInformationThread(GetCurrentThread(), ThreadBasicInformation, (&raw mut info).cast(), size_of::<BasicInfo>() as u32, std::ptr::null_mut())
    };
    if status != 0 || info.teb.is_null() {
        return frames;
    }
    // SAFETY: this thread TEB: stack base at +8, limit at +0x10.
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    COPY.with(|copy| {
        let mut copy = copy.borrow_mut();
        // SAFETY: the current thread context (no suspend); its live stack is
        // copied through the kernel and unwound in the copy.
        unsafe {
            // GetThreadContext on the calling thread is not valid (it is
            // not suspended); RtlCaptureContext captures it at this call.
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureContext(&mut context.0);
            let rsp = context.0.Rsp as usize;
            let want = high.saturating_sub(rsp).min(COPY_BYTES);
            let mut read = 0usize;
            let ok = rsp >= low && want > 0
                && ReadProcessMemory(GetCurrentProcess(), rsp as *const c_void, copy.as_mut_ptr().cast(), want, &mut read) != 0;
            let len = if ok { want } else { read };
            copy[len..].fill(0);
            unwind_copy(context.0, &copy, len, &mut frames);
        }
    });
    frames
}

#[cfg(test)]
mod watch_tests {
    use super::*;

    #[inline(never)]
    fn symbolizer_plant_marker() -> String {
        dump_thread_symbolized(unsafe { GetCurrentThreadId() })
    }

    /// STALL-WATCH-1: the dumper names OUR frames from the pdb beside the
    /// exe (the marker function is on this thread's stack), while the title's
    /// stay image+offset. A positive control for the symbolized dump.
    #[test]
    fn symbolizer_names_our_frames() {
        let s = symbolizer_plant_marker();
        assert!(s.contains("thread"), "no thread header: {s}");
        assert!(
            s.contains("symbolizer_plant_marker"),
            "our frame was not named from the pdb (is it beside the test exe?): {s}"
        );
    }

    #[inline(never)]
    fn other_thread_plant_marker(rx: std::sync::mpsc::Receiver<()>) {
        // Parked here until the dump is taken.
        let _ = rx.recv();
        std::hint::black_box(());
    }

    /// STALL-WATCH-1: a dump of ANOTHER (suspended) thread names its frame
    /// from the pdb: the path a present-stall dump takes for every thread.
    #[test]
    fn symbolizer_names_another_threads_frame() {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (idtx, idrx) = std::sync::mpsc::channel::<u32>();
        let h = std::thread::spawn(move || {
            idtx.send(unsafe { GetCurrentThreadId() }).unwrap();
            other_thread_plant_marker(rx);
        });
        let tid = idrx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let s = dump_thread_symbolized(tid);
        tx.send(()).unwrap();
        h.join().unwrap();
        assert!(
            s.contains("other_thread_plant_marker"),
            "the other thread's frame was not named: {s}"
        );
    }

    /// The thread-state word maps the KTHREAD_STATE values the dump shows.
    #[test]
    fn state_words() {
        assert_eq!(state_word(2, 0), "running");
        assert_eq!(state_word(1, 0), "ready");
        assert_eq!(state_word(5, 6), "waiting (UserRequest)");
        assert_eq!(state_word(5, 29), "waiting (WrMutex)");
    }
}
