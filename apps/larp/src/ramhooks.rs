//! LARP-RAM-CUT-1: puts in the hooks the RAM count names call sites with
//! (`larp_gpu::ramcut`), and starts its thread. `LARP_RAM` off (the default):
//! nothing is put in and nothing starts.
//!
//! The hooked entries are the system's own system-call stubs, whose first
//! eight bytes are `mov r10, rcx; mov eax, <number>`: whole instructions with
//! no relative operand, read from the running system and checked for that
//! shape before the detour copies them (`larp_loader::detour`); an entry of
//! another shape is left alone and said. Put in at the start of `larp run`,
//! before any graphics DLL is loaded and before the title runs.

use std::sync::atomic::AtomicUsize;

use larp_gpu::ramcut;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The module `name`'s base and image size (loaded if it is not).
fn module(name: &str) -> Option<(usize, usize)> {
    let w = wide(name);
    // SAFETY: a NUL-terminated name.
    let mut h = unsafe { GetModuleHandleW(w.as_ptr()) };
    if h.is_null() && name.eq_ignore_ascii_case("win32u.dll") {
        // SAFETY: as above; a system DLL every graphics process loads.
        h = unsafe { LoadLibraryW(w.as_ptr()) };
    }
    if h.is_null() {
        return None;
    }
    let base = h as usize;
    // SAFETY: a loaded image's headers: `e_lfanew` at 0x3c, the optional
    // header's `SizeOfImage` 0x18 + 0x38 past the PE signature.
    let size = unsafe {
        let pe = base + (base as *const u8).add(0x3c).cast::<u32>().read_unaligned() as usize;
        (pe as *const u8).add(0x18 + 0x38).cast::<u32>().read_unaligned() as usize
    };
    Some((base, size))
}

/// Detours `function` of `dll` to `hook`; whether it went in.
fn hook(dll: &str, function: &str, hook: usize, original: &AtomicUsize) -> bool {
    let Some((base, _)) = module(dll) else {
        tracing::warn!(dll, "ram count: {dll} not loaded; {function} not hooked");
        return false;
    };
    let name: Vec<u8> = function.bytes().chain(std::iter::once(0)).collect();
    // SAFETY: a loaded module and a NUL-terminated name.
    let Some(at) = (unsafe { GetProcAddress(base as _, name.as_ptr()) }) else {
        tracing::warn!(function, "ram count: {function} not found; not hooked");
        return false;
    };
    let at = at as usize;
    // SAFETY: the entry's first eight bytes, mapped code.
    let bytes: [u8; 8] = unsafe { (at as *const [u8; 8]).read_unaligned() };
    if bytes[..4] != [0x4C, 0x8B, 0xD1, 0xB8] {
        tracing::warn!(function, bytes = ?bytes, "ram count: {function} is not a system-call stub of the known shape; not hooked");
        return false;
    }
    // SAFETY: eight bytes of whole instructions with no relative operand,
    // checked above; the hook has the entry's signature and lives for the
    // process. Put in at start, before the title and the graphics DLLs run.
    match unsafe { larp_loader::detour(at, &bytes, &[], hook, original) } {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(function, %error, "ram count: {function} not hooked");
            false
        }
    }
}

/// mimalloc's collection: delayed purges done now (the trim calls it).
fn collect() {
    unsafe extern "C" {
        fn mi_collect(force: bool);
    }
    // SAFETY: mimalloc's own entry, callable from any thread.
    unsafe { mi_collect(true) };
}

pub fn install() {
    let mode = ramcut::mode();
    if mode == ramcut::Mode::Off {
        return;
    }
    // D86: larp.exe's range (our frames in the driver's stacks) and the
    // heap sampler (what holds our own heap), both from here on.
    let (exe, size) = larp_gpu::ramheap::exe_range();
    ramcut::set_exe(exe, size);
    // Heap allocation sampling is opt-in via `LARP_RAM_HEAP_SAMPLE=1` (or legacy
    // `--features ram-heap-sampler` build). Off by default so normal `LARP_RAM=trim`
    // pays zero sampling overhead.
    if larp_gpu::ramheap::switch_on() || cfg!(feature = "ram-heap-sampler") {
        larp_gpu::ramheap::activate();
        tracing::info!("ram heap profiler: active (LARP_RAM_HEAP_SAMPLE=1)");
    }
    for dll in ["ntdll.dll", "kernelbase.dll", "kernel32.dll", "win32u.dll", "gdi32.dll", "gdi32full.dll", "ucrtbase.dll", "msvcrt.dll"] {
        if let Some((base, size)) = module(dll) {
            ramcut::skip_module(base, size);
        }
    }
    let mut armed = 0u8;
    let hooks: [(&str, &str, usize, &AtomicUsize); 7] = [
        ("ntdll.dll", "NtAllocateVirtualMemory", ramcut::hook_alloc as usize, &ramcut::ORIGINAL_ALLOC),
        ("ntdll.dll", "NtAllocateVirtualMemoryEx", ramcut::hook_alloc_ex as usize, &ramcut::ORIGINAL_ALLOC_EX),
        ("ntdll.dll", "NtMapViewOfSection", ramcut::hook_view as usize, &ramcut::ORIGINAL_VIEW),
        ("ntdll.dll", "NtMapViewOfSectionEx", ramcut::hook_view_ex as usize, &ramcut::ORIGINAL_VIEW_EX),
        ("win32u.dll", "NtGdiDdDDILock2", ramcut::hook_lock2 as usize, &ramcut::ORIGINAL_LOCK2),
        ("ntdll.dll", "NtFreeVirtualMemory", ramcut::hook_free as usize, &ramcut::ORIGINAL_FREE),
        ("ntdll.dll", "NtUnmapViewOfSection", ramcut::hook_unmap as usize, &ramcut::ORIGINAL_UNMAP),
    ];
    for (i, (dll, function, at, original)) in hooks.into_iter().enumerate() {
        if hook(dll, function, at, original) {
            armed |= 1 << i;
        }
    }
    ramcut::armed(armed);
    ramcut::title_heap_bytes_from(larp_hle::modules::xmem::title_heap_bytes);
    ramcut::collect_with(collect);
    tracing::info!(
        mode = ?mode,
        hooks = armed.count_ones(),
        "ram count: LARP_RAM={mode:?}: {} of 7 allocation/free hooks in; a count line every 5 s",
        armed.count_ones()
    );
    ramcut::start();
}

#[cfg(test)]
mod tests {
    /// Positive + negative control of the hooks (audit step 1): with alloc+free
    /// hooks in, a planted allocation appears with a call site & generation,
    /// then disappears on `VirtualFree(MEM_RELEASE)`.
    #[test]
    fn the_hooks_record_an_allocation_with_its_call_site() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        assert!(super::hook("ntdll.dll", "NtAllocateVirtualMemory", larp_gpu::ramcut::hook_alloc as usize, &larp_gpu::ramcut::ORIGINAL_ALLOC));
        assert!(super::hook("ntdll.dll", "NtFreeVirtualMemory", larp_gpu::ramcut::hook_free as usize, &larp_gpu::ramcut::ORIGINAL_FREE));
        assert_ne!(larp_gpu::ramcut::ORIGINAL_ALLOC.load(Relaxed), 0);
        assert_ne!(larp_gpu::ramcut::ORIGINAL_FREE.load(Relaxed), 0);
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let site = larp_gpu::ramcut::site_of(at).expect("the allocation was recorded by the hook");
        let gen1 = larp_gpu::ramcut::generation_of(at).expect("generation assigned on alloc");
        let here = the_hooks_record_an_allocation_with_its_call_site as usize;
        assert!(site.iter().any(|&f| f != 0 && f.abs_diff(here) < 0x10_0000), "a frame lies in this test: {site:x?} vs {here:#x}");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        assert!(larp_gpu::ramcut::site_of(at).is_none(), "released allocation must disappear from table");
        assert!(larp_gpu::ramcut::generation_of(at).is_none());
        let at2 = unsafe { VirtualAlloc(std::ptr::null(), 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at2, 0);
        let gen2 = larp_gpu::ramcut::generation_of(at2).expect("second alloc gets a fresh generation");
        assert!(gen2 > gen1, "generation must advance across alloc/free: {gen1} -> {gen2}");
        unsafe { VirtualFree(at2 as *mut _, 0, MEM_RELEASE) };
        assert!(larp_gpu::ramcut::site_of(at2).is_none());
    }
}
