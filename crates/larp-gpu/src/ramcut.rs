//! LARP-RAM-CUT-1: what holds the process's RAM, by owner and call site, and
//! the cut of the GPU-only part of it. `LARP_RAM=off|count|trim`; DEFAULT
//! off: nothing here runs, no hook is put in, no thread is started (the
//! front end asks [`mode`] once and installs nothing for `off`).
//!
//! **The count (`count`, and `trim` counts too).** Every 5 s a thread walks
//! the whole user address space (`VirtualQuery`, as upstream #2821's walk
//! did with `VirtualQueryEx`) and the working set (`QueryWorkingSet`: every
//! resident page of the process in one call, in place of a
//! `QueryWorkingSetEx` per page), and gives each resident page one owner:
//! - an image (DLL or exe) by its file name;
//! - the title's reservations (`crate::regions`) by class, and of the pager's
//!   arena (`crate::pager`) its GPU chunks, CPU chunks and kept free pages;
//!   in each title class the pages under a title texture whose host copy is
//!   made (`crate::resource`; the card holds its texels) apart from the rest;
//! - every other allocation by its CALL SITE: the front end detours the
//!   system's entries that make address space (`NtAllocateVirtualMemory`,
//!   `...Ex`, `NtMapViewOfSection`, `...Ex`: every `VirtualAlloc*`,
//!   `MapViewOfFile*`, heap creation and large heap block goes through them)
//!   and the graphics kernel's CPU mapping of its allocations
//!   (`NtGdiDdDDILock2`, D3D12's `Map` of an upload or read-back heap), and
//!   records for each new allocation base the first return addresses
//!   outside the system's own DLLs ([`record`]); the module they lie in names
//!   the owner (the driver, D3D12Core, DLSS, larp.exe, the title's image);
//! - what no hook saw, by what it is: made before the hooks went in (process
//!   start), thread stacks (a guard page), or a kernel-made mapping no user
//!   call asked for (write-combined or read/write private with no record).
//! Pages above the user range in the working set (page tables) are a row
//! too. The rows add up to the working set `QueryWorkingSet` gave; the
//! line also says the OS's working-set and private figures and the
//! difference to its own sum (`unaccounted`).
//!
//! **The cut (`trim`).** Pages whose bytes are the card's already (the
//! arena's GPU chunks: their pieces were made from them; title textures
//! with a host copy) leave the working set every 5 s with `VirtualUnlock`
//! on pages that are not locked, which takes them out of the working set
//! and leaves them committed, mapped, with their protection: the system
//! writes a dirty one to the paging file once and then holds it as standby
//! memory (available to every process). An access by the title or the layer
//! is an ordinary page fault that brings the same bytes back (the
//! guarantee of the system's own pager): no fault handler, no restore of
//! ours, no address changes. `DiscardVirtualMemory`, `MEM_RESET` and
//! `OfferVirtualMemory` were not taken: they drop the bytes, and a title
//! read would need them restored from the card (a read-back under a fault)
//! or from disk; the trim keeps them for the price of one paging-file write.
//! Pages trimmed that are resident again at the next walk were read or
//! written: counted ("came back"), and their ranges left alone for 60 s.
//! A start-up positive control plants 1 MiB, trims it, checks that it left
//! the working set and that a read returns its bytes ([`control`]).
//! `LARP_RAM_TRIM_MB` caps the bytes trimmed a walk (DEFAULT 1024). `LARP_RAM_TRIM_ALSO`
//! names further holders of the count line (rows or modules) whose pages the
//! trim takes the same way (DEFAULT none): the per-holder cut, with the same
//! came-back count and 60 s hold-off.

use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
    PAGE_WRITECOMBINE, VirtualQuery, VirtualUnlock,
};

const PAGE: usize = 4096;

/// MEM-PRO2 round 6: the display driver's resident bytes (`nvwgf2umx.dll` module rows) at the
/// last walk, and that walk's number (0: no walk yet, or `LARP_RAM` off). Read by
/// `LARP_RAM_STREAM_IN_PLAY=3` (`pipeline::make::stream`) to count the driver memory a
/// pipeline let go gives back, beside the process's private bytes.
static DRIVER_RESIDENT: AtomicU64 = AtomicU64::new(0);
static DRIVER_WALK: AtomicU64 = AtomicU64::new(0);

/// The display driver's resident bytes at the last walk, with the walk's number; `None`
/// before the first walk or with `LARP_RAM` off.
pub fn driver_resident() -> Option<(u64, u64)> {
    let walk = DRIVER_WALK.load(std::sync::atomic::Ordering::Acquire);
    (walk != 0).then(|| (walk, DRIVER_RESIDENT.load(Relaxed)))
}

/// The display driver's resident bytes of a walk's module rows (any module named like
/// `nvwgf2umx`, case ignored).
fn driver_bytes_of(modules: &std::collections::BTreeMap<String, u64>) -> u64 {
    modules
        .iter()
        .filter(|(name, _)| name.to_ascii_lowercase().contains("nvwgf2umx"))
        .map(|(_, bytes)| *bytes)
        .sum()
}

/// The top of the user address space of a 64-bit process.
const USER_TOP: usize = 0x7FFF_FFFF_0000;

// ---------------------------------------------------------------------------
// The switch.

/// What `LARP_RAM` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Count,
    Trim,
}

/// `LARP_RAM`'s parse: `count`, `trim`; anything else (unset included) is off.
pub fn mode_of(v: Option<&str>) -> Mode {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("count") => Mode::Count,
        Some("trim") => Mode::Trim,
        _ => Mode::Off,
    }
}

/// `LARP_RAM`, read once.
pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("LARP_RAM").ok().as_deref()))
}

/// `LARP_RAM_TRIM_MB`: the most bytes trimmed a walk; DEFAULT 1024 MB.
fn trim_cap_of(v: Option<&str>) -> usize {
    v.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1024).min(1 << 20) << 20
}

/// `LARP_RAM_TRIM_ALSO`: comma-separated row or module names (as the count
/// line prints them, e.g. `nvwgf2umx.dll`, `GPU only`) whose resident pages
/// the trim takes too; DEFAULT none.
/// MEM-PRO2: `LARP_RAM_TRIM_HOLDERS=<names>` (comma-separated rows or
/// modules of the count line, as `LARP_RAM_TRIM_ALSO`; unset: off): with
/// `LARP_RAM=count`, the count's thread trims the resident pages of these
/// holders only, every walk, as `trim` does (`VirtualUnlock`: out of the
/// working set, bytes kept, came-back pages left alone 60 s, at most
/// `LARP_RAM_TRIM_MB` a walk), and never the card-held title pages whose
/// trim hitched. Meant for `NvMemMapStoragex.dll`: the driver's shader
/// cache file, mapped by our first mesh pipeline creation, 1,876 of 2,048 MB
/// resident in pc5-rv43 (read at pipeline creation, idle in play). With
/// `LARP_RAM=trim` it does nothing (`LARP_RAM_TRIM_ALSO` is that mode's).
/// Round 4: a holder whose pages come back is trimmed no more
/// ([`holder_stops`]; pc5-rv44-tracy's spikes were nvgpucomp64.dll's pages
/// faulting back), and the allocator's forced collection stays `trim`'s.
fn holders_of(v: Option<&str>) -> Vec<String> {
    also_of(v)
}

fn also_of(v: Option<&str>) -> Vec<String> {
    v.map(|v| v.split([',', '+']).map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}

/// First in-play observation by the pipeline progress thread.
static PLAY_SINCE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Record the first observation of the world in play.
pub fn note_in_play() {
    let _ = PLAY_SINCE.get_or_init(Instant::now);
}

/// Whether the world counted as in play (set only with [`play_switches_on`]).
pub fn in_play() -> bool {
    PLAY_SINCE.get().is_some()
}

/// MEM-PRO2 round 7: `LARP_RAM_PLAY_HEAP_KEEP` (`crate::heaps::play_keep_of`), read once;
/// with `LARP_RAM=count|trim` only (the count's thread does the release).
fn play_heap_keep() -> Option<usize> {
    static K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        if mode() == Mode::Off {
            return None;
        }
        crate::heaps::play_keep_of(std::env::var("LARP_RAM_PLAY_HEAP_KEEP").ok().as_deref())
    })
}

/// Whether a round 7 switch needs the in-play instant ([`note_in_play`]). Read once.
pub fn play_switches_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        play_heap_keep().is_some()
            || crate::texevents::play_bound_on()
            || crate::cardonly::mode() != crate::cardonly::Mode::Off
            || crate::coldram::mode() != crate::coldram::Mode::Off
    })
}

// ---------------------------------------------------------------------------
// The call sites: who asked for each allocation base. Written from the
// hooks, so with no allocation, no lock and no thread-local: a fixed table
// of atomics, open addressing by base.

/// How an allocation came: a reservation, a view of a section, a mapping of
/// the graphics kernel's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Via {
    Alloc = 1,
    View = 2,
    Wddm = 3,
}

const SLOTS: usize = 1 << 16;
const FRAMES: usize = 3;
/// D86: the first frames of the stack inside larp.exe (our call that made
/// the driver's or D3D12's allocation: the inner frames stop inside the
/// driver), and the outermost frame (the thread's origin when no frame is
/// ours: a driver worker thread).
const OURS: usize = 8;

struct Entry {
    base: AtomicUsize,
    size: AtomicUsize,
    via: AtomicU8,
    /// The [`Ecl`] it was mapped inside (0: none).
    ecl: AtomicU8,
    generation: AtomicU64,
    frames: [AtomicUsize; FRAMES],
    ours: [AtomicUsize; OURS],
    outer: AtomicUsize,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Entry = Entry {
    base: AtomicUsize::new(0),
    size: AtomicUsize::new(0),
    via: AtomicU8::new(0),
    ecl: AtomicU8::new(0),
    generation: AtomicU64::new(0),
    frames: [const { AtomicUsize::new(0) }; FRAMES],
    ours: [const { AtomicUsize::new(0) }; OURS],
    outer: AtomicUsize::new(0),
};
/// Sentinel for a freed/unmapped slot so open-addressing probes continue past it.
const TOMBSTONE: usize = 1;
/// Monotonic allocation/map generation counter (MEMORY-1).
static GEN: AtomicU64 = AtomicU64::new(1);
/// Freed/unmapped removals recorded.
static FREED_RECORDS: AtomicU64 = AtomicU64::new(0);
/// larp.exe's image range (the front end sets it before the hooks).
static EXE: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// The front end names larp.exe's image (base, size).
pub fn set_exe(base: usize, size: usize) {
    EXE[1].store(base + size, Relaxed);
    EXE[0].store(base, Relaxed);
}

fn in_exe(at: usize) -> bool {
    EXE[0].load(Relaxed) <= at && at < EXE[1].load(Relaxed)
}
static TABLE: [Entry; SLOTS] = [EMPTY; SLOTS];
/// Records that found the table full (counted, said in the line).
static FULL: AtomicU64 = AtomicU64::new(0);
/// Records made, by [`Via`].
static RECORDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The system's DLLs whose frames are skipped for a call site (ntdll,
/// kernelbase, kernel32, win32u, gdi32, ucrtbase, msvcrt): their image ranges.
static SKIP: [[AtomicUsize; 2]; 8] = [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; 8];

fn slot_of(base: usize) -> usize {
    ((base >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) & (SLOTS - 1)
}

fn skipped(at: usize) -> bool {
    SKIP.iter().any(|r| {
        let (a, b) = (r[0].load(Relaxed), r[1].load(Relaxed));
        a != 0 && a <= at && at < b
    })
}

/// Notes the allocation at `base` (`size` bytes, `via`) with the first
/// [`FRAMES`] return addresses of the stack outside the system's DLLs. A
/// later allocation at the same base takes the entry over. For [`Via::Wddm`]
/// an entry already there stays (the first mapping names the maker).
#[inline(never)]
pub fn record(base: usize, size: usize, via: Via) {
    record_skip(base, size, via, 2, 0);
}

/// [`record`], the stack read from `skip` frames up: 2 is the caller of
/// `record`, and from a hook (reached by a jump from the system's entry,
/// so its return address is the entry's caller's) the entry's caller.
#[inline(never)]
fn record_skip(base: usize, size: usize, via: Via, skip: u32, ecl: usize) {
    if base == 0 {
        return;
    }
    // Skip plus frames stays under 63 (the call's limit on older systems).
    let mut raw = [std::ptr::null_mut::<core::ffi::c_void>(); 60];
    // SAFETY: room for 60 frames; the walk reads only this thread's stack.
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(skip, 60 - skip.min(2), raw.as_mut_ptr(), std::ptr::null_mut())
    } as usize;
    let mut frames = [0usize; FRAMES];
    let mut ours = [0usize; OURS];
    let mut outer = 0usize;
    let (mut k, mut o) = (0, 0);
    for &f in &raw[..n.min(raw.len())] {
        let f = f as usize;
        if skipped(f) {
            continue;
        }
        if k < FRAMES {
            frames[k] = f;
            k += 1;
        }
        if o < OURS && in_exe(f) {
            ours[o] = f;
            o += 1;
        }
        outer = f;
    }
    let mut i = slot_of(base);
    let mut tomb: Option<usize> = None;
    for _ in 0..64 {
        let e = &TABLE[i];
        let old = e.base.load(Relaxed);
        if old == base {
            if via == Via::Wddm {
                return;
            }
            let g = GEN.fetch_add(1, Relaxed);
            e.size.store(size, Relaxed);
            e.via.store(via as u8, Relaxed);
            e.ecl.store(ecl as u8, Relaxed);
            e.generation.store(g, Relaxed);
            for (slot, f) in e.frames.iter().zip(frames) {
                slot.store(f, Relaxed);
            }
            for (slot, f) in e.ours.iter().zip(ours) {
                slot.store(f, Relaxed);
            }
            e.outer.store(outer, Relaxed);
            RECORDS[via as usize].fetch_add(1, Relaxed);
            return;
        } else if old == TOMBSTONE {
            if tomb.is_none() {
                tomb = Some(i);
            }
        } else if old == 0 {
            let target = tomb.unwrap_or(i);
            let te = &TABLE[target];
            let expect = if tomb.is_some() { TOMBSTONE } else { 0 };
            if te.base.compare_exchange(expect, base, Relaxed, Relaxed).is_ok() {
                let g = GEN.fetch_add(1, Relaxed);
                te.size.store(size, Relaxed);
                te.via.store(via as u8, Relaxed);
                te.ecl.store(ecl as u8, Relaxed);
                te.generation.store(g, Relaxed);
                for (slot, f) in te.frames.iter().zip(frames) {
                    slot.store(f, Relaxed);
                }
                for (slot, f) in te.ours.iter().zip(ours) {
                    slot.store(f, Relaxed);
                }
                te.outer.store(outer, Relaxed);
                RECORDS[via as usize].fetch_add(1, Relaxed);
                return;
            }
            tomb = None;
            continue;
        }
        i = (i + 1) & (SLOTS - 1);
    }
    if let Some(target) = tomb {
        let te = &TABLE[target];
        if te.base.compare_exchange(TOMBSTONE, base, Relaxed, Relaxed).is_ok() {
            let g = GEN.fetch_add(1, Relaxed);
            te.size.store(size, Relaxed);
            te.via.store(via as u8, Relaxed);
            te.ecl.store(ecl as u8, Relaxed);
            te.generation.store(g, Relaxed);
            for (slot, f) in te.frames.iter().zip(frames) {
                slot.store(f, Relaxed);
            }
            for (slot, f) in te.ours.iter().zip(ours) {
                slot.store(f, Relaxed);
            }
            te.outer.store(outer, Relaxed);
            RECORDS[via as usize].fetch_add(1, Relaxed);
            return;
        }
    }
    FULL.fetch_add(1, Relaxed);
}

/// Removes a freed allocation or unmapped section view from `TABLE` so a later
/// reuse of the same base address starts a fresh generation (MEMORY-1).
pub fn unrecord(base: usize) {
    if base <= TOMBSTONE {
        return;
    }
    let mut i = slot_of(base);
    for _ in 0..64 {
        let e = &TABLE[i];
        let at = e.base.load(Relaxed);
        if at == 0 {
            return;
        }
        if at == base && e.base.compare_exchange(base, TOMBSTONE, Relaxed, Relaxed).is_ok() {
            FREED_RECORDS.fetch_add(1, Relaxed);
            return;
        }
        i = (i + 1) & (SLOTS - 1);
    }
}

/// Generation number recorded for allocation base `base`, if present.
pub fn generation_of(base: usize) -> Option<u64> {
    if base <= TOMBSTONE {
        return None;
    }
    let mut i = slot_of(base);
    for _ in 0..64 {
        let e = &TABLE[i];
        let at = e.base.load(Relaxed);
        if at == 0 {
            return None;
        }
        if at == base {
            return Some(e.generation.load(Relaxed));
        }
        i = (i + 1) & (SLOTS - 1);
    }
    None
}

/// The record of allocation base `base`: how it came and its frames.
fn lookup(base: usize) -> Option<(Via, [usize; FRAMES])> {
    lookup_deep(base).map(|d| (d.0, d.1))
}

/// [`lookup`] with the frames inside larp.exe and the outermost frame.
fn lookup_deep(base: usize) -> Option<(Via, [usize; FRAMES], [usize; OURS], usize)> {
    if base <= TOMBSTONE {
        return None;
    }
    let mut i = slot_of(base);
    for _ in 0..64 {
        let e = &TABLE[i];
        let at = e.base.load(Relaxed);
        if at == 0 {
            return None;
        }
        if at == base {
            let via = match e.via.load(Relaxed) {
                2 => Via::View,
                3 => Via::Wddm,
                _ => Via::Alloc,
            };
            return Some((via, e.frames.each_ref().map(|f| f.load(Relaxed)), e.ours.each_ref().map(|f| f.load(Relaxed)), e.outer.load(Relaxed)));
        }
        i = (i + 1) & (SLOTS - 1);
    }
    None
}

/// The call-site frames recorded for allocation base `base`, if any.
pub fn site_of(base: usize) -> Option<[usize; FRAMES]> {
    lookup(base).map(|l| l.1)
}

/// The front end names the system DLLs to skip (their base and size), before
/// the hooks go in.
pub fn skip_module(base: usize, size: usize) {
    for r in &SKIP {
        if r[0].load(Relaxed) == 0 {
            r[1].store(base + size, Relaxed);
            r[0].store(base, Relaxed);
            return;
        }
    }
}

// The hooks. Each calls the system's entry as it was (`ORIGINAL_*`, filled in
// by the front end's detour) and records a new allocation of this process.

/// The current process's pseudo handle.
const SELF: isize = -1;

pub static ORIGINAL_ALLOC: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_ALLOC_EX: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_VIEW: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_VIEW_EX: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_LOCK2: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_FREE: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_UNMAP: AtomicUsize = AtomicUsize::new(0);

type Alloc = unsafe extern "system" fn(isize, *mut *mut core::ffi::c_void, usize, *mut usize, u32, u32) -> i32;
type Free = unsafe extern "system" fn(isize, *mut *mut core::ffi::c_void, *mut usize, u32) -> i32;
type Unmap = unsafe extern "system" fn(isize, *mut core::ffi::c_void) -> i32;
type AllocEx =
    unsafe extern "system" fn(isize, *mut *mut core::ffi::c_void, *mut usize, u32, u32, *mut core::ffi::c_void, u32) -> i32;
type View = unsafe extern "system" fn(
    isize,
    isize,
    *mut *mut core::ffi::c_void,
    usize,
    usize,
    *mut i64,
    *mut usize,
    u32,
    u32,
    u32,
) -> i32;
type ViewEx = unsafe extern "system" fn(
    isize,
    isize,
    *mut *mut core::ffi::c_void,
    *mut i64,
    *mut usize,
    u32,
    u32,
    *mut core::ffi::c_void,
    u32,
) -> i32;
type Lock2 = unsafe extern "system" fn(*mut Lock2Args) -> i32;

/// `D3DKMT_LOCK2`: device, allocation, flags, then the CPU address.
#[repr(C)]
pub struct Lock2Args {
    device: u32,
    allocation: u32,
    flags: u32,
    data: *mut core::ffi::c_void,
}

/// `NtAllocateVirtualMemory` as the hook.
///
/// # Safety
/// The system's arguments, passed on unchanged.
#[inline(never)]
pub unsafe extern "system" fn hook_alloc(
    process: isize,
    base: *mut *mut core::ffi::c_void,
    zero: usize,
    size: *mut usize,
    kind: u32,
    protect: u32,
) -> i32 {
    // SAFETY: the detour stored the original entry before the hook was reachable.
    let f: Alloc = unsafe { std::mem::transmute(ORIGINAL_ALLOC.load(Relaxed)) };
    // SAFETY: as the caller passed them.
    let status = unsafe { f(process, base, zero, size, kind, protect) };
    if status >= 0 && process == SELF && kind & MEM_RESERVE != 0 && !base.is_null() && !size.is_null() {
        // SAFETY: the call succeeded and wrote both.
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::Alloc, 2, 0);
    }
    status
}

/// `NtAllocateVirtualMemoryEx` (`VirtualAlloc2`) as the hook.
///
/// # Safety
/// As [`hook_alloc`].
#[inline(never)]
pub unsafe extern "system" fn hook_alloc_ex(
    process: isize,
    base: *mut *mut core::ffi::c_void,
    size: *mut usize,
    kind: u32,
    protect: u32,
    params: *mut core::ffi::c_void,
    count: u32,
) -> i32 {
    // SAFETY: as in `hook_alloc`.
    let f: AllocEx = unsafe { std::mem::transmute(ORIGINAL_ALLOC_EX.load(Relaxed)) };
    // SAFETY: as the caller passed them.
    let status = unsafe { f(process, base, size, kind, protect, params, count) };
    if status >= 0 && process == SELF && kind & MEM_RESERVE != 0 && !base.is_null() && !size.is_null() {
        // SAFETY: the call succeeded and wrote both.
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::Alloc, 2, 0);
    }
    status
}

/// `NtMapViewOfSection` as the hook.
///
/// # Safety
/// As [`hook_alloc`].
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe extern "system" fn hook_view(
    section: isize,
    process: isize,
    base: *mut *mut core::ffi::c_void,
    zero: usize,
    commit: usize,
    offset: *mut i64,
    size: *mut usize,
    inherit: u32,
    kind: u32,
    protect: u32,
) -> i32 {
    // SAFETY: as in `hook_alloc`.
    let f: View = unsafe { std::mem::transmute(ORIGINAL_VIEW.load(Relaxed)) };
    // SAFETY: as the caller passed them.
    let status = unsafe { f(section, process, base, zero, commit, offset, size, inherit, kind, protect) };
    if status >= 0 && process == SELF && !base.is_null() && !size.is_null() {
        // SAFETY: the call succeeded and wrote both.
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::View, 2, 0);
    }
    status
}

/// `NtMapViewOfSectionEx` (`MapViewOfFile3`) as the hook.
///
/// # Safety
/// As [`hook_alloc`].
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe extern "system" fn hook_view_ex(
    section: isize,
    process: isize,
    base: *mut *mut core::ffi::c_void,
    offset: *mut i64,
    size: *mut usize,
    kind: u32,
    protect: u32,
    params: *mut core::ffi::c_void,
    count: u32,
) -> i32 {
    // SAFETY: as in `hook_alloc`.
    let f: ViewEx = unsafe { std::mem::transmute(ORIGINAL_VIEW_EX.load(Relaxed)) };
    // SAFETY: as the caller passed them.
    let status = unsafe { f(section, process, base, offset, size, kind, protect, params, count) };
    if status >= 0 && process == SELF && !base.is_null() && !size.is_null() {
        // SAFETY: the call succeeded and wrote both.
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::View, 2, 0);
    }
    status
}

/// Hooks `NtFreeVirtualMemory` to clear released allocation bases (generation tracking).
///
/// # Safety
/// As [`hook_alloc`].
#[inline(never)]
pub unsafe extern "system" fn hook_free(
    process: isize,
    base: *mut *mut core::ffi::c_void,
    size: *mut usize,
    free_type: u32,
) -> i32 {
    let before = if process == SELF && !base.is_null() { unsafe { *base as usize } } else { 0 };
    let f: Free = unsafe { std::mem::transmute(ORIGINAL_FREE.load(Relaxed)) };
    let status = unsafe { f(process, base, size, free_type) };
    if status >= 0 && process == SELF && free_type & windows_sys::Win32::System::Memory::MEM_RELEASE != 0 && before != 0 {
        unrecord(before);
    }
    status
}

/// Hooks `NtUnmapViewOfSection` to clear unmapped view bases (generation tracking).
///
/// # Safety
/// As [`hook_alloc`].
#[inline(never)]
pub unsafe extern "system" fn hook_unmap(process: isize, base: *mut core::ffi::c_void) -> i32 {
    let f: Unmap = unsafe { std::mem::transmute(ORIGINAL_UNMAP.load(Relaxed)) };
    let status = unsafe { f(process, base) };
    if status >= 0 && process == SELF && !base.is_null() {
        unrecord(base as usize);
    }
    status
}

/// `NtGdiDdDDILock2` as the hook: the CPU address of a graphics kernel
/// allocation, recorded by the allocation base it lies in.
///
/// # Safety
/// As [`hook_alloc`].
#[inline(never)]
pub unsafe extern "system" fn hook_lock2(args: *mut Lock2Args) -> i32 {
    // SAFETY: as in `hook_alloc`.
    let f: Lock2 = unsafe { std::mem::transmute(ORIGINAL_LOCK2.load(Relaxed)) };
    // SAFETY: as the caller passed it.
    let status = unsafe { f(args) };
    if status >= 0 && !args.is_null() {
        // SAFETY: the call succeeded and wrote the address.
        let data = unsafe { (*args).data } as usize;
        if let Some(info) = query(data) {
            let base = info.AllocationBase as usize;
            let ecl = ECL.get();
            if ecl != 0 {
                // (Two threads never map one new allocation.)
                let new = generation_of(base).is_none();
                ECL_COUNTS[ecl][if new { 1 } else { 3 }].fetch_add(1, Relaxed);
                if new {
                    ECL_COUNTS[ecl][2].fetch_add(info.RegionSize as u64, Relaxed);
                }
            }
            record_skip(base, info.RegionSize, Via::Wddm, 2, ecl);
        }
    }
    status
}

static ARMED: AtomicU8 = AtomicU8::new(0);

/// Kinds of `ExecuteCommandLists` call, for the PC memory the driver maps
/// inside them (its own pools: no object of ours holds it). On the graphics
/// and the compute queue by what made the call go ([`Ecl::of`]): a title's
/// submission, a send of the layer's own, or with `LARP_JOIN_SENDS` the
/// lists held, flushed by another queue operation or by the fence's signal.
/// (A submission's call carries what was held before it too.)
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Ecl {
    Submission = 1,
    Layer = 2,
    HeldByOperation = 3,
    HeldBySignal = 4,
    /// The same on the compute queue are 5 to 8.
    Copies = 9,
    /// The layer's lists sent beside `Host::ecl`, with a fence of their own.
    Direct = 10,
}
const ECLS: usize = 11;
const ECL_NAMES: [&str; ECLS] = [
    "outside these calls",
    "graphics: submission",
    "graphics: layer's own",
    "graphics: held, by a queue operation",
    "graphics: held, by the signal",
    "compute: submission",
    "compute: layer's own",
    "compute: held, by a queue operation",
    "compute: held, by the signal",
    "copy queue",
    "layer's own, direct",
];

/// By [`Ecl`]: calls; allocations the driver mapped inside them at an address
/// not seen before, their bytes; and mappings at an address already known (an
/// old allocation again, or a new one where one the kernel freed lay: the
/// hooks do not see that).
static ECL_COUNTS: [[AtomicU64; 4]; ECLS] = [const { [const { AtomicU64::new(0) }; 4] }; ECLS];

thread_local! {
    /// The kind of call this thread is in. Read by the graphics kernel's hook
    /// only: the memory hooks run before a thread has its locals.
    static ECL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Ecl {
    /// Its row for a call on host queue `queue`.
    fn of(self, queue: usize) -> usize {
        self as usize + if queue == crate::queues::COMPUTE && (self as usize) <= 4 { 4 } else { 0 }
    }

    /// `call`, an `ExecuteCommandLists` on `queue`, counted. Just the call
    /// where the RAM count's hooks are not in (`LARP_RAM`).
    /// One that takes long is in the hitch line, with its `lists` (`crate::slowcalls`).
    #[track_caller]
    pub(crate) fn during<T>(self, queue: usize, lists: usize, call: impl FnOnce() -> T) -> T {
        let row = self.of(queue);
        let what = || format!("{}, {lists} lists", ECL_NAMES[row]);
        crate::slowcalls::named("ExecuteCommandLists", what, || self.counted(row, call))
    }

    fn counted<T>(self, row: usize, call: impl FnOnce() -> T) -> T {
        if ARMED.load(Relaxed) == 0 {
            return call();
        }
        ECL_COUNTS[row][0].fetch_add(1, Relaxed);
        let outer = ECL.replace(row);
        let out = call();
        ECL.set(outer);
        out
    }
}

/// [`Ecl`]'s row the mapping at allocation base `base` was made in.
fn ecl_of(base: usize) -> usize {
    let mut i = slot_of(base);
    for _ in 0..64 {
        let e = &TABLE[i];
        match e.base.load(Relaxed) {
            0 => break,
            at if at == base => return e.ecl.load(Relaxed) as usize,
            _ => i = (i + 1) & (SLOTS - 1),
        }
    }
    0
}

type EclCounts = [[u64; 4]; ECLS];

fn ecl_counts() -> EclCounts {
    ECL_COUNTS.each_ref().map(|k| k.each_ref().map(|c| c.load(Relaxed)))
}

/// The kinds inside which the driver mapped memory from `last` to `now`.
fn ecl_mapped(now: &EclCounts, last: &EclCounts) -> Option<String> {
    let rows: Vec<String> = (1..ECLS)
        .filter_map(|k| {
            let [calls, new, bytes, known] = std::array::from_fn(|c| now[k][c] - last[k][c]);
            (new + known != 0)
                .then(|| format!("[{}] {} KB in {new} new, {known} at known addresses, {calls} calls", ECL_NAMES[k], bytes >> 10))
        })
        .collect();
    (!rows.is_empty()).then(|| rows.join("; "))
}

/// Resident bytes of the mappings by the kind that made them, with what
/// changed since the last walk.
fn ecl_resident(now: &[u64; ECLS], last: &[u64; ECLS]) -> String {
    let kb = |b: u64| (b >> 10) as i64;
    (0..ECLS)
        .filter(|&k| now[k] != 0 || last[k] != 0)
        .map(|k| format!("[{}] {} KB ({:+})", ECL_NAMES[k], kb(now[k]), kb(now[k]) - kb(last[k])))
        .collect::<Vec<_>>()
        .join("; ")
}

/// Sleeps `left`, saying each second what the driver mapped inside which
/// calls since `last`, where it mapped anything.
fn sleep_saying_ecl(left: Duration, last: &mut (Instant, EclCounts)) {
    let until = Instant::now() + left;
    loop {
        let left = until.saturating_duration_since(Instant::now());
        std::thread::sleep(left.min(Duration::from_secs(1)));
        say_ecl(last);
        if left <= Duration::from_secs(1) {
            return;
        }
    }
}

/// What the driver mapped inside `ExecuteCommandLists` since `last`, where it did.
fn say_ecl(last: &mut (Instant, EclCounts)) {
    let now = ecl_counts();
    if let Some(by) = ecl_mapped(&now, &last.1) {
        tracing::info!(ms = last.0.elapsed().as_millis() as u64, "RAMHOLD mapped by the driver inside ExecuteCommandLists: {by}");
    }
    *last = (Instant::now(), now);
}

/// The front end put the hooks in (`hooks` of the five): the census says
/// which, and the control checks a planted allocation is found.
pub fn armed(hooks: u8) {
    ARMED.store(hooks, Relaxed);
}

// ---------------------------------------------------------------------------
// What the census asks the rest of the layer.

/// The title's `XMemAllocDefault` blocks' bytes (larp-hle), told by the front end.
static TITLE_HEAP: std::sync::OnceLock<fn() -> usize> = std::sync::OnceLock::new();
/// The allocator's collection (mimalloc `mi_collect(true)`), told by the front end.
static COLLECT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

pub fn title_heap_bytes_from(f: fn() -> usize) {
    let _ = TITLE_HEAP.set(f);
}

pub fn collect_with(f: fn()) {
    let _ = COLLECT.set(f);
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: queries this process's address space into `info`.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    (n != 0 && info.RegionSize != 0).then_some(info)
}

// ---------------------------------------------------------------------------
// The working set.

/// Every resident page of the process, sorted (page addresses), with the
/// pages above the user range counted apart.
struct Resident<'a> {
    pages: &'a [usize],
    system: usize,
    /// Full query allocation after any retry/growth, not just the sorted prefix.
    own: (usize, usize),
}

/// Compact into the already allocated query buffer. The output ends before
/// the next unread entry, even when every earlier entry is a user page.
fn compact_working_set(words: &mut [usize], entries: usize) -> (usize, usize) {
    debug_assert!(entries < words.len());
    let mut users = 0;
    for i in 1..=entries {
        let at = words[i] & !0xFFF;
        if at < USER_TOP {
            words[users] = at;
            users += 1;
        }
    }
    words[..users].sort_unstable();
    (users, entries - users)
}

fn working_set(buffer: &mut Vec<usize>) -> Option<Resident<'_>> {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if buffer.len() < 1 << 20 {
        buffer.resize(1 << 20, 0);
    }
    for _ in 0..4 {
        let bytes = (buffer.len() * size_of::<usize>()).min(u32::MAX as usize) as u32;
        // SAFETY: `buffer` holds `bytes`.
        let began = Instant::now();
        let ok = unsafe { K32QueryWorkingSet(GetCurrentProcess(), buffer.as_mut_ptr().cast(), bytes) } != 0;
        crate::hitchline::waited(crate::hitchline::Wait::WorkingSet, began.elapsed().as_micros() as u64);
        let entries = buffer[0];
        if ok && entries < buffer.len() {
            let start = buffer.as_ptr() as usize;
            let own = (start, start + buffer.capacity() * size_of::<usize>());
            let (users, system) = compact_working_set(buffer, entries);
            return Some(Resident { pages: &buffer[..users], system, own });
        }
        buffer.resize((entries + entries / 4 + (1 << 18)).max(buffer.len() * 2), 0);
    }
    None
}

/// Resident pages of `pages` (sorted) in `[from, to)`.
fn resident_in(pages: &[usize], from: usize, to: usize) -> usize {
    pages.partition_point(|&p| p < to) - pages.partition_point(|&p| p < from)
}

/// Of the resident pages in `[from, to)`, those inside `ranges` (sorted by
/// start, apart or not): how many.
fn resident_under(pages: &[usize], from: usize, to: usize, ranges: &[(usize, usize)]) -> usize {
    let mut n = 0;
    let first = ranges.partition_point(|r| r.1 <= from);
    let mut covered = from;
    for &(a, b) in &ranges[first..] {
        if a >= to {
            break;
        }
        let a = a.max(covered).max(from);
        let b = b.min(to);
        if a < b {
            n += resident_in(pages, a, b);
            covered = b;
        }
    }
    n
}

/// The runs of resident pages inside `ranges` (sorted), as `[start, end)`.
fn resident_runs(pages: &[usize], ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in ranges {
        let (i, j) = (pages.partition_point(|&p| p < a), pages.partition_point(|&p| p < b));
        for &p in &pages[i..j] {
            match runs.last_mut() {
                Some(last) if last.1 == p => last.1 = p + PAGE,
                Some(last) if last.1 > p => {}
                _ => runs.push((p, p + PAGE)),
            }
        }
    }
    runs
}

// ---------------------------------------------------------------------------
// Naming.

/// The file name of the module or mapped file at `at` ("" if none).
fn file_name(at: usize) -> String {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 512];
    // SAFETY: room for 512 characters.
    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), at as *const _, name.as_mut_ptr(), name.len() as u32) } as usize;
    let full = String::from_utf16_lossy(&name[..n]);
    full.rsplit(['\\', '/']).next().unwrap_or("").to_owned()
}

/// Names call-site frames: "module+offset", the module by its image's
/// allocation base; a frame in private executable memory (the title's image
/// as the loader maps it) by that.
struct Namer {
    modules: std::collections::BTreeMap<usize, String>,
    /// "module+offset" by frame address (the walk named each region's three
    /// frames afresh: 4.6 s a walk in the 12-11 count run).
    frames: std::collections::HashMap<usize, String>,
    /// Function names of larp.exe's frames (its pdb, first walk only).
    names: Option<crate::ramheap::Names>,
}

impl Namer {
    fn module(&mut self, at: usize) -> (usize, String) {
        let Some(info) = query(at) else { return (0, "?".into()) };
        let base = info.AllocationBase as usize;
        let name = self.modules.entry(base).or_insert_with(|| {
            let n = file_name(base);
            if !n.is_empty() {
                n
            } else if info.Type == MEM_PRIVATE {
                format!("private code at {base:#x} (the title's image)")
            } else {
                format!("code at {base:#x}")
            }
        });
        (base, name.clone())
    }

    fn frame(&mut self, at: usize) -> String {
        if at == 0 {
            return String::new();
        }
        if let Some(f) = self.frames.get(&at) {
            return f.clone();
        }
        let (base, name) = self.module(at);
        let f = format!("{name}+{:#x}", at - base);
        self.frames.insert(at, f.clone());
        f
    }

    fn names(&mut self) -> &mut crate::ramheap::Names {
        self.names.get_or_insert_with(crate::ramheap::Names::new)
    }

    /// Whether `at` is in larp.exe's allocator (mimalloc's OS calls), by
    /// the name the pdb gives it (unnamed: no; the region's sampled blocks
    /// decide then, in [`walk`]).
    fn is_heap_frame(&mut self, at: usize) -> bool {
        let names = self.names();
        if !names.in_exe(at) {
            return false;
        }
        names
            .function(at)
            .is_some_and(|n| n.starts_with("mi_") || n.starts_with("_mi_") || n.contains("win_virtual_alloc") || n.contains("mimalloc"))
    }

    /// OUR call that made a driver's / D3D12's allocation: the first two
    /// named larp.exe frames past the plumbing; with none, the thread's
    /// outermost frame (a driver's own worker thread).
    fn caller(&mut self, ours: &[usize], outer: usize) -> String {
        let mut parts: Vec<String> = Vec::new();
        for &f in ours.iter().filter(|&&f| f != 0) {
            let named = self.names().function(f);
            match named {
                Some(n) if crate::ramheap::plumbing(&n) => continue,
                Some(n) => parts.push(n),
                None => {
                    let exe = self.names().exe_base();
                    parts.push(format!("larp.exe+{:#x}", f - exe));
                }
            }
            if parts.len() == 2 {
                break;
            }
        }
        if parts.is_empty() {
            format!("no larp.exe frame: thread from {}", self.frame(outer))
        } else {
            parts.join(" < ")
        }
    }
}

// ---------------------------------------------------------------------------
// The census.

#[derive(Default, Clone, Copy)]
struct Bytes {
    committed: u64,
    resident: u64,
}

/// One walk: resident and committed bytes by owner row and by module.
pub struct Census {
    rows: std::collections::BTreeMap<String, Bytes>,
    modules: std::collections::BTreeMap<String, u64>,
    listed: u64,
    system: u64,
    /// The title's pages that the card holds (trim candidates), as runs.
    gpu_only: Vec<(usize, usize)>,
    /// `LARP_RAM_TRIM_ALSO`: row or module names whose pages are trimmed too.
    also: Vec<String>,
    /// The regions of those rows (trim candidates).
    extra: Vec<(usize, usize)>,
    /// larp.exe's own allocator (mimalloc's arenas, by its OS calls or by
    /// the sampled blocks inside a region no hook saw made): split by the
    /// heap sampler's call sites after the walk ([`Census::split_heap`]).
    heap: Bytes,
    heap_regions: Vec<(usize, usize)>,
    /// Rows made by the driver / D3D12 / the compiler: resident bytes by
    /// OUR call that made them ([`Namer::caller`]).
    callers: std::collections::BTreeMap<String, std::collections::BTreeMap<String, u64>>,
    /// The `also` regions by the entry that named them (index into `also`),
    /// sorted by start after the walk: the trim's figures per holder.
    labels: Vec<(usize, usize, usize)>,
    /// Resident bytes now per `also` entry.
    label_resident: Vec<u64>,
    /// Detailed live heap call-site summary when `ramheap::active()` is true.
    heap_summary: String,
    /// Resident bytes of the graphics kernel's mappings, by [`Ecl`].
    ecl: [u64; ECLS],
}

impl Census {
    fn label(&mut self, from: usize, to: usize, idx: usize, resident_pages: usize) {
        self.labels.push((from, to, idx));
        if let Some(r) = self.label_resident.get_mut(idx) {
            *r += (resident_pages * PAGE) as u64;
        }
    }

    /// [`Census::add`] for a region `[from, to)` wholly in the row: its pages
    /// are trim candidates when the row or module is named in `also`.
    fn add_region(&mut self, row: String, module: &str, from: usize, to: usize, resident: usize) {
        if resident != 0 {
            if let Some(idx) = self.also.iter().position(|a| row.contains(a.as_str()) || module.contains(a.as_str())) {
                self.extra.push((from, to));
                self.label(from, to, idx, resident);
            }
        }
        self.add(row, module, to - from, resident);
    }

    fn add(&mut self, row: String, module: &str, committed: usize, resident: usize) {
        let b = self.rows.entry(row).or_default();
        b.committed += committed as u64;
        b.resident += (resident * PAGE) as u64;
        if resident != 0 {
            *self.modules.entry(module.to_owned()).or_default() += (resident * PAGE) as u64;
        }
    }

    /// [`Census::add`] in bytes.
    fn add_bytes(&mut self, row: String, module: &str, committed: u64, resident: u64) {
        let b = self.rows.entry(row).or_default();
        b.committed += committed;
        b.resident += resident;
        if resident != 0 {
            *self.modules.entry(module.to_owned()).or_default() += resident;
        }
    }

    /// larp.exe's heap into rows: the sampler's call sites share the exact
    /// live bytes (at most the heap's resident bytes) by their sampled
    /// weight; what is resident beyond the live blocks is one row of its
    /// own (freed blocks awaiting mimalloc's purge, partly used pages).
    /// With the sampler off, one row.
    fn split_heap(&mut self, names: &mut crate::ramheap::Names) {
        let heap = self.heap;
        if heap.resident == 0 && heap.committed == 0 {
            return;
        }
        let exe = "larp.exe (own heap, mimalloc)";
        if let Some(idx) = self.also.iter().position(|a| "larp.exe heap".contains(a.as_str()) || a.contains("larp.exe heap")) {
            let r = std::mem::take(&mut self.heap_regions);
            for &(a, b) in &r {
                self.labels.push((a, b, idx));
            }
            if let Some(x) = self.label_resident.get_mut(idx) {
                *x += heap.resident;
            }
            self.extra.extend(r);
        }
        if !crate::ramheap::active() {
            self.add_bytes("larp.exe heap: all (the heap sampler is off)".into(), exe, heap.committed, heap.resident);
            return;
        }
        let (groups, sampled) = crate::ramheap::groups(names);
        let live_exact = crate::ramheap::live_bytes();
        let live = live_exact.min(heap.resident);
        let mut given = 0u64;
        for (name, w) in &groups {
            let share = if sampled == 0 { 0 } else { (u128::from(live) * u128::from(*w) / u128::from(sampled)) as u64 };
            if share < (1 << 20) {
                continue;
            }
            given += share;
            self.add_bytes(format!("larp.exe heap: live blocks from {name}"), exe, 0, share);
        }
        self.add_bytes("larp.exe heap: live blocks of call sites under 1 MB each".into(), exe, 0, live - given.min(live));
        self.add_bytes(
            "larp.exe heap: resident in no live block (freed, awaiting mimalloc's purge; partly used pages)".into(),
            exe,
            heap.committed,
            heap.resident - live,
        );
        // Full live breakdown scaled to exact live_bytes (independent of paging or top-40 cutoff).
        use std::fmt::Write;
        let full = crate::ramheap::TABLE_FULL.load(Relaxed);
        let unlive_com = heap.committed.saturating_sub(live_exact);
        let mut hs = String::new();
        let _ = write!(
            hs,
            "; heap profile (live {} MB, committed {} MB, resident {} MB, unlive_committed {} MB, sampled {} MB, table_full {}):",
            mb(live_exact),
            mb(heap.committed),
            mb(heap.resident),
            mb(unlive_com),
            mb(sampled),
            full,
        );
        let mut shown_bytes = 0u64;
        for (name, w) in groups.iter().take(20) {
            let share = if sampled == 0 { 0 } else { (u128::from(live_exact) * u128::from(*w) / u128::from(sampled)) as u64 };
            if share < (1 << 20) {
                continue;
            }
            shown_bytes += share;
            let _ = write!(hs, " {name} {} MB,", mb(share));
        }
        let rest_live = live_exact.saturating_sub(shown_bytes);
        let _ = write!(hs, " rest {} MB", mb(rest_live));
        self.heap_summary = hs;
    }

    /// The resident bytes of the rows whose name starts with `prefix`.
    pub fn resident_of(&self, prefix: &str) -> u64 {
        self.rows.iter().filter(|(k, _)| k.starts_with(prefix)).map(|(_, b)| b.resident).sum()
    }
}

/// What the census knows of the title at a walk.
struct Title {
    classes: Vec<(usize, usize, &'static str)>,
    arena: [Vec<(usize, usize)>; 3],
    hosted: Vec<(usize, usize)>,
}

impl Title {
    fn now() -> Title {
        Title {
            classes: crate::regions::census_classes(),
            arena: crate::pager::census_ranges(),
            hosted: crate::resource::hosted_title_ranges(),
        }
    }

    #[cfg(test)]
    fn none() -> Title {
        Title { classes: Vec::new(), arena: [Vec::new(), Vec::new(), Vec::new()], hosted: Vec::new() }
    }

    fn class_of(&self, at: usize) -> Option<&'static str> {
        self.classes.iter().find(|&&(b, l, _)| b <= at && at - b < l).map(|c| c.2)
    }
}

fn walk(resident: &Resident<'_>, title: &Title, namer: &mut Namer, own: (usize, usize), also: &[String]) -> Census {
    walk_with(resident, title, namer, own, also, true)
}

/// [`walk`]; `card_held`: the card-held title pages (the arena's GPU chunks,
/// title textures with a host copy) are trim candidates too (`trim`), or
/// only the `also` holders are (`LARP_RAM_TRIM_HOLDERS`).
fn walk_with(resident: &Resident<'_>, title: &Title, namer: &mut Namer, own: (usize, usize), also: &[String], card_held: bool) -> Census {
    let heaps = process_heaps();
    let mut c = Census {
        rows: Default::default(),
        modules: Default::default(),
        listed: 0,
        system: (resident.system * PAGE) as u64,
        gpu_only: Vec::new(),
        also: also.to_vec(),
        extra: Vec::new(),
        heap: Bytes::default(),
        heap_regions: Vec::new(),
        callers: Default::default(),
        labels: Vec::new(),
        label_resident: vec![0; also.len()],
        heap_summary: String::new(),
        ecl: [0; ECLS],
    };
    // The heap sampler's live blocks (sorted): a private region no hook saw
    // made that holds one is mimalloc's (its first arena comes before the
    // hooks).
    let blocks = crate::ramheap::block_addresses();
    let pages = resident.pages;
    // Allocation bases holding a guard page: thread stacks.
    let mut guarded: std::collections::BTreeSet<usize> = Default::default();
    let mut regions: Vec<MEMORY_BASIC_INFORMATION> = Vec::new();
    let mut at = 0x10000usize;
    while at < USER_TOP {
        let Some(info) = query(at) else { break };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if info.State == MEM_COMMIT {
            if info.Protect & PAGE_GUARD != 0 {
                guarded.insert(info.AllocationBase as usize);
            }
            regions.push(info);
        }
        if next <= at {
            break;
        }
        at = next;
    }
    let mut gpu_only: Vec<(usize, usize)> = if card_held { title.arena[0].clone() } else { Vec::new() };
    for info in &regions {
        let (from, size) = (info.BaseAddress as usize, info.RegionSize);
        let to = from + size;
        let n = resident_in(pages, from, to);
        c.listed += (n * PAGE) as u64;
        let alloc = info.AllocationBase as usize;
        let kind = if info.Type == MEM_MAPPED { "section view" } else { "private" };
        let mut n = n;
        if from < own.1 && own.0 < to {
            let mine = resident_in(pages, from.max(own.0), to.min(own.1));
            c.add("the count's own buffer".into(), "larp (the count)", 0, mine);
            n -= mine;
        }
        if info.Type == MEM_IMAGE {
            let (_, name) = namer.module(from);
            c.add(format!("image: {name}"), &name, size, n);
            continue;
        }
        if crate::pager::in_arena(from, 1) {
            let gpu = resident_under(pages, from, to, &title.arena[0]);
            let cpu = resident_under(pages, from, to, &title.arena[1]);
            let kept = resident_under(pages, from, to, &title.arena[2]);
            let rest = n.saturating_sub(gpu + cpu + kept);
            c.add("title pager arena: GPU chunks (the card's pieces made)".into(), "title memory", 0, gpu);
            c.add("title pager arena: CPU chunks".into(), "title memory", 0, cpu);
            c.add("title pager arena: free pages kept (LARP_ARENA_KEEP)".into(), "title memory", 0, kept);
            c.add("title pager arena: committed, handed out by no live chunk".into(), "title memory", size, rest);
            continue;
        }
        if let Some(class) = title.class_of(from) {
            let under = resident_under(pages, from, to, &title.hosted);
            c.add(format!("{class} ({kind}): under textures the card holds"), "title memory", 0, under);
            if under == 0 {
                c.add_region(format!("{class} ({kind}): rest"), "title memory", from, to, n);
            } else {
                c.add(format!("{class} ({kind}): rest"), "title memory", size, n - under.min(n));
            }
            continue;
        }
        let heap_block_inside = |a: usize, b: usize| blocks.partition_point(|&x| x < b) > blocks.partition_point(|&x| x < a);
        match lookup_deep(alloc) {
            Some((Via::Alloc, frames, _, _))
                if frames[0] != 0
                    && (namer.is_heap_frame(frames[0]) || (namer.names().in_exe(frames[0]) && heap_block_inside(from, to))) =>
            {
                c.heap.committed += size as u64;
                c.heap.resident += (n * PAGE) as u64;
                c.heap_regions.push((from, to));
            }
            Some((via, frames, ours, outer)) => {
                let (_, module) = if frames[0] != 0 { namer.module(frames[0]) } else { (0, "?".into()) };
                let sites: Vec<String> = frames.iter().map(|&f| namer.frame(f)).filter(|s| !s.is_empty()).collect();
                let how = match via {
                    Via::Alloc if heaps.contains(&alloc) => "heap",
                    Via::Alloc => "allocation",
                    Via::View => "section view",
                    Via::Wddm => "graphics kernel allocation mapped",
                };
                if via == Via::Wddm {
                    c.ecl[ecl_of(alloc)] += (n * PAGE) as u64;
                }
                let row = format!("{how} ({kind}) from {}", if sites.is_empty() { "the system DLLs only".into() } else { sites.join(" < ") });
                if n != 0 && !namer.names().in_exe(frames[0]) {
                    let who = namer.caller(&ours, outer);
                    *c.callers.entry(row.clone()).or_default().entry(who).or_default() += (n * PAGE) as u64;
                }
                c.add_region(row, &module, from, to, n);
            }
            None if info.Type == MEM_PRIVATE && n != 0 && heap_block_inside(from, to) => {
                c.heap.committed += size as u64;
                c.heap.resident += (n * PAGE) as u64;
                c.heap_regions.push((from, to));
            }
            None => {
                let mut row = if guarded.contains(&alloc) {
                    "thread stacks (no record: made before the hooks or by the system)".to_owned()
                } else if heaps.contains(&alloc) {
                    "process heaps made before the hooks".to_owned()
                } else if info.Protect & PAGE_WRITECOMBINE != 0 {
                    "write-combined private with no user call (graphics kernel allocations)".to_owned()
                } else if info.Type == MEM_MAPPED {
                    let name = file_name(from);
                    format!("section views with no record: {}", if name.is_empty() { "pagefile-backed".into() } else { name })
                } else if ARMED.load(Relaxed) == 0 {
                    "private with no record (the hooks are not in)".to_owned()
                } else {
                    format!("private with no record (made before the hooks or by the kernel), protection {:#x}", info.Protect)
                };
                if info.Type == MEM_PRIVATE && row.starts_with("private with no record") && alloc < 0x1_0000_0000 {
                    row.push_str(", below 4 GiB");
                }
                c.add_region(row, "no record", from, to, n);
            }
        }
    }
    c.split_heap(namer.names());
    c.labels.sort_unstable();
    if card_held {
        gpu_only.extend_from_slice(&title.hosted);
    }
    gpu_only.extend_from_slice(&c.extra);
    gpu_only.sort_unstable();
    c.gpu_only = gpu_only;
    c
}

fn process_heaps() -> std::collections::BTreeSet<usize> {
    use windows_sys::Win32::System::Memory::GetProcessHeaps;
    let mut h = vec![std::ptr::null_mut(); 256];
    // SAFETY: room for 256 handles.
    let n = unsafe { GetProcessHeaps(h.len() as u32, h.as_mut_ptr()) } as usize;
    h[..n.min(h.len())].iter().map(|&p| p as usize).collect()
}

// ---------------------------------------------------------------------------
// The cut.

#[derive(Default)]
struct Trim {
    /// Runs trimmed at the last walk.
    last: Vec<(usize, usize)>,
    /// Ranges left alone until a time: they came back.
    hot: Vec<(usize, usize, Instant)>,
    totals: [u64; 4],
    /// Per holder (`LARP_RAM_TRIM_ALSO` entry; the last slot = card-held
    /// title pages): bytes trimmed and bytes that came back, since start.
    by: Vec<[u64; 2]>,
    /// Microseconds the last walk's give-back took (its own cost on the
    /// count's thread; the title's cost is the came-back faults).
    last_us: u64,
    /// `LARP_RAM_GIVE_SPREAD`: a cut only decides, its runs (`last`) go out behind the walk
    /// (`crate::cardonly::Round`), before the next.
    spread: bool,
    /// What the last cut gave back itself.
    given: crate::cardonly::Given,
    /// MEM-PRO2 round 4: per holder, trimmed no more (its pages came back:
    /// [`holder_stops`]).
    stopped: Vec<bool>,
    /// Whether [`holder_stops`] applies: `LARP_RAM_TRIM_HOLDERS` (count mode);
    /// `trim` and its `LARP_RAM_TRIM_ALSO` as before.
    stop_holders: bool,
}

/// MEM-PRO2 round 4: a holder is trimmed no more once [`STOP_AFTER`] of it
/// was trimmed and more than a tenth of that came back. Its owner uses those
/// pages: every one that comes back is a fault (from the paging file once
/// memory is short) on a thread of the title or the driver. pc5-rv44-tracy:
/// nvgpucomp64.dll 4,161 MB trimmed, 2,228 MB back (870k faults a walk,
/// >50 ms frames 20 vs 2 without); NvMemMapStoragex.dll 1,876 trimmed, 0 back.
const STOP_AFTER: u64 = 64 << 20;

fn holder_stops(trimmed: u64, back: u64) -> bool {
    trimmed >= STOP_AFTER && back.saturating_mul(10) > trimmed
}

/// Takes the resident pages of `runs` out of the working set, one after the
/// other, each in one call.
fn trim_runs(runs: &[(usize, usize)]) -> crate::cardonly::Given {
    let mut given = crate::cardonly::Given::default();
    let first = Instant::now();
    for &(a, b) in runs {
        // SAFETY: committed pages of this process; unlocking pages that are
        // not locked takes them out of the working set and changes nothing
        // else (the call returns "not locked", which is expected).
        let began = Instant::now();
        unsafe { VirtualUnlock(a as *const _, b - a) };
        let us = began.elapsed().as_micros() as u64;
        crate::hitchline::waited(crate::hitchline::Wait::GivenBack, us);
        given.bytes += (b - a) as u64;
        given.slices += 1;
        given.runs = 1;
        given.slowest_us = given.slowest_us.max(us);
    }
    given.took_us = first.elapsed().as_micros() as u64;
    given.longest_run_us = given.took_us;
    given
}

impl Trim {
    /// One walk's cut: what came back of the last walk's runs is counted and
    /// left alone for 60 s; the rest of the resident GPU-only pages leave,
    /// up to `cap` bytes. Returns (trimmed, came back) bytes.
    /// [`Trim::cut`], with the trimmed and came-back bytes also counted per
    /// holder: `labels` (sorted) name the `also` regions, `holders` their count;
    /// a run in none is a card-held title page (the last slot).
    fn cut_by(&mut self, pages: &[usize], gpu_only: &[(usize, usize)], cap: usize, labels: &[(usize, usize, usize)], holders: usize) -> (u64, u64) {
        if self.by.len() != holders + 1 {
            self.by = vec![[0; 2]; holders + 1];
            self.stopped = vec![false; holders + 1];
        }
        // What came back of the last walk's runs, by holder.
        for (a, b) in resident_runs(pages, &self.last) {
            for (l, bytes) in split_by_holder(a, b, labels, holders) {
                self.by[l][1] += bytes;
            }
        }
        // A named holder whose pages come back is trimmed no more (the
        // card-held slot, `LARP_RAM=trim`'s own, keeps its 60 s hold-off).
        for l in 0..holders {
            if self.stop_holders && !self.stopped[l] && holder_stops(self.by[l][0], self.by[l][1]) {
                self.stopped[l] = true;
                tracing::info!(
                    holder = l,
                    trimmed_mb = self.by[l][0] >> 20,
                    came_back_mb = self.by[l][1] >> 20,
                    "MEM-PRO2 ram trim: this holder's pages come back (its owner uses them): it is trimmed no more"
                );
            }
        }
        let kept: Vec<(usize, usize)>;
        let gpu_only = if self.stopped.iter().take(holders).any(|&s| s) {
            let stopped = &self.stopped;
            kept = gpu_only
                .iter()
                .copied()
                .filter(|&(a, b)| !labels.iter().any(|&(la, lb, l)| l < holders && stopped[l] && la < b && a < lb))
                .collect();
            &kept[..]
        } else {
            gpu_only
        };
        let out = self.cut(pages, gpu_only, cap);
        for &(a, b) in &self.last {
            for (l, bytes) in split_by_holder(a, b, labels, holders) {
                self.by[l][0] += bytes;
            }
        }
        out
    }

    fn cut(&mut self, pages: &[usize], gpu_only: &[(usize, usize)], cap: usize) -> (u64, u64) {
        let now = Instant::now();
        let back = resident_runs(pages, &self.last);
        let back_bytes: u64 = back.iter().map(|r| (r.1 - r.0) as u64).sum();
        for &(a, b) in &back {
            self.hot.push((a, b, now + Duration::from_secs(60)));
        }
        self.hot.retain(|h| h.2 > now);
        let mut runs = resident_runs(pages, gpu_only);
        if !self.hot.is_empty() {
            runs.retain(|&(a, b)| !self.hot.iter().any(|h| h.0 < b && a < h.1));
        }
        let mut left = cap;
        let mut taken = Vec::new();
        for (a, b) in runs {
            if left == 0 {
                break;
            }
            let b = b.min(a + left);
            left -= b - a;
            taken.push((a, b));
        }
        self.given = if self.spread { Default::default() } else { trim_runs(&taken) };
        self.last_us = self.given.took_us;
        let trimmed = taken.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>();
        self.last = taken;
        self.totals[0] += trimmed;
        self.totals[1] += back_bytes;
        (trimmed, back_bytes)
    }
}

/// The trim's positive control: 1 MiB planted with a pattern, trimmed; it
/// must leave the working set and read back its bytes. (left, bytes right).
pub fn control() -> (bool, bool) {
    control_with(|a, len| {
        trim_runs(&[(a, a + len)]);
    })
}

/// [`control`] with the give-back `give` (the must-fail test passes one that
/// drops the bytes).
fn control_with(give: impl Fn(usize, usize)) -> (bool, bool) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const LEN: usize = 1 << 20;
    // SAFETY: a fresh private allocation of ours.
    let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if at == 0 {
        return (false, false);
    }
    let pattern = |i: usize| (i.wrapping_mul(2654435761) >> 7) as u8 | 1;
    // SAFETY: LEN committed bytes at `at`.
    let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = pattern(i);
    }
    give(at, LEN);
    let left = !resident_ex(at, LEN / PAGE).iter().any(|&r| r);
    let right = bytes.iter().enumerate().all(|(i, &b)| b == pattern(i));
    // SAFETY: ours, released whole.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    (left, right)
}

/// Whether each of `count` pages from `at` is in the working set
/// (`QueryWorkingSetEx`'s valid bit).
pub(crate) fn resident_ex(at: usize, count: usize) -> Vec<bool> {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (0..count)
        .map(|i| {
            let mut e: PSAPI_WORKING_SET_EX_INFORMATION = Default::default();
            e.VirtualAddress = (at + i * PAGE) as *mut _;
            e
        })
        .collect();
    let bytes = (info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
    // SAFETY: `info` holds `bytes`.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), bytes) } != 0;
    // SAFETY: plain integer view of the union.
    info.iter().map(|e| ok && unsafe { e.VirtualAttributes.Flags } & 1 != 0).collect()
}

// ---------------------------------------------------------------------------
// The thread and the line.

/// The process's page faults since it started (soft and hard).
pub(crate) fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut p: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    p.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: a counters structure of the size given.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) };
    u64::from(p.PageFaultCount)
}

/// The OS's figures: (working set, private bytes, available memory).
fn os_figures() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut p: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: a counters structure of the size given.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(), p.cb) };
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as above.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (p.WorkingSetSize as u64, p.PrivateUsage as u64, m.ullAvailPhys)
}

fn mb(b: u64) -> u64 {
    b >> 20
}

/// The count's line from one walk: the OS's figures, the rows by resident
/// bytes (top 40), the modules, the trim's.
fn line(n: u64, c: &Census, os: (u64, u64, u64), faults: u64, trim: Option<(u64, u64, [u64; 4], u64)>) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let sum = c.listed + c.system;
    let _ = write!(
        s,
        "ram count {n} (LARP_RAM={}), MB: OS working set {}, private {}, available {}; resident by owner {} + page tables and system pages {} = {} (unaccounted against the OS working set {}); hooks in {}/7, records {} allocations {} views {} graphics mappings {} freed, table full {}",
        if trim.is_some() { "trim" } else { "count" },
        mb(os.0),
        mb(os.1),
        mb(os.2),
        mb(c.listed),
        mb(c.system),
        mb(sum),
        mb(os.0) as i64 - mb(sum) as i64,
        ARMED.load(Relaxed).count_ones(),
        RECORDS[1].load(Relaxed),
        RECORDS[2].load(Relaxed),
        RECORDS[3].load(Relaxed),
        FREED_RECORDS.load(Relaxed),
        FULL.load(Relaxed),
    );
    if let Some(f) = TITLE_HEAP.get() {
        let _ = write!(s, "; title XMemAllocDefault blocks (in larp.exe's allocator) {}", mb(f() as u64));
    }
    // Like for like in count and trim runs: the trim's cost to the title is
    // the faults of pages it took that came back.
    let _ = write!(s, "; page faults since the last walk {faults}");
    if let Some((trimmed, back, totals, us)) = trim {
        let _ = write!(
            s,
            "; trim: card-held title pages resident now {}, trimmed {} (since start {}), came back {} (since start {}), its give-back took {} ms on the count's thread",
            mb(resident_bytes_in(c)),
            mb(trimmed),
            mb(totals[0]),
            mb(back),
            mb(totals[1]),
            us / 1000
        );
    }
    let mut modules: Vec<(&String, &u64)> = c.modules.iter().collect();
    modules.sort_by(|a, b| b.1.cmp(a.1));
    let _ = write!(s, "; by module:");
    for (m, b) in modules.iter().take(16) {
        let _ = write!(s, " {m} {},", mb(**b));
    }
    let mut rows: Vec<(&String, &Bytes)> = c.rows.iter().filter(|r| r.1.resident != 0 || r.1.committed >= 64 << 20).collect();
    rows.sort_by(|a, b| b.1.resident.cmp(&a.1.resident));
    let shown = 40.min(rows.len());
    let _ = write!(s, "; rows (resident / committed MB):");
    for (k, b) in &rows[..shown] {
        let _ = write!(s, " [{} / {}] {k};", mb(b.resident), mb(b.committed));
    }
    let rest: u64 = rows[shown..].iter().map(|r| r.1.resident).sum();
    let _ = write!(s, " the other {} rows {} MB", rows.len() - shown, mb(rest));
    // MEMORY-1 (audit step 1): sorted-by-committed-extent top 20 + total committed extent
    // so large low-resident regions never fall out of view.
    let mut by_com: Vec<(&String, &Bytes)> = c.rows.iter().filter(|r| r.1.committed != 0).collect();
    let total_com: u64 = by_com.iter().map(|r| r.1.committed).sum();
    by_com.sort_by(|a, b| b.1.committed.cmp(&a.1.committed));
    let shown_com = 20.min(by_com.len());
    let rest_com: u64 = by_com[shown_com..].iter().map(|r| r.1.committed).sum();
    let _ = write!(s, "; rows by committed (committed / resident MB, sum {} MB):", mb(total_com));
    for (k, b) in &by_com[..shown_com] {
        let _ = write!(s, " [{} / {}] {k};", mb(b.committed), mb(b.resident));
    }
    let _ = write!(s, " other {} rows {} MB committed", by_com.len() - shown_com, mb(rest_com));
    // D86: the driver's / D3D12's / the compiler's rows of 256 MB or more by
    // OUR call that made their allocations (or the driver thread's origin).
    let _ = write!(s, "; made by (rows of 256 MB or more, our call that made them: MB):");
    for (k, b) in &rows[..shown] {
        if b.resident < 256 << 20 {
            continue;
        }
        let Some(by) = c.callers.get(*k) else { continue };
        let mut by: Vec<(&String, &u64)> = by.iter().collect();
        by.sort_by(|a, b| b.1.cmp(a.1));
        let short: String = k.chars().take(70).collect();
        let _ = write!(s, " [{short}...]:");
        for (who, bytes) in by.iter().take(4) {
            let _ = write!(s, " {who} {},", mb(**bytes));
        }
        let rest: u64 = by.iter().skip(4).map(|x| *x.1).sum();
        let _ = write!(s, " {} others {};", by.len().saturating_sub(4), mb(rest));
    }
    // What makes the driver's and the compiler's rows: the host pipelines
    // alive (each holds the driver's code and state for it) and the shader
    // table (larp.exe's heap); the layer's resources in PC memory (mapped
    // graphics kernel allocations: D3D12Core's row).
    let p = crate::pipeline::make::ram_counts();
    let k = crate::pipeline::kept();
    let _ = write!(
        s,
        "; pipelines alive: graphics {} (cap LARP_RAM_KEEP_CAP {}), compute {}, released after making {}; shader table: containers {} ({} MB), translations {} ({} MB)",
        p[0],
        if p[3] == 0 { "off".to_owned() } else { p[3].to_string() },
        p[1],
        p[2],
        k[0],
        mb(k[1]),
        k[2],
        mb(k[3])
    );
    let a = crate::hostmem::now();
    let _ = write!(s, "; layer resources in PC memory {} MB:", mb(a.total(crate::hostmem::Place::Pc)));
    for (pool, bytes) in a.largest(crate::hostmem::Place::Pc) {
        let _ = write!(s, " {} {},", pool.name(), mb(bytes));
    }
    if !c.heap_summary.is_empty() {
        s.push_str(&c.heap_summary);
    }
    s.push_str(&crate::hostmem::backing_summary());
    s.push_str(&mapped_by_maker(c));
    s
}

/// LARP-RAM-CUT-1 (D87): the "graphics kernel allocation mapped" rows
/// (D3D12Core's mappings of the graphics kernel's allocations) by EVERY
/// maker, our call that made them, with its resident MB (no "others" under
/// 1 MB hidden in a count: each named), then what those makers are made of:
/// the heaps of placed buffers by kind (`crate::heaps`) and the command
/// allocators (`crate::allocators`), with the D87 switches' figures.
fn mapped_by_maker(c: &Census) -> String {
    use std::fmt::Write;
    let mut by: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
    for (row, callers) in &c.callers {
        if !row.starts_with("graphics kernel allocation mapped") {
            continue;
        }
        for (who, bytes) in callers {
            *by.entry(who.as_str()).or_default() += *bytes;
        }
    }
    let mut by: Vec<(&str, u64)> = by.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = by.iter().map(|x| x.1).sum();
    let mut s = String::new();
    let _ = write!(s, "; D3D12Core mapped by maker ({} MB, {} makers):", mb(total), by.len());
    for (who, bytes) in &by {
        let _ = write!(s, " {who} {},", mb(*bytes));
    }
    let k = crate::heaps::by_kind();
    let _ = write!(s, "; placed-buffer heaps (alive, MB, pieces taken MB, empty, released since start):");
    for (name, v) in ["card", "upload", "read-back", "shared"].iter().zip(k) {
        let _ = write!(s, " {name} {} {} {} {} {},", v[0], mb(v[1]), mb(v[2]), v[3], v[4]);
    }
    let _ = write!(
        s,
        " PC heap MB {} (LARP_RAM_PC_HEAP_MB), PC spare {}, PC empty heaps kept {} (LARP_PC_HEAP_KEEP), heaps made {} released {}",
        mb(crate::heaps::heap_len(crate::heaps::Kind::Upload)),
        if std::env::var("LARP_RAM_PC_SPARE").is_ok_and(|v| v.trim() == "0") { "off" } else { "kept" },
        crate::heaps::pc_keep(),
        crate::heaps::made_and_released().0,
        crate::heaps::made_and_released().1
    );
    let u = crate::texevents::ram_counts();
    let _ = write!(
        s,
        "; texture feed uploads: bound {} MB (LARP_RAM_UPLOAD_BOUND_MB), arena {} MB, made in card memory {} (LARP_RAM_UPLOAD_CARD)",
        mb(u[0]),
        mb(u[1]),
        u[2]
    );
    // MEM-PRO2 round 4: nothing with `LARP_RAM_UPLOAD_CARD_KEEP_MB` off.
    if let Some([reused, kept, kept_bytes, let_go]) = crate::texevents::card_keep_counts() {
        let _ = write!(s, ", card buffers reused {reused}, kept {kept} ({} MB), let go idle {let_go} (LARP_RAM_UPLOAD_CARD_KEEP_MB)", mb(kept_bytes));
    }
    // MEM-PRO2 round 4: nothing with `LARP_RAM_TWIN_LAZY` off.
    if let Some((deferred, late, late_mb)) = crate::resource::twin_lazy_counts() {
        let _ = write!(s, "; depth twins left out {deferred}, made at a first ask {late} ({late_mb} MB) (LARP_RAM_TWIN_LAZY)");
    }
    // RAMHOLD: nothing until `LARP_RAM_STAGING_SHARE_MB` was on.
    if let Some([mb_each, made, taken, given, idle]) = crate::staging::share_counts() {
        let [gone, _, heaps] = crate::ramletgo::counts();
        let _ = write!(
            s,
            "; staging arenas shared: {mb_each} MB each (0: off now), made {made}, taken from the pool {taken}, given to it {given}, in it {idle}, let go {} ({} MB), heaps let go {} ({} MB) (LARP_RAM_STAGING_SHARE_MB)",
            gone[0],
            mb(gone[1]),
            heaps[0],
            mb(heaps[1])
        );
    }
    // RAMHOLD: nothing until `LARP_RAM_PIECES_LET_GO` was on.
    if let Some([on, made, again]) = crate::pieces::let_go_counts() {
        let [_, gone, _] = crate::ramletgo::counts();
        let _ = write!(
            s,
            "; pieces' upload buffers (on now {on}): made {made}, written again {again}, let go idle {} ({} MB) (LARP_RAM_PIECES_LET_GO)",
            gone[0],
            mb(gone[1])
        );
    }
    let a = crate::allocators::ram_counts();
    let _ = write!(
        s,
        "; command allocators alive {} (reset and free {}), released idle {} (LARP_RAM_ALLOC_IDLE), renewed {} (LARP_RAM_ALLOC_RENEW)",
        a[0], a[1], a[2], a[3]
    );
    let k = crate::host::scratch_ram_counts();
    let _ = write!(
        s,
        "; list scratch: kept chunks {} ({} MB), over 4 MiB from kept chunks {} (of them reused {}), cap {} MB (LARP_SCRATCH_KEEP_MB, 0 off)",
        k[3],
        mb(k[4]),
        k[1],
        k[2],
        mb(k[0])
    );
    s
}

/// The bytes of run `[a, b)` by holder: the parts inside `labels` (sorted,
/// apart) to their holder, the rest to slot `holders` (card-held). A run of
/// resident pages can span two regions side by side.
fn split_by_holder(a: usize, b: usize, labels: &[(usize, usize, usize)], holders: usize) -> Vec<(usize, u64)> {
    let mut out = Vec::new();
    let mut at = a;
    let mut i = labels.partition_point(|l| l.1 <= a);
    while at < b {
        match labels.get(i) {
            Some(&(la, lb, l)) if la < b => {
                if at < la {
                    out.push((holders, (la - at) as u64));
                    at = la;
                }
                let end = lb.min(b);
                if end > at {
                    out.push((l.min(holders), (end - at) as u64));
                    at = end;
                }
                i += 1;
            }
            _ => {
                out.push((holders, (b - at) as u64));
                at = b;
            }
        }
    }
    out
}

/// The trim's measured result per holder (MAX / supervisor 18:4x: a cut or
/// a limit per holder, not an expectation): trimmed since start, came back
/// since start (pages the owner used again: its cost), net = what stayed
/// out, and what is resident now.
fn per_holder(also: &[String], by: &[[u64; 2]], resident: &[u64], stopped: &[bool]) -> String {
    use std::fmt::Write;
    let mut s = String::from("; trim by holder (trimmed / came back / net out since start, resident now, MB):");
    for (i, name) in also.iter().enumerate() {
        let [t, b] = by.get(i).copied().unwrap_or([0, 0]);
        let stop = if stopped.get(i).copied().unwrap_or(false) { " (stopped: came back)" } else { "" };
        let _ = write!(s, " [{name}] {} / {} / {}, {}{stop};", mb(t), mb(b), mb(t.saturating_sub(b)), mb(resident.get(i).copied().unwrap_or(0)));
    }
    let [t, b] = by.get(also.len()).copied().unwrap_or([0, 0]);
    let _ = write!(s, " [card-held title pages] {} / {} / {}", mb(t), mb(b), mb(t.saturating_sub(b)));
    s
}

fn resident_bytes_in(c: &Census) -> u64 {
    c.resident_of("title pager arena: GPU") + c.rows.iter().filter(|(k, _)| k.ends_with("under textures the card holds")).map(|(_, b)| b.resident).sum::<u64>()
}

/// Starts the count's thread (`count` or `trim`); nothing for `off`.
pub fn start() {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let trim_on = mode == Mode::Trim;
    let cap = trim_cap_of(std::env::var("LARP_RAM_TRIM_MB").ok().as_deref());
    let holders = if trim_on { Vec::new() } else { holders_of(std::env::var("LARP_RAM_TRIM_HOLDERS").ok().as_deref()) };
    let holders_on = !holders.is_empty();
    if holders_on {
        tracing::info!(holders = ?holders, cap_mb = cap >> 20, "MEM-PRO2 LARP_RAM_TRIM_HOLDERS on: the count trims only these holders' resident pages each walk");
    }
    let also = if trim_on { also_of(std::env::var("LARP_RAM_TRIM_ALSO").ok().as_deref()) } else { holders };
    // Trims at each walk: `trim`, or the named holders only.
    let cutting = trim_on || holders_on;
    let _ = std::thread::Builder::new().name("larp-ram".into()).spawn(move || {
        larp_tracy::thread_name("larp-ram");
        if trim_on {
            let (left, right) = control();
            tracing::info!(left, right, "ram trim control: 1 MiB planted and trimmed: left the working set {left}, read back its bytes {right}");
        }
        let planted = plant_control();
        let mut buffer: Vec<usize> = Vec::new();
        let mut namer = Namer { modules: Default::default(), frames: Default::default(), names: None };
        let mut trim = Trim { stop_holders: holders_on, ..Trim::default() };
        // MEM-PRO2 round 7: the play switches' last proof figures.
        let heap_keep = play_heap_keep();
        let play_bound = crate::texevents::play_bound_on();
        if let Some(keep) = heap_keep {
            tracing::info!(keep, "MEM-PRO2 LARP_RAM_PLAY_HEAP_KEEP on: in play the count's thread releases empty idle PC heaps past this many of each kind");
        }
        let mut heap_said = (0u64, 0u64, crate::heaps::made_and_released().0);
        let mut bound_said = (0u64, 0u64);
        let mut upload_at_play: Option<u64> = None;
        // RAM-TWIN-1: `LARP_RAM_CARD_ONLY` (`crate::cardonly`).
        let card_only = crate::cardonly::mode();
        let card_knobs = crate::cardonly::Knobs::from_env();
        let mut card_ledger = crate::cardonly::Ledger::default();
        let mut card_askings: Vec<u64> = Vec::new();
        let mut card_found: Vec<usize> = Vec::new();
        // RAM-60: `LARP_RAM_COLD` (`crate::coldram`).
        let mut cold = (crate::coldram::mode() != crate::coldram::Mode::Off).then(|| crate::coldram::Cold::new(crate::coldram::mode()));
        if card_only != crate::cardonly::Mode::Off {
            tracing::info!(
                mode = ?card_only,
                age_s = card_knobs.age.as_secs(),
                cap_mb = card_knobs.cap >> 20,
                slice_kb = card_knobs.slice >> 10,
                fuse_mb = card_knobs.fuse >> 20,
                "RAM-TWIN LARP_RAM_CARD_ONLY on: per range of the arena's GPU chunks, what the CPU writes (write watch) and \
                 reads (came back after a give-back); ranges proven card-only leave the working set (Give, in play)"
            );
        }
        let mut n = 0u64;
        let mut last_faults = page_faults();
        let mut ecl_said = (Instant::now(), ecl_counts());
        let mut ecl_was = [0u64; ECLS];
        loop {
            n += 1;
            let started = Instant::now();
            let piece_sample = if crate::piece_inventory::on() {
                crate::host::piece_upload_completed().map(crate::piece_inventory::before)
            } else {
                None
            };
            let Some(resident) = working_set(&mut buffer) else {
                tracing::warn!("ram count: the working set could not be read");
                std::thread::sleep(Duration::from_secs(5));
                continue;
            };
            if let Some(sample) = piece_sample
                && let Some(done) = crate::host::piece_upload_completed()
            {
                sample.after(done, |a, b| resident_in(resident.pages, a, b));
            }
            let title = Title::now();
            let census = walk_with(&resident, &title, &mut namer, resident.own, if cutting { &also } else { &[] }, trim_on);
            // MEM-PRO2 round 6: the driver's rows for `LARP_RAM_STREAM_IN_PLAY=3`.
            DRIVER_RESIDENT.store(driver_bytes_of(&census.modules), Relaxed);
            DRIVER_WALK.store(n, std::sync::atomic::Ordering::Release);
            let os = os_figures();
            // Whatever this walk gives back (`LARP_RAM_GIVE_SPREAD`: at its end).
            let mut round = crate::cardonly::Round::new(crate::cardonly::spread());
            trim.spread = round.spread();
            let cut = cutting.then(|| {
                let (t, b) = trim.cut_by(resident.pages, &census.gpu_only, cap, &census.labels, also.len());
                if round.spread() {
                    round.give(&trim.last, usize::MAX);
                } else {
                    round.done(trim.given);
                }
                // MEM-PRO2 round 4: the allocator's forced collection is
                // `trim`'s (as before round 2), not the named holders'.
                if trim_on && let Some(f) = COLLECT.get() {
                    f();
                }
                (t, b, trim.totals, trim.last_us)
            });
            let holders = cutting.then(|| per_holder(&also, &trim.by, &census.label_resident, &trim.stopped));
            let now_faults = page_faults();
            let faults = now_faults.saturating_sub(last_faults);
            last_faults = now_faults;
            if n == 1 {
                if let Some(at) = planted {
                    let found = census.rows.iter().any(|(k, b)| k.starts_with("allocation (private) from") && k.contains("larp") && b.resident >= 1 << 20)
                        && lookup(at).is_some();
                    tracing::info!(found, "ram count control: 1 MiB planted through VirtualAlloc after the hooks: recorded with a larp call site {found}");
                }
            }
            let mut text = line(n, &census, os, faults, cut);
            if !trim_on && cutting {
                // MEM-PRO2 round 4: `count` trimming named holders only, not
                // `trim` (its card-held title pages stay): said as such.
                text = text
                    .replacen("(LARP_RAM=trim)", "(LARP_RAM=count, LARP_RAM_TRIM_HOLDERS)", 1)
                    .replacen("; trim: card-held title pages resident now", "; trim of the named holders (card-held title pages untouched, resident now", 1);
            }
            if round.spread() {
                text = text.replacen("its give-back took 0 ms on the count's thread", "its give-back in short runs behind this walk (LARP_RAM_GIVE_SPREAD, a line of its own)", 1);
            }
            tracing::info!("{} (walk {} ms)", text + holders.as_deref().unwrap_or(""), started.elapsed().as_millis());
            tracing::info!(
                "RAMHOLD graphics kernel mappings resident, by the ExecuteCommandLists kind that first mapped them (change since the last walk): {}",
                ecl_resident(&census.ecl, &ecl_was)
            );
            ecl_was = census.ecl;
            if card_only != crate::cardonly::Mode::Off {
                let now = Instant::now();
                let ranges = &title.arena[0];
                crate::watch::last_writes(ranges, &mut card_askings);
                let looks: Vec<crate::cardonly::Look> = ranges
                    .iter()
                    .zip(&card_askings)
                    .map(|(&(a, b), &asking)| crate::cardonly::Look {
                        asking,
                        dirty: crate::watch::dirty_pages(a, b, &mut card_found),
                        resident: resident_in(resident.pages, a, b),
                    })
                    .collect();
                let giving = card_only == crate::cardonly::Mode::Give && in_play();
                let (f, give) = card_ledger.step(now, ranges, &looks, giving, &card_knobs);
                let crate::cardonly::Given { bytes: given, slowest_us, .. } = round.give(&give, card_knobs.slice);
                let m = |b: u64| b >> 20;
                tracing::info!(
                    giving,
                    paused = card_ledger.paused(now),
                    ranges = f.ranges,
                    total_mb = m(f.total),
                    resident_mb = m(f.resident),
                    card_only_mb = m(f.card_only),
                    out_mb = m(f.out),
                    written_mb = m(f.written),
                    young_mb = m(f.young),
                    hot_read_mb = m(f.hot_read),
                    hot_write_mb = m(f.hot_write),
                    unwatched_mb = m(f.unwatched),
                    given_mb_5s = m(given),
                    came_back_mb_5s = m(f.back),
                    came_back_resident_mb_5s = m(f.back_resident),
                    given_mb = m(card_ledger.totals[0]),
                    came_back_mb = m(card_ledger.totals[1]),
                    slowest_slice_us = slowest_us,
                    look_ms = now.elapsed().as_millis() as u64,
                    all_faults_5s = faults,
                    available_mb = os.2 >> 20,
                    "RAM-TWIN card-only (arena GPU chunks by CPU use: written = write seen within the age; hot_read = came back \
                     unwritten after a give-back, a CPU read; out = given back and untouched; card_only = proven, still resident)"
                );
            }
            if let Some(cold) = cold.as_mut() {
                let pages = resident.pages;
                cold.walk(&title.arena[1], &title.classes, &title.hosted, &|a, b| resident_in(pages, a, b), in_play(), os.2, faults, &mut round);
            }
            // MEM-PRO2 round 7: `LARP_RAM_PLAY_HEAP_KEEP`, released here (the count's thread),
            // and its proof line every walk once in play.
            if let Some(keep) = heap_keep
                && in_play()
            {
                let t = Instant::now();
                let (h, b) = crate::heaps::give_back_play(keep);
                let took_us = t.elapsed().as_micros() as u64;
                heap_said.0 += h;
                heap_said.1 += b;
                let made = crate::heaps::made_and_released().0;
                let made_5s = made - heap_said.2;
                heap_said.2 = made;
                let k = crate::heaps::by_kind();
                tracing::info!(
                    keep,
                    released_heaps_5s = h,
                    released_mb_5s = b >> 20,
                    released_mb = heap_said.1 >> 20,
                    released_heaps = heap_said.0,
                    heaps_made_5s = made_5s,
                    release_ms = took_us / 1000,
                    upload_alive_mb = k[1][1] >> 20,
                    upload_taken_mb = k[1][2] >> 20,
                    readback_alive_mb = k[2][1] >> 20,
                    shared_alive_mb = k[3][1] >> 20,
                    "MEM-PRO2 LARP_RAM_PLAY_HEAP_KEEP proof (released = released_mb_5s; cost = heaps_made_5s, heaps made \
                     again in the window, every kind; released on the count's thread, not the landing thread)"
                );
            }
            // MEM-PRO2 round 7: `LARP_RAM_PLAY_UPLOAD_BOUND_MB`'s proof line every walk once in play.
            if play_bound && in_play() {
                let k = crate::heaps::by_kind();
                let taken = k[1][2];
                let at_play = *upload_at_play.get_or_insert(taken);
                let (n, bytes) = crate::texevents::past_play_bound();
                let (n5, b5) = (n - bound_said.0, bytes - bound_said.1);
                bound_said = (n, bytes);
                tracing::info!(
                    bound_mb = crate::texevents::ram_counts()[0] >> 20,
                    upload_taken_mb = taken >> 20,
                    upload_taken_at_play_mb = at_play >> 20,
                    released_mb = at_play.saturating_sub(taken) >> 20,
                    upload_alive_mb = k[1][1] >> 20,
                    sent_to_drain_5s = n5,
                    sent_to_drain_mb_5s = b5 >> 20,
                    sent_to_drain = n,
                    "MEM-PRO2 LARP_RAM_PLAY_UPLOAD_BOUND_MB proof (released = upload pieces taken under the play start's; \
                     cost = reads the play bound sent to the drain, read and detiled there as past the load's bound)"
                );
            }
            drop(census);
            let left = || Duration::from_secs(5).saturating_sub(started.elapsed()).max(Duration::from_millis(500));
            // (Before the next walk, which asks whether the pages came back: 9/10 of the time to it at most.)
            round.rest(Instant::now() + left().mul_f64(0.9), |time| {
                std::thread::sleep(time);
                if ecl_said.0.elapsed() >= Duration::from_secs(1) {
                    say_ecl(&mut ecl_said);
                }
            });
            sleep_saying_ecl(left(), &mut ecl_said);
        }
    });
}

/// The count's positive control: 1 MiB through `VirtualAlloc` once the hooks
/// are in, touched, kept for the run (the first line says whether its row
/// was found).
fn plant_control() -> Option<usize> {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc};
    if ARMED.load(Relaxed) == 0 {
        return None;
    }
    // SAFETY: a fresh private allocation of ours, kept.
    let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if at == 0 {
        return None;
    }
    // SAFETY: 1 MiB committed at `at`.
    unsafe { std::ptr::write_bytes(at as *mut u8, 0x5A, 1 << 20) };
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off, the call alone; on, counted to its kind, a call inside a call to
    /// its own, and the outer one's again behind it.
    #[test]
    fn a_mapping_is_named_by_the_call_it_was_made_in() {
        use crate::queues::{COMPUTE, GRAPHICS};
        let armed = ARMED.swap(0, Relaxed);
        let before = ecl_counts();
        assert_eq!(Ecl::Submission.during(GRAPHICS, 1, || ECL.get()), 0);
        assert!(ecl_counts() == before);
        ARMED.store(1, Relaxed);
        let base = 0x7ab0_0000_0000;
        let rows = Ecl::Submission.during(GRAPHICS, 1, || {
            let side = Ecl::Layer.during(COMPUTE, 1, || ECL.get());
            record_skip(base, PAGE, Via::Wddm, 2, ECL.get());
            (side, ECL.get())
        });
        assert_eq!((rows, ECL.get()), ((6, 1), 0));
        assert_eq!(Ecl::HeldBySignal.during(COMPUTE, 1, || ECL.get()), 8);
        ARMED.store(armed, Relaxed);
        assert_eq!(ecl_of(base), 1);
        // The first mapping names it, until it is unmapped.
        record_skip(base, PAGE, Via::Wddm, 2, 5);
        assert_eq!(ecl_of(base), 1);
        unrecord(base);
        record(base, PAGE, Via::Alloc);
        assert_eq!(ecl_of(base), 0);
        unrecord(base);
        let after = ecl_counts();
        assert_eq!([1, 8, 6].map(|k| after[k][0] - before[k][0]), [1, 1, 1]);
    }

    #[test]
    fn the_driver_memory_lines_name_the_kinds_that_moved() {
        let last = [[7u64; 4]; ECLS];
        let mut now = last;
        now[1][0] += 60;
        assert_eq!(ecl_mapped(&now, &last), None, "calls alone");
        now[5] = [10, 9, 7 + (3 << 20), 8];
        assert_eq!(ecl_mapped(&now, &last).unwrap(), "[compute: submission] 3072 KB in 2 new, 1 at known addresses, 3 calls");
        let mut was = [0u64; ECLS];
        was[0] = 8 << 10;
        let mut is = was;
        is[9] = 4 << 10;
        is[0] = 2 << 10;
        assert_eq!(ecl_resident(&is, &was), "[outside these calls] 2 KB (-6); [copy queue] 4 KB (+4)");
    }

    #[test]
    fn resident_words_reuse_the_os_buffer_without_losing_pages_or_using_the_tail() {
        let mut words = [5, 0x3008, USER_TOP | 2, 0x1007, 0x1020, USER_TOP - PAGE + 3, 0x7777];
        let (user, system) = compact_working_set(&mut words, 5);
        assert_eq!((user, system), (4, 1));
        assert_eq!(&words[..user], &[0x1000, 0x1000, 0x3000, USER_TOP - PAGE]);
        assert_eq!(resident_in(&words[..user], 0x1000, 0x3000), 2);
        // Reuse a grown, stale buffer for an empty working set and a smaller sample.
        assert_eq!(compact_working_set(&mut words, 0), (0, 0));
        words[0] = 1;
        words[1] = USER_TOP;
        assert_eq!(compact_working_set(&mut words, 1), (0, 1));
        assert_eq!(words[6], 0x7777);
    }

    #[test]
    fn mode_is_off_unless_asked() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::Off);
        assert_eq!(mode_of(Some("count")), Mode::Count);
        assert_eq!(mode_of(Some(" Trim ")), Mode::Trim);
        assert_eq!(trim_cap_of(None), 1024 << 20);
        assert_eq!(trim_cap_of(Some("64")), 64 << 20);
    }

    /// MEM-PRO2 round 6: the driver's bytes are its module rows only; must fail: another
    /// module's bytes counted.
    #[test]
    fn driver_bytes_are_the_nvwgf2umx_rows() {
        let mut m = std::collections::BTreeMap::new();
        m.insert("nvwgf2umx.dll".to_owned(), 3u64 << 30);
        m.insert("NVWGF2UMX.DLL".to_owned(), 1u64 << 20);
        m.insert("nvgpucomp64.dll".to_owned(), 2u64 << 30);
        m.insert("larp.exe".to_owned(), 5u64 << 30);
        assert_eq!(driver_bytes_of(&m), (3u64 << 30) + (1 << 20));
        assert_eq!(driver_bytes_of(&std::collections::BTreeMap::new()), 0);
    }

    #[test]
    fn trim_also_names_rows_and_is_empty_by_default() {
        assert!(also_of(None).is_empty());
        assert!(also_of(Some(" , ")).is_empty());
        assert_eq!(also_of(Some("nvwgf2umx.dll, GPU only")), vec!["nvwgf2umx.dll".to_owned(), "GPU only".to_owned()]);
        // MEM-PRO2 LARP_RAM_TRIM_HOLDERS: off unless named.
        assert!(holders_of(None).is_empty());
        assert!(holders_of(Some("")).is_empty());
        assert_eq!(holders_of(Some("NvMemMapStoragex.dll")), vec!["NvMemMapStoragex.dll".to_owned()]);
    }

    #[test]
    fn resident_counts_split_by_ranges() {
        let pages: Vec<usize> = (0..10).map(|i| 0x10000 + i * PAGE).collect();
        assert_eq!(resident_in(&pages, 0x10000, 0x10000 + 10 * PAGE), 10);
        let ranges = [(0x10000 + 2 * PAGE, 0x10000 + 4 * PAGE), (0x10000 + 3 * PAGE, 0x10000 + 6 * PAGE)];
        // Overlapping ranges count a page once.
        assert_eq!(resident_under(&pages, 0x10000, 0x10000 + 10 * PAGE, &ranges), 4);
        let runs = resident_runs(&pages, &ranges);
        assert_eq!(runs, vec![(0x10000 + 2 * PAGE, 0x10000 + 6 * PAGE)]);
    }

    /// Positive control: a trimmed page leaves the working set and reads
    /// back its bytes.
    #[test]
    fn trim_leaves_the_working_set_and_keeps_the_bytes() {
        let (left, right) = control();
        assert!(left, "the trimmed pages left the working set");
        assert!(right, "a read of a trimmed page returns its bytes");
    }

    /// Must fail: a give-back that drops the bytes (`DiscardVirtualMemory`)
    /// is caught by the same check.
    #[test]
    fn the_control_catches_a_give_back_that_drops_the_bytes() {
        let (_, right) = control_with(|a, len| {
            use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree};
            // A give-back that drops the bytes (as a decommit, `MEM_RESET` or
            // `DiscardVirtualMemory` may): decommitted and committed again,
            // the pages read as zeros.
            // SAFETY: the control's own committed pages.
            unsafe {
                VirtualFree(a as *mut _, len, MEM_DECOMMIT);
                VirtualAlloc(a as *const _, len, MEM_COMMIT, PAGE_READWRITE);
            }
        });
        assert!(!right, "the check must report a give-back that lost the bytes");
    }

    /// The census attributes a planted, recorded allocation to its call site,
    /// every resident page of the walk lands in a row, and the cut takes the
    /// planted card-held range out of the working set and counts its return.
    #[test]
    fn census_names_a_planted_allocation_and_the_cut_counts_its_return() {
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 2 << 20;
        // SAFETY: a fresh allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: LEN committed bytes.
        unsafe { std::ptr::write_bytes(at as *mut u8, 7, LEN) };
        record(at, LEN, Via::Alloc);
        let mut buffer = Vec::new();
        let resident = working_set(&mut buffer).expect("the working set");
        let mut namer = Namer { modules: Default::default(), frames: Default::default(), names: None };
        let census = walk(&resident, &Title::none(), &mut namer, resident.own, &[]);
        let planted: u64 = census
            .rows
            .iter()
            .filter(|(k, _)| k.starts_with("allocation (private) from") && k.contains("larp_gpu"))
            .map(|(_, b)| b.resident)
            .sum();
        assert!(planted >= LEN as u64, "the planted 2 MiB is under its call site: {planted}");
        let rows: u64 = census.rows.values().map(|b| b.resident).sum();
        assert_eq!(rows, census.listed, "every resident page of the walk is in exactly one row");
        // The cut: the planted range as card-held.
        let mut trim = Trim::default();
        let (trimmed, back) = trim.cut(resident.pages, &[(at, at + LEN)], 1 << 30);
        assert_eq!(trimmed, LEN as u64);
        assert_eq!(back, 0);
        assert!(!resident_ex(at, LEN / PAGE).iter().any(|&r| r));
        // A read brings a page back, with its bytes; the next cut counts it.
        // SAFETY: committed.
        assert_eq!(unsafe { (at as *const u8).add(5).read_volatile() }, 7);
        let resident = working_set(&mut buffer).expect("the working set");
        let (_, back) = trim.cut(resident.pages, &[(at, at + LEN)], 1 << 30);
        assert!(back >= PAGE as u64, "the page read came back and is counted: {back}");
        assert!(trim.hot.iter().any(|h| h.0 <= at && at < h.1), "and is left alone for a while");
    }

    /// `LARP_RAM_GIVE_SPREAD`: a cut decides the same runs and takes none of them; they go out behind the
    /// walk, and the next cut finds them gone.
    #[test]
    fn spread_a_cut_decides_and_takes_nothing() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 2 << 20;
        // SAFETY: a fresh allocation of ours, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        // SAFETY: LEN committed bytes.
        let touch = || unsafe { std::ptr::write_bytes(at as *mut u8, 7, LEN) };
        let resident_pages = || resident_ex(at, LEN / PAGE).iter().filter(|&&r| r).count();
        touch();
        let ranges = [(at, at + LEN)];
        let mut buffer = Vec::new();
        let resident = working_set(&mut buffer).expect("the working set");
        let mut on = Trim { spread: true, ..Trim::default() };
        assert_eq!(on.cut(resident.pages, &ranges, 1 << 30), (LEN as u64, 0));
        assert_eq!((on.given, on.last_us), (Default::default(), 0));
        assert_eq!(resident_pages(), LEN / PAGE, "nothing went in the walk");
        let mut off = Trim::default();
        assert_eq!(off.cut(resident.pages, &ranges, 1 << 30), (LEN as u64, 0));
        assert_eq!((off.given.bytes, &off.last), (LEN as u64, &on.last));
        assert_eq!(resident_pages(), 0);
        touch();
        let mut round = crate::cardonly::Round::new(true);
        round.give(&on.last, usize::MAX);
        let given = round.rest(Instant::now() + Duration::from_millis(200), std::thread::sleep);
        assert_eq!(given.bytes, LEN as u64);
        assert_eq!(resident_pages(), 0);
        let resident = working_set(&mut buffer).expect("the working set");
        assert_eq!(on.cut(resident.pages, &ranges, 1 << 30), (0, 0), "gone, and nothing came back");
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The trim's per-holder figures: a run inside a named holder's region
    /// is counted to it (trimmed, then came back once read), a run in none to
    /// the card-held slot. MUST-FAIL half: the page read again is counted as
    /// came back to its holder, never to the card-held slot.
    #[test]
    fn the_trim_counts_trimmed_and_came_back_per_holder() {
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 2 << 20;
        // SAFETY: fresh allocations of ours.
        let a = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        let b = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(a != 0 && b != 0);
        // SAFETY: LEN committed bytes each.
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 1, LEN);
            std::ptr::write_bytes(b as *mut u8, 2, LEN);
        }
        let mut labels = vec![(a, a + LEN, 0usize)];
        labels.sort_unstable();
        let mut ranges = vec![(a, a + LEN), (b, b + LEN)];
        ranges.sort_unstable();
        let mut buffer = Vec::new();
        let mut trim = Trim::default();
        let ws = working_set(&mut buffer).unwrap();
        trim.cut_by(ws.pages, &ranges, 1 << 30, &labels, 1);
        assert_eq!(trim.by[0][0], LEN as u64, "holder 0 trimmed whole");
        assert_eq!(trim.by[1][0], LEN as u64, "the unnamed range counts as card-held");
        // The holder's first page is used again.
        // SAFETY: as above.
        let v = unsafe { std::ptr::read_volatile(a as *const u8) };
        assert_eq!(v, 1);
        let ws = working_set(&mut buffer).unwrap();
        trim.cut_by(ws.pages, &ranges, 1 << 30, &labels, 1);
        assert!(trim.by[0][1] >= PAGE as u64, "came back counted to its holder");
        assert_eq!(trim.by[1][1], 0, "nothing came back to the card-held slot");
        // A run across both (adjacent allocations) splits at the boundary.
        let parts = split_by_holder(0x1000_0000, 0x1040_0000, &[(0x1020_0000, 0x1040_0000, 0)], 1);
        assert_eq!(parts, vec![(1, 0x20_0000), (0, 0x20_0000)]);
        let parts = split_by_holder(0x1000_0000, 0x1040_0000, &[(0x1010_0000, 0x1020_0000, 0)], 1);
        assert_eq!(parts, vec![(1, 0x10_0000), (0, 0x10_0000), (1, 0x20_0000)]);
        let line = per_holder(&["holder".into()], &trim.by, &[0], &trim.stopped);
        assert!(line.contains("[holder]") && line.contains("[card-held title pages]"), "{line}");
        assert!(!line.contains("stopped"), "2 MiB is under the stop's floor: {line}");
    }

    /// MEM-PRO2 round 4: a holder whose pages come back is trimmed no more; one
    /// whose pages stay out (the driver's cache file view) goes on. Must fail
    /// without the stop: the came-back holder's range would be trimmed again.
    #[test]
    fn a_holder_whose_pages_come_back_is_trimmed_no_more() {
        assert!(!holder_stops(STOP_AFTER - 1, STOP_AFTER), "under the floor: goes on");
        assert!(!holder_stops(1876 << 20, 0), "NvMemMapStoragex: nothing back");
        assert!(holder_stops(4161 << 20, 2228 << 20), "nvgpucomp64 in pc5-rv44-tracy");
        assert!(!holder_stops(1000 << 20, 100 << 20), "a tenth exactly: goes on");
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 2 << 20;
        // SAFETY: fresh allocations of ours.
        let a = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        let b = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(a != 0 && b != 0);
        // SAFETY: LEN committed bytes each.
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 1, LEN);
            std::ptr::write_bytes(b as *mut u8, 2, LEN);
        }
        let mut labels = vec![(a, a + LEN, 0usize), (b, b + LEN, 1usize)];
        labels.sort_unstable();
        let mut ranges = vec![(a, a + LEN), (b, b + LEN)];
        ranges.sort_unstable();
        let mut buffer = Vec::new();
        let mut trim = Trim { stop_holders: true, ..Trim::default() };
        let ws = working_set(&mut buffer).unwrap();
        trim.cut_by(ws.pages, &ranges, 1 << 30, &labels, 2);
        // Holder 0 is past the floor with most of it back (as if read since).
        trim.by[0] = [STOP_AFTER, STOP_AFTER / 2];
        // SAFETY: as above; both used again.
        unsafe {
            std::ptr::write_bytes(a as *mut u8, 3, LEN);
            std::ptr::write_bytes(b as *mut u8, 4, LEN);
        }
        let ws = working_set(&mut buffer).unwrap();
        trim.cut_by(ws.pages, &ranges, 1 << 30, &labels, 2);
        assert!(trim.stopped[0] && !trim.stopped[1]);
        assert!(trim.last.iter().all(|&(x, y)| !(x < a + LEN && a < y)), "the stopped holder was trimmed again");
        let line = per_holder(&["h0".into(), "h1".into()], &trim.by, &[0, 0], &trim.stopped);
        assert!(line.contains("(stopped: came back)"), "{line}");
    }

    fn empty_census() -> Census {
        Census {
            rows: Default::default(),
            modules: Default::default(),
            listed: 0,
            system: 0,
            gpu_only: Vec::new(),
            also: Vec::new(),
            extra: Vec::new(),
            heap: Bytes::default(),
            heap_regions: Vec::new(),
            callers: Default::default(),
            labels: Vec::new(),
            label_resident: Vec::new(),
            heap_summary: String::new(),
            ecl: [0; ECLS],
        }
    }

    /// D87: every maker of the mapped rows is in the line with its MB, from
    /// every mapped row, summed; a maker of another row is not (must-fail).
    #[test]
    fn the_mapped_row_lists_every_maker_with_its_mb() {
        let mut c = empty_census();
        let mapped = |n: &str| format!("graphics kernel allocation mapped (private) from D3D12Core.dll+{n}");
        let mut add = |row: String, who: &str, mib: u64| {
            *c.callers.entry(row).or_default().entry(who.to_owned()).or_default() += mib << 20;
        };
        add(mapped("0x1"), "Host::upload_buffer < texevents::upload_then", 394);
        add(mapped("0x2"), "Host::upload_buffer < texevents::upload_then", 6);
        add(mapped("0x1"), "allocators::open < HostList::open_side", 238);
        for i in 0..14 {
            add(mapped("0x3"), &format!("small maker {i}"), 3);
        }
        add("allocation (private) from nvwgf2umx.dll+0x1".into(), "pipeline::host::mesh_pipeline", 900);
        let line = mapped_by_maker(&c);
        assert!(line.contains("D3D12Core mapped by maker (680 MB, 16 makers)"), "{line}");
        assert!(line.contains("Host::upload_buffer < texevents::upload_then 400,"), "{line}");
        assert!(line.contains("allocators::open < HostList::open_side 238,"), "{line}");
        assert!(line.contains("small maker 13 3,"), "{line}");
        assert!(!line.contains("mesh_pipeline"), "{line}");
        assert!(line.contains("placed-buffer heaps"), "{line}");
        assert!(line.contains("command allocators alive"), "{line}");
    }

    #[inline(never)]
    fn a_caller_of_ours() -> usize {
        a_caller_of_ours as *const () as usize + 1
    }

    /// D86: a driver's allocation is named by OUR frame that made it.
    /// POSITIVE control: a frame inside a function of this exe is named by
    /// that function (or its exe offset when the pdb is not found); MUST-FAIL
    /// half: with no frame of ours the row says so and names the thread's
    /// origin, never a function of ours.
    #[test]
    fn a_driver_row_is_named_by_our_calling_frame() {
        let (exe, size) = crate::ramheap::exe_range();
        assert!(exe != 0 && size != 0);
        let mut namer = Namer { modules: Default::default(), frames: Default::default(), names: None };
        // A frame of ours outside the count (the count's own functions are
        // passed over as plumbing): inside `pipeline::make::ram_counts`.
        let at = crate::pipeline::make::ram_counts as *const () as usize + 1;
        let who = namer.caller(&[at, 0, 0, 0, 0, 0, 0, 0], 0);
        assert!(who.contains("ram_counts") || who.starts_with("larp.exe+"), "{who}");
        let own = a_caller_of_ours();
        let skipped = namer.caller(&[own, 0, 0, 0, 0, 0, 0, 0], 0);
        assert!(skipped.contains("ram_counts") || skipped.starts_with("no larp.exe frame") || skipped.starts_with("larp.exe+"), "{skipped}");
        let none = namer.caller(&[0; OURS], at);
        assert!(none.starts_with("no larp.exe frame: thread from"), "{none}");
        assert!(!none.starts_with("larp_gpu"), "{none}");
    }

    /// D86: larp.exe's heap rows add up to its resident bytes (unaccounted 0)
    /// and a planted live block of ours is in a row named by its call site.
    #[test]
    fn the_heap_split_adds_up_and_names_a_planted_block() {
        use std::alloc::{GlobalAlloc, Layout};
        let a = crate::ramheap::Sampled(std::alloc::System);
        crate::ramheap::activate();
        let layout = Layout::from_size_align(8 * crate::ramheap::PERIOD, 16).unwrap();
        // SAFETY: a fresh block, freed below.
        let p = unsafe { a.alloc(layout) };
        assert!(crate::ramheap::block_addresses().contains(&(p as usize)));
        let mut c = empty_census();
        c.heap = Bytes { committed: 256 << 20, resident: 64 << 20 };
        let mut names = crate::ramheap::Names::new();
        c.split_heap(&mut names);
        let heap_rows: u64 = c.rows.iter().filter(|(k, _)| k.starts_with("larp.exe heap")).map(|(_, b)| b.resident).sum();
        assert_eq!(heap_rows, 64 << 20, "the heap's rows add up to its resident bytes");
        assert!(c.rows.keys().any(|k| k.starts_with("larp.exe heap: live blocks")), "{:?}", c.rows.keys().collect::<Vec<_>>());
        // SAFETY: as above.
        unsafe { a.dealloc(p, layout) };
        assert!(!crate::ramheap::block_addresses().contains(&(p as usize)), "a freed block leaves");
    }
}
