//! LARP-RAM-CUT-1 (D86): what holds larp.exe's own heap, by call site, and
//! the names of the call sites the RAM count prints.
//!
//! The count (`crate::ramcut`) names every allocation base by the return
//! addresses of the call that made it. For larp.exe's own allocator
//! (mimalloc) that names only mimalloc's arena code: one base holds the
//! blocks of every caller (12-11 count run: 1,841 MB resident under
//! `win_virtual_alloc_prim < mi_os_prim_alloc_at < mi_os_prim_alloc_aligned`).
//! So the blocks themselves are sampled here, as heap profilers do:
//! [`Sampled`] stands around the global allocator; with the count on
//! ([`activate`], `LARP_RAM=count|trim`, read at the first line of `main`)
//! every block of 256 KiB or more is recorded with its stack, and of the
//! smaller ones one per 256 KiB allocated on each thread, weighted 256 KiB;
//! a freed block leaves the table. The live bytes are counted exactly beside
//! (sharded counters). Each walk sums the table by the first three frames
//! that are not allocator plumbing (named with the exe's own pdb through
//! dbghelp, loaded at the first walk only in count mode), scales the
//! sampled total to the exact live bytes, and the count line splits the
//! mimalloc rows into those groups plus "committed in no live block"
//! (freed, waiting for mimalloc's purge, or fragmentation).
//!
//! OFF (the default): [`Sampled`] passes every call to the inner allocator
//! after one relaxed load of a flag that is never set; no table page is
//! touched, no DLL is loaded.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::Release};

/// The sampling period: blocks this size or larger are always recorded.
pub const PERIOD: usize = 256 << 10;
const FRAMES: usize = 12;
const SLOTS: usize = 1 << 17;
const PROBES: usize = 256;
/// A slot whose block was freed (probing goes past it).
const TOMB: usize = 1;
/// A slot being written (not yet a block).
const CLAIM: usize = 2;

const COUNT: u8 = 1;
const SAMPLE: u8 = 2;
static ACTIVE: AtomicU8 = AtomicU8::new(0);

/// LARP_MI_COLLECT needs the live counter, but does not request stack sampling.
pub fn count_live() {
    ACTIVE.fetch_max(COUNT, Release);
}

/// `LARP_RAM_HEAP_SAMPLE`: `1` enables sampling of our global allocator when
/// `LARP_RAM=count|trim` is active. Off by default.
pub fn switch_of(v: Option<&str>) -> bool {
    v.map(str::trim).is_some_and(|s| s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true"))
}

pub fn switch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch_of(std::env::var("LARP_RAM_HEAP_SAMPLE").ok().as_deref()))
}

/// Starts the sampling (the count's front end, first thing in `main`).
pub fn activate() {
    ACTIVE.store(SAMPLE, Release);
}

pub fn active() -> bool {
    ACTIVE.load(Relaxed) == SAMPLE
}

#[repr(align(64))]
struct Shard(AtomicI64);

/// Live bytes of ours, exact, in 16 shards (by thread) to keep the cores off
/// one line.
static LIVE: [Shard; 16] = [const { Shard(AtomicI64::new(0)) }; 16];

struct Slot {
    at: AtomicUsize,
    weight: AtomicUsize,
    frames: [AtomicUsize; FRAMES],
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot { at: AtomicUsize::new(0), weight: AtomicUsize::new(0), frames: [const { AtomicUsize::new(0) }; FRAMES] };
static TABLE: [Slot; SLOTS] = [EMPTY; SLOTS];
/// Blocks in the table now; a free probes only while some are.
static SAMPLED: AtomicUsize = AtomicUsize::new(0);
/// Samples that found no slot (said in the line).
pub static TABLE_FULL: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Bytes this thread allocates before its next sample.
    static LEFT: Cell<isize> = const { Cell::new(PERIOD as isize) };
}

fn shard() -> usize {
    LEFT.with(|c| (c as *const Cell<isize> as usize >> 6) & 15)
}

fn slot_of(at: usize) -> usize {
    ((at >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 47) & (SLOTS - 1)
}

/// The weight `size` is sampled with now, if it is (the thread's countdown).
fn sample_weight(size: usize) -> Option<usize> {
    if size >= PERIOD {
        return Some(size);
    }
    LEFT.with(|left| {
        let l = left.get() - size as isize;
        if l <= 0 {
            left.set(l + PERIOD as isize);
            Some(PERIOD)
        } else {
            left.set(l);
            None
        }
    })
}

#[inline(never)]
fn insert(at: usize, weight: usize) {
    let mut raw = [std::ptr::null_mut::<core::ffi::c_void>(); FRAMES];
    // SAFETY: room for FRAMES frames; reads this thread's stack only.
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(2, FRAMES as u32, raw.as_mut_ptr(), std::ptr::null_mut())
    } as usize;
    let mut i = slot_of(at);
    for _ in 0..PROBES {
        let s = &TABLE[i];
        let old = s.at.load(Relaxed);
        if (old == 0 || old == TOMB) && s.at.compare_exchange(old, CLAIM, Relaxed, Relaxed).is_ok() {
            s.weight.store(weight, Relaxed);
            for (k, f) in s.frames.iter().enumerate() {
                f.store(if k < n { raw[k] as usize } else { 0 }, Relaxed);
            }
            s.at.store(at, Release);
            SAMPLED.fetch_add(1, Relaxed);
            return;
        }
        i = (i + 1) & (SLOTS - 1);
    }
    TABLE_FULL.fetch_add(1, Relaxed);
}

fn remove(at: usize) {
    let mut i = slot_of(at);
    for _ in 0..PROBES {
        let s = &TABLE[i];
        let a = s.at.load(Relaxed);
        if a == 0 {
            return;
        }
        if a == at && s.at.compare_exchange(at, TOMB, Relaxed, Relaxed).is_ok() {
            SAMPLED.fetch_sub(1, Relaxed);
            return;
        }
        i = (i + 1) & (SLOTS - 1);
    }
}

fn note_made(at: *mut u8, size: usize, mode: u8) {
    if at.is_null() {
        return;
    }
    LIVE[shard()].0.fetch_add(size as i64, Relaxed);
    if mode == SAMPLE && let Some(w) = sample_weight(size) {
        insert(at as usize, w);
    }
}

fn note_freed(at: *mut u8, size: usize, mode: u8) {
    LIVE[shard()].0.fetch_sub(size as i64, Relaxed);
    if mode == SAMPLE && SAMPLED.load(Relaxed) != 0 {
        remove(at as usize);
    }
}

/// The exact live bytes of ours since [`activate`].
pub fn live_bytes() -> u64 {
    LIVE.iter().map(|s| s.0.load(Relaxed)).sum::<i64>().max(0) as u64
}

/// The global allocator's sampling wrapper (see the module's text).
pub struct Sampled<A>(pub A);

// SAFETY: every call goes to the inner allocator unchanged; the notes kept
// beside allocate nothing and take no lock.
unsafe impl<A: GlobalAlloc> GlobalAlloc for Sampled<A> {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { self.0.alloc(layout) };
        let mode = ACTIVE.load(Relaxed);
        if mode != 0 {
            note_made(at, layout.size(), mode);
        }
        at
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { self.0.alloc_zeroed(layout) };
        let mode = ACTIVE.load(Relaxed);
        if mode != 0 {
            note_made(at, layout.size(), mode);
        }
        at
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        let mode = ACTIVE.load(Relaxed);
        if mode != 0 {
            note_freed(at, layout.size(), mode);
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.dealloc(at, layout) };
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let mode = ACTIVE.load(Relaxed);
        // The old block leaves the table while `at` is still ours.
        if mode != 0 {
            note_freed(at, layout.size(), mode);
        }
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { self.0.realloc(at, layout, size) };
        if mode != 0 {
            if moved.is_null() {
                note_made(at, layout.size(), mode);
            } else {
                note_made(moved, size, mode);
            }
        }
        moved
    }
}

// ---------------------------------------------------------------------------
// Names: the exe's own pdb through dbghelp, loaded on the count's thread at
// its first walk (dbghelp is single-threaded; only that thread calls it).

type SymSetOptions = unsafe extern "system" fn(u32) -> u32;
type SymInitializeW = unsafe extern "system" fn(isize, *const u16, i32) -> i32;
type SymFromAddrW = unsafe extern "system" fn(isize, u64, *mut u64, *mut SymbolInfoW) -> i32;

#[repr(C)]
struct SymbolInfoW {
    size_of_struct: u32,
    type_index: u32,
    reserved: [u64; 2],
    index: u32,
    size: u32,
    mod_base: u64,
    flags: u32,
    value: u64,
    address: u64,
    register: u32,
    scope: u32,
    tag: u32,
    name_len: u32,
    max_name_len: u32,
    name: [u16; 512],
}

/// larp.exe's image: (base, size).
pub fn exe_range() -> (usize, usize) {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    // SAFETY: the process's own module.
    let exe = unsafe { GetModuleHandleW(std::ptr::null()) } as usize;
    if exe == 0 {
        return (0, 0);
    }
    // SAFETY: a loaded image's headers (e_lfanew, then SizeOfImage in the
    // optional header).
    let size = unsafe {
        let pe = exe + (exe as *const u8).add(0x3c).cast::<u32>().read_unaligned() as usize;
        (pe as *const u8).add(0x18 + 0x38).cast::<u32>().read_unaligned() as usize
    };
    (exe, size)
}

/// `sizeof(SYMBOL_INFOW)` on x64.
const SYMBOL_INFOW_SIZE: u32 = 88;

/// Function names of the exe's frames (others by module+offset).
pub struct Names {
    from_addr: Option<SymFromAddrW>,
    exe: (usize, usize),
    cache: std::collections::HashMap<usize, Option<String>>,
}

impl Names {
    /// dbghelp with the exe's folder as its search path (its pdb lies
    /// beside it); `None` names if either cannot be had.
    pub fn new() -> Names {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let (exe, size) = exe_range();
        let mut names = Names { from_addr: None, exe: (exe, exe + size), cache: Default::default() };
        let dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_owned()));
        let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
        let dll = wide("dbghelp.dll");
        // SAFETY: a system DLL by name.
        let h = unsafe { LoadLibraryW(dll.as_ptr()) };
        if h.is_null() {
            return names;
        }
        // SAFETY: exports of dbghelp with the signatures above.
        unsafe {
            let (Some(opt), Some(init), Some(from)) = (
                GetProcAddress(h, c"SymSetOptions".as_ptr().cast()),
                GetProcAddress(h, c"SymInitializeW".as_ptr().cast()),
                GetProcAddress(h, c"SymFromAddrW".as_ptr().cast()),
            ) else {
                return names;
            };
            let opt: SymSetOptions = std::mem::transmute(opt);
            let init: SymInitializeW = std::mem::transmute(init);
            // SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_FAIL_CRITICAL_ERRORS
            opt(0x2 | 0x4 | 0x200);
            // The exe's pdb is named larp.pdb inside it, whatever the exe is
            // renamed to; a renamed exe beside other builds finds its own in
            // `<exe stem>-pdb\larp.pdb` first (dbghelp passes over a pdb whose
            // signature is another build's, such as the folder's larp.pdb).
            let stem = std::env::current_exe().ok().and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()));
            let path = match (dir, stem) {
                (Some(d), Some(stem)) => wide(&format!("{}\\{stem}-pdb;{}", d.to_string_lossy(), d.to_string_lossy())),
                (Some(d), None) => wide(&d.to_string_lossy()),
                _ => wide(""),
            };
            // A handle of our own (not the process's), so that no other user
            // of dbghelp in this process shares its state.
            if init(0x5A5A, path.as_ptr(), 0) == 0 {
                return names;
            }
            let load = GetProcAddress(h, c"SymLoadModuleExW".as_ptr().cast());
            if let (Some(load), Ok(exe_path)) = (load, std::env::current_exe()) {
                type Load = unsafe extern "system" fn(isize, isize, *const u16, *const u16, u64, u32, *const core::ffi::c_void, u32) -> u64;
                let load: Load = std::mem::transmute(load);
                let p = wide(&exe_path.to_string_lossy());
                load(0x5A5A, 0, p.as_ptr(), std::ptr::null(), exe as u64, size as u32, std::ptr::null(), 0);
            }
            names.from_addr = Some(std::mem::transmute::<_, SymFromAddrW>(from));
        }
        names
    }

    pub fn exe_base(&self) -> usize {
        self.exe.0
    }

    pub fn in_exe(&self, at: usize) -> bool {
        self.exe.0 <= at && at < self.exe.1
    }

    /// The function at `at` in the exe, if dbghelp names it.
    pub fn function(&mut self, at: usize) -> Option<String> {
        if !self.in_exe(at) {
            return None;
        }
        let from = self.from_addr?;
        self.cache
            .entry(at)
            .or_insert_with(|| {
                // SAFETY: a zeroed SYMBOL_INFOW with its size and room set.
                let mut s: SymbolInfoW = unsafe { std::mem::zeroed() };
                // SYMBOL_INFOW's own size (its fixed part and one WCHAR,
                // aligned: 88). The size of this struct less its room plus one
                // WCHAR is 90, which dbghelp refuses (error 87): every frame
                // of the ram-cap run went unnamed.
                s.size_of_struct = SYMBOL_INFOW_SIZE;
                s.max_name_len = 511;
                let mut disp = 0u64;
                // SAFETY: our dbghelp handle, the address, the structure above.
                (unsafe { from(0x5A5A, at as u64, &mut disp, &mut s) } != 0)
                    .then(|| String::from_utf16_lossy(&s.name[..(s.name_len as usize).min(511)]))
                    .map(|n| short(&n))
            })
            .clone()
    }
}

impl Default for Names {
    fn default() -> Self {
        Self::new()
    }
}

/// A Rust symbol's path without generic arguments and hash, at most 90
/// characters ("larp_gpu::pipeline::make::Pending::make"); a trait method
/// `<T as Trait>::f` by its self type, `T::f`.
fn short(n: &str) -> String {
    fn strip(n: &str) -> String {
        let mut out = String::new();
        let mut depth = 0i32;
        for ch in n.chars() {
            match ch {
                '<' => depth += 1,
                '>' => depth -= 1,
                _ if depth == 0 => out.push(ch),
                _ => {}
            }
        }
        out
    }
    let base = if let Some(inner) = n.strip_prefix('<') {
        let mut depth = 1i32;
        let close = inner.char_indices().find_map(|(i, ch)| {
            match ch {
                '<' => depth += 1,
                '>' => depth -= 1,
                _ => {}
            }
            (depth == 0).then_some(i)
        });
        match close {
            Some(i) => format!("{}{}", strip(inner[..i].split(" as ").next().unwrap_or("")), strip(&inner[i + 1..])),
            None => strip(n),
        }
    } else {
        strip(n)
    };
    if base.chars().count() > 90 { base.chars().take(90).collect() } else { base }
}

/// Whether a function is allocation plumbing (allocator, collections'
/// growth, the count's own), passed over for a holder's name.
pub fn plumbing(name: &str) -> bool {
    const P: &[&str] = &[
        "mi_", "_mi_", "win_virtual_alloc", "alloc::", "core::", "hashbrown::", "std::alloc", "__rust", "__rdl", "__rg_",
        "larp_gpu::ramheap", "larp_gpu::ramcut", "larp_gpu::copystat::Counting", "std::sys::alloc",
    ];
    P.iter().any(|p| name.starts_with(p))
}

/// The addresses of the sampled live blocks, sorted (the count finds
/// mimalloc's regions no hook saw made by them).
pub fn block_addresses() -> Vec<usize> {
    if !active() {
        return Vec::new();
    }
    let mut v: Vec<usize> = TABLE.iter().map(|s| s.at.load(Relaxed)).filter(|&a| a > CLAIM).collect();
    v.sort_unstable();
    v
}

/// The heap's groups at one walk: name of the first three frames that are
/// not plumbing -> sampled bytes; and the sampled total.
pub fn groups(names: &mut Names) -> (Vec<(String, u64)>, u64) {
    let mut by: std::collections::HashMap<String, u64> = Default::default();
    let mut total = 0u64;
    for s in TABLE.iter() {
        let at = s.at.load(Relaxed);
        if at <= CLAIM {
            continue;
        }
        let w = s.weight.load(Relaxed) as u64;
        let frames: Vec<usize> = s.frames.iter().map(|f| f.load(Relaxed)).filter(|&f| f != 0).collect();
        total += w;
        by.entry(group_name(names, &frames)).and_modify(|b| *b += w).or_insert(w);
    }
    let mut v: Vec<(String, u64)> = by.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    (v, total)
}

/// The first three named frames past the plumbing ("a < b < c"); a frame
/// without a name by its exe offset.
pub fn group_name(names: &mut Names, frames: &[usize]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for &f in frames {
        match names.function(f) {
            Some(n) if plumbing(&n) => continue,
            Some(n) => parts.push(n),
            None if names.in_exe(f) => parts.push(format!("exe+{:#x}", f - names.exe.0)),
            None => parts.push(format!("{f:#x}")),
        }
        if parts.len() == 3 {
            break;
        }
    }
    if parts.is_empty() { "allocator plumbing only".into() } else { parts.join(" < ") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plumbing_is_passed_over_and_short_drops_generics() {
        assert!(plumbing(&short("alloc::raw_vec::RawVec<T>::grow_one")));
        assert!(plumbing(&short("<alloc::vec::Vec<T> as core::clone::Clone>::clone")));
        assert!(plumbing("mi_malloc"));
        assert!(!plumbing(&short("larp_gpu::pipeline::make::Pending::make")));
        assert_eq!(short("larp_gpu::foo::Bar<u8>::baz"), "larp_gpu::foo::Bar::baz");
        assert_eq!(short("<larp_gpu::x::Y<u8> as core::ops::Drop>::drop"), "larp_gpu::x::Y::drop");
    }

    /// The struct's fixed part ends where the name starts (offset 84) and
    /// SYMBOL_INFOW is that plus one WCHAR, 8-aligned: 88. MUST-FAIL guard
    /// of the 12-11 bug (90 was passed and every name failed).
    #[test]
    fn symbol_info_size_is_the_windows_one() {
        assert_eq!(std::mem::offset_of!(SymbolInfoW, name), 84);
        assert_eq!(SYMBOL_INFOW_SIZE, 88);
        assert_ne!((size_of::<SymbolInfoW>() - 512 * 2 + 2) as u32, SYMBOL_INFOW_SIZE);
    }

    #[test]
    fn countdown_samples_one_per_period_and_big_blocks_always() {
        assert_eq!(sample_weight(PERIOD), Some(PERIOD));
        assert_eq!(sample_weight(3 * PERIOD), Some(3 * PERIOD));
        let mut hits = 0;
        for _ in 0..(4 * PERIOD / 4096) {
            if sample_weight(4096).is_some() {
                hits += 1;
            }
        }
        assert!((3..=5).contains(&hits), "{hits}");
    }

    /// POSITIVE control: a planted live block is in the table with its weight;
    /// MUST-FAIL half: once freed it is not (a sampler that forgot frees
    /// would keep it and fail here).
    #[test]
    fn a_planted_block_is_sampled_live_and_leaves_when_freed() {
        let a = Sampled(std::alloc::System);
        activate();
        let layout = Layout::from_size_align(2 * PERIOD, 16).unwrap();
        // SAFETY: a fresh block of ours, freed below.
        let p = unsafe { a.alloc(layout) };
        let find = |at: usize| TABLE.iter().any(|s| s.at.load(Relaxed) == at && s.weight.load(Relaxed) == 2 * PERIOD);
        assert!(find(p as usize), "planted block not sampled");
        assert!(live_bytes() >= 2 * PERIOD as u64);
        // SAFETY: as above.
        unsafe { a.dealloc(p, layout) };
        assert!(!find(p as usize), "freed block still sampled");
    }

    #[test]
    fn heap_sample_switch_is_off_by_default() {
        assert!(!switch_of(None));
        assert!(!switch_of(Some("")));
        assert!(!switch_of(Some("0")));
        assert!(!switch_of(Some("off")));
        assert!(switch_of(Some("1")));
        assert!(switch_of(Some(" on ")));
        assert!(switch_of(Some("true")));
    }
}
