//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing. A CPU whose
//!   fastest cores sit under several third-level caches of one size (a
//!   symmetric multi-CCD part) counts as all alike: binding the title to one
//!   CCD gave more long frames while streaming (#1802).
//! - `ccd`: as `fast`, but on such a CPU the title's threads are bound to the
//!   first CCD that holds all of the console's processors (the placement of
//!   #1223, for CPU-bound runs that gain from one shared cache).
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

mod lighting_bench;

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs the equally sized L3 domains are unioned (the
/// cores are all alike), unless `one_domain` (`LARP_CORES=ccd`): then the
/// lowest-numbered domain is picked when it can provide all console
/// processors; otherwise the union is kept.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64, one_domain: bool) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if one_domain
        && masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// The host's better cores, as a mask of their processors: of its cores of
/// the fastest class, those under the largest third-level cache where cache
/// sizes differ (or, with `LARP_CORES=ccd`, one sufficiently large domain
/// when equal-sized L3 caches span multiple CCDs); otherwise all of that class. `None` where the host
/// does not describe its cores or has several processor groups.
fn better() -> Option<u64> {
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    // (size, the processors under it) of each third-level cache over them.
    let caches = l3_caches(fast);
    let under = largest_cache_mask(&caches, fast, mode() == Mode::Ccd);
    Some(if under & fast != 0 { under & fast } else { fast })
}

/// Validated, group-zero L3 cache entries intersecting the given processor set.
fn l3_caches(processors: u64) -> Vec<(u64, u64)> {
    const ENTRY: usize = 56;
    described(CACHE).unwrap_or_default().iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|&(_, mask)| mask & processors != 0)
        .collect()
}

fn small_l3_domain(mut caches: Vec<(u64, u64)>, allowed: u64, title: u64) -> Option<u64> {
    caches.sort_unstable();
    caches.dedup();
    let [(small_size, small), (large_size, large)] = caches.as_slice() else { return None };
    if *small_size == 0 || small_size >= large_size || *large != title
        || small & large != 0 || small | large != allowed
        || small.count_ones() < 8
    {
        return None;
    }
    Some(*small)
}

/// Strict cache parser for the opt-in only. Existing title placement is unchanged.
/// The 8-byte entry header precedes CACHE_RELATIONSHIP. On 64-bit Windows
/// a single GROUP_AFFINITY takes 16 bytes, starting at entry offset 40.
fn worker_l3_entry(entry: &[u8]) -> Option<Option<(u64, u64)>> {
    if *entry.get(8)? != 3 {
        return Some(None);
    }
    if entry.len() != 56 || word(entry, 38, 2) != 1 || word(entry, 48, 2) != 0 {
        return None;
    }
    let (size, mask) = (word(entry, 12, 4), word(entry, 40, 8));
    (size != 0 && mask != 0).then_some(Some((size, mask)))
}

fn list_worker_ccd(title: usize) -> Option<usize> {
    let groups = host!("kernel32.dll", "GetActiveProcessorGroupCount": extern "system" fn() -> u16);
    if groups() != 1 {
        return None;
    }
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        return None;
    }
    let allowed = allowed as u64;
    let caches = described(CACHE)?.iter()
        .map(|entry| worker_l3_entry(entry))
        .collect::<Option<Vec<_>>>()?
        .into_iter().flatten().filter(|&(_, mask)| mask & allowed != 0).collect();
    small_l3_domain(caches, allowed, title as u64).map(|mask| mask as usize)
}

#[test]
fn list_worker_l3_records_require_exactly_group_zero() {
    let mut entry = [0u8; 56];
    entry[8] = 3;
    entry[12] = 32;
    entry[38] = 1;
    entry[40] = 0xff;
    assert_eq!(worker_l3_entry(&entry), Some(Some((32, 0xff))));
    assert_eq!(worker_l3_entry(&entry[..48]), None);
    entry[48] = 1;
    assert_eq!(worker_l3_entry(&entry), None);
    entry[48] = 0;
    entry[38] = 2;
    assert_eq!(worker_l3_entry(&entry), None);
    entry[38] = 0;
    assert_eq!(worker_l3_entry(&entry), None);
}

#[test]
fn list_workers_need_one_separate_smaller_l3_domain() {
    let title = 0xff00u64;
    let small = 0x00ffu64;
    let all = title | small;
    assert_eq!(small_l3_domain(vec![(96, title), (32, small)], all, title), Some(small));
    assert_eq!(small_l3_domain(vec![(32, title), (32, small)], all, title), None);
    assert_eq!(small_l3_domain(vec![(96, title), (32, small)], all, small), None);
    assert_eq!(small_l3_domain(vec![(96, title), (32, small)], all & !1, title), None);
    assert_eq!(small_l3_domain(vec![(96, title), (32, small | 0x0100)], all, title), None);
    assert_eq!(small_l3_domain(vec![(96, title), (32, small), (16, 1 << 20)], all | (1 << 20), title), None);
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Fast,
    /// `fast`, with one CCD picked on a symmetric multi-CCD CPU.
    Ccd,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var_os("LARP_CORES").as_deref());
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// `LARP_CORES` (`fast`, `title` or `free`), as [`larp_core::switch::word`]
/// reads it: anything else is [`Mode::Fast`].
fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    match larp_core::switch::word_in("LARP_CORES", value, &["fast", "ccd", "title", "free"]) {
        Some("title") => Mode::Title,
        Some("free") => Mode::Free,
        Some("ccd") => Mode::Ccd,
        _ => Mode::Fast,
    }
}

/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame threads bound as they start. Called
/// once, before any title code runs.
pub fn start() {
    if let Some(mask) = bound_to() {
        // The CPU helper (LARP_CPU_HELP) keeps off these processors.
        larp_gpu::cpuhelp::title_processors(mask);
        let list_workers = std::env::var("LARP_LIST_WORKER_SMALL_CCD").as_deref() == Ok("1");
        let frame_roles = std::env::var_os("LARP_FRAME_CCD_SPLIT").is_some()
            && !matches!(std::env::var("LARP_FRAME_CCD_SPLIT").as_deref(), Ok("" | "0" | "off"));
        // One-launch rotation benches (control port `list_worker_ccd`): the smaller L3 the
        // deferred list workers may move to live; nothing moves unless asked.
        if std::env::var_os("LARP_CONTROL").is_some() && !list_workers && !frame_roles {
            if let Some(worker_mask) = list_worker_ccd(mask) {
                larp_gpu::list::deferred_translation_live_offer(worker_mask);
            }
        }
        if list_workers && frame_roles {
            tracing::warn!("frame CCD split: cannot combine with deferred-list worker placement; both experiments off");
        } else if list_workers || frame_roles {
            if let Some(worker_mask) = list_worker_ccd(mask) {
                if list_workers {
                    larp_gpu::list::deferred_translation_processors(worker_mask);
                } else {
                    larp_gpu::configure_frame_ccd(worker_mask);
                }
            } else {
                tracing::warn!("frame CCD split: no verified smaller L3; original thread placements retained");
            }
        }
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    static BOUND: OnceLock<Option<usize>> = OnceLock::new();
    *BOUND.get_or_init(|| if matches!(mode(), Mode::Fast | Mode::Ccd) { chosen() } else { None })
}

fn chosen() -> Option<usize> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some(better) = better() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return None;
    };
    // (Inside what the process was started with.)
    let wanted = better & allowed as u64;
    if wanted == 0 || wanted == allowed as u64 {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return None;
    }
    tracing::info!(
        bound = listed(wanted),
        free = listed(allowed as u64),
        "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
         as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
         libraries' threads) runs on all of the process's processors"
    );
    Some(wanted as usize)
}

fn lighting_l3_domain(mut caches: Vec<(u64, u64)>, allowed: u64, title: u64) -> Option<u64> {
    caches.sort_unstable();
    caches.dedup();
    let [(small_size, small), (large_size, large)] = caches.as_slice() else { return None };
    if *small_size == 0 || small_size >= large_size || *large != title
        || small & large != 0 || small | large != allowed
        || small.count_ones() < 8
    {
        return None;
    }
    Some(*small)
}

/// Strict cache parser for the opt-in only. Existing title placement is unchanged.
/// The 8-byte entry header precedes CACHE_RELATIONSHIP. On 64-bit Windows
/// a single GROUP_AFFINITY takes 16 bytes, starting at entry offset 40.
fn lighting_l3_entry(entry: &[u8]) -> Option<Option<(u64, u64)>> {
    if *entry.get(8)? != 3 {
        return Some(None);
    }
    if entry.len() != 56 || word(entry, 38, 2) != 1 || word(entry, 48, 2) != 0 {
        return None;
    }
    let (size, mask) = (word(entry, 12, 4), word(entry, 40, 8));
    (size != 0 && mask != 0).then_some(Some((size, mask)))
}

fn lighting_small_ccd(title: usize) -> Option<usize> {
    let groups = host!("kernel32.dll", "GetActiveProcessorGroupCount": extern "system" fn() -> u16);
    if groups() != 1 {
        return None;
    }
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        return None;
    }
    let allowed = allowed as u64;
    let caches = described(CACHE)?.iter()
        .map(|entry| lighting_l3_entry(entry))
        .collect::<Option<Vec<_>>>()?
        .into_iter().flatten().filter(|&(_, mask)| mask & allowed != 0).collect();
    lighting_l3_domain(caches, allowed, title as u64).map(|mask| mask as usize)
}

#[test]
fn lighting_l3_records_require_exactly_group_zero() {
    let mut entry = [0u8; 56];
    entry[8] = 3;
    entry[12] = 32;
    entry[38] = 1;
    entry[40] = 0xff;
    assert_eq!(lighting_l3_entry(&entry), Some(Some((32, 0xff))));
    assert_eq!(lighting_l3_entry(&entry[..48]), None);
    entry[48] = 1;
    assert_eq!(lighting_l3_entry(&entry), None);
    entry[48] = 0;
    entry[38] = 2;
    assert_eq!(lighting_l3_entry(&entry), None);
    entry[38] = 0;
    assert_eq!(lighting_l3_entry(&entry), None);
}

#[test]
fn lighting_workers_need_one_separate_smaller_l3_domain() {
    let title = 0xff00u64;
    let small = 0x00ffu64;
    let all = title | small;
    assert_eq!(lighting_l3_domain(vec![(96, title), (32, small)], all, title), Some(small));
    assert_eq!(lighting_l3_domain(vec![(32, title), (32, small)], all, title), None);
    assert_eq!(lighting_l3_domain(vec![(96, title), (32, small)], all, small), None);
    assert_eq!(lighting_l3_domain(vec![(96, title), (32, small)], all & !1, title), None);
    assert_eq!(lighting_l3_domain(vec![(96, title), (32, small | 0x0100)], all, title), None);
    assert_eq!(lighting_l3_domain(vec![(96, title), (32, small), (16, 1 << 20)], all | (1 << 20), title), None);
}
/// The opt-in moves only one guest phase callback; separate from host list-worker
/// and frame-helper placement. Neither process affinity nor another thread changes.
static LIGHTING_PHASE_MASKS: OnceLock<(usize, usize)> = OnceLock::new();
static LIGHTING_PHASE_DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    static LIGHTING_PHASE_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn lighting_phase_ccd_requested() -> bool {
    // The bench alone arms the hook too; it moves nothing until the control port asks.
    larp_core::switch::on("LARP_LIGHTING_PHASE_SMALL_CCD") || larp_core::switch::on("LARP_LIGHTING_PHASE_CCD_BENCH")
}

/// Called only by the exact title render-phase hook before title threads start.
pub fn prepare_lighting_phase_ccd() -> bool {
    if larp_core::switch::on("LARP_LIGHTING_PHASE_CCD_BENCH") && !larp_core::switch::on("LARP_CONTROL") {
        tracing::warn!("lighting CCD bench requires the explicitly armed local control port; off");
        return false;
    }
    let conflicted = [
        "LARP_LIST_WORKER_SMALL_CCD",
        "LARP_FRAME_CCD_SPLIT",
        "LARP_LIST_FIRST",
        "LARP_LIGHTING_QUEUE_TRACE",
    ]
    .iter()
    .any(|name| std::env::var_os(name).is_some_and(|v| !matches!(v.to_str(), Some("" | "0" | "off"))));
    let stock = std::env::var_os("LARP_SUBRENDER_WORKERS").is_none_or(|v| v == "5");
    if conflicted || !stock {
        tracing::warn!("lighting CCD: conflicting placement/trace policy or non-stock guest workers; off");
        return false;
    }
    let Some((title, small)) = bound_to().and_then(|title| lighting_small_ccd(title).map(|small| (title, small))) else {
        tracing::warn!("lighting CCD: no distinct, complete smaller L3 domain beside the bound title domain; off");
        return false;
    };
    LIGHTING_PHASE_MASKS.set((title, small)).is_ok()
}

struct PhaseActive;
impl Drop for PhaseActive {
    fn drop(&mut self) {
        LIGHTING_PHASE_ACTIVE.with(|flag| flag.set(false));
    }
}

struct PhaseMaskReset<F: FnMut(usize) -> usize, E: FnMut()> {
    previous: usize,
    set: F,
    failed: E,
    // Restoration is valid only on the originating thread.
    _same_thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl<F: FnMut(usize) -> usize, E: FnMut()> Drop for PhaseMaskReset<F, E> {
    fn drop(&mut self) {
        if (self.set)(self.previous) == 0 && (self.set)(self.previous) == 0 {
            (self.failed)();
        }
    }
}

/// Apply only from the proven primary mask; use the OS-returned old mask
/// as the transaction receipt, not the earlier observation, for restoration.
fn with_phase_mask<T>(
    observed: usize,
    title: usize,
    small: usize,
    mut set: impl FnMut(usize) -> usize,
    failed: impl FnMut(),
    body: impl FnOnce() -> T,
) -> (T, bool) {
    if observed != title || title == 0 || small == 0 || title & small != 0 {
        return (body(), false);
    }
    let previous = set(small);
    if previous == 0 {
        return (body(), false);
    }
    let guard = PhaseMaskReset { previous, set, failed, _same_thread: std::marker::PhantomData };
    if previous != title {
        // A policy changed between the probe and the set. Undo our change first.
        drop(guard);
        return (body(), false);
    }
    let result = body();
    drop(guard);
    (result, true)
}

/// Called only after the digest-gated phase invoke detour has succeeded.
pub fn lighting_phase_ccd_hook_installed() {
    if larp_core::switch::on("LARP_LIGHTING_PHASE_CCD_BENCH") {
        // If registration fails, remain primary; never fall back to an always-on treatment.
        LIGHTING_PHASE_BENCH.store(true, Relaxed);
        lighting_bench::arm();
    }
}

static LIGHTING_PHASE_BENCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Control port `lighting_ccd_plain` (rotation benches while driving): the Lighting phase moves to the
/// smaller L3 on every call, without the bench's still-scene gate. Needs the bench armed at launch.
static LIGHTING_PLAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) fn lighting_plain_set(on: bool) -> Result<bool, String> {
    if !LIGHTING_PHASE_BENCH.load(Relaxed) || LIGHTING_PHASE_MASKS.get().is_none() {
        return Err("lighting_ccd_plain: LARP_LIGHTING_PHASE_CCD_BENCH=1 with a smaller L3 at the start is wanted".into());
    }
    Ok(LIGHTING_PLAIN.swap(on, Relaxed))
}

pub(crate) use lighting_bench::CHOICES as LIGHTING_BENCH_CHOICES;
pub(crate) fn lighting_ccd_control_snapshot() -> Option<(String, String)> { lighting_bench::snapshot() }
pub(crate) fn lighting_ccd_control_set(value: &str) -> Result<String, String> { lighting_bench::request(value) }

/// The app calls this only around the original guest callback for phase ID 1.
pub fn with_lighting_phase_ccd<T>(body: impl FnOnce() -> T) -> T {
    if LIGHTING_PLAIN.load(Relaxed) {
        return with_selected_lighting_ccd(body).0;
    }
    if !LIGHTING_PHASE_BENCH.load(Relaxed) {
        return with_selected_lighting_ccd(body).0;
    }
    if !lighting_bench::armed() { return body(); }
    let (ticket, move_this_phase) = lighting_bench::Ticket::begin();
    let (result, moved) = if move_this_phase { with_selected_lighting_ccd(body) } else { (body(), false) };
    ticket.finished(moved);
    result
}

fn with_selected_lighting_ccd<T>(body: impl FnOnce() -> T) -> (T, bool) {
    let Some(&(title, small)) = LIGHTING_PHASE_MASKS.get() else { return (body(), false) };
    if LIGHTING_PHASE_DISABLED.load(Relaxed) || LIGHTING_PHASE_ACTIVE.with(|flag| flag.replace(true)) {
        return (body(), false);
    }
    let _active = PhaseActive;
    let thread = current_thread();
    let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    let mut before = GroupAffinity { mask: 0, group: 0, reserved: [0; 3] };
    if get(thread, &mut before) == 0 || before.group != 0 {
        return (body(), false);
    }
    let (result, moved) = with_phase_mask(
        before.mask, title, small,
        |mask| set(thread, mask),
        || {
            LIGHTING_PHASE_DISABLED.store(true, Relaxed);
            lighting_bench::restore_failed();
            tracing::error!(error = %std::io::Error::last_os_error(),
                "lighting CCD: primary-mask restore failed twice; further phase moves disabled");
        },
        body,
    );
    if moved && !LIGHTING_PHASE_DISABLED.load(Relaxed) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(
            primary = format_args!("{title:#x}"), secondary = format_args!("{small:#x}"),
            "lighting CCD: phase 1 ran on the smaller L3 and restored its previous mask"
        ));
    }
    (result, moved && !LIGHTING_PHASE_DISABLED.load(Relaxed))
}

#[cfg(test)]
#[test]
fn lighting_on_secondary_restores_the_actual_per_thread_mask() {
    use std::cell::Cell;
    let mask = Cell::new(0xff00usize);
    let calls = Cell::new(0);
    let run = || with_phase_mask(mask.get(), 0xff00, 0x00ff,
        |next| { calls.set(calls.get() + 1); mask.replace(next) },
        || panic!("restore failed in fixture"),
        || { assert_eq!(mask.get(), 0x00ff); 17 },
    );
    assert_eq!(run(), (17, true));
    assert_eq!(mask.get(), 0xff00);
    assert_eq!(calls.get(), 2);

    // Refuse a subset/custom affinity and leave the body untouched.
    mask.set(0x0f00);
    assert_eq!(with_phase_mask(mask.get(), 0xff00, 0x00ff,
        |_| panic!("unexpected write"), || panic!("unexpected restore"),
        || mask.get()), (0x0f00, false));

    // Plant a race between query and migration. Follow the actual old mask.
    let moved = with_phase_mask(0xff00, 0xff00, 0x00ff,
        |next| mask.replace(next), || panic!("unexpected restore failure"),
        || mask.get());
    assert_eq!(moved, (0x0f00, false));
    assert_eq!(mask.get(), 0x0f00);

    mask.set(0xff00);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = with_phase_mask(0xff00, 0xff00, 0x00ff,
            |next| mask.replace(next), || panic!("unexpected restore failure"),
            || panic!("planted callback return by unwind"));
    }));
    assert!(panicked.is_err());
    assert_eq!(mask.get(), 0xff00);
}

#[cfg(test)]
#[test]
fn lighting_restore_retries_and_reports_a_real_failure() {
    use std::cell::Cell;
    let restores = Cell::new(0);
    let failure = Cell::new(false);
    let result = with_phase_mask(0xff00, 0xff00, 0x00ff, |mask| {
        if mask == 0x00ff { return 0xff00; }
        restores.set(restores.get() + 1);
        0
    }, || failure.set(true), || 19);
    assert_eq!(result, (19, true));
    assert_eq!(restores.get(), 2);
    assert!(failure.get());
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads bound so far: the title's, the layer's frame threads; and binds
/// the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound to the better cores so far: {} title threads, {} of the layer's frame threads; \
         {} binds refused",
        now[0],
        now[1],
        now[2]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

fn resume_created_thread(
    thread: *mut c_void,
    flags: u32,
    resume: impl FnOnce(*mut c_void) -> u32,
    close: impl FnOnce(*mut c_void),
) -> bool {
    if flags & CREATE_SUSPENDED != 0 {
        return true;
    }
    if resume(thread) == u32::MAX {
        close(thread);
        false
    } else {
        true
    }
}

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    if bound_to().is_none() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    bind(thread, Side::Title);
    if !resume_created_thread(
        thread,
        flags,
        |thread| host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread),
        |thread| {
            host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32)(thread);
        },
    ) {
        tracing::warn!("thread placement: ResumeThread failed; closing the suspended title thread");
        return std::ptr::null_mut();
    }
    thread
}

fn place_affinity_mask(
    mode: Mode,
    mask: usize,
    place_title: impl FnOnce(u64) -> Placed,
) -> Placed {
    if mask == 0 {
        return Placed::AsItIs;
    }
    match mode {
        Mode::Title => place_title(mask as u64),
        Mode::Fast | Mode::Ccd | Mode::Free => Placed::Dropped,
    }
}

fn apply_affinity_mask(
    thread: *mut c_void,
    mask: usize,
    action: Placed,
    set: impl FnOnce(*mut c_void, usize) -> usize,
    current: impl FnOnce(*mut c_void) -> usize,
    note: impl FnOnce(u64, Option<u64>, bool),
) -> usize {
    match action {
        Placed::AsItIs => set(thread, mask),
        Placed::Host(host_mask) => {
            let previous = set(thread, host_mask as usize);
            note(mask as u64, Some(host_mask), previous != 0);
            previous
        }
        Placed::Dropped => {
            note(mask as u64, None, true);
            current(thread)
        }
    }
}

/// The mask `thread` currently runs on, as `SetThreadAffinityMask` would have
/// returned had it changed it (`0` if `thread` is not a valid thread handle).
fn current_thread_mask(thread: *mut c_void) -> usize {
    let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
    let mut previous = GroupAffinity { mask: 0, group: 0, reserved: [0; 3] };
    if get(thread, &mut previous) == 0 { 0 } else { previous.mask }
}

/// A title image's mask for a thread: in [`Mode::Fast`], [`Mode::Ccd`] and
/// [`Mode::Free`] not passed on (the module's text; the answer is the mask
/// the thread already has); in [`Mode::Title`] translated from console
/// processors to host cores just like [`SetThreadGroupAffinity`].
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    let action = place_affinity_mask(mode(), mask, placed);
    apply_affinity_mask(
        thread,
        mask,
        action,
        |thread, mask| {
            host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(
                thread, mask,
            )
        },
        current_thread_mask,
        said,
    )
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placed {
    /// A mask of console processors, in [`Mode::Title`]: these host processors.
    Host(u64),
    /// Not passed on: in [`Mode::Fast`], [`Mode::Ccd`], [`Mode::Free`], or in
    /// [`Mode::Title`] when the host has no core for each console processor.
    Dropped,
    /// Passed to the host as it is: `mask == 0`, or in [`Mode::Title`] a mask
    /// naming processors past the console's (the title's mask of "all", built
    /// from the host's own count).
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![hle_export!(SetThreadGroupAffinity), hle_export!(SetThreadAffinityMask), hle_export!(CreateThread)],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_PROCESSORS, CREATE_SUSPENDED, Mode, Placed, apply_affinity_mask, current_thread,
        current_thread_mask, largest_cache_mask, parse_mode, place_affinity_mask, placed,
        resume_created_thread,
    };
    use std::ffi::c_void;
    use std::ffi::OsStr;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast, "unset");
        assert_eq!(mode("fast"), Mode::Fast);
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast, "{value:?}");
        }
    }

    #[test]
    fn failed_resume_closes_the_new_thread() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let mut closed = std::ptr::null_mut();
        assert!(!resume_created_thread(
            thread,
            0,
            |_| u32::MAX,
            |handle| closed = handle,
        ));
        assert_eq!(closed, thread);
    }

    #[test]
    fn caller_suspended_threads_are_not_resumed_or_closed() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        assert!(resume_created_thread(
            thread,
            CREATE_SUSPENDED,
            |_| panic!("a caller-suspended thread must stay suspended"),
            |_| panic!("a caller-suspended thread must stay open"),
        ));
    }

    /// A 5950X / 7950X / 9950X: two CCDs of 8 cores (16 processors) under
    /// two 32 MiB caches.
    const FIRST: u64 = 0xffff;
    const SECOND: u64 = 0xffff_0000;

    #[test]
    fn symmetric_l3_domains_are_all_alike_by_default() {
        // #1802: binding the title to one CCD gave more long frames.
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, false),
            FIRST | SECOND
        );
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain_with_ccd() {
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, true),
            FIRST
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, first), (32, second)], first | second, one_domain),
                first | second
            );
        }
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_fourteen), (32, fourteen)], fourteen | second_fourteen, true),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_thirteen), (32, thirteen)], thirteen | second_thirteen, true),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        // An X3D part: the stacked-cache CCD, in either mode.
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, FIRST), (96, SECOND)], FIRST | SECOND, one_domain),
                SECOND
            );
        }
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(96, larger_cache), (32, smaller_cache)], larger_cache | smaller_cache, one_domain),
                larger_cache
            );
        }
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest, false), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX, false), 0);
    }

    #[test]
    fn set_thread_affinity_mask_drops_console_masks_in_fast_ccd_and_free() {
        let slot_a = 0u8;
        let slot_b = 1u8;
        let thread_a = (&raw const slot_a).cast_mut().cast::<c_void>();
        let thread_b = (&raw const slot_b).cast_mut().cast::<c_void>();

        for mode in [Mode::Fast, Mode::Ccd, Mode::Free] {
            for mask in [1 << 4, 0x1f00, 0xffff] {
                let action = place_affinity_mask(mode, mask, |_| {
                    unreachable!("only Title translates console masks")
                });
                assert_eq!(action, Placed::Dropped, "{mode:?} mask {mask:#x}");

                for (thread, live_mask) in [(thread_a, 0x303c03), (thread_b, 0x00ff_ffff)] {
                    let mut noted = None;
                    let returned = apply_affinity_mask(
                        thread,
                        mask,
                        action,
                        |_, _| panic!("must not pass mask through in {mode:?}"),
                        |t| {
                            assert_eq!(t, thread);
                            live_mask
                        },
                        |asked, host, done| noted = Some((asked, host, done)),
                    );
                    assert_eq!(returned, live_mask, "{mode:?} must return thread's live mask");
                    assert_eq!(noted, Some((mask as u64, None, true)));
                }
            }
        }
    }

    #[test]
    fn set_thread_affinity_mask_passes_zero_through_in_every_mode() {
        let slot = 0u8;
        let thread = (&raw const slot).cast_mut().cast::<c_void>();

        for mode in [Mode::Fast, Mode::Ccd, Mode::Title, Mode::Free] {
            let action = place_affinity_mask(mode, 0, |_| {
                unreachable!("mask == 0 must pass through without consulting cores")
            });
            assert_eq!(action, Placed::AsItIs, "{mode:?}");

            let mut forwarded = None;
            let returned = apply_affinity_mask(
                thread,
                0,
                action,
                |t, m| {
                    forwarded = Some((t, m));
                    0
                },
                |_| panic!("mask == 0 must not fall back to current_thread_mask"),
                |_, _, _| panic!("mask == 0 must not log via said"),
            );
            assert_eq!(forwarded, Some((thread, 0)), "{mode:?}");
            assert_eq!(returned, 0, "{mode:?}");
        }
    }

    #[test]
    fn set_thread_affinity_mask_translates_drops_or_passes_through_in_title_mode() {
        let slot = 0u8;
        let thread = (&raw const slot).cast_mut().cast::<c_void>();

        let translated = place_affinity_mask(Mode::Title, 1 << 2, |asked| {
            assert_eq!(asked, 1 << 2);
            Placed::Host(0x30)
        });
        assert_eq!(translated, Placed::Host(0x30));
        for (host_prev, expected_accepted) in [(0xffffusize, true), (0usize, false)] {
            let mut forwarded = None;
            let mut noted = None;
            let returned = apply_affinity_mask(
                thread,
                1 << 2,
                translated,
                |t, m| {
                    forwarded = Some((t, m));
                    host_prev
                },
                |_| panic!("Host translation must not query current_thread_mask"),
                |asked, host, done| noted = Some((asked, host, done)),
            );
            assert_eq!(forwarded, Some((thread, 0x30)));
            assert_eq!(noted, Some((1 << 2, Some(0x30), expected_accepted)));
            assert_eq!(returned, host_prev);
        }

        let dropped = place_affinity_mask(Mode::Title, 1 << 2, |_| Placed::Dropped);
        assert_eq!(dropped, Placed::Dropped);
        let mut noted = None;
        let returned = apply_affinity_mask(
            thread,
            1 << 2,
            dropped,
            |_, _| panic!("Dropped must not call host SetThreadAffinityMask"),
            |t| {
                assert_eq!(t, thread);
                0x0fff
            },
            |asked, host, done| noted = Some((asked, host, done)),
        );
        assert_eq!(noted, Some((1 << 2, None, true)));
        assert_eq!(returned, 0x0fff);

        let all_host = 1usize << CONSOLE_PROCESSORS;
        let as_it_is = place_affinity_mask(Mode::Title, all_host, placed);
        assert_eq!(as_it_is, Placed::AsItIs);
        let mut forwarded = None;
        let returned = apply_affinity_mask(
            thread,
            all_host,
            as_it_is,
            |t, m| {
                forwarded = Some((t, m));
                0xffff
            },
            |_| panic!("AsItIs must not query current_thread_mask"),
            |_, _, _| panic!("AsItIs must not log via said"),
        );
        assert_eq!(forwarded, Some((thread, all_host)));
        assert_eq!(returned, 0xffff);
    }

    #[test]
    fn current_thread_mask_reports_live_non_zero_affinity_and_rejects_null() {
        assert_ne!(current_thread_mask(current_thread()), 0);
        assert_eq!(current_thread_mask(std::ptr::null_mut()), 0);
    }
}
