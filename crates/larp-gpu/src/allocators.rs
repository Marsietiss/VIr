//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and returned to the
//! thread that created it (or dropped if that thread has ended). Keeping
//! reset allocators affine to their thread prevents a thread that records
//! dozens of lists a frame from rotating its allocators into lighter
//! threads' pools and inflating every pool's command-buffer high-water
//! mark. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: for direct lists, for the copy queue's, and for the lists of a
/// compute queue of the host's (`crate::queues::async_compute`).
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] =
    [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_COMPUTE];

/// The list type of allocator kind `kind`: the copy queue's lists are direct ones while it is the graphics
/// queue itself (`LARP_COPY_ON_GRAPHICS`, `crate::donorsw`).
fn list_type(kind: usize) -> D3D12_COMMAND_LIST_TYPE {
    if kind == COPY && crate::donorsw::copy_on_graphics() { crate::donorsw::copy_list_type(true) } else { KINDS[kind] }
}

/// One thread's reset-and-free allocators, by kind (LIFO for hot reuse).
struct Home<T> {
    by_kind: Mutex<[Vec<T>; 3]>,
}

impl<T> Home<T> {
    fn new() -> Self {
        Self { by_kind: Mutex::new([Vec::new(), Vec::new(), Vec::new()]) }
    }

    fn push(&self, kind: usize, item: T, free_count: &AtomicUsize) {
        self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].push(item);
        free_count.fetch_add(1, Relaxed);
    }

    fn pop(&self, kind: usize, free_count: &AtomicUsize) -> Option<T> {
        let item = self.by_kind.lock().unwrap_or_else(|e| e.into_inner())[kind].pop();
        if item.is_some() {
            free_count.fetch_sub(1, Relaxed);
        }
        item
    }

    fn drain_all(&self, free_count: &AtomicUsize) -> Vec<T> {
        let mut by_kind = self.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut drained = Vec::with_capacity(by_kind.iter().map(Vec::len).sum());
        for q in &mut *by_kind {
            free_count.fetch_sub(q.len(), Relaxed);
            drained.append(q);
        }
        drained
    }
}

/// Reset allocators currently held across all threads' [`Home`] pools.
static FREE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// LARP-RAM-CUT-1 (D87): an allocator's memory is the largest set of lists
/// it ever held (module text: reused, not given back, at its reset); the
/// 12-11 ram-cap walk named 238 MB of the "D3D12Core mapped" row made by
/// `allocators::open` < `HostList::open_side`. Two launch switches, off
/// (unset or 0) = the old path:
/// - `LARP_RAM_ALLOC_IDLE=<frames>`: a reset allocator that waited in its
///   thread's pool that many frames with no list opened on it is released
///   (made again when a thread needs one more);
/// - `LARP_RAM_ALLOC_RENEW=<frames>`: an allocator made that many frames ago
///   is released at its reset instead of returned, so the high-water mark
///   of one heavy frame (a world load) does not stay for the whole run.
fn frames_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

fn idle_frames() -> u64 {
    in_force(idle_at_launch(), IDLE_LIVE.load(Relaxed))
}

fn idle_at_launch() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| frames_of(std::env::var("LARP_RAM_ALLOC_IDLE").ok().as_deref()))
}

/// Control port `alloc_idle`: frames, 0 for the launch value.
static IDLE_LIVE: AtomicU64 = AtomicU64::new(0);

/// The limit in force: the live one, if the launch had the switch on (the pools are only
/// registered for the sweep then).
fn in_force(launch: u64, live: u64) -> u64 {
    if launch == 0 || live == 0 { launch } else { live }
}

/// The control port's `alloc_idle` (frames; 0: back to the launch value), for one-launch
/// rotation benches; the frames before. Needs a launch with `LARP_RAM_ALLOC_IDLE` set.
pub fn set_idle_live(frames: u64) -> Result<u64, String> {
    if idle_at_launch() == 0 {
        return Err("alloc_idle: launch with LARP_RAM_ALLOC_IDLE=<frames> first".into());
    }
    let was = idle_frames();
    IDLE_LIVE.store(frames, Relaxed);
    Ok(was)
}

fn renew_frames() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| frames_of(std::env::var("LARP_RAM_ALLOC_RENEW").ok().as_deref()))
}

/// Whether an allocator last used in `last` (made in `born`) goes at frame
/// `now`: idle past `idle` frames, or older than `renew` frames (0: never).
fn goes(now: u64, last: u64, born: u64, idle: u64, renew: u64) -> (bool, bool) {
    (idle != 0 && now.saturating_sub(last) >= idle, renew != 0 && now.saturating_sub(born) >= renew)
}

/// Every thread's pool, for [`release_idle`] from the report (a thread that
/// stopped recording, a world load's, frees nothing that would sweep its
/// own pool). Registered only with `LARP_RAM_ALLOC_IDLE` set.
static HOMES: Mutex<Vec<Weak<Home<Arc<Pooled>>>>> = Mutex::new(Vec::new());

/// Releases the reset allocators of `home` unused for `idle` frames (both
/// kinds), after the pool's lock.
fn release_idle(home: &Home<Arc<Pooled>>, now: u64, idle: u64) {
    let gone: Vec<Arc<Pooled>> = {
        let mut by_kind = home.by_kind.lock().unwrap_or_else(|e| e.into_inner());
        let mut old = Vec::new();
        for q in by_kind.iter_mut() {
            let (out, kept): (Vec<_>, Vec<_>) = q.drain(..).partition(|p| goes(now, lock(p).frame, p.born, idle, 0).0);
            *q = kept;
            old.extend(out);
        }
        old
    };
    FREE_COUNT.fetch_sub(gone.len(), Relaxed);
    RAM_GONE[0].fetch_add(gone.len() as u64, Relaxed);
    drop(gone);
}

/// [`release_idle`] over every thread's pool (from [`log`]).
fn release_idle_everywhere() {
    let idle = idle_frames();
    if idle == 0 {
        return;
    }
    let now = crate::queue::presented();
    let homes: Vec<Arc<Home<Arc<Pooled>>>> = {
        let mut h = HOMES.lock().unwrap_or_else(|e| e.into_inner());
        h.retain(|w| w.strong_count() != 0);
        h.iter().filter_map(Weak::upgrade).collect()
    };
    for home in homes {
        release_idle(&home, now, idle);
    }
}

/// Allocators released by the two switches since the start: idle, renewed.
static RAM_GONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the RAM count's line: allocators alive, reset and free, released as
/// idle, released as renewed (since the start).
pub(crate) fn ram_counts() -> [u64; 4] {
    [
        COUNTS[ALIVE].load(Relaxed),
        FREE_COUNT.load(Relaxed) as u64,
        RAM_GONE[0].load(Relaxed),
        RAM_GONE[1].load(Relaxed),
    ]
}

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    home: Weak<Home<Arc<Pooled>>>,
    state: Mutex<State>,
    /// The frame it was made in (`LARP_RAM_ALLOC_RENEW`).
    born: u64,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// One of those lists is recording.
    recording: bool,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Resets an allocator no lease and no thread holds and returns it to its
/// owning thread's [`Home`] pool, or drops it if that thread has ended.
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    let Some(home) = pooled.home.upgrade() else {
        return;
    };
    let (idle, renew) = (idle_frames(), renew_frames());
    if idle != 0 || renew != 0 {
        let now = crate::queue::presented();
        // Renewed: released, not reset (no lease, no thread holds it, no
        // list the card may run is on it, as for a reset).
        if goes(now, now, pooled.born, 0, renew).1 {
            RAM_GONE[1].fetch_add(1, Relaxed);
            let _zone = larp_tracy::zone!("allocator: renewed (released)");
            drop(pooled);
            return;
        }
        if idle != 0 {
            let _zone = larp_tracy::zone!("allocator: idle ones released");
            release_idle(&home, now, idle);
        }
    }
    let _zone = larp_tracy::zone!("allocator: host Reset");
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    let reset = crate::slowcalls::named("command allocator Reset", String::new, || unsafe { pooled.allocator.Reset() });
    if let Err(e) = reset {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    home.push(kind, pooled, &FREE_COUNT);
}

/// A thread's allocators for the frame, by kind, and its affine free pool.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
    home: Option<Arc<Home<Arc<Pooled>>>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::{COPY, DIRECT, Home, drain_preserving_capacity};

    /// LARP-RAM-CUT-1 (D87): both switches off unless set; set, an idle or
    /// old allocator goes and a recently used young one stays (must-fail
    /// half).
    #[test]
    fn idle_and_renew_release_only_when_set() {
        use super::{frames_of, goes};
        assert_eq!(frames_of(None), 0);
        assert_eq!(frames_of(Some("x")), 0);
        assert_eq!(frames_of(Some("600")), 600);
        // Live: only over a launch that had it on; 0 is the launch value again.
        assert_eq!(super::in_force(0, 60), 0);
        assert_eq!(super::in_force(300, 60), 60);
        assert_eq!(super::in_force(300, 0), 300);
        // Off: nothing goes, however old.
        assert_eq!(goes(10_000, 0, 0, 0, 0), (false, false));
        // Idle 300: unused 300 frames goes, used last frame stays.
        assert_eq!(goes(1000, 700, 0, 300, 0), (true, false));
        assert_eq!(goes(1000, 999, 0, 300, 0), (false, false));
        // Renew 600: made 600 frames ago goes, made 10 ago stays.
        assert_eq!(goes(1000, 1000, 400, 0, 600), (false, true));
        assert_eq!(goes(1000, 1000, 990, 0, 600), (false, false));
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }

    #[test]
    fn home_keeps_allocators_affine_per_thread_and_tracks_free_count() {
        let free_count = AtomicUsize::new(0);
        let heavy = Arc::new(Home::new());
        let light = Arc::new(Home::new());

        heavy.push(DIRECT, "heavy-1", &free_count);
        heavy.push(DIRECT, "heavy-2", &free_count);
        light.push(DIRECT, "light-1", &free_count);
        light.push(COPY, "light-copy", &free_count);
        assert_eq!(free_count.load(Relaxed), 4);

        assert_eq!(light.pop(DIRECT, &free_count), Some("light-1"));
        assert_eq!(light.pop(DIRECT, &free_count), None);
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-2"));
        assert_eq!(heavy.pop(DIRECT, &free_count), Some("heavy-1"));
        assert_eq!(light.pop(COPY, &free_count), Some("light-copy"));
        assert_eq!(free_count.load(Relaxed), 0);
    }

    #[test]
    fn dropping_home_drains_buffered_items_and_invalidates_weak_return() {
        let free_count = AtomicUsize::new(0);
        let home = Arc::new(Home::new());
        let weak = Arc::downgrade(&home);

        home.push(DIRECT, 10u32, &free_count);
        home.push(COPY, 20u32, &free_count);
        assert_eq!(free_count.load(Relaxed), 2);

        let drained = home.drain_all(&free_count);
        assert_eq!(drained, [10, 20]);
        assert_eq!(free_count.load(Relaxed), 0);

        drop(home);
        assert!(weak.upgrade().is_none());
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
        if let Some(home) = self.home.take() {
            drop(home.drain_all(&FREE_COUNT));
        }
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const {
        RefCell::new(Taken { frame: 0, by_kind: [Vec::new(), Vec::new(), Vec::new()], home: None })
    };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().find(|p| claim(p, frame)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let home = taken
                        .home
                        .get_or_insert_with(|| {
                            let home = Arc::new(Home::new());
                            if idle_frames() != 0 {
                                HOMES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&home));
                            }
                            home
                        })
                        .clone();
                    let p = take(kind, true, Some(&home))?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false, None)?;
            claim(&p, frame);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept in this thread's [`Home`] pool or made,
/// taken by a thread (`taken`) or by one list alone.
fn take(kind: usize, taken: bool, home: Option<&Arc<Home<Arc<Pooled>>>>) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.and_then(|h| h.pop(kind, &FREE_COUNT));
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator =
                crate::slowcalls::named("CreateCommandAllocator", String::new, || unsafe { host.device.CreateCommandAllocator(list_type(kind)) })?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                home: home.map(Arc::downgrade).unwrap_or_default(),
                state: Mutex::default(),
                born: crate::queue::presented(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| {
        crate::slowcalls::named("command list Reset", String::new, || unsafe { list.Reset(allocator, None) })
    })
    .map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    let made: windows::core::Result<(Lease, ID3D12GraphicsCommandList)> =
        open_with(kind, |allocator| {
            crate::slowcalls::named("CreateCommandList", String::new, || unsafe { device.CreateCommandList(0, list_type(kind), allocator, None) })
        });
    // LARP_CPU_HELP_CARD: the lists' writing methods are watched (once).
    if let Ok((_, list)) = &made {
        crate::cpuhelp::seal_list(list);
    }
    made
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    let list: ID3D12GraphicsCommandList =
        unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, list_type(kind), D3D12_COMMAND_LIST_FLAG_NONE) }?;
    crate::cpuhelp::seal_list(&list);
    Ok(list)
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); and allocators alive.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): untouched host lists skipped without
/// submission (`crate::host::HostList::untouched`: no draw, dispatch, copy,
/// clear, texture state, barrier, or bottom-of-pipe write).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// An untouched host list with no work was skipped without submission (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn skipped_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    release_idle_everywhere();
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = FREE_COUNT.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists skipped as untouched (no work or barriers) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free; host lists not sent as they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        skipped as f64 / frames,
    );
    crate::emptylists::log(frames);
}
