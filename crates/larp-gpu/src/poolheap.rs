//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share bytes of a physical page
//! ([`sharing`]): two that lie side by side inside one page (the console
//! places a small texture on 4 KiB, a page is 64 KiB) share none, the title
//! may use both at once, and they stay apart. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so the heap of a layout
//! the title has replaced goes with the last resource in it. The title
//! normally releases its members before it places the pool again, but a view slot
//! keeps what it shows until something looks at the slot, and the title need
//! not write it again: so a replaced layout is kept here ([`Replaced`]) while
//! a submission has the slots that still show a resource in its heaps made
//! again from their records (`crate::host` `let_replaced_pools_go`), and
//! until nothing is placed in them. A recorded list can keep a host copy
//! long after the title released every member, so residency is given back
//! before the heap goes ([`Evicted`]), once no submission sent from then on
//! should read it. A layout no title object outlived is evicted at its
//! replacement: the look due at once makes its slots again before the next
//! submission is sent. One a title object outlived is evicted only after a
//! look begun after the release of the last of them, as a look keeps the
//! slot of an object that lives, and after the submission that look was
//! made for ([`Eviction`]). Not covered: a list recorded before that
//! release and sent after the eviction can still name a resource in the
//! heap; its host copy is alive, but not resident.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`). Where that hangs on what the members
//! come to (`crate::cardmem::share_pool_of`), it is decided for a whole
//! placement at the first host copy asked for in it, so no member of it is
//! made one way and the next another; with room, nothing else here is used.
//!
//! The memory of a texture taken into use holds what the member before it
//! left: `crate::barriers` gives it zeros where the title's shaders may read
//! it unwritten.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) and the card's figures' (`crate::cardmem`) are taken,
//! and `larp_hle`'s table of pages is asked without waiting for it. A place
//! is fixed per member and nothing is reserved by asking: a copy made and
//! let go unused (another thread's was stored first) leaves nothing behind.
//! A submission takes it for its look at the replaced layouts with only its
//! own lock held, and never while it looks at or makes slots.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2, ID3D12Heap,
    ID3D12Pageable, ID3D12Resource,
};

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
#[derive(Clone)]
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
}

/// Share the layout's one COM reference with retirement so that [`left`]
/// does not count the retirement itself as a placed resource.
type Heaps = Arc<[ID3D12Heap]>;

/// A layout the title replaced: it placed the pool again, or freed the
/// reservation. Nothing is placed in its heaps any more.
struct Replaced {
    placement: u64,
    /// Held here so that a resource placed in one is known by it
    /// ([`heap_of`]): no other heap has its address meanwhile.
    heaps: Heaps,
    /// The view slots that let go of a resource in them, the looks made
    /// for such slots, and when the next is due (`crate::host::now_ms`;
    /// `u64::MAX`: none).
    slots: usize,
    looks: u64,
    due: u64,
    eviction: Eviction,
}

/// When a replaced layout's heaps are handed to retirement for eviction
/// ([`Evicted`]). A view slot goes on showing a resource of the layout
/// until a look makes the slot again (`crate::host`
/// `let_replaced_pools_go`), and a look keeps the slot of a title object
/// that lives: so the heaps of a layout a title object outlived go only
/// after a look begun after the release of the last of them.
enum Eviction {
    /// Handed to retirement.
    Handed,
    /// These title objects of the layout live ([`State::objects`]' keys).
    Owners(HashSet<usize>),
    /// The last of them was released: the next look begun hands the heaps
    /// to retirement when it ends.
    Released,
    /// A look began after the last release: it hands the heaps to
    /// retirement when it ends.
    Looking,
}

/// A replaced layout's end here ([`State::ended`], [`State::looked`]).
struct Ended {
    layout: Replaced,
    /// How many resources are still placed in its heaps.
    left: usize,
}

/// What a look at the slots of replaced layouts ends with
/// ([`State::looked`]).
struct Looked {
    /// The layouts let go of.
    ended: Vec<Ended>,
    /// The heaps to hand to retirement for eviction.
    evict: Vec<Heaps>,
}

/// The looks made for the slots of a replaced layout, the second this long
/// after the first and each later one that much longer after the one before:
/// the last is 45 seconds after the first. While a title object of the
/// layout lives, none is made after the last; its release brings one more.
const LOOKS: u64 = 10;
const LOOK_AGAIN_MS: u64 = 1000;

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    /// Unlike `members`, retain every object at an address until its own
    /// release, with the placement in which it was registered.
    objects: HashMap<usize, (usize, u64)>,
    layouts: Vec<Layout>,
    replaced: Vec<Replaced>,
    /// Reservations (with their placement) whose members each have memory
    /// of their own: no heap could be made, or the card has room. Not tried
    /// again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

impl State {
    /// The layouts of placements before `placement`, and of reservations
    /// not in `live`, are replaced. Return the heaps of those no title
    /// object outlived, ready for retirement: the look due at once makes
    /// their slots again before the next submission is sent.
    fn replace(&mut self, placement: u64, live: &[(usize, usize)]) -> Vec<Heaps> {
        let mut due = Vec::new();
        for l in self.layouts.extract_if(.., |l| l.placement < placement || !live.contains(&l.range)) {
            let owners: HashSet<_> = self
                .objects
                .iter()
                .filter_map(|(&object, &(address, since))| {
                    (since <= l.placement && l.places.contains_key(&address)).then_some(object)
                })
                .collect();
            let heaps: Heaps = l.heaps.into();
            let eviction = if owners.is_empty() {
                due.push(heaps.clone());
                Eviction::Handed
            } else {
                Eviction::Owners(owners)
            };
            self.replaced.push(Replaced { placement: l.placement, heaps, slots: 0, looks: 0, due: 0, eviction });
        }
        due
    }

    /// `object` at `address` ended. A layout it was the last live title
    /// object of is due a look at once; its heaps go after that look
    /// ([`Eviction::Released`]), not here. Whether a look became due.
    fn gone(&mut self, object: usize, address: usize) -> bool {
        if self.members.get(&address).is_some_and(|m| m.object == object) {
            self.members.remove(&address);
        }
        if self.objects.remove(&object).is_none() {
            return false;
        }
        let mut due = false;
        for r in &mut self.replaced {
            if let Eviction::Owners(owners) = &mut r.eviction
                && owners.remove(&object)
                && owners.is_empty()
            {
                r.eviction = Eviction::Released;
                r.due = 0;
                due = true;
            }
        }
        due
    }

    /// Takes the replaced layouts with nothing placed in their heaps
    /// (`left`: how many resources are). A member need not have made a host
    /// copy: one that lives does not keep empty heaps.
    fn ended(&mut self, left: impl Fn(&Replaced) -> usize) -> Vec<Ended> {
        self.replaced.extract_if(.., |r| left(r) == 0).map(|layout| Ended { layout, left: 0 }).collect()
    }

    /// A look at the slots of the replaced layouts due at time `now` begins:
    /// their heaps, by address. It follows every release already made
    /// ([`Eviction::Looking`]).
    fn due(&mut self, now: u64) -> Vec<usize> {
        let mut heaps = Vec::new();
        for r in self.replaced.iter_mut().filter(|r| r.due <= now) {
            if matches!(r.eviction, Eviction::Released) {
                r.eviction = Eviction::Looking;
            }
            heaps.extend(r.heaps.iter().map(raw));
        }
        heaps
    }

    /// The slots of replaced layouts were looked for at time `now`, and
    /// `slots` of them let go of resources in a layout's heaps (`None`: that
    /// layout was not looked for). Hands the heaps of the layouts whose look
    /// began after their last title object's release to retirement; takes
    /// the layouts with nothing placed in their heaps now, and those looked
    /// for [`LOOKS`] times that no title object of theirs keeps.
    fn looked(
        &mut self,
        now: u64,
        slots: impl Fn(&Replaced) -> Option<usize>,
        left: impl Fn(&Replaced) -> usize,
    ) -> Looked {
        let mut evict = Vec::new();
        for r in &mut self.replaced {
            let Some(slots) = slots(r) else { continue };
            r.slots += slots;
            r.looks += 1;
            r.due = now + LOOK_AGAIN_MS * r.looks;
            match r.eviction {
                Eviction::Looking => {
                    evict.push(r.heaps.clone());
                    r.eviction = Eviction::Handed;
                }
                // Released while this look went on, which began before it
                // and kept its slots: the next is due at once.
                Eviction::Released => r.due = 0,
                // Looked at again only once the last of them is released.
                Eviction::Owners(_) if r.looks >= LOOKS => r.due = u64::MAX,
                Eviction::Owners(_) | Eviction::Handed => {}
            }
        }
        let mut ended = self.ended(&left);
        ended.extend(
            self.replaced
                .extract_if(.., |r| r.looks >= LOOKS && matches!(r.eviction, Eviction::Handed))
                .map(|layout| Ended { left: left(&layout), layout }),
        );
        Looked { ended, evict }
    }

    /// Tells [`replaced_due`] what there is to look at.
    fn publish(&self) {
        OLDEST.store(self.layouts.iter().map(|l| l.placement).min().unwrap_or(u64::MAX), Relaxed);
        DUE.store(self.replaced.iter().map(|r| r.due).min().unwrap_or(u64::MAX), Relaxed);
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The earliest placement a layout stands for, and when the next look for
/// the slots of a replaced one is due (`u64::MAX`: none): what
/// [`replaced_due`] goes by without the lock.
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);
static DUE: AtomicU64 = AtomicU64::new(u64::MAX);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
/// Of [`LATE`]: at an address no title object has now (a buffer's copy of a part of a member).
const NO_MEMBER: usize = 8;
/// Replaced layouts whose heaps were evicted, and evictions skipped or failed ([`Evicted`]).
const EVICTED: usize = 9;
const NOT_EVICTED: usize = 10;
const COUNTS: usize = 11;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// The bytes on the host of the copies [`LATE`], [`UNLIKE`] and [`NO_MEMBER`] count: what is not shared.
static MISSED_BYTES: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Why [`place`] gave no place where the pool shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    /// Not in the pool, or the pool does not share: nothing counted here.
    None,
    Late,
    NoMember,
    Unlike,
}
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    s.objects.insert(object, (address, crate::regions::pool_placements()));
    s.members.insert(address, Member { object, end, desc, casts });
}

#[cfg(test)]
thread_local! {
    /// Run with [`gone`]'s arguments as it is entered, before anything can
    /// return early: tests of when a release reaches the pool.
    pub(crate) static ON_GONE: std::cell::RefCell<Option<Box<dyn FnMut(usize, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

/// `object` at `address` ended. The heaps of a layout it outlived go after
/// the next look at the slots ([`replaced_due`]), not here: a slot may
/// still show it.
pub(crate) fn gone(object: usize, address: usize) {
    #[cfg(test)]
    ON_GONE.with_borrow_mut(|probe| {
        if let Some(probe) = probe {
            probe(object, address);
        }
    });
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.gone(object, address) {
        s.publish();
    }
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    match &found {
        Ok(_) => {
            COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
        }
        &Err(miss) if miss != Miss::None => missed(miss, || {
            // SAFETY: a plain query on a live device (not under the pool's lock).
            crate::host::host().map_or(0, |h| unsafe { h.device.GetResourceAllocationInfo(0, &[*desc]) }.SizeInBytes)
        }),
        Err(_) => {}
    }
    found.ok()
}

/// Counts a copy the pool shares no memory with, and its bytes.
fn missed(miss: Miss, bytes: impl FnOnce() -> u64) {
    let at = match miss {
        Miss::None => return,
        Miss::Late => LATE,
        Miss::NoMember => NO_MEMBER,
        Miss::Unlike => UNLIKE,
    };
    COUNT[at].fetch_add(1, Relaxed);
    if at == NO_MEMBER {
        COUNT[LATE].fetch_add(1, Relaxed);
    }
    let b = bytes();
    if b != u64::MAX {
        MISSED_BYTES[at].fetch_add(b, Relaxed);
    }
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, &buffer_desc(size));
    match found {
        Ok(_) => {
            COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
        }
        Err(miss) => missed(miss, || size),
    }
    found.ok()
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// The private data under which a placed resource holds its heap ([`hold`]).
// {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);

/// Whether host resource `resource` was placed in a pool's heap ([`hold`]):
/// its memory is other members' too, so what it held before the title took
/// it into use again is not what it was left with.
pub(crate) fn pooled(resource: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: a plain query on a live object; no data is asked for, only its size.
    let asked = unsafe { resource.GetPrivateData(&KEY, &mut size, None) };
    held(&asked, size)
}

/// The address of the heap `resource` was made to hold ([`hold`]), if any:
/// to compare with heaps held meanwhile ([`replaced_due`]).
pub(crate) fn heap_of(resource: &ID3D12Resource) -> Option<usize> {
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut size = size_of_val(&raw) as u32;
    // SAFETY: a plain query on a live object, into a place of the size given
    // for the one pointer `hold` keeps there.
    unsafe { resource.GetPrivateData(&KEY, &mut size, Some((&raw mut raw).cast())) }.ok()?;
    if raw.is_null() {
        return None;
    }
    // SAFETY: the host took a reference for the caller with the pointer it
    // gave; it ends here.
    drop(unsafe { <ID3D12Heap as windows::core::Interface>::from_raw(raw) });
    Some(raw as usize)
}

/// The heaps, by address, of the layouts the title has replaced whose slots
/// are to be looked for at time `now` ([`Replaced`]); `None`, at the cost of
/// three loads, while there are none. They stay until [`replaced_looked`]:
/// both are called under the submission lock alone.
pub(crate) fn replaced_due(now: u64) -> Option<Vec<usize>> {
    // A placement of the pool is seen here before anything is placed in it:
    // the old heaps can go before the new ones are made.
    let placement = crate::regions::pool_placements();
    if OLDEST.load(Relaxed) >= placement && DUE.load(Relaxed) > now {
        return None;
    }
    let (due, ended, heaps) = {
        let mut g = state();
        let s = g.as_mut()?;
        let due = s.replace(placement, &crate::regions::pool_ranges());
        let ended = s.ended(left);
        let heaps = s.due(now);
        s.publish();
        (due, ended, heaps)
    };
    retire(due);
    ended.into_iter().for_each(Ended::say);
    (!heaps.is_empty()).then_some(heaps)
}

/// The slots that showed resources in `heaps` ([`replaced_due`]'s at `now`)
/// were looked for, and as many as `slots` has for each let go of them. A
/// layout a title object outlived has its heaps handed to retirement here,
/// by the first look begun after the release of the last of them, so after
/// the submission this look is made for. A layout's heaps are let go here
/// with the last resource in them, or after [`LOOKS`] looks: what is placed
/// in them then holds them, as before.
pub(crate) fn replaced_looked(now: u64, heaps: &[usize], slots: &[usize]) {
    let of = |r: &Replaced| {
        let theirs = |heap: usize| r.heaps.iter().any(|own| raw(own) == heap);
        heaps.iter().zip(slots).filter(|&(&heap, _)| theirs(heap)).map(|(_, &n)| n).reduce(|a, b| a + b)
    };
    let Looked { ended, evict } = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let looked = s.looked(now, of, left);
        s.publish();
        looked
    };
    retire(evict);
    ended.into_iter().for_each(Ended::say);
}

fn raw(heap: &ID3D12Heap) -> usize {
    windows::core::Interface::as_raw(heap) as usize
}

/// `LARP_POOL_EVICT` (upstream #197 and #565, off unless `1`): a replaced
/// pool's heaps are evicted once nothing should read them, though a recorded
/// list still holds a resource in them. Off: they go with their last resource.
fn evicts() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_POOL_EVICT"))
}

fn retire(due: Vec<Heaps>) {
    retire_if(!due.is_empty() && evicts(), due);
}

fn retire_if(on: bool, due: Vec<Heaps>) {
    if !on {
        return;
    }
    for heaps in due {
        #[cfg(test)]
        HANDED.fetch_add(1, Relaxed);
        crate::host::retire(Evicted(heaps));
    }
}

/// Layouts' heaps handed to retirement for eviction, counted as they are
/// handed (the driver call comes later, on the worker).
#[cfg(test)]
static HANDED: AtomicU64 = AtomicU64::new(0);

/// Since the start: the layouts whose heaps were handed to retirement for
/// eviction, and those the driver evicted.
#[cfg(test)]
pub(crate) fn evictions() -> (u64, u64) {
    (HANDED.load(Relaxed), COUNT[EVICTED].load(Relaxed))
}

/// Dropped after the last submission that could use these heaps. An idle
/// retire can drop inline under a texture lock, and synchronous completion
/// under the submission lock. Only the worker makes the driver call.
struct Evicted(Heaps);

impl Drop for Evicted {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        // (A channel and a thread of its own: a replaced pool is rare.)
        static WORKER: OnceLock<Option<std::sync::mpsc::Sender<Heaps>>> = OnceLock::new();
        let worker = WORKER.get_or_init(|| {
            let (send, queue) = std::sync::mpsc::channel::<Heaps>();
            let run = move || queue.into_iter().for_each(|heaps| evict_on_host(&heaps));
            std::thread::Builder::new().name("larp-pool-evict".into()).spawn(run).ok().map(|_| send)
        });
        if !worker.as_ref().is_some_and(|q| q.send(self.0.clone()).is_ok()) {
            COUNT[NOT_EVICTED].fetch_add(1, Relaxed);
        }
    }
}

fn evict_on_host(heaps: &Heaps) {
    let Some(host) = crate::host::host_if_initialized() else { return };
    let bytes: u64 = heaps.iter().map(size_of_heap).sum();
    if evict(heaps, |heaps| {
        let pageables: Vec<_> = heaps.iter().cloned().map(|h| Some(ID3D12Pageable::from(h))).collect();
        // SAFETY: the host created these heaps, held through the call, so
        // the call itself is sound. GPU work that reads a resource in them
        // after this is not, and of that only part is ruled out (module
        // docs): the layout was replaced; no title object of it lives, or
        // none did at the replacement; a look begun after that ran over the
        // slots that showed a resource in them; and host::retire waited out
        // the submissions running or being prepared then. A list recorded
        // before the last release and sent after this call can still name
        // such a resource: the switch starts off.
        unsafe { host.device.Evict(&pageables) }
    }) {
        COUNT[EVICTED].fetch_add(1, Relaxed);
        tracing::info!("alias pool: ACTED: a replaced pool's heaps left the card, {} MB (LARP_POOL_EVICT)", bytes >> 20);
    }
}

fn size_of_heap(heap: &ID3D12Heap) -> u64 {
    // SAFETY: a plain query on a live heap.
    unsafe { heap.GetDesc() }.SizeInBytes
}

fn evict<T>(heaps: &[T], driver: impl FnOnce(&[T]) -> windows::core::Result<()>) -> bool {
    if heaps.is_empty() {
        return false;
    }
    if let Err(e) = driver(heaps) {
        COUNT[NOT_EVICTED].fetch_add(1, Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(error = %e, "alias pool: Evict failed, leaving the heaps to their last resource (said once)"));
        return false;
    }
    true
}

/// How many resources are placed in the heaps of `layout`: each holds its
/// heap once ([`hold`]), beside the reference the layout has. (A heap
/// [`place`] gave for a resource not made yet counts as one too.)
fn left(layout: &Replaced) -> usize {
    layout.heaps.iter().map(|heap| crate::host::references(heap).saturating_sub(1) as usize).sum()
}

impl Ended {
    /// Lets the layout's heaps go and says so: the line that tells whether
    /// view slots were what kept them.
    fn say(self) {
        let Replaced { placement, heaps, slots, looks, .. } = self.layout;
        // SAFETY: plain queries of live heaps.
        let bytes: u64 = heaps.iter().map(|heap| unsafe { heap.GetDesc() }.SizeInBytes).sum();
        drop(heaps);
        tracing::info!(
            "alias pool: the title replaced its placement {placement}, {} MB shared: {slots} view slots let go of what they \
             showed there in {looks} look(s), {} resources are still placed in it: {}",
            bytes >> 20,
            self.left,
            if self.left == 0 { "no resources left" } else { "still held, not looked at again" },
        );
    }
}

/// Whether a size query of private data ([`pooled`]) found some: the runtime
/// answers it with S_OK and the size; an answer of DXGI_ERROR_MORE_DATA (the
/// contract of a buffer too small) with a size is taken as found too, so the
/// answer does not hang on which of the two a runtime gives.
fn held(asked: &windows::core::Result<()>, size: u32) -> bool {
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_MORE_DATA;
    size != 0 && asked.as_ref().map_or_else(|e| e.code() == DXGI_ERROR_MORE_DATA, |()| true)
}

#[cfg(test)]
mod held_tests {
    use super::held;
    use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};

    /// A size query that found data says so by either answer, with a size; none
    /// found (DXGI_ERROR_NOT_FOUND, or no size) is not held.
    #[test]
    fn found_by_either_answer_with_a_size() {
        assert!(held(&Ok(()), 8));
        assert!(held(&Err(DXGI_ERROR_MORE_DATA.into()), 8));
        assert!(!held(&Ok(()), 0));
        assert!(!held(&Err(DXGI_ERROR_MORE_DATA.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 8));
    }
}

#[cfg(test)]
mod replaced_tests {
    #[test]
    fn heaps_are_handed_to_retirement_only_with_the_switch_on() {
        // (No heaps in them: nothing reaches a driver.)
        let due = || vec![Heaps::from([]), Heaps::from([])];
        let before = evictions().0;
        retire_if(false, due());
        assert_eq!(evictions().0, before);
        retire_if(true, due());
        assert_eq!(evictions().0, before + 2);
    }

    use super::*;

    const POOL: (usize, usize) = (0x1000_0000, 0x2000_0000);
    const ELSEWHERE: (usize, usize) = (0x5000_0000, 0x6000_0000);

    /// A state with a layout per (range, placement); no heaps.
    fn laid_out(layouts: &[((usize, usize), u64)]) -> State {
        let layout = |&(range, placement): &_| Layout { range, placement, heaps: Vec::new(), places: HashMap::new() };
        State { layouts: layouts.iter().map(layout).collect(), ..Default::default() }
    }

    fn placements(s: &State) -> (Vec<u64>, Vec<u64>) {
        (s.layouts.iter().map(|l| l.placement).collect(), s.replaced.iter().map(|r| r.placement).collect())
    }

    fn with_owner() -> State {
        let mut s = laid_out(&[(POOL, 1)]);
        s.layouts[0].places.insert(POOL.0, Place { heap: 0, offset: 0, desc: buffer_desc(1) });
        s.objects.insert(10, (POOL.0, 1));
        s
    }

    /// Whether layout `r` waits for the look that follows its last title
    /// object's release, due at once.
    fn released(r: &Replaced) -> bool {
        matches!(r.eviction, Eviction::Released) && r.due == 0
    }

    /// A submission's look at the slots begins at `now`: the placements of
    /// the replaced layouts it looks at.
    fn begin(s: &mut State, now: u64) -> Vec<u64> {
        let placements = s.replaced.iter().filter(|r| r.due <= now).map(|r| r.placement).collect();
        s.due(now);
        placements
    }

    /// The look `begun` ends at `now`, no slot having let go and `left`
    /// resources still placed in each layout: the layouts let go, and the
    /// heaps handed to retirement for eviction.
    fn end(s: &mut State, now: u64, begun: &[u64], left: usize) -> (Vec<Ended>, Vec<Heaps>) {
        let Looked { ended, evict } = s.looked(now, |r| begun.contains(&r.placement).then_some(0), |_| left);
        (ended, evict)
    }

    /// While a title object of a replaced layout lives, its slot may show it:
    /// looks keep the heaps. Its release evicts nothing by itself; the next
    /// look, due at once, lets go of what slots still showed and only then
    /// hands the heaps to retirement, once.
    #[test]
    fn the_last_release_evicts_only_after_the_next_look() {
        let mut s = with_owner();
        assert!(s.replace(2, &[POOL]).is_empty(), "an owner lives: nothing is evicted at the replacement");
        let heaps = s.replaced[0].heaps.clone();
        let begun = begin(&mut s, 0);
        assert_eq!(begun, [1]);
        assert!(end(&mut s, 0, &begun, 1).1.is_empty(), "the owner lives");

        assert!(s.gone(10, POOL.0), "the last release makes a look due");
        assert!(released(&s.replaced[0]), "the release hands nothing over: the next look does");
        // Well before the next look the owner alone would have had.
        let now = 1;
        let begun = begin(&mut s, now);
        assert_eq!(begun, [1], "a look is due at once after the last release");
        let (ended, evicted) = end(&mut s, now, &begun, 1);
        assert!(ended.is_empty(), "a resource is still placed in it");
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &heaps));

        let now = s.replaced[0].due;
        let begun = begin(&mut s, now);
        assert_eq!(begun, [1]);
        assert!(end(&mut s, now, &begun, 1).1.is_empty(), "evicted once");
    }

    /// A look that began while the owner lived kept its slots: a release
    /// before it ends waits for the next look.
    #[test]
    fn a_release_during_a_look_evicts_after_the_next_one() {
        let mut s = with_owner();
        assert!(s.replace(2, &[POOL]).is_empty());
        let heaps = s.replaced[0].heaps.clone();
        let begun = begin(&mut s, 0);
        assert_eq!(begun, [1]);
        assert!(s.gone(10, POOL.0), "the last release makes a look due");
        assert!(end(&mut s, 0, &begun, 1).1.is_empty(), "the look began while the owner lived");
        assert!(released(&s.replaced[0]), "still waiting for a look begun after the release");

        let begun = begin(&mut s, 0);
        assert_eq!(begun, [1], "a look is still due at once");
        let evicted = end(&mut s, 0, &begun, 1).1;
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &heaps));
    }

    /// A layout no title object outlived is handed to retirement at its
    /// replacement, and no look hands it again.
    #[test]
    fn a_layout_without_owners_is_evicted_once_at_its_replacement() {
        let mut s = laid_out(&[(POOL, 1)]);
        let due = s.replace(2, &[POOL]);
        assert_eq!(due.len(), 1);
        assert!(Arc::ptr_eq(&due[0], &s.replaced[0].heaps));
        let mut now = 0;
        for _ in 0..LOOKS {
            let begun = begin(&mut s, now);
            assert_eq!(begun, [1]);
            assert!(end(&mut s, now, &begun, 1).1.is_empty());
            now = s.replaced.first().map_or(now, |r| r.due);
        }
        assert!(s.replaced.is_empty(), "let go after its last look");
    }

    #[test]
    fn only_freed_and_older_layouts_are_scheduled_once() {
        let mut s = laid_out(&[(POOL, 1), (ELSEWHERE, 2), (POOL, 2), (POOL, 3)]);
        let due = s.replace(2, &[POOL]);
        assert_eq!(placements(&s), (vec![2, 3], vec![1, 2]));
        assert_eq!(due.len(), 2);
        assert!(Arc::ptr_eq(&due[0], &s.replaced[0].heaps));
        assert!(Arc::ptr_eq(&due[1], &s.replaced[1].heaps));
        assert!(s.replace(2, &[POOL]).is_empty());
    }

    #[test]
    fn a_live_object_keeps_its_old_heap_resident_across_address_reuse() {
        let mut s = with_owner();
        s.layouts.extend(laid_out(&[(POOL, 2)]).layouts);
        s.objects.insert(11, (POOL.0, 1));
        s.objects.insert(12, (POOL.0, 2));
        assert!(s.replace(2, &[POOL]).is_empty());
        assert!(!s.gone(10, POOL.0), "object 11 of the old placement lives: no look is due");
        let begun = begin(&mut s, 0);
        assert!(end(&mut s, 0, &begun, 1).1.is_empty(), "object 11 of the old placement lives");
        assert!(s.gone(11, POOL.0), "the last of the old placement's objects makes a look due");
        let begun = begin(&mut s, 0);
        let due = end(&mut s, 0, &begun, 1).1;
        assert_eq!(due.len(), 1);
        assert!(Arc::ptr_eq(&due[0], &s.replaced[0].heaps));
        // Object 12 is of the new placement.
        assert!(!s.gone(12, POOL.0));
        assert_eq!(placements(&s), (vec![2], vec![1]));
    }

    #[test]
    fn a_member_without_a_host_copy_does_not_pin_unused_heaps() {
        let mut s = with_owner();
        assert!(s.replace(2, &[POOL]).is_empty());
        assert!(matches!(&s.replaced[0].eviction, Eviction::Owners(owners) if owners.contains(&10)));
        assert_eq!(s.ended(|_| 0).len(), 1);
        assert!(s.replaced.is_empty());
        assert!(!s.gone(10, POOL.0), "no look is due for a layout let go of");
    }

    /// After the last of its looks, a layout whose title object still lives
    /// is no longer looked at, but kept: the release brings one more look,
    /// and the heaps are evicted after it.
    #[test]
    fn a_release_after_the_last_look_evicts_after_one_more() {
        let mut s = with_owner();
        assert!(s.replace(2, &[POOL]).is_empty());
        let heaps = s.replaced[0].heaps.clone();
        let mut now = 0;
        for _ in 0..LOOKS {
            now = s.replaced[0].due;
            let begun = begin(&mut s, now);
            assert!(end(&mut s, now, &begun, 1).1.is_empty(), "the owner lives");
        }
        assert!(begin(&mut s, u64::MAX - 1).is_empty(), "no look after the last, however late");

        assert!(s.gone(10, POOL.0), "the release makes a look due again");
        assert!(released(&s.replaced[0]));
        let now = now + 1;
        let begun = begin(&mut s, now);
        assert_eq!(begun, [1], "the release brings a look");
        let (ended, evicted) = end(&mut s, now, &begun, 1);
        assert_eq!(evicted.len(), 1);
        assert!(Arc::ptr_eq(&evicted[0], &heaps));
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.layout.looks)).collect::<Vec<_>>(), [(1, LOOKS + 1)]);
        assert!(s.replaced.is_empty());
    }

    #[test]
    fn eviction_skips_empty_batches_and_tolerates_driver_failure() {
        use windows::Win32::Foundation::E_NOTIMPL;
        let mut calls = Vec::new();
        let mut driver = |heaps: &[u32]| {
            calls.push(heaps.to_vec());
            if heaps == [1, 2] { Err(E_NOTIMPL.into()) } else { Ok(()) }
        };
        assert!(!evict(&[], &mut driver));
        assert!(!evict(&[1, 2], &mut driver));
        assert!(evict(&[3], &mut driver));
        assert_eq!(calls, [vec![1, 2], vec![3]]);
    }

    /// The same range placed again replaces the layout it had; a thread
    /// that comes late with the placement before does not replace the new one.
    #[test]
    fn a_placement_of_the_same_range_replaces_the_layout_before_it() {
        let mut s = laid_out(&[(POOL, 1)]);
        s.replace(1, &[POOL]);
        assert_eq!(placements(&s), (vec![1], vec![]));
        s.replace(2, &[POOL]);
        assert_eq!(placements(&s), (vec![], vec![1]));

        let mut s = laid_out(&[(POOL, 2)]);
        s.replace(1, &[POOL]);
        assert_eq!(placements(&s), (vec![2], vec![]));
        // A reservation the title freed.
        s.replace(2, &[ELSEWHERE]);
        assert_eq!(placements(&s), (vec![], vec![2]));
    }

    /// A replaced layout stays until nothing is placed in its heaps,
    /// whatever becomes of another.
    #[test]
    fn a_replaced_layout_stays_until_nothing_is_placed_in_it() {
        let mut s = laid_out(&[(POOL, 1), (POOL, 2)]);
        s.replace(3, &[POOL]);
        let held = |r: &Replaced| if r.placement == 1 { 3 } else { 0 };
        let ended = s.ended(held);
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.left)).collect::<Vec<_>>(), [(2, 0)]);
        assert_eq!(placements(&s).1, [1]);

        // Its slots let go of two resources; the third is still there.
        assert!(s.looked(500, |_| Some(2), |_| 1).ended.is_empty());
        assert_eq!((s.replaced[0].slots, s.replaced[0].looks, s.replaced[0].due), (2, 1, 500 + LOOK_AGAIN_MS));
        let ended = s.looked(1500, |_| Some(1), |_| 0).ended;
        assert_eq!(ended.iter().map(|e| (e.left, e.layout.slots, e.layout.looks)).collect::<Vec<_>>(), [(0, 3, 2)]);
        assert_eq!(placements(&s).1, []);
    }

    /// What goes on holding a heap is looked for a number of times, ever
    /// further apart, and the layout is then let go with it; a look for
    /// another layout's slots does not count.
    #[test]
    fn looks_for_a_layout_still_in_use_end() {
        let mut s = laid_out(&[(POOL, 1), (POOL, 2)]);
        s.replace(3, &[POOL]);
        let of_first = |r: &Replaced| (r.placement == 1).then_some(0);
        let mut now = 0;
        for look in 1..LOOKS {
            assert!(s.looked(now, of_first, |_| 1).ended.is_empty(), "look {look}");
            assert_eq!(s.replaced[0].due, now + look * LOOK_AGAIN_MS);
            now = s.replaced[0].due;
        }
        assert_eq!(now, 45_000);
        let ended = s.looked(now, of_first, |_| 1).ended;
        assert_eq!(ended.iter().map(|e| (e.layout.placement, e.layout.looks, e.left)).collect::<Vec<_>>(), [(1, LOOKS, 1)]);
        assert_eq!(placements(&s).1, [2]);
        assert_eq!((s.replaced[0].looks, s.replaced[0].due), (0, 0));
    }
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Result<(ID3D12Heap, u64), Miss> {
    let range = crate::regions::pool_range_of(address).ok_or(Miss::None)?;
    if !crate::cardmem::share_pool() && !crate::cardmem::may_share_by_need() {
        return Err(Miss::None);
    }
    let placement = crate::regions::pool_placements();
    // (Upstream #527) The first question goes to the driver: not under the pool's lock.
    let one_heap = crate::host::host()
        .ok_or(Miss::None)?
        .options()
        .is_some_and(|options| options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0);
    let mut g = state();
    let s = g.as_mut().ok_or(Miss::None)?;
    let mut due = Vec::new();
    let placed = place_in(s, address, desc, range, placement, one_heap, &mut due);
    drop(g);
    retire(due);
    placed
}

fn place_in(
    s: &mut State,
    address: usize,
    desc: &D3D12_RESOURCE_DESC,
    range: (usize, usize),
    placement: u64,
    one_heap: bool,
    due: &mut Vec<Heaps>,
) -> Result<(ID3D12Heap, u64), Miss> {
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one, and of reservations the
        // title freed, are replaced: a submission has their heaps let go.
        let live = crate::regions::pool_ranges();
        *due = s.replace(placement, &live);
        s.publish();
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return Err(Miss::None);
        }
        match lay_out(&s.members, range, placement, one_heap) {
            Ok(layout) => {
                s.layouts.push(layout);
                s.publish();
            }
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return Err(Miss::None);
            }
            Err(why @ (Why::NoHeap | Why::Room)) => {
                COUNT[NO_HEAP].fetch_add(u64::from(matches!(why, Why::NoHeap)), Relaxed);
                s.refused.push((range.0, range.1, placement));
                return Err(Miss::None);
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement).ok_or(Miss::None)?;
    let Some(place) = layout.places.get(&address) else {
        return Err(if s.members.contains_key(&address) { Miss::Late } else { Miss::NoMember });
    };
    if !same(&place.desc, desc) {
        return Err(Miss::Unlike);
    }
    Ok((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
    /// The card has room for a host copy each.
    Room,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// A member as laid out: its size and alignment on the host, and the heap it goes in.
#[derive(Clone, Copy)]
struct One {
    address: usize,
    desc: D3D12_RESOURCE_DESC,
    size: u64,
    alignment: u64,
    heap: usize,
}

/// The bytes of one physical page that a member's title memory lies on: the page, and from where to
/// where in it.
type Part = ([usize; 2], usize, usize);

/// Of a member at `[address, end)`, what lies on the address page at `at` (64 KiB, with physical page
/// `page` under it).
fn part(address: usize, end: usize, at: usize, page: [usize; 2]) -> Part {
    (page, address.max(at) - at, end.min(at + PAGE).saturating_sub(at))
}

/// The parts of a member at `[address, end)`: of each address page under it that shows a physical
/// page (`pages`, in address order).
fn parts_of(address: usize, end: usize, pages: &[(usize, [usize; 2])]) -> Vec<Part> {
    let first = pages.partition_point(|p| p.0 < address & !(PAGE - 1));
    pages[first..].iter().take_while(|p| p.0 < end).map(|&(at, page)| part(address, end, at, page)).collect()
}

/// Which members share bytes of a physical page, by each one's parts; and which have a physical page
/// under both, bytes in common or not (the rule before, kept for what the difference costs).
///
/// Two members share where one physical page is under both and their bytes of it overlap: the title
/// then uses one or the other. Two that lie on one page side by side (one ends inside an address page
/// and the next starts in it, or each has its own part of a page mapped twice) are not kept apart by
/// the title: it may use both in the same pass. Laid over each other on the host, each would write
/// the other's bytes while both are in use.
fn sharing(parts: &[Vec<Part>]) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let mut by_page: HashMap<[usize; 2], Vec<(usize, usize, usize)>> = HashMap::new();
    for (i, of) in parts.iter().enumerate() {
        for &(page, from, to) in of {
            by_page.entry(page).or_default().push((i, from, to));
        }
    }
    let n = parts.len();
    let mut shares: Vec<Vec<bool>> = vec![vec![false; n]; n];
    let mut on_page: Vec<Vec<bool>> = vec![vec![false; n]; n];
    for there in by_page.values() {
        for &(i, from, to) in there {
            for &(j, other_from, other_to) in there {
                if i == j {
                    continue;
                }
                on_page[i][j] = true;
                if from < other_to && other_from < to {
                    shares[i][j] = true;
                }
            }
        }
    }
    (shares, on_page)
}

/// The pairs of members that lie on one physical page side by side: a page under both (`on_page`) and
/// no byte of one in common (`shares`).
fn beside(shares: &[Vec<bool>], on_page: &[Vec<bool>]) -> usize {
    let n = shares.len();
    (0..n).map(|i| (i + 1..n).filter(|&j| on_page[i][j] && !shares[i][j]).count()).sum::<usize>()
}

/// The members of reservation `range` with pages under them (`pages`, in address order), as the host
/// makes them, and [`sharing`]'s two tables of them; `one_heap`: the device takes all kinds in one heap.
fn measure(
    host: &crate::host::Host,
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    pages: &[(usize, [usize; 2])],
    one_heap: bool,
) -> (Vec<One>, Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let mut ones: Vec<One> = Vec::new();
    let mut parts: Vec<Vec<Part>> = Vec::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let of = parts_of(address, m.end, pages);
        if of.is_empty() {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One { address, desc: m.desc, size, alignment, heap: if one_heap { 0 } else { kind(&m.desc) } });
        parts.push(of);
    }
    let (shares, on_page) = sharing(&parts);
    (ones, shares, on_page)
}

/// Where `ones` go in `heaps` heaps (module comment): largest first, each at the lowest offset (0, or the
/// end of one placed) where everything placed that it would overlap shares a page with it (`shares`). Each
/// one's offset, and each heap's size and alignment.
fn pack(ones: &[One], shares: &[Vec<bool>], heaps: usize) -> (Vec<u64>, Vec<(u64, u64)>) {
    let mut order: Vec<usize> = (0..ones.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps];
    let mut offsets = vec![0u64; ones.len()];
    for &i in &order {
        let one = &ones[i];
        let there = &mut placed[one.heap];
        let at = ends[one.heap]
            .iter()
            .map(|&end| end.next_multiple_of(one.alignment))
            .find(|&at| there.iter().all(|&(from, to, j)| to <= at || from >= at + one.size || shares[i][j]))
            .unwrap_or(0);
        offsets[i] = at;
        there.push((at, at + one.size, i));
        let end = at + one.size;
        let ends = &mut ends[one.heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    let sizes = placed
        .iter()
        .map(|there| {
            let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
            let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
            (top.next_multiple_of(alignment), alignment)
        })
        .collect();
    (offsets, sizes)
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment); `one_heap`: the device takes all kinds of them in one heap.
fn lay_out(
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    placement: u64,
    one_heap: bool,
) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    let (ones, shares, on_page) = measure(host, members, range, &pages, one_heap);
    let beside = beside(&shares, &on_page);
    let own: u64 = ones.iter().map(|o| o.size).sum();
    // The figure [`crate::cardmem::share_pool_of`] goes by, for every run:
    // read once, so the line states the budget the decision was made on.
    let budget = crate::cardmem::figures().map(|f| f.budget);
    // Of the members there are now, those without pages under them (or no size on the host): not laid out.
    let without = members.range(range.0..range.1).count().saturating_sub(ones.len());
    let said = format!(
        "alias pool: {} members, {} MB with memory of their own each ({}% of the card's budget of {} MB), laid out at the \
         first host copy asked for in it, on the thread {} ({without} more objects in it with no pages under them yet; \
         {beside} pairs of members lie side by side on one physical page and share no byte of it: never laid over each other)",
        ones.len(),
        own >> 20,
        (u128::from(own) * 100).checked_div(u128::from(budget.unwrap_or(0))).unwrap_or(0),
        budget.unwrap_or(0) >> 20,
        std::thread::current().name().unwrap_or("with no name"),
    );
    let Some(why) = crate::cardmem::share_pool_of(own, budget) else {
        tracing::info!("{said}: not shared, the card has room for it");
        return Err(Why::Room);
    };
    let heaps_n = if one_heap { 1 } else { 3 };
    let (offsets, sizes) = pack(&ones, &shares, heaps_n);
    // What the pairs kept apart cost: the heaps against those of the rule that went by the page alone.
    let apart = if beside == 0 {
        0
    } else {
        let before: u64 = pack(&ones, &on_page, heaps_n).1.iter().map(|s| s.0).sum();
        sizes.iter().map(|s| s.0).sum::<u64>().saturating_sub(before)
    };
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, &(size, alignment)) in sizes.iter().enumerate() {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = crate::slowcalls::named("CreateHeap", || crate::slowcalls::size(desc.SizeInBytes) + " of the alias pool", || unsafe { host.device.CreateHeap(&desc, &mut heap) });
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        // The pool's members are the title's render targets and depth
        // buffers; with a host copy each they are committed and tagged by
        // `crate::resource` (`residency::for_texture_flags`), placed here
        // they take their heap's priority, which is theirs (high) unless
        // turned off (`residency::alias_pool`, LARP_RESIDENCY_ALIAS_POOL=0).
        if crate::residency::alias_pool() {
            crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
        }
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::info!(
        "{said}: shared in {} MB of {} heap(s), {why}; the pairs kept apart take {:.1} MB of that",
        held >> 20,
        heaps.len(),
        apart as f64 / f64::from(1u32 << 20),
    );
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc }))
        .collect();
    Ok(Layout { range, placement, heaps, places })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// With the card memory lines every 5 s (`crate::vramcut::line`), where anything changed: the layouts
/// made, what was placed in them, and what got memory of its own while the pool shares (the members made
/// after the layout, which a pool laid out too early has by the hundred), with their bytes on the host.
pub(crate) fn line() {
    static SAID: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let b: [u64; COUNTS] = std::array::from_fn(|i| MISSED_BYTES[i].load(Relaxed) >> 20);
    let left = crate::cpuhelp::stream::LEFT_TO_USE.load(Relaxed);
    let now = [c[LAID_OUT], c[PLACED_TEXTURES] + c[PLACED_BUFFERS], c[LATE] + c[UNLIKE] + c[REFUSED], left];
    let changed = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *said, now) != now
    };
    if changed && now != [0; 4] {
        tracing::info!(
            "  alias pool ({}): {} layout(s), the last of {} members, {} MB with memory of their own each, {} MB shared; \
             placed in it since the start {} textures, {} buffers; with memory of their own while it shares: {} made \
             after its layout ({} MB), {} at an address no object has ({} MB), {} of another description ({} MB), {} the \
             host refused; textures the title's passes write left to their first use and not made at their creation {left}",
            crate::cardmem::share_pool_why().unwrap_or("not shared"),
            c[LAID_OUT],
            LAST[0].load(Relaxed),
            LAST[1].load(Relaxed) >> 20,
            LAST[2].load(Relaxed) >> 20,
            c[PLACED_TEXTURES],
            c[PLACED_BUFFERS],
            c[LATE].saturating_sub(c[NO_MEMBER]),
            b[LATE],
            c[NO_MEMBER],
            b[NO_MEMBER],
            c[UNLIKE],
            b[UNLIKE],
            c[REFUSED],
        );
    }
    would();
}

/// With `LARP_TEX_CENSUS=1`, where the pool does not share: once a placement, when the number of its
/// members has held for two lines, what its members come to with memory of their own each and what they
/// would come to shared, worked out as a layout would be on a thread of its own (a layout of hundreds of
/// members takes some milliseconds). It names the share of the budget past which the pool would share
/// (`LARP_ALIAS_SHARE_NEED`).
fn would() {
    static DONE: AtomicU64 = AtomicU64::new(0);
    static SEEN: Mutex<(usize, u32)> = Mutex::new((0, 0));
    if !crate::vramcut::census::on() || crate::cardmem::share_pool() {
        return;
    }
    let placement = crate::regions::pool_placements();
    if placement == 0 || DONE.load(Relaxed) == placement {
        return;
    }
    let ranges = crate::regions::pool_ranges();
    let (members, made) = {
        let g = state();
        let Some(s) = g.as_ref() else { return };
        let members: BTreeMap<usize, Member> = ranges
            .iter()
            .flat_map(|r| s.members.range(r.0..r.1))
            .map(|(&a, m)| (a, m.clone()))
            .collect();
        // Which textures have a host copy now. (Under the lock no member is gone: an object's end takes it,
        // `gone`; a copy's lock held by another thread now is counted as none.)
        let made: std::collections::HashSet<usize> = members
            .iter()
            .filter(|(_, m)| m.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
            .filter(|(_, m)| crate::resource::has_copy(m.object as crate::object::This) == Some(true))
            .map(|(&a, _)| a)
            .collect();
        (members, made)
    };
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let n = members.len();
        *seen = if seen.0 == n { (n, seen.1 + 1) } else { (n, 0) };
        if n == 0 || seen.1 < 2 {
            return;
        }
    }
    DONE.store(placement, Relaxed);
    let work = move || {
        let Some(host) = crate::host::host() else { return };
        let one_heap = host.options().is_some_and(|options| options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0);
        let heaps_n = if one_heap { 1 } else { 3 };
        let (mut own, mut shared, mut textures, mut buffers, mut made_n, mut made_b) = (0u64, 0u64, 0usize, 0usize, 0usize, 0u64);
        for range in ranges {
            let Some(pages) = crate::regions::pool_pages(range.0, range.1) else {
                // Asked again at the next line.
                DONE.store(0, Relaxed);
                return;
            };
            let (ones, shares, _) = measure(host, &members, range, &pages, one_heap);
            let (_, sizes) = pack(&ones, &shares, heaps_n);
            own += ones.iter().map(|o| o.size).sum::<u64>();
            shared += sizes.iter().filter(|s| s.0 > PAGE as u64).map(|s| s.0).sum::<u64>();
            for o in &ones {
                if o.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    buffers += 1;
                } else {
                    textures += 1;
                    if made.contains(&o.address) {
                        made_n += 1;
                        made_b += o.size;
                    }
                }
            }
        }
        let budget = crate::cardmem::figures().map_or(0, |f| f.budget);
        let percent = (u128::from(own) * 100).checked_div(u128::from(budget)).unwrap_or(0);
        tracing::info!(
            "alias pool, not shared (LARP_TEX_CENSUS): {} members with pages under them ({textures} textures, {buffers} \
             buffers), {} MB with memory of their own each ({percent}% of the card's budget of {} MB), of the textures \
             {made_n} with a host copy now ({} MB); shared they would take {} MB, {} MB less (LARP_ALIAS_SHARE=1; \
             LARP_ALIAS_SHARE_NEED shares it at {} or less)",
            textures + buffers,
            own >> 20,
            budget >> 20,
            made_b >> 20,
            shared >> 20,
            own.saturating_sub(shared) >> 20,
            percent.max(1),
        );
    };
    if let Err(e) = std::thread::Builder::new().name("larp-alias-would".into()).spawn(work) {
        tracing::warn!(error = %e, "alias pool: no thread for what it would take shared");
    }
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}, replaced layouts evicted {}, evictions skipped or failed {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        c[EVICTED],
        c[NOT_EVICTED],
    );
}

#[cfg(test)]
mod pack_tests {
    use super::*;

    fn one(address: usize, mb: u64, heap: usize) -> One {
        One { address, desc: buffer_desc(mb << 20), size: mb << 20, alignment: PAGE as u64, heap }
    }

    /// Two members that share a page lie on each other, one that shares none with them beside them; in
    /// another heap is another count. Must fail: everything side by side (no saving), or two members that
    /// share nothing on one another (the picture).
    #[test]
    fn members_overlap_only_where_they_share_a_page() {
        let ones = [one(0x1000_0000, 4, 0), one(0x1100_0000, 4, 0), one(0x1200_0000, 2, 0), one(0x1300_0000, 1, 1)];
        let mut shares = vec![vec![false; 4]; 4];
        shares[0][1] = true;
        shares[1][0] = true;
        let (offsets, sizes) = pack(&ones, &shares, 2);
        assert_eq!(offsets, [0, 0, 4 << 20, 0]);
        assert_eq!(sizes, [(6 << 20, PAGE as u64), (1 << 20, PAGE as u64)]);
        // Nothing shares: all side by side, largest first.
        let (offsets, sizes) = pack(&ones, &vec![vec![false; 4]; 4], 2);
        assert_eq!(offsets, [0, 4 << 20, 8 << 20, 0]);
        assert_eq!(sizes[0].0, 10 << 20);
        // An alignment past the page's is kept.
        let big = One { alignment: 4 << 20, ..one(0x1400_0000, 1, 0) };
        let (offsets, sizes) = pack(&[one(0x1000_0000, 1, 0), big], &vec![vec![false; 2]; 2], 1);
        assert_eq!(offsets, [0, 4 << 20]);
        assert_eq!(sizes, [(8 << 20, 4 << 20)]);
    }
}

#[cfg(test)]
mod sharing_tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    const A: [usize; 2] = [7, 0];
    const B: [usize; 2] = [7, 1];

    /// The fault this is for: a buffer that ends inside an address page and a small texture the
    /// console placed on 4 KiB behind it in the same page have one physical page under both and no
    /// byte in common; the title uses both at once. They share nothing and are placed apart. The
    /// control, in the test: the rule that went by the page alone (`on_page`) has them share, and
    /// `pack` then lays the texture over the buffer's first bytes.
    #[test]
    fn two_members_side_by_side_in_one_page_share_nothing() {
        let base = 0x4000_0000;
        let pages = [(base, A), (base + PAGE, B)];
        // 100 KiB of buffer: page A whole, 36 KiB of page B. A texture at +104 KiB, 8 KiB long.
        let buffer = parts_of(base, base + (100 << 10), &pages);
        let texture = parts_of(base + (104 << 10), base + (112 << 10), &pages);
        assert_eq!(buffer, [(A, 0, PAGE), (B, 0, 36 << 10)]);
        assert_eq!(texture, [(B, 40 << 10, 48 << 10)]);
        let (shares, on_page) = sharing(&[buffer, texture]);
        assert_eq!(shares, [[false, false], [false, false]]);
        assert_eq!(on_page, [[false, true], [true, false]]);
        assert_eq!(beside(&shares, &on_page), 1);
        let ones = [
            One { address: base, desc: buffer_desc(128 << 10), size: 128 << 10, alignment: PAGE as u64, heap: 0 },
            One { address: base + (104 << 10), desc: buffer_desc(PAGE as u64), size: PAGE as u64, alignment: PAGE as u64, heap: 0 },
        ];
        assert_eq!(pack(&ones, &shares, 1).0, [0, 128 << 10]);
        // The rule before: both at offset 0.
        assert_eq!(pack(&ones, &on_page, 1).0, [0, 0]);
    }

    /// The same two members under the rule before (a physical page under both is sharing), held to
    /// what the test above asks of the rule now: red. `should_panic` with the failure's words, so a
    /// round shows the old rule failing.
    #[test]
    #[should_panic(expected = "laid over each other")]
    fn the_rule_by_the_page_alone_fails_the_neighbours_test() {
        let base = 0x4000_0000;
        let pages = [(base, A), (base + PAGE, B)];
        let (_, on_page) = sharing(&[
            parts_of(base, base + (100 << 10), &pages),
            parts_of(base + (104 << 10), base + (112 << 10), &pages),
        ]);
        let ones = [
            One { address: base, desc: buffer_desc(128 << 10), size: 128 << 10, alignment: PAGE as u64, heap: 0 },
            One { address: base + (104 << 10), desc: buffer_desc(PAGE as u64), size: PAGE as u64, alignment: PAGE as u64, heap: 0 },
        ];
        let at = pack(&ones, &on_page, 1).0;
        assert!(
            at[0] + ones[0].size <= at[1] || at[1] + ones[1].size <= at[0],
            "two members with no byte in common are laid over each other: {at:x?}"
        );
    }

    /// What must stay shared: one physical page under two members at two addresses, their bytes of it
    /// overlapping (whole pages, or a part of one); and two objects at overlapping addresses. Must
    /// fail: nothing shares (no saving).
    #[test]
    fn members_with_bytes_of_a_page_in_common_share() {
        let (x, y) = (0x4000_0000, 0x5000_0000);
        let both = vec![vec![false, true], vec![true, false]];
        // The same two physical pages under two members, whole.
        let whole = [parts_of(x, x + 2 * PAGE, &[(x, A), (x + PAGE, B)]), parts_of(y, y + 2 * PAGE, &[(y, B), (y + PAGE, A)])];
        assert_eq!(sharing(&whole), (both.clone(), both.clone()));
        // One ends inside the page (36 KiB of it), the other has all of it at another address.
        let partly = [parts_of(x, x + (36 << 10), &[(x, A)]), parts_of(y, y + PAGE, &[(y, A)])];
        assert_eq!(sharing(&partly), (both.clone(), both.clone()));
        // Two objects whose addresses overlap by 4 KiB inside one address page.
        let over = [parts_of(x, x + (36 << 10), &[(x, A)]), parts_of(x + (32 << 10), x + PAGE, &[(x, A)])];
        assert_eq!(sharing(&over), (both.clone(), both));
        // Three: the first two share, the third lies beside the first and shares with the second.
        let three = [
            parts_of(x, x + (36 << 10), &[(x, A)]),
            parts_of(y, y + PAGE, &[(y, A)]),
            parts_of(x + (40 << 10), x + (48 << 10), &[(x, A)]),
        ];
        let (shares, on_page) = sharing(&three);
        assert_eq!(shares, [[false, true, false], [true, false, true], [false, true, false]]);
        assert_eq!(beside(&shares, &on_page), 1);
        // A page twice under one member is no pair.
        let twice = sharing(&[parts_of(x, x + 2 * PAGE, &[(x, A), (x + PAGE, A)])]);
        assert_eq!(twice, (vec![vec![false]], vec![vec![false]]));
    }

    /// Over 300 made-up reservations (members on 4 KiB, behind one another with gaps of 0 to 96 KiB,
    /// their address pages given a physical page out of a few at random, so that some pages lie under
    /// several members and some members side by side on one): two members share exactly where they
    /// have a byte of a physical page in common, counted here 4 KiB by 4 KiB from the addresses, and
    /// no two that have none are laid over each other. The control: on the same sets the rule that
    /// went by the page alone lays such pairs over each other.
    #[test]
    fn no_two_members_without_a_byte_in_common_are_laid_over_each_other() {
        const SLOT: usize = 4 << 10;
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        let (mut apart, mut laid_over_before) = (0usize, 0usize);
        for _ in 0..300 {
            let base = 0x4000_0000_usize;
            let mut cursor = base;
            let mut spans: Vec<(usize, usize)> = Vec::new();
            let members = 2 + next(10);
            for _ in 0..members {
                let start = cursor + SLOT * next(25);
                let end = start + SLOT * (1 + next(50));
                spans.push((start, end));
                cursor = end;
            }
            // Their address pages: each a physical page out of a few; one in eight shows none.
            let physical = 2 + next(12);
            let mut pages: Vec<(usize, [usize; 2])> = Vec::new();
            let mut at = base;
            while at < cursor {
                if next(8) != 0 {
                    pages.push((at, [9, next(physical)]));
                }
                at += PAGE;
            }
            let under: HashMap<usize, [usize; 2]> = pages.iter().copied().collect();
            // As `measure`: one with no page under it is no member of the layout.
            let mut ones: Vec<One> = Vec::new();
            let mut parts: Vec<Vec<Part>> = Vec::new();
            let mut bytes: Vec<HashSet<([usize; 2], usize)>> = Vec::new();
            for &(start, end) in &spans {
                let of = parts_of(start, end, &pages);
                if of.is_empty() {
                    continue;
                }
                let size = ((end - start) as u64).next_multiple_of(PAGE as u64);
                ones.push(One { address: start, desc: buffer_desc(size), size, alignment: PAGE as u64, heap: 0 });
                parts.push(of);
                bytes.push(
                    (start..end)
                        .step_by(SLOT)
                        .filter_map(|a| under.get(&(a & !(PAGE - 1))).map(|&page| (page, a % PAGE / SLOT)))
                        .collect(),
                );
            }
            let (shares, on_page) = sharing(&parts);
            let (offsets, _) = pack(&ones, &shares, 1);
            let (before, _) = pack(&ones, &on_page, 1);
            let over = |o: &[u64], i: usize, j: usize| o[i] < o[j] + ones[j].size && o[j] < o[i] + ones[i].size;
            for i in 0..ones.len() {
                for j in i + 1..ones.len() {
                    let common = !bytes[i].is_disjoint(&bytes[j]);
                    assert_eq!(shares[i][j], common, "members {i} and {j} of {spans:x?} over {pages:x?}");
                    assert_eq!(shares[j][i], common, "members {j} and {i} of {spans:x?} over {pages:x?}");
                    if !common {
                        apart += 1;
                        assert!(!over(&offsets, i, j), "members {i} and {j} of {spans:x?} over {pages:x?} at {offsets:x?}");
                        laid_over_before += usize::from(over(&before, i, j));
                    }
                }
            }
        }
        // (a model of this test in Python gave 3,413 pairs apart, 330 of them laid over each other before)
        assert!(apart > 1000, "the sets hold pairs with no byte in common ({apart})");
        assert!(laid_over_before > 0, "the control: the rule by the page alone laid none of them over each other");
    }
}

#[cfg(test)]
mod kind_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS,
    };

    fn texture(flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Flags: flags, ..Default::default() }
    }

    /// On a host whose heaps hold one kind, a member with the render target
    /// flag added to its unordered access goes to the targets' heap.
    #[test]
    fn a_member_with_the_render_target_flag_goes_to_the_targets_heap() {
        let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(kind(&texture(unordered)), 1);
        assert_eq!(kind(&texture(D3D12_RESOURCE_FLAGS(unordered.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0))), 0);
        assert_eq!(kind(&buffer_desc(1 << 16)), 2);
    }

    /// The pool places a copy only where the description it is asked for has
    /// the flags of the member's, so the flag added to one must be added to
    /// the other.
    #[test]
    fn the_flags_of_a_description_tell_two_members_apart() {
        let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let flagged = texture(D3D12_RESOURCE_FLAGS(unordered.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0));
        assert!(same(&flagged, &flagged));
        assert!(!same(&flagged, &texture(unordered)));
    }
}
