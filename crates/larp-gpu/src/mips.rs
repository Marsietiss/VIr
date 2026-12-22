//! Streamed mip levels held on the card only, under handles.
//!
//! The title's mip streaming kept the address of a range of its memory in a
//! texture's memory field (+0x18) and in a job entry, read the levels' bytes
//! into that range and made its views at the address. Its functions that did
//! so are replaced whole (`apps/larp` `mips.rs`) and ask this module for a
//! handle where they asked the pager for a range: the levels' bytes pass
//! through a buffer of this module's for the time of their read, are detiled
//! into upload memory and copied into a host texture, and the title's views
//! of the texture are host views of the handle's texture.
//!
//! A mip handle is one range of the title's: a level set the title loads whole
//! into a range of its own ([`Kind::Whole`]: one handle per load), or a
//! texture's in-place memory from its first in-place residency to its
//! release ([`Kind::InPlace`]: the handle stays while the level set changes
//! under it, [`set_levels`]). A piece of a range is named by its offset from
//! the value the title's memory field held for the range; nothing is added
//! to a handle.
//!
//! Every function here may be called on any thread and takes no lock of the
//! title's; none calls into the title. The title's mip functions call them
//! on the stream tick's thread under `g_tex_mip_lock`, the view writers on
//! whatever thread makes or views a texture.
//!
//! **Handles.** Bit 62 ([`HANDLE`]), a generation of 16 bits and an index of
//! 24 bits (bits 24-39 and 0-23); the bits between are 0, as a view's
//! record carries the 40 below them where a placed view has its address
//! (`crate::descriptor` `MIP`). An index goes back to the end of a queue at
//! its handle's release and its generation moves on (never to 0), so a
//! handle used after its release names no record (counted), and generation
//! 0 names none ever: a value of another shape is recorded so.
//!
//! **Changes.** A handle's level set changes only through a change: the
//! hand-out's (the levels from `first`), or one [`set_levels`] opens. Each
//! has a host texture of its own (`crate::texevents::Hosted`, made by the
//! first that needs it) of the levels from its first on, and the new levels
//! (those the handle did not hold before it: all of a hand-out's). A read
//! of the change ([`read_into`]) gets a buffer of the read's size; when all
//! its bytes have landed, the levels of the change whose bytes lie whole in
//! it (by the class layout's offsets, slice after slice) are detiled into
//! upload memory and their uploads into the change's texture queued, on the
//! thread that landed the last bytes. A change is complete when it was
//! [`issued`] and all its buffers are detiled, and the changes of a handle
//! complete in the order they were opened (the first waits for none; a
//! later one for the one before): at completion the levels it keeps are
//! copied on the card from the texture the handle shows (the one before
//! it), its texture becomes the handle's (the registry's entry at the
//! handle, `crate::texevents::handle_shows`), and the slots showing the
//! handle are made again at the next drain, after its copies.
//!
//! A texture per change, where the console mapped pages into one range: a
//! host texture whose levels come and go in place would be a reserved
//! (tiled) one, which Direct3D 12 guarantees at this layer's floor only for
//! a single 2D texture (an array or cube with a full chain needs tier 4, a
//! volume tier 3; vkd3d-proton refuses the same). One path serves every
//! kind. The bytes are detiled on the CPU: detiling on the card would save
//! the CPU's second pass over them, not the buffer.
//!
//! **Completion.** A buffer's bytes land in pieces (a read is cut into
//! requests that finish on several workers in any order): each request
//! that names memory in a buffer says so when it ends ([`landed`], with the
//! bytes of its destination), and the buffer is complete when every byte of
//! it has landed. A byte two requests bring (requests that overlap, or one
//! said twice) counts once, and is said: the sizes said adding up to the
//! buffer's is no completion, as bytes no request has written yet would be
//! detiled. The storage queue writes a request's status entry after that
//! call, so a change is complete, and its copies queued, before the title's
//! poll can see its reads done.
//!
//! **Order.** The uploads, card copies and exchanges are one list in the
//! order they were queued (`Host::texture_send`, ahead of the submission's
//! lists): a change's uploads come before its completion, which comes after
//! the completion of the change before it, so a card copy follows its
//! source's uploads. Until the drain that sends a new texture's copies, a
//! making of a slot showing the handle finds the texture before it
//! (`crate::texevents::handle_shows`), whose copies are ahead of every list
//! sent since; a slot made again is held on its old texture until the
//! new one's copies run before every list that can read it
//! (`crate::texevents::hold`).
//!
//! **Locks.** One lock over the handles and their buffers, taken before the
//! registry's and the upload queue's, never under either. The detiling runs
//! with no lock; what it made is queued under the handles' lock, with the
//! completion that may follow.
//!
//! **Release.** The record goes, and the entry with it
//! (`crate::texevents::handle_released`): the slots showing its texture keep
//! it until their lists have finished (`crate::texevents::linger`), and the
//! texture is retired when no list, slot or queued copy holds it
//! (`crate::host::retire`). Buffers of a released handle are kept until
//! their bytes have landed, and dropped then.
//!
//! A buffer's memory is not dropped with the buffer: what holds it is the
//! buffer (until every byte has landed) and each storage request that names
//! memory in it, from the request's enqueue, where its destination is asked
//! ([`destination`], a [`Hold`]), to its end ([`landed`], or the request
//! dropped unrun). Only then can it be reused, so a request still to
//! start or still writing never writes memory that is gone, whatever the
//! bytes said landed; and while a request holds it no other buffer is made
//! at its address, so a request's end names its own buffer.
//!
//! **Kept textures.** A mip handle's texture is named by its content
//! ([`Name`]): the hash of its mip file's path (the file record's +36), the
//! texinfo's index in that file, and the first title level it holds; what
//! names the bytes of a level set for the whole run.
//! Not the file's index or the texinfo's address (reused
//! after an unregister), not the texture's key alone (two files may hold
//! it). The name has no kind: a level's texels on the card are the same
//! whichever read brought them, whole or in place, shifted or not (the
//! host texture of a description and first level is one shape,
//! `crate::texevents::handle_shape`; the kind and `shifted` change only
//! where the read's bytes lie, which the detiling undoes). That is a
//! premise, checked by `LARP_KEPT_CHECK` ([`kept_check`]).
//!
//! The store ([`Store`], under the handles' lock) indexes every complete
//! such texture on the card by its name, with its users: the handles that
//! show it and the open changes that took it. A texture enters it when a
//! change that made it completes with every piece of its levels in it (its
//! own reads and the card copies of the levels it keeps, from a texture
//! that was whole too); one of a name whose texture a handle shows already
//! is shown, not indexed, and retired as before. A texture whose users are
//! gone is kept (the kept side): where it was retired before, at its
//! handle's release and when a completed change puts another texture in
//! its place. One the host never made is not kept; one the title's CPU
//! reads (`cpu_read`) is never named. Loaded handles have no name.
//!
//! Where a change is opened ([`hand_out`], [`set_levels`]) the store is
//! asked for the name at the change's first level. Found (shown, or kept:
//! the kept one goes back to the shown side), the change takes that
//! texture as a user: no buffer, no read, no detiling, no upload, no card
//! copy, and it is complete when it is [`issued`] (in its turn among the
//! handle's changes, as a drop in place is). The front end asks
//! ([`wants_reads`]) and makes no storage read for such a change; the
//! job's stamp, lists and the pool's count stay the title's. Not found, the
//! change is as before.
//!
//! The order that makes a found texture safe to show: a texture is in the
//! store only once the change that made it completed, and that change
//! queued every op that writes the texture (its uploads, the card copies
//! into it) before its own exchange, under the queue's lock; nothing writes
//! a texture after that. The found change's exchange is queued after them,
//! so the drain sends the texture's copies (if they are still queued: a
//! texture shown, or kept, before its first drain) ahead of the exchange
//! and of the slots it makes again; the texture's `sent` is its first
//! drain's, kept (`crate::texevents::Hosted::set_sent`), so a slot made
//! to show a texture drained long ago is not held, and one drained in the
//! same submission is held until that submission's lists are behind it, as
//! any new texture. A texture shown by two handles is two registry entries
//! of one `Hosted` (`crate::texevents::handle_shows`): the `Arc` is the
//! card resource and its drain state, shared; what is per entry (its
//! slots, their holds and lingers) is the registry's, by handle.
//!
//! **The limit.** The kept textures are a cache of the card's budget
//! (`crate::cardmem`): they may hold what the target leaves. While the
//! card's use is far under the target nothing is dropped, and the host
//! textures' heaps grow as they fill (`crate::texheap`). Near it they stop
//! growing, and the kept side is dropped least recently kept first until
//! the heaps' free space is the budget's reserve and what the use is past
//! the target less the reserve: `free >= use + reserve - target`, so that
//! what is in use and not free space fits under the target with the
//! reserve, which the next textures take. With the use past the target
//! from other pools that asks for more free space than the reserve, down
//! to nothing kept: a heap all of whose textures went is given back to the
//! system by the allocator. The measure is the heaps' free space and not
//! the system's figure alone, because a dropped texture's piece goes back
//! to its heap and the heap stays while a texture is in it: the memory in
//! use does not fall at once, and dropping while it is above a limit
//! emptied the store (in a driven run with a limit of 15 GB, 3.4 GB of kept
//! textures went in six seconds with the use unchanged, and nothing was
//! kept after). Looked
//! at once a frame, where a texture is kept or a submission is sent
//! ([`submission`]); the bytes dropped count as free until their textures
//! can have gone. Nothing a user holds is dropped. The title's pool count never holds a kept texture: the release
//! counts as before.
//!
//! **Loaded handles.** A third kind beside the two above: a loaded
//! texture's (one whose place constructor is `tex_init_loaded_q`, replaced
//! whole in the front end), from its place to its release. Its bytes come
//! with its resource's physical chunk, read into the arena before the place,
//! so the handle is handed out with them ([`hand_out_loaded`]): they are
//! detiled there, on the placing thread, by the full layout of the
//! description, its upload queued with the handle's exchange, and the handle
//! is complete at once and never changes its level set (the mip handles'
//! calls refuse it, counted). Its views are the handle's as for the other
//! kinds. Its texture rests in the shader-read and copy-source states
//! (`crate::texevents::Hosted::for_loaded`): a view and a copy out of it
//! both read it there with no move.
//!
//! The handle lives while the texture's memory field or a resource object
//! of the layer's names it: the field by the front end's word
//! ([`field_names`]: once `tex_create_d3d_resource` returned, and at the
//! replaced `tex_release`), an object from its making at the handle
//! ([`object_asked`], `crate::resource` `at_handle`: its texture is the
//! handle's, which a list moves for a use its resting state does not hold
//! and back before it closes, `HostList::own_use`) to its last Release
//! ([`object_gone`]). One that nothing names when the field is first said
//! is released there, counted.
//!
//! A CPU reader's image of a level ([`level_image`]) is made when it
//! asks, since which textures are read is known only then: from the
//! upload memory while the upload has not gone to the queue, else by a copy
//! on the card into a read-back buffer that the asking thread waits for. A
//! texture with an object is refused there (said): its state between lists
//! is the title's lists' to change.
//!
//! The arena pages that hold nothing but loaded textures' bytes are given
//! up at the end of the place ([`placed_pages`], `crate::streamed::placed`):
//! the ranges handed out on the placing thread are noted until then.
//!
//! **Premises.** What the design takes from the title and could be wrong is
//! counted and said once per kind in every build, with the counts in the
//! periodic line ([`line`]): a handle not known, or used after its release;
//! a view or object of another description than the handle's; bytes
//! landing past a buffer, at a handle, or twice in a buffer (requests that
//! overlap); a buffer never completed (a view naming levels whose
//! reads have not landed, a release with reads still to land, a read that
//! failed); a level's place in the layout disagreeing with a read's or a
//! loaded texture's bytes or size; a read with no change open; a handle of
//! one kind used as the other; an object at a loaded handle in a layout
//! that writes, or mapped; a texture view or object in a resource's chunk
//! of the streaming arena;
//! a CPU reader's texture with an object; a level not read back; pages the
//! system would not take back; of the kept textures: a mip texture with no
//! name; a name found with another description than the change's (the name
//! does not name one texture); a read made for a change answered from the
//! store; levels detiled again that differ from what filled the found
//! texture (`LARP_KEPT_CHECK`); no budget reported for the card.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;
use crate::texevents::{Hosted, Shape};

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle (of this module's making or not: [`view`] and the others count one
/// they do not know).
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

/// Bits of a handle's index, and of its generation above it.
const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;
/// The bits of a handle a view's record carries (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

/// The index and generation of `value`, if it has a handle's shape.
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, (value >> INDEX_BITS) as u16))
}

/// The bits a view's record carries for `value` (a handle where a view's
/// address was): a value of another shape is recorded with generation 0,
/// which no handle has.
pub(crate) fn to_record(value: u64) -> u64 {
    match parts(value) {
        Some(_) => value & RECORD_MASK,
        None => value & ((1 << INDEX_BITS) - 1),
    }
}

/// The handle a view's record names by [`to_record`]'s bits.
pub(crate) fn from_record(bits: u64) -> u64 {
    HANDLE | bits & RECORD_MASK
}

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key (the class table entry's first qword).
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// `tex_desc_to_d3d_desc_thunk(class + 8, bind 8, allow_swizzle 1)`
    /// writes it and as the title's views of the texture carry it.
    pub desc: [u32; 14],
    /// The first title level (of `desc`'s levels) the range will hold when
    /// its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level
    /// ([`cpu_image`]): a plain image of level 0 is kept when it is detiled.
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted
    /// to start at `first` (width and height halved `first` times, `first`
    /// levels fewer), not a prefix of the full description's image: the
    /// title's cube view of a whole range (`desc_rewrite_texture_srv_mip_range`
    /// 0x144ECC6C6), whose faces lie one such image apart.
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]); none where
    /// the front end found no file record for the texinfo.
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's texture: its content and the first title level
/// it holds (module comment, "Kept textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// With [`kept_check`]: a hash of the detiled bytes of each (level, slice)
/// piece of a texture, with the kind and `shifted` of the handle whose read
/// brought it.
type Hashes = BTreeMap<(u32, u32), (u64, Kind, bool)>;

/// A change of a handle's level set ([`hand_out`], [`set_levels`]).
struct Change {
    /// Its number in the handle's changes.
    id: u64,
    /// The first title level the handle holds once it is complete.
    first: u32,
    /// The title levels it brings, `[from, to)`: those the handle did not
    /// hold before it (none for a drop).
    new: (u32, u32),
    /// The texture of its levels; none where the layout library does not
    /// know the description, or the host makes no such texture.
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    /// Its buffers not yet landed and detiled.
    open: u32,
    issued: bool,
    /// The new levels' pieces detiled from its buffers, (level, slice).
    done: BTreeSet<(u32, u32)>,
    /// The name of its texture, if the handle's content has one.
    name: Option<Name>,
    /// Its texture was found in the store ([`Store::find`]): the change is
    /// one of its users and reads nothing (but with [`kept_check`]); with
    /// the texture's hashes.
    found: bool,
    found_hashes: Option<Arc<Hashes>>,
    /// With [`kept_check`]: the hashes of the pieces its reads brought.
    hashes: Hashes,
}

/// A handle's record.
struct Record {
    range: Range,
    /// `range.desc` as the views' descriptions are compared
    /// (`crate::resource::placed_desc_key`).
    key: [u32; 14],
    /// The texture the handle shows (the registry's entry at the handle):
    /// its first title level, shape and texture. None before the first
    /// change is complete.
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    /// The name under which the store has the texture shown, if it is the
    /// store's (the handle is one of its users); whether it holds every
    /// piece of its levels; with [`kept_check`], its pieces' hashes.
    shown_name: Option<Name>,
    shown_whole: bool,
    shown_hashes: Option<Arc<Hashes>>,
    /// The first level of the last change opened.
    target: u32,
    /// Changes not complete, oldest first.
    changes: VecDeque<Change>,
    next_change: u64,
    /// With `range.cpu_read`: level 0's slices detiled so far, and the
    /// image once they all are.
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
    /// A loaded handle's own ([`hand_out_loaded`]); none for a mip handle.
    /// A loaded handle's `range` is its texture as one load: the texture
    /// object for the texinfo, no class, kind [`Kind::Whole`] from level 0,
    /// its bytes' size; it has no changes, and shows its one texture from
    /// its hand-out on.
    loaded: Option<Box<Loading>>,
}

/// A transient buffer: the destination of one read of a handle.
struct Buffer {
    handle: u64,
    /// The change it was asked for; none: its bytes are dropped (a handle
    /// not known, or with no change open).
    change: Option<u64>,
    /// Its place in the range's image (from the value of the memory field).
    offset: u64,
    /// Its bytes: the map's reference, given up when every byte has landed
    /// (module comment, "Release").
    memory: Arc<Memory>,
    /// The pieces said landed ([`landed`]): disjoint ranges from its start,
    /// start to end, those that meet or touch joined; the bytes they cover;
    /// whether a request into it failed.
    landed: BTreeMap<usize, usize>,
    covered: usize,
    failed: bool,
    /// With [`kept_check`], a read of a change answered from the store:
    /// what its bytes are compared with.
    check: Option<Box<Check>>,
}

// The storage workers return allocations to the issuing threads. Keep the
// search bounded even for small reads. Never wait for the pool (Drop can
// run under MIPS), and never acquire MIPS while holding the pool.
#[derive(Default)]
struct ReadPool(Mutex<Vec<Box<[u8]>>>);

static READ_POOL: ReadPool = ReadPool(Mutex::new(Vec::new()));

impl ReadPool {
    const LIMIT: usize = 32 << 20;
    const SLOTS: usize = 16;

    fn zeroed(&self, len: usize) -> Box<[u8]> {
        let reused = self.0.try_lock().ok().and_then(|mut pool| {
            let i = pool.iter().rposition(|b| b.len() == len)?;
            Some(pool.swap_remove(i))
        });
        if let Some(mut bytes) = reused {
            // A plain or stored request may write fewer bytes than its
            // destination size. Those gaps must still read as zero.
            bytes.fill(0);
            bytes
        } else {
            vec![0; len].into_boxed_slice()
        }
    }

    fn recycle(&self, bytes: Box<[u8]>, memory_low: bool) {
        let Ok(mut pool) = self.0.try_lock() else { return };
        if memory_low {
            let idle = std::mem::take(&mut *pool);
            drop(pool);
            drop(idle);
        } else if pool.len() < Self::SLOTS && bytes.len() <= Self::LIMIT - pool.iter().map(|b| b.len()).sum::<usize>() {
            pool.push(bytes);
        } else {
            drop(pool);
            drop(bytes);
        }
    }
}

/// A transient buffer's bytes, reusable only after the last reference: the
/// map's, and one per storage request that names memory in them, from the
/// request's enqueue to its end ([`Hold`]).
struct Memory {
    at: *mut u8,
    len: usize,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read by the
// detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    /// `len` zeroed bytes.
    fn zeroed(len: usize) -> Arc<Memory> {
        let at = Box::into_raw(READ_POOL.zeroed(len)).cast::<u8>();
        Arc::new(Memory { at, len })
    }

    /// The bytes, to read.
    ///
    /// # Safety
    /// Every byte has landed: no request writes them but one that brings
    /// bytes already landed again (said, [`OUTSIDE`]).
    unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: `zeroed`'s allocation, live while `self` is; the caller's.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: the box from zeroed, reclaimed only here after the
        // registration and every outstanding storage hold are gone.
        let bytes = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.len)) };
        READ_POOL.recycle(bytes, crate::pipeline::make::commit_low_now());
    }
}

/// What a storage request whose destination lies in a transient buffer
/// holds, from its enqueue ([`destination`]) to its end ([`landed`], or the
/// request dropped unrun): the buffer's memory, and the bytes of it the
/// request writes, `[from, from + len)` from its start.
pub struct Hold {
    memory: Arc<Memory>,
    from: usize,
    len: usize,
}

/// A read made only for [`kept_check`]: the found texture and what filled
/// it, and what the read brings had the change not been found.
struct Check {
    name: Name,
    key: [u32; 14],
    kind: Kind,
    shifted: bool,
    first: u32,
    new: (u32, u32),
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    expected: Option<Arc<Hashes>>,
}

/// An index of handles: its next handle's generation and its record.
struct Slot {
    generation: u16,
    record: Option<Record>,
}

#[derive(Default)]
struct Mips {
    slots: Vec<Slot>,
    free: VecDeque<u32>,
    /// By the address of their bytes.
    buffers: BTreeMap<usize, Buffer>,
    store: Store,
    /// The compaction's look under way, with `LARP_TEX_COMPACT_BUDGET_US` ([`compact_step`]).
    compacting: Option<Job>,
    /// With `LARP_RAM_TEX_HEAP_COMPACT` ([`drain`]): the emptying of heaps under way, and the heaps it
    /// leaves alone until a time of [`compact_clock`].
    draining: Option<drain::Drain>,
    drain_rests: HashMap<u64, u64>,
}

static MIPS: Mutex<Option<Mips>> = Mutex::new(None);

fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let mut g = crate::hitchline::lock(&MIPS, crate::hitchline::Wait::Mips);
    let m = g.get_or_insert_with(Mips::default);
    if !defer_sent() { return f(m); }
    drain_sent(m);
    let result = f(m);
    drop(g);
    try_drain_sent();
    result
}

/// Buffers registered and not landed: with none, a request's destination
/// is title memory, with no look at the map ([`destination`]).
static BUFFERS: AtomicU64 = AtomicU64::new(0);

/// What a drain puts on the queue for the handles (`Host::texture_send`),
/// in the order queued.
pub(crate) enum Op {
    /// Detiled levels into a change's texture: per subresource, the
    /// footprint of its bytes in `buffer`.
    Upload { into: Arc<Hosted>, buffer: ID3D12Resource, copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> },
    /// Levels a change keeps, from the texture the handle showed into the
    /// change's: (source subresource, destination subresource).
    Copy { from: Arc<Hosted>, into: Arc<Hosted>, subresources: Vec<(u32, u32)> },
    /// `hosted` is the handle's texture from now on: the copies before
    /// this go ahead of the submission whose drain has it, and the slots
    /// showing the handle are made again after them.
    Shows { handle: u64, hosted: Arc<Hosted> },
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Op {}

/// Whether `ops` change nothing a flight on the card can read: they write
/// only textures no slot has shown, and copy only out of such ones or out of
/// ones that rest as a copy source too (no move). `LARP_LAYER_WAIT_FRESH`.
pub(crate) fn unseen(ops: &[Op]) -> bool {
    let still = |h: &Hosted| h.unseen() || h.rest().0 & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_SOURCE.0 != 0;
    ops.iter().all(|op| match op {
        Op::Upload { into, .. } => into.unseen(),
        Op::Copy { from, into, .. } => into.unseen() && still(from),
        // (One drained already is in its state of rest: no move.)
        Op::Shows { .. } => true,
    })
}

static OPS: Mutex<Vec<Op>> = Mutex::new(Vec::new());

fn queue(ops: impl IntoIterator<Item = Op>) {
    put(&mut OPS.lock().unwrap_or_else(|e| e.into_inner()), ops);
}

/// Puts `ops` on the queue `queued` (under its lock). With
/// `LARP_MIPS_AHEAD` the textures they copy into or show are also handed to
/// the thread that makes them ahead of the drain ([`ahead`]); how many were
/// handed over (0 with the switch off: the queue alone, as before).
///
/// After aptenstudio/larp 7bd608462 (branch perf/mips-ahead-texture-create,
/// GPL-3.0): there every mip handle's host texture was made on the
/// submitting thread, in `Host::mips_send`'s first look at each queued
/// copy, so world loads put thousands of placed-resource creations on that
/// thread. Ours makes a streamed change's texture ahead already
/// (`LARP_MIP_PRECREATE`, `LARP_CPU_HELP_STREAM`); this covers what those
/// leave to the drain: loaded handles' textures and exchanges. The thread
/// makes with our [`Hosted::try_precreate`] (no failure stored, one maker a
/// texture) in place of their `make_ahead` and `publish_first`.
fn put(queued: &mut Vec<Op>, ops: impl IntoIterator<Item = Op>) -> usize {
    if !crate::texevents::mips_ahead_on() {
        queued.extend(ops);
        return 0;
    }
    let from = queued.len();
    queued.extend(ops);
    let targets = queued[from..].iter().map(|op| match op {
        Op::Upload { into, .. } | Op::Copy { into, .. } => into,
        Op::Shows { hosted, .. } => hosted,
    });
    // (A change's upload or copies and its showing name one texture.)
    run_heads(targets, |a, b| Arc::ptr_eq(a, b)).into_iter().filter(|hosted| ahead(hosted)).count()
}

/// The first of each run of neighbours of `items` that are the `same`.
fn run_heads<'a, T>(items: impl Iterator<Item = &'a T>, same: impl Fn(&T, &T) -> bool) -> Vec<&'a T> {
    let mut heads: Vec<&'a T> = Vec::new();
    let mut last: Option<&'a T> = None;
    for item in items {
        if last.is_none_or(|l| !same(l, item)) {
            heads.push(item);
        }
        last = Some(item);
    }
    heads
}

/// Places held for the thread that makes textures ahead.
const AHEAD_PLACES: usize = 16384;

/// What the thread that makes textures ahead did since its last line:
/// handed over, left to the drain with no place, made, not made (let go,
/// made or settled by another maker first, or no memory now).
static AHEAD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const AHEAD_SENT: usize = 0;
const AHEAD_FULL: usize = 1;
const AHEAD_MADE: usize = 2;
const AHEAD_NOT: usize = 3;

/// Has the thread `larp-mips-ahead` make `hosted`'s texture before the
/// drain that sends its copies needs it, so the submitting thread finds it
/// made (`Host::mips_send`). Never blocks: with no place left, or no
/// thread, the drain makes it as before. It is sent as a `Weak`, so a
/// texture let go before the thread reaches it is not made and lives no
/// longer. Whether it was handed over.
///
/// Lock order: called under the handles' lock and the queue's ([`OPS`]);
/// the channel's own lock is taken last and only for the send. The thread
/// takes neither the handles' lock nor the queue's: it holds no lock of
/// this module while it makes a texture.
fn ahead(hosted: &Arc<Hosted>) -> bool {
    static THREAD: OnceLock<Option<std::sync::mpsc::SyncSender<Weak<Hosted>>>> = OnceLock::new();
    if settled(hosted) {
        return false;
    }
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::sync_channel::<Weak<Hosted>>(AHEAD_PLACES);
        let work = move || {
            crate::host::frame_thread();
            let mut said = std::time::Instant::now();
            for hosted in receive {
                let mut made = false;
                make_ahead_of(&hosted, |h| settled(h), |h| made = h.try_precreate());
                AHEAD[if made { AHEAD_MADE } else { AHEAD_NOT }].fetch_add(1, Relaxed);
                if said.elapsed().as_secs() >= 30 {
                    said = std::time::Instant::now();
                    let [sent, full, made, not] = AHEAD.each_ref().map(|n| n.swap(0, Relaxed));
                    tracing::info!(
                        "mip handles: LARP_MIPS_AHEAD over the last 30 s: textures handed to the thread {sent}, left to the drain with no place {full}, made ahead {made}, not made (let go, made by another first, or no memory now) {not}"
                    );
                }
            }
        };
        match std::thread::Builder::new().name("larp-mips-ahead".into()).spawn(work) {
            Ok(_) => Some(send),
            Err(e) => {
                tracing::warn!("mip handles: no thread to make textures ahead, the drains make them: {e}");
                None
            }
        }
    });
    let Some(send) = thread else { return false };
    match send.try_send(Arc::downgrade(hosted)) {
        Ok(()) => {
            AHEAD[AHEAD_SENT].fetch_add(1, Relaxed);
            true
        }
        Err(std::sync::mpsc::TrySendError::Full(_)) => {
            AHEAD[AHEAD_FULL].fetch_add(1, Relaxed);
            false
        }
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => false,
    }
}

/// Whether a maker settled `hosted`: its texture was made, or the host had
/// no memory for it.
fn settled(hosted: &Hosted) -> bool {
    hosted.made().is_some() || hosted.unmade()
}

/// One texture for the thread that makes textures ahead: made with `make`
/// if it still lives and `settled` says none made it yet. Whether `make`
/// ran.
fn make_ahead_of<T>(item: &Weak<T>, settled: impl FnOnce(&T) -> bool, make: impl FnOnce(&T)) -> bool {
    let Some(item) = item.upgrade() else { return false };
    if settled(&item) {
        return false;
    }
    make(&item);
    true
}

/// Tests drain [`Host::mips_send`] over ops they queue themselves (the
/// title's handle machinery is not needed to record the copies).
#[cfg(test)]
pub(crate) fn queue_for_test(ops: impl IntoIterator<Item = Op>) {
    queue(ops);
}

/// Whether ops wait for a submission ([`take`]).
pub(crate) fn waiting() -> bool {
    !OPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// What waits for the submission about to start, in order.
pub(crate) fn take() -> Vec<Op> {
    let ops = std::mem::take(&mut *OPS.lock().unwrap_or_else(|e| e.into_inner()));
    // Measure the queued copies together, with neither MIPS nor OPS held.
    // A normal build needs no driver queries for these counters.
    #[cfg(feature = "diagnostics")]
    for op in &ops {
        if let Op::Copy { into, subresources, .. } = op {
            let bytes = subresources.iter().fold(0u64, |total, &(_, to)| {
                total.saturating_add(footprint(into.desc(), to).map_or(0, |f| f.3))
            });
            add(CARD_COPIES, subresources.len() as u64);
            add(CARD_BYTES, bytes);
        }
    }
    ops
}

/// [`take`] within the time `meter` has (`crate::texdrain`): the ops that must go now with those they
/// follow from, and of the others what there is time for; the rest goes back to the front of the
/// queue, in its order.
pub(crate) fn take_within(meter: &mut crate::texdrain::Meter) -> Vec<Op> {
    let ops = take();
    if ops.is_empty() {
        meter.all();
        return ops;
    }
    let touches: Vec<crate::texdrain::Touch> = ops.iter().map(touch).collect();
    let now = crate::texdrain::plan(&touches, |i, urgent| {
        let into = target(&ops[i]);
        meter.may(urgent, into.drain_marks(), !settled(into), || ahead(into), || {
            let _ = into.texture(crate::texevents::Maker::Drain);
        })
    });
    let (go, rest) = crate::texdrain::split(ops, &now);
    if !rest.is_empty() {
        crate::texdrain::put_back(&mut OPS.lock().unwrap_or_else(|e| e.into_inner()), rest);
    }
    meter.parted(&now);
    go
}

/// The texture an op copies into or shows.
fn target(op: &Op) -> &Arc<Hosted> {
    match op {
        Op::Upload { into, .. } | Op::Copy { into, .. } => into,
        Op::Shows { hosted, .. } => hosted,
    }
}

/// What an op touches, and whether it must go with the next submission: its texture is one that slots
/// may show already and no drain has sent ([`crate::texdrain::Marks::at_once`]).
fn touch(op: &Op) -> crate::texdrain::Touch {
    let at = |hosted: &Arc<Hosted>| Some(Arc::as_ptr(hosted) as usize);
    let urgent = target(op).unseen() && target(op).drain_marks().at_once();
    let (writes, reads, handle) = match op {
        Op::Upload { into, .. } => (at(into), None, None),
        Op::Copy { from, into, .. } => (at(into), at(from), None),
        Op::Shows { handle, hosted } => (None, at(hosted), Some(*handle)),
    };
    crate::texdrain::Touch { writes, reads, handle, urgent }
}

/// The record of `handle`, or the premise its use breaks: not of a
/// handle's shape or never handed out ([`UNKNOWN`]), released ([`STALE`]).
fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record_in(&mut m.slots, handle)
}

/// [`record`], in the handles' slots alone (beside the store).
fn record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_mut().ok_or(STALE)
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`:
/// with the store's texture of its name if it has one (no read), else a
/// texture of its own.
fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    let shape = crate::texevents::handle_shape(&r.key, first);
    let name = r.range.content.filter(|_| !r.range.cpu_read).map(|c| Name { path: c.path, index: c.index, first });
    let found = match (&shape, name) {
        (Some(_), Some(name)) => store.find(name, &r.key, r.range.texinfo),
        _ => None,
    };
    let (hosted, found, found_hashes) = match found {
        Some((hosted, hashes)) => (Some(hosted), true, hashes),
        None => (shape.as_deref().and_then(Hosted::for_handle), false, None),
    };
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of texinfo {:#x}'s description (class {:#x}): its levels \
                 are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: BTreeSet::new(),
        name,
        found,
        found_hashes,
        hashes: Hashes::new(),
    });
    // LARP_CPU_HELP_STREAM: the change's host texture made on the helper
    // ahead of its read landing (off: nothing).
    if let Some(h) = r.changes.back().and_then(|c| c.hosted.as_ref()) {
        crate::cpuhelp::stream_ahead(h);
    }
}

/// The levels of `r`'s description.
fn levels_of(r: &Record) -> u32 {
    crate::texevents::handle_shape(&r.key, 0).map_or(0, |s| s.layout().desc.mips)
}

/// A handle for `range`, with a host texture of its levels being filled: the
/// change is open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    add(if range.kind == Kind::Whole { HANDED_WHOLE } else { HANDED_IN_PLACE }, 1);
    let key = crate::resource::placed_desc_key(&range.desc);
    if range.content.is_none() && !range.cpu_read {
        let texinfo = range.texinfo;
        premise(KEPT_UNNAMED, || format!("texinfo {texinfo:#x} handed out with no name: its textures are not kept"));
    }
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: None,
    };
    let mips = levels_of(&record);
    with_mips(|m| {
        open_change(&mut m.store, &mut record, range.first, (range.first, mips.max(range.first)));
        insert(m, record)
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot { generation: 1, record: None });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || "every handle index is in use: a handle of no record is handed out".into());
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(record);
    handle_of(index, slot.generation)
}

/// The record of a mip handle, or the premise its use breaks ([`record`]'s,
/// or [`OTHER_KIND`] for a loaded handle).
fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record(m, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

/// `handle`'s record goes and its index is free: a handle used from now on
/// names no record. Its registry entry leaves with it
/// (`crate::texevents::handle_released`, under the handles' lock: a change
/// that completes on a worker finds the record gone, and shows nothing at
/// the handle again).
fn free(m: &mut Mips, handle: u64) {
    let Some((index, _)) = parts(handle) else { return };
    let Some(slot) = m.slots.get_mut(index as usize) else { return };
    slot.record = None;
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    crate::texevents::handle_released(handle);
}

/// The in-place handle's level set becomes the levels from `first` on
/// (fewer than it holds: a growth, whose new levels' reads follow; more: a
/// drop, with no read). The change is open until [`issued`]; the handle
/// shows its levels as before until the change is complete. A change may be
/// opened while an earlier one of the handle still waits for its reads: they
/// complete in the order they were opened.
pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("set_levels({handle:#x}, {first})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        let before = r.target;
        add(if first < before { GROWN } else { SHRUNK }, 1);
        open_change(&mut m.store, r, first, (first, before.max(first)));
    });
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose texture was found in the store (but with
/// [`kept_check`], which reads it to compare). A handle not known reads, as
/// before ([`read_into`] counts it).
pub fn wants_reads(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => kept_check() || !r.changes.back().is_some_and(|c| !c.issued && c.found),
        Err(_) => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store (counted).
pub fn not_read(len: u64) {
    add(READS_SAVED, 1);
    add(READ_BYTES_SAVED, len);
}

/// The destination of one read of the handle's open change: real memory of
/// `len` bytes, for the bytes the title's memory held from `offset` (from
/// the value of the memory field) on. The title's read is issued with this
/// address; the bytes that land in it are this module's. Never null: for a
/// handle not known, or with no open change, the bytes are dropped when they
/// have landed (counted, said once).
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    add(READS, 1);
    add(READ_BYTES, len);
    // Made (and zeroed) before the lock: every way through below keeps it,
    // and zeroing megabytes under `MIPS` held up the other threads.
    let memory = Memory::zeroed(len as usize);
    with_mips(move |m| {
        let mut check = None;
        let change = match mip_record(m, handle) {
            Err(kind) => {
                premise(kind, || format!("read_into({handle:#x}, {offset:#x}, {len:#x})"));
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!("a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes")
                    });
                }
                let (key, kind, shifted) = (r.key, r.range.kind, r.range.shifted);
                match r.changes.back_mut().filter(|c| !c.issued) {
                    // A change answered from the store: read only for the
                    // check, which the change does not wait for.
                    Some(c) if c.found => {
                        if let (true, Some(name), Some(shape), Some(hosted)) =
                            (kept_check(), c.name, c.shape.clone(), c.hosted.clone())
                        {
                            check = Some(Box::new(Check {
                                name,
                                key,
                                kind,
                                shifted,
                                first: c.first,
                                new: c.new,
                                shape,
                                hosted,
                                expected: c.found_hashes.clone(),
                            }));
                        } else {
                            premise(KEPT_READ, || {
                                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from the store")
                            });
                        }
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"));
                        None
                    }
                }
            }
        };
        let at = memory.at;
        m.buffers.insert(
            at as usize,
            Buffer { handle, change, offset, memory, landed: BTreeMap::new(), covered: 0, failed: false, check },
        );
        BUFFERS.fetch_add(1, Relaxed);
        at
    })
}

/// Every read of the handle's open change has been asked for
/// ([`read_into`]): the change is complete when they have all landed, at
/// once if there is none.
pub fn issued(handle: u64) {
    // LARP_MIP_PRECREATE (#2694): when a validated change has no pending
    // storage reads (a mip-level drop that only copies kept levels on the
    // GPU), speculatively pre-create its host texture here on the title's
    // streaming thread, before `advance` queues `Op::Copy`, so
    // `Host::mips_send` does not stall on D3D12MA / CreateHeap.
    // `try_precreate` does not cache transient allocation failures, so the
    // submit/drain path can still retry authoritatively if VRAM is tight.
    if crate::texevents::mip_precreate_on() {
        let precreate = with_mips(|m| {
            if mip_record(m, handle).is_err() {
                return None;
            }
            let Ok(r) = record_in(&mut m.slots, handle) else { return None };
            let c = r.changes.iter().rev().find(|c| !c.issued)?;
            if c.open == 0 && !c.found {
                c.hosted.as_ref().filter(|h| h.made().is_none()).cloned()
            } else {
                None
            }
        });
        if let Some(hosted) = precreate {
            hosted.try_precreate();
        }
    }
    with_mips(|m| {
        if let Err(kind) = mip_record(m, handle).map(|_| ()) {
            return premise(kind, || format!("issued({handle:#x})"));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => return premise(NO_CHANGE, || format!("issued({handle:#x}) with no change open")),
        }
        advance(&mut m.store, handle, r);
    });
}

/// Whether a read into the handle is still to land (the title's question
/// before it releases or drops: `tex_mip_release_ready_q`,
/// `tex_mip_drop_ready_q` are true when this is false).
pub fn reads_pending(handle: u64) -> bool {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// The handle is the title's no longer. Its texture is freed when no
/// submission in flight can read it and no slot shows it.
pub fn release(handle: u64) {
    with_mips(|m| {
        let pending = match mip_record(m, handle) {
            Ok(r) => r.changes.iter().any(|c| c.open > 0),
            Err(kind) => return premise(kind, || format!("release({handle:#x})")),
        };
        if pending {
            premise(UNLANDED, || format!("handle {handle:#x} released with reads still to land (dropped as they land)"));
        }
        add(RELEASED, 1);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            let_go(&mut m.store, r);
        }
        free(m, handle);
    });
}

/// The store's textures `r` uses (its found changes', the one it shows) are
/// let go: those no other user holds are kept ([`Store::release`]).
fn let_go(store: &mut Store, r: &Record) {
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted);
    }
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of the console's device method 0x230 as the title's view writer
/// built them (`resource` the texture's description, `desc` the view's, with
/// the handle where the address was: words 10 and 11), and the slot. The
/// slot is made at the next submission after the texture's copies; a handle
/// with no texture yet, or not known, gets a null slot.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    // SAFETY: the caller's descriptions.
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&resource, &desc, slot, false);
}

/// [`view`], also for device method 0x230 called with a handle
/// (`via_device`: a view writer the front end does not replace; counted).
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, via_device: bool) {
    let _zone = larp_tracy::zone_fine!("mips: a view of a handle");
    let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    add(if via_device { VIEWS_DEVICE } else { VIEWS }, 1);
    let first = crate::resource::first_mip(desc);
    with_mips(|m| match record(m, handle) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if crate::resource::placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with description \
                         {resource:x?}, not the handle's {:x?}",
                        r.key
                    )
                });
            }
            // Levels below those shown that a change still on its way
            // brings: the title swapped them in before their reads landed.
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!("a view of handle {handle:#x} from level {first}, whose reads have not all landed (shown from {shown})")
                });
            }
        }
    });
    if slot != 0 {
        crate::descriptor::write_mip_view(slot, View::Placed(false, *resource, *desc));
    }
}


/// Where a storage request's destination `[at, at + len)` lies.
pub enum Destination {
    /// In title memory (none of this module's).
    Title,
    /// Inside a transient buffer ([`read_into`]): written there, in the
    /// memory the hold keeps until the request has ended ([`landed`]).
    Buffer(Hold),
    /// At a handle, or partly inside a buffer: no memory to write (counted,
    /// said once).
    Refused,
}

/// Where the storage queue writes a request's bytes, asked when the request
/// is enqueued and kept with it to its end (`larp_hle` dstorage
/// `enqueue_request`, `into_destination`, [`landed`]): from then on the
/// request names the memory, so a buffer's memory is held from then on.
pub fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || format!("a read names {at:#x}+{len:#x}: a handle, as its destination"));
        return Destination::Refused;
    }
    if BUFFERS.load(Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips(|m| {
        let before = m.buffers.range(..=at).next_back().filter(|&(&a, b)| a + b.memory.len > at);
        let after = m.buffers.range(at..end).next().filter(|&(&a, _)| a > at);
        match (before, after) {
            (Some((&a, b)), None) if end <= a + b.memory.len => {
                Some(Destination::Buffer(Hold { memory: b.memory.clone(), from: at - a, len }))
            }
            (None, None) => Some(Destination::Title),
            _ => None,
        }
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || format!("a read into {at:#x}+{len:#x} runs past a mip handle's buffer"));
        Destination::Refused
    })
}

/// Adds `[from, to)` to `landed` (a buffer's pieces landed: disjoint ranges,
/// start to end), joined with those it meets or touches: the bytes it adds
/// to those covered, and whether it meets bytes already landed.
fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    // If even the rightmost candidate ends before the new range,
    // no interval touches it and there is nothing to extract.
    if landed.range(..=to).next_back().is_none_or(|(_, &end)| end < from) {
        landed.insert(from, to);
        return (to - from, false);
    }
    // Only the immediate predecessor can reach the left boundary.
    let first = landed
        .range(..from)
        .next_back()
        .filter(|&(_, &e)| e >= from)
        .map_or(from, |(&s, _)| s);
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in landed.extract_if(first..=to, |_, _| true) {
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}

#[test]
fn cover_inserts_sparse_ranges_and_merges_exact_touch() {
    let mut landed = BTreeMap::from([(0, 4), (16, 20)]);
    assert_eq!(cover(&mut landed, 8, 12), (4, false));
    assert_eq!(landed, BTreeMap::from([(0, 4), (8, 12), (16, 20)]));
    assert_eq!(cover(&mut landed, 4, 8), (4, false));
    assert_eq!(landed, BTreeMap::from([(0, 12), (16, 20)]));
    assert_eq!(cover(&mut landed, 11, 17), (4, true));
    assert_eq!(landed, BTreeMap::from([(0, 20)]));
    assert_eq!(cover(&mut landed, 20, 24), (4, false));
    assert_eq!(landed, BTreeMap::from([(0, 24)]));
}

/// A storage request into `into` ended, `ok` or failed (`larp_hle`
/// dstorage, on the worker, before the status entry after it is written).
/// If that lies in a transient buffer, the bytes it names are landed; the
/// buffer whose every byte has then landed is detiled here and its uploads
/// queued, and the changes this completes are completed here. The request's
/// hold on the buffer's memory goes at the end.
pub fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else { return };
    if hold.len == 0 {
        return;
    }
    // The buffer, once all its bytes have landed, with what its change
    // needs for the detiling (or, a read for the check, the found texture).
    enum Work {
        Change { id: u64, shape: Arc<Shape>, hosted: Arc<Hosted>, new: (u32, u32), cpu: bool, image: Image, origin: (Kind, bool) },
        Check(Box<Check>, Image),
    }
    type Image = Option<(Option<larp_formats::texture::Layout>, u32)>;
    let complete = with_mips(|m| {
        // The hold keeps the memory, so no other buffer starts at its
        // address: the entry there, if any, is the hold's buffer. None: every
        // byte of it had landed before, all this request's among them.
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let Some(b) = m.buffers.get_mut(&start) else {
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of a buffer at {start:#x} landed after all its bytes had")
            });
            return None;
        };
        let size = b.memory.len;
        if from + len > size {
            // (Not by `destination`, which refuses it: its bytes are not
            // counted.)
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} runs past it")
            });
            return None;
        }
        let (added, twice) = cover(&mut b.landed, from, from + len);
        b.covered += added;
        b.failed |= !ok;
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} brings bytes \
                     that had landed (requests that overlap): counted once"
                )
            });
        }
        if b.covered < size {
            return None;
        }
        let mut b = m.buffers.remove(&start)?;
        BUFFERS.fetch_sub(1, Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || format!("a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"));
        }
        // A read for the check alone: compared whether the handle lives or
        // not, with no change to wait for it.
        if let Some(check) = b.check.take() {
            if b.failed {
                return None;
            }
            let image = (check.shifted && check.first > 0).then(|| (shifted_layout(&check.key, check.first), check.first));
            return Some((b, Work::Check(check, image)));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return None };
        let id = b.change?;
        let cpu = r.range.cpu_read;
        let origin = (r.range.kind, r.range.shifted);
        let c = r.changes.iter_mut().find(|c| c.id == id)?;
        if let (Some(shape), Some(hosted), false) = (c.shape.clone(), c.hosted.clone(), b.failed) {
            let image = (r.range.shifted && c.first > 0).then(|| (shifted_layout(&r.key, c.first), c.first));
            return Some((b, Work::Change { id, shape, hosted, new: c.new, cpu, image, origin }));
        }
        // (Nothing to detile: the change goes on without it.)
        c.open -= 1;
        advance(&mut m.store, handle, r);
        None
    });
    let Some((b, work)) = complete else { return };
    let handle = b.handle;
    let shifted_image = |image: Image| match image {
        Some((Some(layout), first)) => Some((layout, first)),
        Some((None, first)) => {
            premise(PLACE, || {
                format!(
                    "the layout library knows no console layout of handle {handle:#x}'s description shifted to level \
                     {first}: its read is detiled by the full one"
                )
            });
            None
        }
        None => None,
    };
    // SAFETY: every byte of it has landed.
    let bytes = unsafe { b.memory.bytes() };
    let (id, d, shape, new, origin) = match work {
        Work::Check(check, image) => {
            let image = shifted_image(image);
            let d = detile(&check.shape, &check.hosted, check.new, b.offset, bytes, false, image.as_ref(), DETILED_BYTES, true);
            // (Its upload is not queued: the found texture stays as it is.)
            compare(&check, handle, &d.hashes);
            return;
        }
        Work::Change { id, shape, hosted, new, cpu, image, origin } => {
            // LARP_MIP_PRECREATE (#2694): pre-create the host texture here on
            // the IO completion worker (outside MIPS and Host::submit) so
            // Host::mips_send never stalls the submit thread on D3D12MA /
            // CreateHeap for streamed mip upgrades. Transient failures are
            // not cached (try_precreate).
            if crate::texevents::mip_precreate_on() && hosted.made().is_none() {
                hosted.try_precreate();
            }
            let image = shifted_image(image);
            let d = detile(&shape, &hosted, new, b.offset, bytes, cpu, image.as_ref(), DETILED_BYTES, kept_check());
            (id, d, shape, new, origin)
        }
    };
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "a read {offset:#x}+{size:#x} of handle {handle:#x} does not hold whole the levels {}..{} it brings where \
                 the layout puts them (size {:#x}, slice size {:#x}, {} slices, {:?}, thick {}, {} samples): what it \
                 does not hold whole is not uploaded",
                new.0,
                new.1,
                shape.layout().size,
                shape.layout().slice_size,
                shape.layout().slices,
                shape.layout().desc.dimension,
                shape.layout().thick,
                shape.layout().desc.samples,
            )
        });
    }
    // The buffer goes here, its bytes in upload memory: the map's reference
    // to its memory with it, which the memory outlives while a request still
    // holds it.
    drop(b);
    with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        // Queued under the handles' lock, before a completion it allows.
        if let Some(upload) = d.upload {
            queue([upload]);
        }
        for (slice, image) in d.cpu {
            r.cpu_slices.insert(slice, image);
        }
        if r.range.cpu_read && r.cpu_image.is_none() {
            r.cpu_image = cpu_image_of(r, &shape);
        }
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else { return };
        c.done.extend(d.done);
        c.hashes.extend(d.hashes.into_iter().map(|(piece, hash)| (piece, (hash, origin.0, origin.1))));
        c.open -= 1;
        advance(&mut m.store, handle, r);
    });
}

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
struct Detiled {
    upload: Option<Op>,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    base: *const u8,
    /// The pieces detiled, (level, slice).
    done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
unsafe fn piece_hash(data: *const u8, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    let (rows, pitch) = (rows as usize, f.Footprint.RowPitch as usize);
    for row in 0..f.Footprint.Depth as usize * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(f.Offset as usize + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
fn shifted_layout(key: &[u32; 14], first: u32) -> Option<larp_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
fn place(layout: &larp_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let d = hosted.desc();
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((footprint, rows, row_bytes, bytes))
}

/// The array slices intersecting a partial read. Whole volumes are handled
/// separately because their depth planes form one subresource.
fn read_slices(layout: &larp_formats::texture::Layout, offset: u64, end: u64) -> std::ops::Range<u32> {
    let stride = layout.slice_size;
    if offset >= end || stride == 0 {
        return 0..0;
    }
    let slices = u64::from(layout.slices);
    (offset / stride).min(slices) as u32..end.div_ceil(stride).min(slices) as u32
}

/// `layout` with the complete levels of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
fn relocated(
    layout: &larp_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
) -> larp_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        let (start, end) = place(layout, level as u32, slice);
        m.offset = if start >= offset && end - offset <= len { start - offset } else { 0 };
    }
    r
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(larp_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
) -> Detiled {
    let _zone = larp_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let Some(end) = offset.checked_add(len) else {
        d.misplaced = true;
        return d;
    };
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 0..1 } else if whole { 0..layout.slices } else { read_slices(layout, offset, end) };
    let levels = new.0.max(shift)..new.1.min(layout.desc.mips + shift);
    // Keep each slice contiguous, in the same order as the upload copies.
    let mut parts = Vec::new();
    let mut total = 0u64;
    for slice in slices {
        for level in levels.clone() {
            if !whole {
                let (a, b) = place(layout, level - shift, slice);
                if a < offset || b > end {
                    d.misplaced |= a < end && b > offset;
                    continue;
                }
            }
            let Some(sub) = subresource(shape, hosted, level, slice) else {
                d.misplaced = true;
                continue;
            };
            let Some((mut f, rows, row_bytes, n)) = footprint(hosted.desc(), sub) else {
                d.misplaced = true;
                continue;
            };
            total = total.next_multiple_of(PLACEMENT);
            f.Offset = total;
            total += n;
            parts.push((level, slice, sub, f, rows, row_bytes));
        }
    }
    if parts.is_empty() {
        d.misplaced = true;
        return d;
    }
    let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
        add(NO_UPLOAD, 1);
        return d;
    };
    let mut copies = Vec::with_capacity(parts.len());
    let mut detile_parts = Vec::with_capacity(levels.len());
    for these in parts.chunk_by(|a, b| a.1 == b.1) {
        let slice = these[0].1;
        // (The title's slice in the layout as it is; the one slice of a
        // relocated one.)
        // Whole reads already use the full layout. Borrow it instead of
        // cloning its mip metadata once per array/cube slice.
        let relocated_layout;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            relocated_layout = relocated(layout, slice, offset, len);
            (&relocated_layout, 0)
        };
        detile_parts.clear();
        detile_parts.extend(these.iter().map(|&(mip, _, _, footprint, rows, _)| {
            crate::texture::Part { mip: mip - shift, slice: in_layout, footprint, rows }
        }));
        if !crate::texture::detile_into(r, bytes, data, &detile_parts) {
            add(NOT_DETILED, 1);
            continue;
        }
        for &(level, slice, sub, f, rows, row_bytes) in these {
            d.done.push((level, slice));
            if hashes {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe { piece_hash(data, &f, rows, row_bytes) }));
            }
            add(count, u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth));
            if cpu && level == 0 {
                let mip = &layout.mips[0];
                // Only the single plane that the CPU layout describes.
                // RowPitch includes upload padding, even for block formats.
                if mip.depth == 1 && f.Footprint.Depth == 1 && mip.height <= rows
                    && let Some(width) = mip.width.checked_mul(layout.desc.element_bytes)
                    && width <= f.Footprint.RowPitch
                {
                    // SAFETY: detile_into just wrote these rows in the live
                    // cut. Its footprint is still relative to data.
                    let image = unsafe { tight_upload(data, &[(sub, f)], mip.height, width) };
                    d.cpu.push((slice, image));
                }
            }
            let mut f = f;
            f.Offset += at;
            copies.push((sub, f));
        }
    }
    if !copies.is_empty() {
        d.upload = Some(Op::Upload { into: hosted.clone(), buffer, copies });
        d.base = data.wrapping_sub(at as usize).cast_const();
    }
    d
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let extra: usize = slices.values().skip(1).map(Vec::len).sum();
    let mut images = slices.into_values();
    let mut bytes = images.next()?;
    bytes.reserve(extra);
    for image in images {
        bytes.extend_from_slice(&image);
    }
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

/// Completes `r`'s changes that are complete, oldest first: each only once
/// the one before it is.
fn advance(store: &mut Store, handle: u64, r: &mut Record) {
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else { break };
        complete(store, handle, r, c);
    }
}

/// The change `c` of `handle` is complete: the levels it keeps are copied on
/// the card from the texture the handle shows into its own, which the
/// handle shows from now on, and the drain makes the slots showing the
/// handle again after those copies. Its texture enters the store if it
/// holds every piece of its levels; the texture shown before is let go
/// ([`Store::release`]). A change found in the store shows its texture with
/// no copy (module comment, "Kept textures": the order).
fn complete(store: &mut Store, handle: u64, r: &mut Record, c: Change) {
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else { return };
    if c.found {
        let Some(name) = c.name else { return };
        // The texture it shows already: the change's hold is let go.
        if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
            store.release(name, &hosted);
            return;
        }
        exchange(handle, r, c.first, shape.clone(), hosted.clone(), Vec::new());
        if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
            store.release(old_name, old);
        }
        r.shown = Some((c.first, shape, hosted));
        (r.shown_name, r.shown_whole, r.shown_hashes) = (Some(name), true, c.found_hashes);
        return;
    }
    let layout = shape.layout();
    let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
    let missing = (c.new.0..c.new.1.min(layout.desc.mips))
        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
        .filter(|p| !c.done.contains(p))
        .count();
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                 whole: not uploaded",
                c.new.0, c.new.1
            )
        });
    }
    // The levels it holds already, with nothing brought: no change.
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, ..)| *first == c.first) {
        return;
    }
    // Whether it will hold every piece of its levels, and their hashes.
    let mut whole = missing == 0;
    let mut hashes = c.hashes;
    let mut ops = Vec::new();
    let kept: Vec<u32> = (c.first..layout.desc.mips).filter(|l| !(c.new.0..c.new.1).contains(l)).collect();
    if !kept.is_empty() {
        match &r.shown {
            Some((_, old_shape, old)) => {
                whole &= r.shown_whole;
                let mut subresources = Vec::new();
                let mut lacking = 0;
                for &level in &kept {
                    for slice in 0..slices {
                        match (subresource(old_shape, old, level, slice), subresource(&shape, &hosted, level, slice)) {
                            (Some(from), Some(to)) => {
                                subresources.push((from, to));
                                if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                                    hashes.insert((level, slice), h);
                                }
                            }
                            _ => lacking += 1,
                        }
                    }
                }
                if lacking > 0 {
                    whole = false;
                    premise(PLACE, || format!("handle {handle:#x}: {lacking} pieces of the levels it keeps are not in its texture"));
                }
                if !subresources.is_empty() {
                    ops.push(Op::Copy { from: old.clone(), into: hosted.clone(), subresources });
                }
            }
            None => {
                whole = false;
                premise(PLACE, || {
                    format!("handle {handle:#x} keeps levels {kept:?} it never held (its first change brought none): not uploaded")
                });
            }
        }
    }
    exchange(handle, r, c.first, shape.clone(), hosted.clone(), ops);
    let hashes = kept_check().then(|| Arc::new(hashes));
    let indexed = match c.name {
        Some(name) if whole => store.enter(name, r.key, &hosted, hashes.clone()).then_some(name),
        _ => None,
    };
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        store.release(old_name, old);
    }
    r.shown = Some((c.first, shape, hosted));
    (r.shown_name, r.shown_whole, r.shown_hashes) = (indexed, whole, hashes);
}

/// `hosted` (of `shape`, from title level `first`) is `handle`'s texture
/// from now on, after `ops`: the registry's entry and the ops under the
/// queue's lock, so a drain takes both or neither (its making of the
/// handle's slots finds the new entry). A texture no drain has sent waits
/// behind the handle's entry until the drain that takes these ops has
/// sent them (`crate::texevents::handle_shows`, `handle_sent`): that drain
/// finds it waiting, as the registry has it before the ops are queued.
fn exchange(handle: u64, r: &Record, first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>, mut ops: Vec<Op>) {
    ops.push(Op::Shows { handle, hosted: hosted.clone() });
    add(EXCHANGED, 1);
    let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
    crate::texevents::handle_shows(handle, r.key, first, shape, hosted);
    put(&mut queued, ops);
}

/// A plain image of a texture's level ([`cpu_image`]: level 0;
/// [`level_image`]: the level asked for): tight rows (of blocks for a
/// block-compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: std::sync::Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's)
    /// or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks) in `bytes`, and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not been detiled for it.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips(|m| match mip_record(m, handle) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

// ---------------------------------------------------------------------------
// Kept textures (module comment).

/// Frames after a drop when its bytes are taken to be free space of the
/// heaps by the allocator's own count: the slots that showed the texture keep it for up to
/// `crate::texevents`' two frames of linger, and its memory goes when the
/// submissions running at the drop have finished (`crate::host::retire`).
const GOING_FRAMES: u64 = 3;

/// A texture of the store.
struct Stored {
    hosted: Arc<Hosted>,
    /// The description it is of: a name found with another is not taken.
    key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since` in [`Store::kept`], of `bytes`.
    users: u32,
    since: u64,
    bytes: u64,
    /// When it was kept last (`crate::host::now_ms`), for `LARP_RAM_VRAM_KEPT_AGE_S`.
    kept_ms: u64,
    /// With [`kept_check`]: its pieces' hashes.
    hashes: Option<Arc<Hashes>>,
}

/// Every complete mip texture on the card by its name (module comment,
/// "Kept textures"). Under the handles' lock.
#[derive(Default)]
struct Store {
    by_name: HashMap<Name, Stored>,
    /// The kept side, least recently kept first: by when, the name.
    kept: BTreeMap<u64, Name>,
    tick: u64,
    kept_bytes: u64,
    /// Bytes dropped that the system may count still: submissions started
    /// and the frame at the drop, the bytes.
    going: VecDeque<(u64, u64, u64)>,
    /// The frame of the last look at the card's memory ([`Store::trim`]).
    looked: Option<u64>,
    /// The kept-side ceiling at that look (zero without a budget).
    limit: u64,
    /// MEM-PRO2 round 8 (`LARP_RAM_VRAM_KEPT_AGE_S`): names whose kept texture went by age,
    /// with its bytes; asked for again, counted as brought back (the title reads them again).
    aged: HashMap<Name, u64>,
}

impl Store {
    /// The texture of `name` for a change of a handle of description `key`
    /// (texinfo `texinfo`, for the premise), now one of its users, with its
    /// hashes; none: not on the card (counted).
    fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<(Arc<Hosted>, Option<Arc<Hashes>>)> {
        let Some(s) = self.by_name.get_mut(&name) else {
            add(NOT_FOUND, 1);
            if let Some(bytes) = self.aged.remove(&name) {
                crate::vramcut::KEPT.back(bytes);
            }
            return None;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!("{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}")
            });
            add(NOT_FOUND, 1);
            return None;
        }
        if s.hosted.unmade() {
            add(NOT_FOUND, 1);
            return None;
        }
        if s.users == 0 {
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(FROM_KEPT, 1);
            crate::vramcut::kept_hit(s.bytes);
        } else {
            add(FROM_SHOWN, 1);
        }
        s.users += 1;
        Some((s.hosted.clone(), s.hashes.clone()))
    }

    /// `hosted`, a complete texture of `name` that a handle shows from now
    /// on, made by a change that was not found: the store's, with that
    /// handle its user, unless a texture of the name has users already (it
    /// was read again while another was on its way: shown, not indexed). A
    /// kept one of the name is dropped for it.
    fn enter(&mut self, name: Name, key: [u32; 14], hosted: &Arc<Hosted>, hashes: Option<Arc<Hashes>>) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                add(NOT_INDEXED, 1);
                return false;
            }
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(SUPERSEDED, 1);
        }
        self.by_name.insert(name, Stored { hosted: hosted.clone(), key, users: 1, since: 0, bytes: 0, kept_ms: 0, hashes });
        true
    }

    /// One user of `name`'s texture `hosted` lets it go (a handle released,
    /// another texture shown in its place, a found change discarded). With
    /// none left it is kept, if the host made it; else it leaves the store.
    fn release(&mut self, name: Name, hosted: &Arc<Hosted>) {
        let Some(s) = self.by_name.get_mut(&name).filter(|s| Arc::ptr_eq(&s.hosted, hosted)) else { return };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let Some(bytes) = s.hosted.bytes() else {
            self.by_name.remove(&name);
            return;
        };
        self.tick += 1;
        (s.since, s.bytes, s.kept_ms) = (self.tick, bytes, crate::host::now_ms());
        self.kept.insert(self.tick, name);
        self.kept_bytes += bytes;
        add(KEPT_ENTERED, 1);
        self.trim();
    }

    /// Drops kept textures, least recently kept first, until the host
    /// textures' heaps have the free space the card's budget asks for
    /// (module comment, "The limit"; the bytes dropped whose textures may
    /// not have gone yet count as free). With no budget reported, nothing
    /// is kept. The card is queried once a frame. The ceiling is enforced
    /// at every keep because a frame can release tens of textures.
    fn trim(&mut self) {
        if self.kept.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        if let Some(age_s) = crate::vramcut::kept_age_s() {
            self.drop_aged(frame, crate::host::now_ms(), age_s * 1_000);
        }
        if self.looked == Some(frame) {
            self.trim_to_limit(frame);
            return;
        }
        self.looked = Some(frame);
        let finished = crate::host::finished();
        self.going.retain(|&(started, at, _)| finished < started || frame < at + GOING_FRAMES);
        let Some(f) = crate::cardmem::figures() else {
            premise(KEPT_NO_BUDGET, || {
                "the system reports no budget for the card's memory: nothing is kept, or up to LARP_KEPT_MIPS_MB if set"
                    .into()
            });
            self.limit = paged_limit(kept_limit(None, kept_cap()), PAGING_CAP.load(Relaxed));
            self.trim_to_limit(frame);
            return;
        };
        self.limit = paged_limit(kept_limit(Some(f.target()), kept_cap()), PAGING_CAP.load(Relaxed));
        self.trim_to_limit(frame);
        let going: u64 = self.going.iter().map(|g| g.2).sum();
        let asked = f.used.saturating_add(f.reserve()).saturating_sub(f.target());
        if asked == 0 {
            return;
        }
        let Some([heaps, taken]) = crate::texheap::bytes() else { return };
        let mut free = heaps.saturating_sub(taken) + going;
        while free < asked {
            let Some(bytes) = self.drop_oldest(frame) else { break };
            free += bytes;
        }
    }

    /// Drops the least recently kept textures until no more than `to` bytes
    /// are kept (paging, [`give_back_kept`]): the textures and bytes dropped.
    fn give_back_to(&mut self, to: u64) -> (u64, u64) {
        let sizes: Vec<u64> =
            self.kept.values().filter_map(|n| self.by_name.get(n)).map(|s| s.bytes).collect();
        let n = drops_for(&sizes, self.kept_bytes, to);
        let frame = crate::frame::current();
        let (mut count, mut bytes) = (0, 0);
        for _ in 0..n {
            let Some(b) = self.drop_oldest(frame) else { break };
            count += 1;
            bytes += b;
        }
        (count, bytes)
    }

    fn trim_to_limit(&mut self, frame: u64) {
        while self.limit == 0 || self.kept_bytes > self.limit {
            if self.drop_oldest(frame).is_none() {
                break;
            }
        }
    }

    /// The kept textures `which` picks leave the store (counted, as
    /// [`Store::drop_oldest`]'s): how many.
    fn drop_where(&mut self, frame: u64, which: impl Fn(&Stored) -> bool) -> u64 {
        self.drop_where_from(frame, 0, usize::MAX, which).0
    }

    /// [`Store::drop_where`] for `most` kept textures at most, those kept since `from` or later: how many
    /// were dropped, and from where to go on (`None`: that was the last).
    fn drop_where_from(&mut self, frame: u64, from: u64, most: usize, which: impl Fn(&Stored) -> bool) -> (u64, Option<u64>) {
        let (mut looked, mut last) = (0, from);
        let picked: Vec<u64> = self
            .kept
            .range(from..)
            .take(most)
            .inspect(|&(&since, _)| (looked, last) = (looked + 1, since))
            .filter(|(_, name)| self.by_name.get(name).is_some_and(&which))
            .map(|(&since, _)| since)
            .collect();
        let mut dropped = 0;
        for since in picked {
            if let Some(name) = self.kept.remove(&since) {
                self.drop_named(frame, name);
                dropped += 1;
            }
        }
        (dropped, (looked == most).then_some(last + 1))
    }

    /// MEM-PRO2 round 8 (`LARP_RAM_VRAM_KEPT_AGE_S`): the kept textures kept for `age_ms` or
    /// longer at `now` leave the store, oldest first (the kept side is in the order of keeping,
    /// so the look ends at the first younger one). A kept texture has no user: no handle shows
    /// it and no view reads it, so no draw waits for its going; a name asked again is read
    /// again by the title's streaming, as a texture never kept is.
    fn drop_aged(&mut self, frame: u64, now: u64, age_ms: u64) {
        while let Some((&since, &name)) = self.kept.first_key_value() {
            let Some(s) = self.by_name.get(&name) else {
                self.kept.remove(&since);
                continue;
            };
            if s.users != 0 || s.kept_ms.saturating_add(age_ms) > now {
                break;
            }
            self.kept.remove(&since);
            if let Some(bytes) = self.drop_named(frame, name) {
                crate::vramcut::KEPT.released(bytes);
                if self.aged.len() >= 1 << 16 {
                    self.aged.clear();
                }
                self.aged.insert(name, bytes);
            }
        }
    }

    /// The kept textures' bytes and, of them, those kept for `age_ms` or longer at `now`
    /// (`LARP_RAM_VRAM_HOLDERS`).
    fn kept_aged_bytes(&self, now: u64, age_ms: u64) -> (u64, u64) {
        let old = self
            .kept
            .values()
            .filter_map(|n| self.by_name.get(n))
            .filter(|s| s.kept_ms.saturating_add(age_ms) <= now)
            .map(|s| s.bytes)
            .sum();
        (self.kept_bytes, old)
    }

    /// The least recently kept texture leaves the store (counted): its
    /// bytes, none with nothing kept.
    fn drop_oldest(&mut self, frame: u64) -> Option<u64> {
        let (_, name) = self.kept.pop_first()?;
        self.drop_named(frame, name)
    }

    /// Kept texture `name`, out of [`Store::kept`] already, leaves the store
    /// (counted): its bytes.
    fn drop_named(&mut self, frame: u64, name: Name) -> Option<u64> {
        let s = self.by_name.remove(&name)?;
        self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
        self.going.push_back((crate::host::started(), frame, s.bytes));
        add(DROPPED, 1);
        add(DROPPED_BYTES, s.bytes);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED, 1);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED_BYTES, s.bytes);
        Some(s.bytes)
    }
}

/// Paging's ceiling on the kept textures (`LARP_STREAM_TRIM` with `mips`,
/// `crate::cpuhelp::stream`): `u64::MAX` (the default) is none; set, the
/// kept side holds no more than it while paging lasts.
static PAGING_CAP: AtomicU64 = AtomicU64::new(u64::MAX);

/// The kept side's ceiling with paging's (pure): the lower of the two.
fn paged_limit(limit: u64, paging: u64) -> u64 {
    limit.min(paging)
}

/// How many of the kept textures, least recently kept first (`sizes`, of
/// `kept` bytes in all), go so that no more than `to` bytes stay (pure).
fn drops_for(sizes: &[u64], kept: u64, to: u64) -> usize {
    let mut left = kept;
    let mut n = 0;
    for &b in sizes {
        if left <= to {
            break;
        }
        left = left.saturating_sub(b);
        n += 1;
    }
    n
}

/// Paging (`crate::cpuhelp::stream`): `Some(to)` drops the kept textures
/// down to `to` bytes now and holds the kept side under it until `None`
/// lifts the ceiling. Returns the textures and bytes dropped.
pub(crate) fn give_back_kept(to: Option<u64>) -> (u64, u64) {
    PAGING_CAP.store(to.unwrap_or(u64::MAX), Relaxed);
    let Some(to) = to else { return (0, 0) };
    let given = with_mips(|m| m.store.give_back_to(to));
    PAGING_GIVEN[0].fetch_add(given.0, Relaxed);
    PAGING_GIVEN[1].fetch_add(given.1, Relaxed);
    given
}

/// Kept textures dropped by paging and their bytes, since the start (at
/// [`give_back_kept`]; those the ceiling drops later count as drops of the
/// store's).
static PAGING_GIVEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`PAGING_GIVEN`].
pub(crate) fn paging_given() -> (u64, u64) {
    (PAGING_GIVEN[0].load(Relaxed), PAGING_GIVEN[1].load(Relaxed))
}

/// An explicit launch limit takes precedence over the target-based ceiling,
/// with a budget for the card's memory (`target`) or without one (then
/// nothing is kept unless the limit asks for it).
fn kept_limit(target: Option<u64>, cap: Option<u64>) -> u64 {
    match (cap, target) {
        (Some(cap), _) => cap,
        (None, Some(target)) => (target / 24).clamp(128 << 20, 512 << 20),
        (None, None) => 0,
    }
}

/// `LARP_KEPT_MIPS_MB=<n>`: an optional override of [`kept_limit`], in MiB.
fn kept_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_kept_cap(std::env::var("LARP_KEPT_MIPS_MB").ok().as_deref());
        if let Some(bytes) = cap {
            tracing::info!(mb = bytes >> 20, "kept mip levels: no more than this kept (LARP_KEPT_MIPS_MB)");
        }
        cap
    })
}

fn parse_kept_cap(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}

#[cfg(test)]
mod kept_cap_tests {
    use super::{drops_for, kept_limit, paged_limit, parse_kept_cap};

    #[test]
    fn paging_drops_the_oldest_kept_textures_down_to_its_ceiling() {
        // 4 textures, oldest first, 400 MB kept: down to 150 MB drops the
        // first three (100+100+100 -> 100 left), not two (F: 200 > 150).
        assert_eq!(drops_for(&[100, 100, 100, 100], 400, 150), 3);
        assert_eq!(drops_for(&[100, 100, 100, 100], 400, 0), 4);
        assert_eq!(drops_for(&[100, 100], 200, 500), 0);
        // The ceiling: none (u64::MAX) leaves the store's limit as before.
        assert_eq!(paged_limit(512 << 20, u64::MAX), 512 << 20);
        assert_eq!(paged_limit(512 << 20, 0), 0);
    }

    #[test]
    fn the_mip_ceiling_scales_with_the_target_and_honours_explicit_limits() {
        assert_eq!(kept_limit(Some(0), None), 128 << 20);
        assert_eq!(kept_limit(Some(7680 << 20), None), 320 << 20);
        assert_eq!(kept_limit(Some(u64::MAX), None), 512 << 20);
        assert_eq!(kept_limit(Some(7680 << 20), Some(0)), 0);
        assert_eq!(kept_limit(Some(7680 << 20), Some(1024 << 20)), 1024 << 20);
    }

    #[test]
    fn with_no_card_budget_only_an_explicit_limit_keeps_anything() {
        assert_eq!(kept_limit(None, None), 0);
        // LARP_KEPT_MIPS_MB still takes precedence (#2470 item 7).
        assert_eq!(kept_limit(None, Some(256 << 20)), 256 << 20);
        assert_eq!(kept_limit(None, Some(0)), 0);
    }

    #[test]
    fn the_cap_is_megabytes_and_unset_or_unreadable_is_no_cap() {
        assert_eq!(parse_kept_cap(None), None);
        assert_eq!(parse_kept_cap(Some("")), None);
        assert_eq!(parse_kept_cap(Some("lots")), None);
        assert_eq!(parse_kept_cap(Some("-1")), None);
        assert_eq!(parse_kept_cap(Some(" 512 ")), Some(512 << 20));
        assert_eq!(parse_kept_cap(Some("0")), Some(0));
        // Never overflows.
        assert_eq!(parse_kept_cap(Some("18446744073709551615")), Some(1 << 40));
    }
}
/// `LARP_RAM_VRAM_HOLDERS`: the kept textures' bytes and those kept `age_ms` or longer.
pub(crate) fn kept_aged(age_ms: u64) -> (u64, u64) {
    let now = crate::host::now_ms();
    with_mips(|m| m.store.kept_aged_bytes(now, age_ms))
}

/// The bytes of the kept textures (`crate::hostmem`'s line), under the
/// handles' lock.
pub(crate) fn kept_bytes() -> u64 {
    with_mips(|m| m.store.kept_bytes)
}

/// The store's look at the card's memory once a submission
/// (`Host::mips_send`).
pub(crate) fn submission() {
    // Port of larpcity #3035, vfrcp's fork (the code's own way since 21 Dec, formerly
    // `LARP_MIP_TRIM_ONCE`): the store is looked at the first submission of each title frame only.
    // Exact: the limit is computed once a frame (`Store::trim`), and every keep enforces it
    // (`Store::release`), so a later submission's look in the same frame finds nothing over it.
    if SUBMISSION_TRIMMED.load(Relaxed) <= crate::frame::current() {
        let _zone = larp_tracy::zone!("mips: store trim");
        trim_store_for_submission(&MIPS, &SUBMISSION_TRIMMED, crate::frame::current, Store::trim);
    }
    // After the trim: the once-a-frame rule is for the trim alone.
    if crate::compact::drain_on() {
        // (`LARP_RAM_TEX_HEAP_COMPACT`: heaps emptied whole, in place of the looks below)
        drain::submission();
    } else if crate::compact::textures()
        && compact_due(COMPACT_LOOKS.fetch_add(1, Relaxed), compact_clock(), COMPACT_RESUME_MS.load(Relaxed))
        && let Some(time) = crate::compact::time_for_a_look()
    {
        let _zone = larp_tracy::zone!("mips: texture compaction");
        with_mips(|m| compact(m, time));
    }
}

/// `LARP_RAM_TEX_HEAP_COMPACT`.
mod drain;
pub(crate) use drain::{beside, drain_off, drained};


/// The latest title frame a submission looked at the store in, plus one (0: none yet).
static SUBMISSION_TRIMMED: AtomicU64 = AtomicU64::new(0);

/// Looks at the store under its lock unless a submission did in this frame (asked again
/// under the lock: the frame may have moved on while this one waited).
fn trim_store_for_submission(
    mips: &Mutex<Option<Mips>>,
    trimmed: &AtomicU64,
    frame: impl FnOnce() -> u64,
    trim: impl FnOnce(&mut Store),
) {
    let mut mips = mips.lock().unwrap_or_else(|e| e.into_inner());
    let checked = frame() + 1;
    if trimmed.load(Relaxed) < checked {
        trim(&mut mips.get_or_insert_with(Mips::default).store);
        trimmed.store(checked, Relaxed);
    }
}

/// Must fail without the switch's rule: every submission would look (8, not 3).
#[cfg(test)]
#[test]
fn mip_trim_once_skips_later_submissions_of_a_frame() {
    let mips = Mutex::new(None);
    let trimmed = AtomicU64::new(0);
    let mut checks = 0;
    for frame in [0, 0, 0, 1, 1, 3, 2, 3] {
        trim_store_for_submission(&mips, &trimmed, || frame, |_| checks += 1);
    }
    assert_eq!(checks, 3);
}

#[test]
fn concurrent_mip_submissions_recheck_under_the_store_lock() {
    let mips = Mutex::new(None);
    let trimmed = AtomicU64::new(0);
    let frame = AtomicU64::new(0);
    let checks = AtomicU64::new(0);
    let ready = std::sync::Barrier::new(3);
    let wait = std::sync::Barrier::new(3);

    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                // Both callers miss the fast path in frame zero.
                assert!(trimmed.load(Relaxed) <= frame.load(Relaxed));
                ready.wait();
                wait.wait();
                trim_store_for_submission(&mips, &trimmed, || frame.load(Relaxed), |_| {
                    checks.fetch_add(1, Relaxed);
                });
            });
        }
        ready.wait();
        frame.store(1, Relaxed);
        wait.wait();
    });

    assert_eq!(checks.load(Relaxed), 1);
    assert_eq!(trimmed.load(Relaxed), 2);
}

// ---------------------------------------------------------------------------
// Compaction.
//
// A heap of the host textures' pools goes back to the system only when it is
// empty (`crate::texheap`), and the title's streamed textures come and go a
// few megabytes at a time: after a while of streaming most heaps hold a few
// textures each, and the free space between them is the card's memory held
// for nothing (on a 6 GB card in a drive, 37 heaps of 32 MB held 500 to 750
// MB of textures, the card past its budget by 740 MB). So while the pools'
// free space is past their slack (`crate::texheap::compaction_wanted`), the
// textures of the heaps that hold least (at most half their size,
// `crate::texheap::sparse`) are moved into the free space of fuller heaps,
// a few each submission: kept ones (`Store::kept`) are dropped, shown ones
// copied on the card into a texture placed there (`crate::texheap::relocate`,
// never a new heap) which the handles showing them show from then on, as a
// change's texture is (the copy and the exchange are one with a change's:
// [`exchange`], `Host::mips_send`). The texture left is retired as any
// texture a handle stops showing: the slots showing it keep it until their
// lists have finished. A heap whose textures are all gone is the allocator's
// to give back.
//
// What is moved: a handle's shown texture once its first drain's copy is
// behind every list (`Hosted::settled`), with no change of the handle open (a
// change copies from the texture shown at its completion), and every user of
// it a handle that shows it (the store's count): an open change of another
// handle that took it from the store would show it later. A loaded handle's
// texture is moved only while no resource object of the layer's holds it
// (`object_asked`: the object has the texture itself) and its upload has
// gone. Textures of several planes are left where they are.

/// The most bytes and textures moved at one look.
const COMPACT_MOST_BYTES: u64 = 32 << 20;
const COMPACT_MOST_TEXTURES: usize = 48;
/// The most sparse heaps looked at, and what a heap holds at most to be one
/// (thousandths of its size).
const COMPACT_HEAPS: usize = 64;
const SPARSE_MILLI: u64 = 500;
/// Submissions between two looks.
const COMPACT_EVERY: u64 = 4;
/// Relocations refused in a look before it ends (no room in fuller heaps).
const COMPACT_MOST_REFUSED: u32 = 4;

static COMPACT_LOOKS: AtomicU64 = AtomicU64::new(0);
/// Since the start: textures moved and their bytes, kept ones dropped from
/// sparse heaps, moves refused.
static COMPACTED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The subresources of a texture of `desc` with one plane; none for a format
/// of several planes (depth with stencil, video).
fn single_plane_subresources(desc: &D3D12_RESOURCE_DESC) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const PLANES: [DXGI_FORMAT; 13] = [
        DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        DXGI_FORMAT_NV12,
        DXGI_FORMAT_P010,
        DXGI_FORMAT_P016,
        DXGI_FORMAT_420_OPAQUE,
        DXGI_FORMAT_NV11,
    ];
    if PLANES.contains(&desc.Format) || desc.SampleDesc.Count != 1 {
        return None;
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    Some(u32::from(desc.MipLevels) * slices)
}

/// Larp-perf: after a look that moved nothing, the looks wait this long. A look goes through every handle's
/// record under the handles' lock; one each four submissions with nowhere to move to took the submission's
/// texture stage from 1-3 ms to 20 ms a frame on a 12 GB card (379 moves refused for room, the space found
/// again at every look). Their fault was this time; it must not come back with the port.
const COMPACT_IDLE: std::time::Duration = std::time::Duration::from_secs(5);
/// When the looks may start again ([`COMPACT_IDLE`]), as milliseconds from [`compact_clock`]'s start. (The
/// looks' count and time on the submitting threads: `crate::compact::TEXTURES`.)
static COMPACT_RESUME_MS: AtomicU64 = AtomicU64::new(0);

fn compact_clock() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// The compaction's looks since the start: how many went through the handles, and their time in ms.
pub(crate) fn compact_cost() -> (u64, f64) {
    crate::compact::TEXTURES.cost()
}

/// Whether a submission looks at all: one in [`COMPACT_EVERY`], and none before `resume` (both ms). Asked
/// before the handles' lock is taken.
fn compact_due(looks: u64, now: u64, resume: u64) -> bool {
    looks.is_multiple_of(COMPACT_EVERY) && now >= resume
}

/// When the looks may start again after one at `now` (ms) that moved `moved` textures ([`compact_look`]).
fn compact_resume(now: u64, moved: Option<usize>) -> Option<u64> {
    (moved == Some(0)).then(|| now + COMPACT_IDLE.as_millis() as u64)
}

/// One look of the compaction (comment above), under the handles' lock: a whole one, or with
/// `LARP_TEX_COMPACT_BUDGET_US` ([`compact_step`]) what the frame has `time` for.
fn compact(m: &mut Mips, time: crate::compact::Time) {
    let started = std::time::Instant::now();
    let (looked, moved) = match time {
        crate::compact::Time::All => {
            m.compacting = None;
            let moved = compact_look(m);
            (moved.is_some(), moved)
        }
        crate::compact::Time::Within(within) => {
            let Some(host) = crate::host::host() else { return };
            let mut cut = false;
            #[cfg(test)]
            let before = COMPACTED[0].load(Relaxed);
            let look = compact_step(
                m,
                compact_wanted,
                || crate::texheap::sparse(SPARSE_MILLI, COMPACT_HEAPS),
                || {
                    cut = started.elapsed() >= within;
                    cut
                },
                |m, g| move_group(m, host, g),
            );
            #[cfg(test)]
            if COMPACTED[0].load(Relaxed) > before {
                crate::host::compaction_tests::between_places();
            }
            crate::compact::spent(started.elapsed(), cut, matches!(look, Look::Through(_)));
            match look {
                Look::Nothing => (false, None),
                Look::Left => (true, None),
                Look::Through(moved) => (true, Some(moved)),
            }
        }
    };
    crate::compact::TEXTURES.looked(started, looked);
    if looked {
        crate::hitchline::waited(crate::hitchline::Wait::Compact, started.elapsed().as_micros() as u64);
    }
    if let Some(at) = compact_resume(compact_clock(), moved) {
        COMPACT_RESUME_MS.store(at, Relaxed);
    }
}

/// Must fail without the rest: a look every fourth submission, 150 a second at 600 submissions.
#[cfg(test)]
#[test]
fn the_compaction_rests_after_a_look_that_moved_nothing() {
    let looks_in_ten_seconds = |moved: Option<usize>| {
        let (mut resume, mut looked) = (0, 0);
        for submission in 0..6_000u64 {
            let now = submission * 10 / 6; // 600 a second
            if compact_due(submission, now, resume) {
                looked += 1;
                resume = compact_resume(now, moved).unwrap_or(resume);
            }
        }
        looked
    };
    assert_eq!(looks_in_ten_seconds(Some(0)), 2, "one at once, one after the rest");
    assert_eq!(looks_in_ten_seconds(Some(1)), 1_500, "while it moves, it goes on");
    assert_eq!(looks_in_ten_seconds(None), 1_500, "a look that asked nothing of the handles is cheap");
}

/// [`compact`]'s look: the textures moved, or `None` when nothing was looked for.
fn compact_look(m: &mut Mips) -> Option<usize> {
    if !compact_wanted() {
        return None;
    }
    let Some((sparse, free)) = crate::texheap::sparse(SPARSE_MILLI, COMPACT_HEAPS) else { return None };
    if sparse.is_empty() || free == 0 {
        return None;
    }
    let Some(host) = crate::host::host() else { return None };
    let heaps = ranks(&sparse);
    // Kept textures there go first: nothing shows them.
    let frame = crate::frame::current();
    let dropped = m.store.drop_where(frame, |s| heaps.contains_key(&s.hosted.heap()));
    COMPACTED[2].fetch_add(dropped, Relaxed);
    // The shown textures there, by texture: the handles showing each.
    let mut found = Found::default();
    found.look(&m.slots, 0..m.slots.len(), &heaps);
    let (mut moved, mut bytes, mut refused) = (0usize, 0u64, 0u32);
    for g in found.order(&m.store) {
        if moved >= COMPACT_MOST_TEXTURES || bytes >= COMPACT_MOST_BYTES || refused >= COMPACT_MOST_REFUSED {
            break;
        }
        match move_group(m, host, &g) {
            Moved::Skipped => {}
            Moved::Refused => refused += 1,
            Moved::To(size) => {
                moved += 1;
                bytes += size;
            }
        }
    }
    COMPACTED[0].fetch_add(moved as u64, Relaxed);
    COMPACTED[1].fetch_add(bytes, Relaxed);
    #[cfg(test)]
    if moved > 0 {
        crate::host::compaction_tests::between_places();
    }
    Some(moved)
}

/// Whether the pools' free space is worth moving textures for ([`compact_look`]'s first question).
fn compact_wanted() -> bool {
    let (Some([_, pooled, all]), Some([_, taken_all])) = (crate::texheap::blocks(), crate::texheap::bytes()) else {
        return false;
    };
    // The heaps of one texture each are full: what is taken in the pools.
    let taken = taken_all.saturating_sub(all.saturating_sub(pooled));
    // Past the card's target, the streaming pressure thins textures
    // (`crate::cardmem`): space stranded in the heaps is then worth moving
    // for even where it is a small share of them.
    let card_over = crate::cardmem::last_figures().is_some_and(|f| f.used > f.target());
    // MEM-CUT-1 `LARP_MEM_TEX_COMPACT`: a lowered trigger (off: the stock rule alone).
    let pct = crate::texheap::mem_compact_pct();
    let stock = crate::texheap::compaction_wanted(pooled, taken, crate::texheap::block(), card_over);
    if let Some(pct) = pct {
        mem_compact_note(pct, pooled, taken, stock);
    }
    crate::texheap::compaction_wanted_at(pooled, taken, crate::texheap::block(), card_over, pct)
}

/// The sparse heaps' places in their list.
fn ranks(sparse: &[u64]) -> HashMap<u64, usize> {
    sparse.iter().enumerate().map(|(i, &heap)| (heap, i)).collect()
}

/// A shown texture in a sparse heap: the heap's place among them, and the handles showing it.
struct Group {
    rank: usize,
    hosted: Weak<Hosted>,
    name: Option<Name>,
    handles: Vec<u64>,
}

impl Group {
    /// Every user of it shows it: no open change took it.
    fn whole(&self, store: &Store) -> bool {
        match self.name {
            Some(name) => store
                .by_name
                .get(&name)
                .is_some_and(|s| std::ptr::eq(Arc::as_ptr(&s.hosted), self.hosted.as_ptr()) && s.users as usize == self.handles.len()),
            None => self.handles.len() == 1,
        }
    }

    /// Whether it can be moved still, found by a look of an earlier submission: every one of its
    /// handles is there, shows it and has no change open, and no other user came.
    fn stands(&self, m: &mut Mips) -> bool {
        let Some(hosted) = self.hosted.upgrade() else { return false };
        self.whole(&m.store)
            && self.handles.iter().all(|&handle| {
                record_in(&mut m.slots, handle).is_ok_and(|r| {
                    r.shown_name == self.name
                        && r.shown.as_ref().is_some_and(|(_, _, shown)| Arc::ptr_eq(shown, &hosted))
                        && movable(r, &hosted)
                })
            })
    }
}

/// Whether the texture `hosted` that the handle of `r` shows can be moved, for that handle.
fn movable(r: &Record, hosted: &Hosted) -> bool {
    r.changes.is_empty()
        && hosted.settled()
        && r.loaded.as_ref().is_none_or(|l| l.objects == 0 && l.unsent.is_none() && l.sent)
}

/// The shown textures of the sparse heaps, by texture (its address; held weakly, so that no other gets
/// it meanwhile), and those that cannot be moved for one of their handles.
#[derive(Default)]
struct Found {
    /// In [`Found::part`]s, as one map of thousands took over a millisecond to grow, all at one handle.
    groups: [HashMap<usize, Group>; 32],
    blocked: HashSet<usize>,
}

impl Found {
    /// Which of the maps a texture is in.
    fn part(key: usize) -> usize {
        ((key >> 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize >> 59
    }

    /// Looks through the handles of `slots[range]`.
    fn look(&mut self, slots: &[Slot], range: std::ops::Range<usize>, heaps: &HashMap<u64, usize>) {
        for index in range {
            let slot = &slots[index];
            let Some(r) = slot.record.as_ref() else { continue };
            let Some((_, _, hosted)) = r.shown.as_ref() else { continue };
            let Some(&rank) = heaps.get(&hosted.heap()) else { continue };
            let key = Arc::as_ptr(hosted) as usize;
            if !movable(r, hosted) {
                self.blocked.insert(key);
                continue;
            }
            let handle = handle_of(index as u32, slot.generation);
            self.groups[Self::part(key)]
                .entry(key)
                .or_insert_with(|| Group { rank, hosted: Arc::downgrade(hosted), name: r.shown_name, handles: Vec::new() })
                .handles
                .push(handle);
        }
    }

    /// What can be moved, those of the heap that holds least first.
    fn order(self, store: &Store) -> Vec<Group> {
        let Found { groups, blocked } = self;
        let mut order: Vec<Group> =
            groups.into_iter().flatten().filter(|(key, g)| !blocked.contains(key) && g.whole(store)).map(|(_, g)| g).collect();
        order.sort_by_key(|g| g.rank);
        order
    }
}

/// What came of moving a texture ([`move_group`]).
enum Moved {
    /// It is none that is moved.
    Skipped,
    /// No fuller heap has room.
    Refused,
    /// Moved: its bytes.
    To(u64),
}

/// A place for a texture in a fuller heap.
enum Place {
    /// It is none that is moved.
    Skipped,
    /// No fuller heap has room.
    Refused,
    /// A texture like it there, with nothing in it, and its bytes.
    At(Arc<Hosted>, u64),
}

/// Makes a place for `hosted` in a fuller heap: the device's work of a move. It asks nothing of the handles,
/// so any thread may, without their lock ([`drain`]).
/// `holds`: as [`crate::texheap::relocate`].
fn place_for(host: &crate::host::Host, hosted: &Hosted, holds: u64) -> Place {
    let Some(old) = hosted.made() else { return Place::Skipped };
    if single_plane_subresources(hosted.desc()).is_none() {
        return Place::Skipped;
    }
    let Some((texture, size)) = crate::texheap::relocate(host, old, holds) else {
        COMPACTED[3].fetch_add(1, Relaxed);
        return Place::Refused;
    };
    Place::At(hosted.moved(texture, size), size)
}

/// Moves one texture to a fuller heap: its copy is queued, and its handles show it there from then on.
fn move_group(m: &mut Mips, host: &crate::host::Host, g: &Group) -> Moved {
    let Some(hosted) = g.hosted.upgrade() else { return Moved::Skipped };
    match place_for(host, &hosted, u64::MAX) {
        Place::Skipped => Moved::Skipped,
        Place::Refused => Moved::Refused,
        Place::At(new, size) => {
            show_moved(m, g, &hosted, new);
            Moved::To(size)
        }
    }
}

/// The handles of `g`, which show `hosted`, show `new` (of [`place_for`]) from here on, its copy queued.
fn show_moved(m: &mut Mips, g: &Group, hosted: &Arc<Hosted>, new: Arc<Hosted>) {
    let Some(count) = single_plane_subresources(hosted.desc()) else { return };
    // Its copy goes with the next submission: the handles name it from here on
    // (`crate::mips::level_image` copies out of what a handle shows).
    new.drain_marks().set_at_once();
    let mut ops = vec![Op::Copy { from: hosted.clone(), into: new.clone(), subresources: (0..count).map(|i| (i, i)).collect() }];
    for &handle in &g.handles {
        let Ok(r) = record_in(&mut m.slots, handle) else { continue };
        let Some((first, shape, _)) = r.shown.clone() else { continue };
        exchange(handle, r, first, shape.clone(), new.clone(), std::mem::take(&mut ops));
        r.shown = Some((first, shape, new.clone()));
        // (Moved twice before a drain: the first holds the levels.)
        if let Some(l) = r.loaded.as_mut()
            && (!hosted.unseen() || l.moved.strong_count() == 0)
        {
            l.moved = Arc::downgrade(hosted);
        }
    }
    if let Some(s) = g.name.and_then(|name| m.store.by_name.get_mut(&name))
        && Arc::ptr_eq(&s.hosted, hosted)
    {
        s.hosted = new;
    }
    crate::texheap::moved_out_of(hosted.heap());
}

// ---------------------------------------------------------------------------
// The compaction within a frame's time (`LARP_TEX_COMPACT_BUDGET_US`, `crate::compact`).
//
// A look is two things: the walk over every handle (0.4 ms in the logs' 2,971 looks), and the moves
// (12 us each, 48 at most). All of it is on the thread that submits, with the handles' lock held, which
// the storage workers need. A limit on the moves alone would not do: the walk would be made again for
// the few moves that fit after it. So a look that has used the frame's time stops where it is, in the
// walk or between two moves, lets the lock go, and the next one goes on from there ([`Job`]). What the
// walk found is a list of what to ask after, no more: before a texture is moved everything that let it
// be moved is asked again ([`Group::stands`]), and what does not stand any more is left to the next
// walk. So nothing is moved that a whole look in that submission would not have moved, and what is not
// moved now is moved later: the rest of the list first, then whatever the next walk finds.

/// What is looked at between two looks at the clock: kept textures, handles.
const KEPT_AT_ONCE: usize = 16;
const SLOTS_AT_ONCE: usize = 256;
/// How long what a walk found is moved from before the next walk, in milliseconds: the heaps that hold
/// least change as textures come and go.
const JOB_MS: u64 = 1_000;

/// A look under way.
struct Job {
    /// The sparse heaps at its start.
    heaps: HashMap<u64, usize>,
    at: At,
    moved: usize,
    refused: u32,
    /// When its moves end, on [`compact_clock`].
    until: u64,
}

/// How far it is.
enum At {
    /// The kept textures of the sparse heaps are dropped, from this one on.
    Kept(u64),
    /// The handles are looked through, from this slot on.
    Handles(usize, Found),
    /// What was found is moved.
    Moves(std::vec::IntoIter<Group>),
}

/// How a look within a time ended.
#[derive(Debug, PartialEq)]
enum Look {
    /// Nothing was to be looked for.
    Nothing,
    /// There is more to do, or a new walk to make.
    Left,
    /// All that was found was gone through, or no fuller heap had room: the textures moved in all.
    Through(usize),
}

/// A look that stops once `over` says the time is used; a piece of the work at least is done each time.
/// `shift` moves one texture ([`move_group`]).
fn compact_step(
    m: &mut Mips,
    wanted: impl FnOnce() -> bool,
    sparse: impl FnOnce() -> Option<(Vec<u64>, u64)>,
    mut over: impl FnMut() -> bool,
    mut shift: impl FnMut(&mut Mips, &Group) -> Moved,
) -> Look {
    if !wanted() {
        m.compacting = None;
        return Look::Nothing;
    }
    let mut job = match m.compacting.take() {
        Some(job) => job,
        None => match sparse() {
            Some((heaps, free)) if !heaps.is_empty() && free != 0 => {
                Job { heaps: ranks(&heaps), at: At::Kept(0), moved: 0, refused: 0, until: 0 }
            }
            _ => return Look::Nothing,
        },
    };
    let (mut moved, mut bytes) = (0usize, 0u64);
    loop {
        job.at = match job.at {
            At::Kept(from) => {
                let heaps = &job.heaps;
                let (dropped, next) = m
                    .store
                    .drop_where_from(crate::frame::current(), from, KEPT_AT_ONCE, |s| heaps.contains_key(&s.hosted.heap()));
                COMPACTED[2].fetch_add(dropped, Relaxed);
                next.map_or_else(|| At::Handles(0, Found::default()), At::Kept)
            }
            At::Handles(from, mut found) => {
                let to = (from + SLOTS_AT_ONCE).min(m.slots.len());
                found.look(&m.slots, from.min(to)..to, &job.heaps);
                if to < m.slots.len() {
                    At::Handles(to, found)
                } else {
                    job.until = compact_clock() + JOB_MS;
                    At::Moves(found.order(&m.store).into_iter())
                }
            }
            At::Moves(mut order) => {
                let Some(g) = order.next() else { return Look::Through(job.moved) };
                if g.stands(m) {
                    match shift(m, &g) {
                        Moved::Skipped => {}
                        Moved::Refused => job.refused += 1,
                        Moved::To(size) => {
                            moved += 1;
                            bytes += size;
                            job.moved += 1;
                            COMPACTED[0].fetch_add(1, Relaxed);
                            COMPACTED[1].fetch_add(size, Relaxed);
                        }
                    }
                }
                if job.refused >= COMPACT_MOST_REFUSED {
                    return Look::Through(job.moved);
                }
                if compact_clock() >= job.until {
                    return Look::Left;
                }
                At::Moves(order)
            }
        };
        if moved >= COMPACT_MOST_TEXTURES || bytes >= COMPACT_MOST_BYTES || over() {
            m.compacting = Some(job);
            return Look::Left;
        }
    }
}

/// MEM-CUT-1 (`LARP_MEM_TEX_COMPACT`): the pools' heaps' bytes and free bytes at their most
/// since the start, and when the line was last written (ms of [`compact_clock`]).
static MEM_COMPACT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The line's interval.
const MEM_COMPACT_EVERY_MS: u64 = 30_000;

/// With `LARP_MEM_TEX_COMPACT` on: notes the pools' heaps (`pooled` bytes, `taken` of them)
/// at a look, and every [`MEM_COMPACT_EVERY_MS`] writes what the compaction gave back: the free
/// space at its most and now (the MB saved), the heaps then and now, the moves since the start.
/// `stock`: whether the stock rule alone would compact now.
fn mem_compact_note(pct: u64, pooled: u64, taken: u64, stock: bool) {
    let free = pooled.saturating_sub(taken);
    let most_heaps = MEM_COMPACT[0].fetch_max(pooled, Relaxed).max(pooled);
    let most_free = MEM_COMPACT[1].fetch_max(free, Relaxed).max(free);
    let now = compact_clock();
    let last = MEM_COMPACT[2].load(Relaxed);
    if now < last + MEM_COMPACT_EVERY_MS
        || MEM_COMPACT[2].compare_exchange(last, now, Relaxed, Relaxed).is_err()
    {
        return;
    }
    let [moved, moved_bytes, dropped, refused] = compacted();
    tracing::info!(
        "texture heaps (LARP_MEM_TEX_COMPACT={pct}%): heaps {} MB (most {}), taken {} MB, free {} MB (most {}): \
         {} MB saved against the most free; the stock rule would {}compact now; since the start {moved} textures \
         moved ({} MB), {dropped} kept textures dropped, {refused} moves refused for room",
        pooled >> 20,
        most_heaps >> 20,
        taken >> 20,
        free >> 20,
        most_free >> 20,
        most_free.saturating_sub(free) >> 20,
        if stock { "" } else { "not " },
        moved_bytes >> 20,
    );
}

/// The compaction since the start (the budget's line, `crate::cardmem`):
/// textures moved, their bytes, kept textures dropped from sparse heaps,
/// moves refused for room.
pub(crate) fn compacted() -> [u64; 4] {
    std::array::from_fn(|i| COMPACTED[i].load(Relaxed))
}

/// Diagnostics builds with `LARP_KEPT_CHECK=1` (read once): a change
/// answered from the store is still read and detiled as before, and the
/// hash of each piece it detiles is compared with the hash of what filled
/// the found texture there ([`Stored::hashes`], made at its fill and
/// carried through the card copies of the levels a change keeps). The
/// found texture is the one shown all the same.
fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LARP_KEPT_CHECK").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// How many differences [`compare`] says, each with its piece.
const DIFFERENCES_SAID: u64 = 8;
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// The pieces a read for the check detiled (`hashes`) against what filled
/// the found texture: counted compared and different, the first few said.
fn compare(check: &Check, handle: u64, hashes: &[((u32, u32), u64)]) {
    for &((level, slice), hash) in hashes {
        let Some(&(expected, kind, shifted)) = check.expected.as_ref().and_then(|e| e.get(&(level, slice))) else {
            add(CHECK_UNCOMPARED, 1);
            continue;
        };
        add(CHECK_COMPARED, 1);
        if expected == hash {
            continue;
        }
        add(CHECK_DIFFERENT, 1);
        let what = || {
            format!(
                "{:?}: level {level} slice {slice} read by handle {handle:#x} ({:?}, shifted {}) differs from what filled \
                 the found texture there (read by a handle {kind:?}, shifted {shifted})",
                check.name, check.kind, check.shifted
            )
        };
        if DIFFERENCES.fetch_add(1, Relaxed) < DIFFERENCES_SAID {
            tracing::debug!("kept mip textures: the check: {}", what());
        }
        premise(KEPT_DIFFERENT, what);
    }
}

// ---------------------------------------------------------------------------
// Loaded handles.

/// A loaded texture at its place (`tex_init_loaded_q`, replaced whole in
/// the front end): what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (its address: a name for the
    /// diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, whole there (a resource's
    /// chunks are read before its place), and their size.
    pub memory: usize,
    pub size: u64,
    /// Maximum prefix the title's CPU row reader can address for this width.
    pub row_prefix_len: usize,
}

// Keep the last image across promotions: level_image cannot read the
// texture while an object owns it. Rebuild each image independently when idle.
struct Snapshot {
    bytes: Arc<[u8]>,
    stale: bool,
}

/// A loaded handle's own part of its record.
struct Loading {
    /// The texture's memory field names the handle ([`field_names`]), and
    /// whether the front end has said so once (before that the handle lives
    /// whatever names it: the title is creating its resource).
    field: bool,
    told: bool,
    /// The layer's resource objects at the handle that live
    /// (`crate::resource` `at_handle`).
    objects: u32,
    /// Original bytes, including tile padding that no GPU readback can supply.
    /// Eligible only as a stale fallback once an object can change the texture.
    row_prefix: Option<Arc<[u8]>>,
    ramp: Option<Snapshot>,
    rebuilt_rows: Option<Snapshot>,
    /// Detect a promotion and release during an unlocked readback.
    object_epoch: u64,
    /// Its upload while the drain has not sent it ([`sent`]): where
    /// [`level_image`] reads its levels; and whether the drain has sent its
    /// upload and exchange (its texture is in its resting state from then).
    unsent: Option<Unsent>,
    sent: bool,
    /// The texture it showed before it was moved to another heap ([`move_group`]), while the move's
    /// copy is not on the queue: read in place of the new one, which holds nothing until then.
    moved: std::sync::Weak<Hosted>,
}

impl Loading {
    fn promoted(&mut self) {
        // Even a read-only initial layout can transition to a write.
        if let Some(prefix) = self.row_prefix.take()
            && self.rebuilt_rows.as_ref().is_none_or(|old| old.bytes.len() < prefix.len())
        {
            self.rebuilt_rows = Some(Snapshot { bytes: prefix, stale: true });
        } else if let Some(s) = &mut self.rebuilt_rows {
            s.stale = true;
        }
        if let Some(s) = &mut self.ramp {
            s.stale = true;
        }
        self.object_epoch = self.object_epoch.wrapping_add(1);
    }

    fn can_cache(&self, epoch: u64) -> bool {
        self.objects == 0 && self.object_epoch == epoch
    }
}

/// A loaded handle's upload memory, kept until its upload is on the queue.
struct Unsent {
    /// Keeps the memory mapped.
    buffer: ID3D12Resource,
    /// The mapping's start: the footprints' offsets are from there.
    base: *const u8,
    copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: detiling finishes before publication. The upload allocation is
// dedicated or cut from an append-only arena, and the card only reads it.
unsafe impl Send for Unsent {}

thread_local! {
    /// The loaded textures handed out on this thread since its last place
    /// ended ([`placed_pages`]): handle, memory, bytes.
    static NOTES: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A handle for loaded texture `l`, its texture complete at once: the bytes
/// at `l.memory` are detiled here, on the calling thread, into upload
/// memory by the full layout of `l.desc` (the levels and places the texture
/// events take for the description, `crate::texevents::handle_shape`), and
/// their upload is queued for the next submission's drain; the handle shows
/// that texture from now on, and its level set never changes. The texture
/// rests in the shader-read and copy-source states
/// (`crate::texevents::Hosted::for_loaded`). Its range is noted for this
/// thread's place ([`placed_pages`]). Never 0.
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _zone = larp_tracy::zone!("mips: a loaded texture handed out");
    add(LOADED_HANDED, 1);
    let key = crate::resource::placed_desc_key(&l.desc);
    let shape = crate::texevents::handle_shape(&key, 0);
    let hosted = shape.as_deref().and_then(Hosted::for_loaded);
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0).then(|| Arc::from(&bytes[..prefix_len]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            row_prefix,
            ramp: None,
            rebuilt_rows: None,
            object_epoch: 0,
            unsent: None,
            sent: false,
            moved: Default::default(),
        })),
    };
    let mut ops = Vec::new();
    match (&shape, &hosted) {
        (Some(shape), Some(hosted)) if !bytes.is_empty() => {
            let mips = shape.layout().desc.mips;
            let d = detile(shape, hosted, (0, mips), 0, bytes, false, None, LOADED_BYTES, false);
            let layout = shape.layout();
            let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
            let missing = (mips * slices) as usize - d.done.len().min((mips * slices) as usize);
            if d.misplaced || missing > 0 {
                premise(PLACE, || {
                    format!(
                        "loaded texture {texture:#x}: {missing} of its (level, slice) pieces are not in its {:#x} bytes \
                         where the layout puts them (size {:#x}): not uploaded",
                        l.size, layout.size
                    )
                });
            }
            if let Some(Op::Upload { buffer, copies, .. }) = &d.upload
                && let Some(loading) = record.loaded.as_mut()
            {
                loading.unsent = Some(Unsent { buffer: buffer.clone(), base: d.base, copies: copies.clone() });
            }
            ops.extend(d.upload);
            ops.push(Op::Shows { handle: 0, hosted: hosted.clone() });
            record.shown = Some((0, shape.clone(), hosted.clone()));
        }
        _ => premise(PLACE, || {
            format!(
                "the layout library knows no console layout of loaded texture {texture:#x}'s description, or it has \
                 no bytes: it is not uploaded"
            )
        }),
    }
    let handle = with_mips(|m| {
        let handle = insert(m, record);
        if handle == HANDLE {
            return handle;
        }
        // The entry and the ops under the queue's lock, as at a change's
        // completion: a drain takes both or neither.
        if let (Some(shape), Some(hosted)) = (&shape, &hosted)
            && let Some(Op::Shows { handle: h, .. }) = ops.last_mut()
        {
            *h = handle;
            let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
            crate::texevents::handle_shows(handle, key, 0, shape.clone(), hosted.clone());
            put(&mut queued, ops);
        }
        handle
    });
    if handle != HANDLE {
        NOTES.with(|n| n.borrow_mut().push((handle, l.memory, l.size as usize)));
    }
    handle
}

/// The host texture `handle` shows, for tests.
#[cfg(test)]
pub(crate) fn shown_for_test(handle: u64) -> Option<ID3D12Resource> {
    with_mips(|m| record(m, handle).ok()?.shown.as_ref()?.2.made().cloned())
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    with_mips(|m| record(m, handle).is_ok_and(|r| r.loaded.is_some()))
}

/// Share a loaded texture's plain colour ramp. Build it outside the lock,
/// caching only if no resource object intervened.
pub fn ramp_image(handle: u64, build: impl FnOnce() -> Option<Arc<[u8]>>) -> Option<Arc<[u8]>> {
    let (cached, epoch) = with_mips(|m| {
        let l = record(m, handle).ok()?.loaded.as_ref()?;
        let cached = l.ramp.as_ref().filter(|s| !s.stale || l.objects > 0).map(|s| s.bytes.clone());
        Some((cached, l.object_epoch))
    })?;
    if cached.is_some() {
        return cached;
    }
    let Some(image) = build() else {
        let fallback = with_mips(|m| {
            let l = record(m, handle).ok()?.loaded.as_ref()?;
            l.ramp.as_ref().map(|s| s.bytes.clone())
        })?;
        premise(NOT_READ, || format!("using retained colour ramp for loaded handle {handle:#x} after readback failed"));
        return Some(fallback);
    };
    with_mips(|m| {
        let l = record(m, handle).ok()?.loaded.as_mut()?;
        if !l.can_cache(epoch) {
            return Some(image);
        }
        if let Some(old) = l.ramp.as_ref().filter(|s| !s.stale) {
            return Some(old.bytes.clone());
        }
        l.ramp = Some(Snapshot { bytes: image.clone(), stale: false });
        Some(image)
    })
}

/// Whether the texture's memory field names loaded handle `handle`: true
/// when `tex_create_d3d_resource` has returned and kept it there, false
/// when it has not (it kept 0, or took a committed way) and from the
/// replaced `tex_release`. The handle is released when neither the field
/// nor an object of the layer's names it any more; one that nothing names
/// when the front end first says is counted. Idempotent; a handle of the
/// other kind, or one not known, is left alone.
pub fn field_names(handle: u64, names: bool) {
    set_field(handle, names, None);
}

/// Clear a field lost during promotion only for its original texture.
/// A different texture can refer to the same resource object.
pub fn promoted_released(handle: u64, texture: usize) {
    set_field(handle, false, Some(texture));
}

fn set_field(handle: u64, names: bool, owner: Option<usize>) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        if owner.is_some_and(|texture| texture != r.range.texinfo) {
            return;
        }
        let Some(l) = r.loaded.as_mut() else { return };
        let first = !l.told;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return;
        }
        if first {
            add(UNNAMED, 1);
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The answer to an object asked for at a handle (`crate::resource`
/// `create_at_address`, device method 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object, as before.
    Mip,
    /// A loaded handle: an object whose texture is this one, in this
    /// resting state (a host resource state).
    Loaded(ID3D12Resource, u32),
    /// Refused (said).
    Refused,
}

/// An object of description `words` in initial layout `layout` (the title's
/// barrier layout) asked for at `handle`. At a loaded handle the object
/// names the handle from here until [`object_gone`] (also when its texture
/// cannot be made: then it is gone here).
pub(crate) fn object_asked(handle: u64, words: &[u32; 14], layout: u32) -> AtHandle {
    let hosted = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                add(OBJECTS_ASKED, 1);
                premise(kind, || format!("a resource object asked for at {handle:#x}"));
                return Err(AtHandle::Mip);
            }
        };
        if r.loaded.is_none() {
            add(OBJECTS_ASKED, 1);
            return Err(AtHandle::Mip);
        }
        let texinfo = r.range.texinfo;
        // The description's layout word (11) names how the memory at the
        // address is tiled. The title leaves it 0 where the place named
        // one, in the place's own tracked path (`tex_create_d3d_resource`,
        // its description made with no swizzle allowed, 0x14193E066) and in
        // the promotion of a placed texture
        // (`tex_ensure_d3d_resource_at_address` 0x1456F7FC0): the object is
        // of the same texels, which the handle's texture holds detiled, so
        // a 0 there is the handle's own.
        let mut asked = crate::resource::placed_desc_key(words);
        if asked[11] == 0 {
            asked[11] = r.key[11];
        }
        if asked != r.key {
            premise(OTHER_DESC, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {:x?}: refused",
                    r.key
                )
            });
            return Err(AtHandle::Refused);
        }
        // The title's barrier layouts that write: render target, unordered access,
        // depth write, copy and resolve destination, and the queue-specific
        // unordered access and copy destination ones.
        const WRITES: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];
        if WRITES.contains(&layout) {
            premise(LAYOUT, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) in layout {layout}, \
                     which writes"
                )
            });
        }
        let Some((_, _, hosted)) = r.shown.clone() else {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, which has no texture: refused"));
            return Err(AtHandle::Refused);
        };
        if let Some(l) = r.loaded.as_mut() {
            l.objects += 1;
            l.object_epoch = l.object_epoch.wrapping_add(1);
        }
        Ok(hosted)
    });
    let hosted = match hosted {
        Ok(hosted) => hosted,
        Err(answer) => return answer,
    };
    // Made outside the handles' lock (the object names the handle already,
    // so it lives meanwhile).
    match hosted.texture(crate::texevents::Maker::Slot) {
        Some(texture) => {
            // The reference acquired above pins the record. Discard the
            // original placement before publishing the object.
            with_mips(|m| {
                if let Ok(r) = record(m, handle)
                    && let Some(l) = r.loaded.as_mut()
                {
                    l.promoted();
                }
            });
            add(OBJECTS_MADE, 1);
            AtHandle::Loaded(texture.clone(), hosted.rest().0 as u32)
        }
        None => {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, whose texture the host did not make: refused"));
            object_gone(handle);
            AtHandle::Refused
        }
    }
}

/// The layer's object at loaded handle `handle` is gone (the title's last
/// Release landed, or the object was refused): it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return;
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The title mapped the layer's object at loaded handle `handle`: it is
/// given the handle, which faults where it is used as an address.
pub(crate) fn object_mapped(handle: u64) {
    premise(MAPPED, || format!("the resource object at loaded handle {handle:#x} was mapped: given the handle"));
}

/// A texture view (`view`) or object of the title's, of description `desc`,
/// at `address` in the streaming arena. A resource's texture there is a
/// loaded texture, at its handle; the title's kind-3 external allocations
/// are in the arena too and hold textures of their own at their address
/// (the video planes, the composed sets, the render targets made in them),
/// which no place
/// covers. So the premise is broken by a texture in a resource's physical
/// chunk: one already placed (a streamed final range,
/// `crate::streamed::placed`), or one this thread's place is making, which
/// is known only at its end ([`placed_arena_textures`]): the texture is
/// noted for this thread until then.
pub(crate) fn arena_texture(address: u64, view: bool, desc: &[u32; 14]) {
    if crate::finals::in_class(crate::finals::Class::Streamed, address as usize) {
        in_chunk(address, view, desc);
        return;
    }
    ARENA_NOTES.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() == ARENA_NOTED {
            n.pop_front();
        }
        n.push_back((address, view, *desc));
    });
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's physical chunks): the arena textures noted on this thread
/// since its last place that lie in one of them break the premise; the
/// notes go, whatever they were.
pub(crate) fn placed_arena_textures(chunks: &[(usize, usize)]) {
    let notes = ARENA_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    for (address, view, desc) in notes {
        let at = address as usize;
        if chunks.iter().any(|&(c, n)| at >= c && at - c < n) {
            in_chunk(address, view, &desc);
        }
    }
}

/// A texture of the title's in a resource's chunk ([`arena_texture`]).
/// Beside the premise's count, each kind and description is said the first
/// time it is seen, so a run names what the title makes there (the first
/// [`ARENA_SAID`] of them).
fn in_chunk(address: u64, view: bool, desc: &[u32; 14]) {
    let kind = if view { "view" } else { "object" };
    premise(ARENA, || format!("a texture {kind} at {address:#x}, in a resource's chunk, of description {desc:x?}"));
    let mut seen = ARENA_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < ARENA_SAID && seen.insert((view, *desc)) {
        tracing::debug!(
            "mip handles: a texture {kind} in a resource's chunk of a description not seen there before \
             (number {} of at most {ARENA_SAID} said): at {address:#x}, description {desc:x?}",
            seen.len()
        );
    }
}

/// How many distinct textures in a resource's chunk [`in_chunk`] says.
const ARENA_SAID: usize = 64;
static ARENA_SEEN: Mutex<BTreeSet<(bool, [u32; 14])>> = Mutex::new(BTreeSet::new());

/// The arena textures a thread notes at most until its next place ends:
/// the oldest go first (a thread that never places, a view writer, holds
/// no more).
const ARENA_NOTED: usize = 256;

thread_local! {
    /// The arena textures not in a placed chunk made on this thread since
    /// its last place ended ([`arena_texture`]): address, view, description.
    static ARENA_NOTES: std::cell::RefCell<VecDeque<(u64, bool, [u32; 14])>> =
        const { std::cell::RefCell::new(VecDeque::new()) };
}

/// The drain sent the uploads queued ahead of `handle`'s exchange
/// (`Host::mips_send`, after its list is on the graphics queue): a loaded
/// handle's levels are read on the card from here on ([`level_image`]),
/// and its upload memory goes.
pub(crate) fn sent(handle: u64) {
    if !defer_sent() { return with_mips(|m| mark_sent(m, handle)); }
    if let Ok(mut g) = MIPS.try_lock() {
        let m = g.get_or_insert_with(Mips::default);
        drain_sent(m);
        mark_sent(m, handle);
    } else {
        SENT_STACK.push(handle);
    }
    try_drain_sent();
}

fn defer_sent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MIPS_DEFER_SENT").as_deref() == Ok("1"))
}

fn mark_sent(m: &mut Mips, handle: u64) {
    // record validates the generation, so release/reallocation cancels old notifications.
    if let Ok(r) = record(m, handle) && let Some(l) = r.loaded.as_mut() {
        l.unsent = None;
        l.sent = true;
        // (One moved since then keeps its old texture until that copy is on the queue too.)
        if r.shown.as_ref().is_none_or(|(_, _, hosted)| !hosted.unseen()) {
            l.moved = Default::default();
        }
    }
}

struct SentNode(u64, *mut SentNode);
struct SentStack(std::sync::atomic::AtomicPtr<SentNode>);
static SENT_STACK: SentStack = SentStack(std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()));

impl SentStack {
    fn push(&self, handle: u64) {
        use std::sync::atomic::Ordering::SeqCst;
        let mut node = Box::new(SentNode(handle, self.0.load(SeqCst)));
        loop {
            let prev = node.1;
            let raw = Box::into_raw(node);
            match self.0.compare_exchange(prev, raw, SeqCst, SeqCst) {
                Ok(_) => return,
                Err(head) => {
                    // SAFETY: failed publication leaves this node exclusively ours.
                    node = unsafe { Box::from_raw(raw) };
                    node.1 = head;
                }
            }
        }
    }

    fn drain(&self, mut mark: impl FnMut(u64)) {
        let mut ptr = self.0.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::SeqCst);
        while !ptr.is_null() {
            // SAFETY: swap detached the entire chain. Producers never dereference the old head.
            let node = unsafe { Box::from_raw(ptr) };
            ptr = node.1;
            mark(node.0);
        }
    }
}

fn drain_sent(m: &mut Mips) {
    SENT_STACK.drain(|h| mark_sent(m, h));
}

fn try_drain_sent() {
    // Check after unlock, including after a drain, to cover a producer
    // racing the last swap while this thread still owned MIPS.
    while !SENT_STACK.0.load(std::sync::atomic::Ordering::SeqCst).is_null() {
        let Ok(mut g) = MIPS.try_lock() else { return };
        drain_sent(g.get_or_insert_with(Mips::default));
    }
}

#[test]
fn sent_stack_concurrent_publication() {
    let queue = SentStack(std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()));
    let mut got = Vec::new();
    std::thread::scope(|s| {
        for i in 0..4 {
            let q = &queue;
            s.spawn(move || for j in 0..100 { q.push(i * 100 + j); });
        }
        queue.drain(|h| got.push(h));
    });
    queue.drain(|h| got.push(h));
    got.sort_unstable();
    assert_eq!(got, (0..400).collect::<Vec<_>>());
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture: tight rows (of blocks), slices in order. From its
/// upload memory while the drain has not sent its upload; else copied on
/// the card into a read-back buffer by a list of the layer's own on the
/// graphics queue, behind the upload, with a fence of its own, which this
/// thread waits for (`Host::read_now`). The texture is in its resting
/// state, which a copy reads, as no list moves a texture with no object.
/// None, with the premise said: not a live loaded handle, a texture with a
/// resource object (its state is the title's lists'), a level not held.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    let _zone = larp_tracy::zone!("mips: a loaded level's image");
    enum Got {
        Upload(ID3D12Resource, *const u8, Plan),
        Card(Arc<Hosted>, Plan),
    }
    let got = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_ref() else {
            premise(OTHER_KIND, || format!("level_image({handle:#x}, {level}) of a mip handle"));
            return None;
        };
        if l.objects > 0 {
            premise(READ_OBJECT, || {
                format!("level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) asked for: it has a resource object")
            });
            return None;
        }
        let Some((_, shape, hosted)) = r.shown.clone() else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it has no texture"));
            return None;
        };
        // (Moved, and the drain has not sent the copy: both rest in the same state.)
        let hosted = if l.unsent.is_none() { l.moved.upgrade().unwrap_or(hosted) } else { hosted };
        let Some(mut plan) = plan(&shape, &hosted, level) else {
            premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it does not hold it"));
            return None;
        };
        match &l.unsent {
            Some(u) => {
                if let Err(sub) = upload_footprints(&mut plan.parts, &u.copies) {
                    premise(NOT_READ, || {
                        format!("level {level} of loaded handle {handle:#x} asked for: subresource {sub} was not detiled")
                    });
                    return None;
                }
                Some(Got::Upload(u.buffer.clone(), u.base, plan))
            }
            None if l.sent => Some(Got::Card(hosted, plan)),
            None => {
                premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} asked for: it had no upload memory"));
                None
            }
        }
    })?;
    let (hosted, plan) = match got {
        Got::Upload(buffer, base, plan) => {
            // SAFETY: the cloned resource keeps the mapping alive even if
            // the handle is sent or released. The footprints name an
            // immutable upload cut; the drain can read it concurrently.
            let bytes = unsafe { tight_upload(base, &plan.parts, plan.rows, plan.row_bytes) };
            drop(buffer);
            add(IMAGES_UPLOAD, 1);
            return Some(plan.image(bytes));
        }
        Got::Card(hosted, plan) => (hosted, plan),
    };
    let began = std::time::Instant::now();
    let read = crate::host::host()
        .zip(hosted.made())
        .and_then(|(host, texture)| host.read_now(texture, &plan.parts, plan.total));
    add(WAIT_US, began.elapsed().as_micros() as u64);
    let Some(bytes) = read else {
        premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} could not be read back from the card"));
        return None;
    };
    add(IMAGES_CARD, 1);
    // SAFETY: the read-back buffer's bytes hold each footprint.
    let bytes = unsafe { tight(bytes.as_ptr(), &plan.parts, plan.rows, plan.row_bytes) };
    Some(plan.image(bytes))
}

fn covering_prefix(bytes: &Option<Arc<[u8]>>, len: usize, size: u64) -> Option<Arc<[u8]>> {
    bytes.as_ref().filter(|bytes| bytes.len() >= len.min(size as usize)).cloned()
}

fn covering_snapshot(snapshot: &Option<Snapshot>, len: usize, size: u64, allow_stale: bool) -> Option<Arc<[u8]>> {
    snapshot
        .as_ref()
        .filter(|s| (!s.stale || allow_stale) && s.bytes.len() >= len.min(size as usize))
        .map(|s| s.bytes.clone())
}

/// Share the original row prefix if it covers the request (or the entire
/// placement, for a short texture). A resource object permanently invalidates
/// this snapshot even after its last Release. Readers keep their own reference.
pub fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips(|m| {
        let r = record(m, handle).ok()?;
        covering_prefix(&r.loaded.as_ref()?.row_prefix, len, r.range.size)
    })
}

/// Prefer original placement bytes, then the longest rebuilt prefix
/// available. Use stale bytes while an object owns the texture or if readback fails.
pub fn row_memory(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    row_memory_with(handle, len, || memory_start(handle, len))
}

fn row_memory_with(handle: u64, len: usize, build: impl FnOnce() -> Option<Vec<u8>>) -> Option<Arc<[u8]>> {
    let (cached, epoch) = with_mips(|m| {
        let r = record(m, handle).ok()?;
        let l = r.loaded.as_ref()?;
        let cached = covering_prefix(&l.row_prefix, len, r.range.size)
            .or_else(|| covering_snapshot(&l.rebuilt_rows, len, r.range.size, l.objects > 0));
        Some((cached, l.object_epoch))
    })?;
    if cached.is_some() {
        return cached;
    }
    let Some(bytes) = build() else {
        let fallback = with_mips(|m| {
            let r = record(m, handle).ok()?;
            let l = r.loaded.as_ref()?;
            covering_snapshot(&l.rebuilt_rows, len, r.range.size, true)
        })?;
        premise(NOT_READ, || format!("using retained rows for loaded handle {handle:#x} after readback failed"));
        return Some(fallback);
    };
    let bytes: Arc<[u8]> = bytes.into();
    with_mips(|m| {
        if let Ok(r) = record(m, handle)
            && let Some(l) = r.loaded.as_mut()
            && l.can_cache(epoch)
            && l.rebuilt_rows.as_ref().is_none_or(|old| old.stale || old.bytes.len() < bytes.len())
        {
            l.rebuilt_rows = Some(Snapshot { bytes: bytes.clone(), stale: false });
        }
    });
    Some(bytes)
}

// Layout::tile checks bytes_from even for a short prefix. Slice zero
// starts earliest, and bytes_from includes all subsequent levels.
fn prefix_storage(layout: &larp_formats::texture::Layout, len: usize) -> Vec<u8> {
    let needed = layout.mips.iter().position(|m| m.offset < len as u64)
        .map_or(0, |first| layout.bytes_from(first as u32) as usize);
    vec![0; len.max(needed)]
}

/// The first `len` bytes of loaded handle `handle`'s memory as the title
/// placed them (fewer where the texture is smaller), for title code that
/// reads a texture's memory itself, with no layout object (`apps/larp`
/// `mips.rs` `rows_from_memory`): the plain images ([`level_image`]) of the
/// levels that begin there, each put back by the layout the bytes came in
/// (`larp_formats::texture::Layout::tile`). What the layout leaves
/// between levels is zero. None, with the premise said: not a live loaded
/// handle, a level's image not to be had, a layout with no address for an
/// element.
pub fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let _zone = larp_tracy::zone!("mips: a loaded texture's memory rebuilt");
    let layout = with_mips(|m| match record(m, handle) {
        Ok(r) if r.loaded.is_some() => r.shown.as_ref().map(|(_, shape, _)| shape.layout().clone()),
        _ => None,
    });
    let Some(layout) = layout else {
        premise(NOT_READ, || format!("the memory of loaded handle {handle:#x} asked for: it has no texture"));
        return None;
    };
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = prefix_storage(&layout, len);
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(&layout, level, slice).0 >= len as u64 {
                continue;
            }
            if image.is_none() {
                image = Some(level_image(handle, level)?);
            }
            let i = image.as_ref()?;
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d { i.bytes.get(..) } else { i.bytes.get(slice as usize * slice_bytes..) };
            let put = rows.map(|rows| layout.tile(&mut tiled, level, slice, rows, i.row_bytes as usize, slice_bytes));
            if !matches!(put, Some(Ok(()))) {
                premise(NOT_READ, || {
                    format!("the memory of loaded handle {handle:#x} asked for: level {level} of slice {slice} is not put back by its layout ({put:?})")
                });
                return None;
            }
        }
    }
    tiled.truncate(len);
    Some(tiled)
}

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
struct Plan {
    parts: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    total: u64,
    rows: u32,
    row_bytes: u32,
    width: u32,
    height: u32,
    depth: u32,
}

impl Plan {
    fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let host = crate::host::host()?;
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0u64;
        total = total.next_multiple_of(PLACEMENT);
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(d, sub, 1, total, Some(&mut f), Some(&mut rows), Some(&mut row_bytes), Some(&mut bytes));
        }
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.DepthOrArraySize) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

// PERF-PORT-1 item 4 (upstream #4448, owsware, 13d9b4f1; the code's own way since 21 Dec, formerly
// `LARP_MIP_READ_UNLOCKED`): an unsent level's rows are copied out of its upload memory after the
// handles' lock is let go (the cloned buffer keeps the mapping), so other handles' lookups do not
// wait on the copy (upstream: 326.9 ms -> 0.007 ms worst unrelated lookup with a 16 MiB unsent mip).

/// Substitute the detiler's offsets and pitches without changing slice order.
fn upload_footprints(
    parts: &mut [(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    copies: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
) -> Result<(), u32> {
    for (sub, footprint) in parts {
        *footprint = copies.iter().find(|c| c.0 == *sub).ok_or(*sub)?.1;
    }
    Ok(())
}

/// Packs unsent rows directly from the write-combined upload mapping.
///
/// # Safety
/// `base` holds every footprint in `parts`, the rows are immutable for the
/// duration of the read, and the upload producer's writes are ordered before
/// this call.
unsafe fn tight_upload(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if row_bytes >= 32
        && std::arch::is_x86_feature_detected!("avx2")
        && parts.iter().all(|(_, f)| {
            base.wrapping_add(f.Offset as usize).addr().is_multiple_of(32)
                && f.Footprint.RowPitch.is_multiple_of(32)
        })
    {
        // SAFETY: AVX2 is available and every row starts on a 32-byte boundary.
        return unsafe { tight_upload_avx2(base, parts, rows, row_bytes) };
    }
    // SAFETY: SSE2 is baseline on x86-64. The MIPS mutex hand-off flushes
    // the producer's WC buffers across threads. MFENCE adds local WC
    // ordering on the scalar fallback path.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_mfence();
    }
    // SAFETY: the caller keeps every footprint mapped and immutable.
    unsafe { tight(base, parts, rows, row_bytes) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tight_upload_avx2(
    base: *const u8,
    parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
    rows: u32,
    row_bytes: u32,
) -> Vec<u8> {
    use std::arch::x86_64::{_mm_mfence, _mm256_storeu_si256, _mm256_stream_load_si256};

    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let capacity = parts
        .iter()
        .map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes)
        .sum();
    let mut out = Vec::with_capacity(capacity);

    // SAFETY: the MIPS mutex hand-off flushes the producer's WC buffers
    // across threads. The reader pairs MFENCE with MOVNTDQA as Intel
    // recommends for local WC ordering.
    // Each aligned vector stays within its row; the scalar tail completes it.
    unsafe {
        _mm_mfence();
        for (_, f) in parts {
            let pitch = f.Footprint.RowPitch as usize;
            for row in 0..f.Footprint.Depth as usize * rows {
                let src = base.add(f.Offset as usize + row * pitch);
                let end = row_bytes - row_bytes % 32;
                let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
                for at in (0..end).step_by(32) {
                    _mm256_storeu_si256(
                        dst.add(at).cast(),
                        _mm256_stream_load_si256(src.add(at).cast()),
                    );
                }
                std::ptr::copy_nonoverlapping(src.add(end), dst.add(end), row_bytes - end);
                out.set_len(out.len() + row_bytes);
            }
        }
        _mm_mfence();
    }
    out
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
unsafe fn tight(base: *const u8, parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)], rows: u32, row_bytes: u32) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let mut out = Vec::with_capacity(parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum());
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        for row in 0..f.Footprint.Depth as usize * rows {
            // SAFETY: the caller's.
            let from = unsafe { std::slice::from_raw_parts(base.add(f.Offset as usize + row * pitch), row_bytes) };
            out.extend_from_slice(from);
        }
    }
    out
}

#[cfg(test)]
mod upload_image_tests {
    use super::*;

    #[test]
    #[ignore = "requires a D3D12 host"]
    fn detile_keeps_tight_cpu_rows_for_whole_and_partial_arrays() {
        assert!(crate::host::host().is_some());
        let desc = [3, 0, 0, 0, 53, 0, 32, 3 | (2 << 16), 28, 1, 0, 0, 0, 0];
        let shape = crate::texevents::handle_shape(&desc, 0).unwrap();
        let hosted = Hosted::for_handle(&shape).unwrap();
        let layout = shape.layout();
        let mut tiled = vec![0; layout.size as usize];
        let mut expected = Vec::new();
        for slice in 0..3 {
            let pixels: Vec<_> = (0..53 * 32 * 4).map(|i| (i / 53 + slice * 37) as u8).collect();
            layout.tile(&mut tiled, 0, slice, &pixels, 53 * 4, pixels.len()).unwrap();
            expected.push((slice, pixels));
        }
        let full = detile(&shape, &hosted, (0, 2), 0, &tiled, true, None, DETILED_BYTES, true);
        assert!(!full.misplaced);
        assert_eq!(full.done, [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]);
        assert!(full.cpu == expected);
        let stride = layout.slice_size as usize;
        let part = detile(&shape, &hosted, (0, 2), layout.slice_size, &tiled[stride..2 * stride],
            true, None, DETILED_BYTES, true);
        assert!(!part.misplaced);
        assert_eq!(part.done, [(0, 1), (1, 1)]);
        assert_eq!(part.hashes, full.hashes[2..4]);
        assert!(part.cpu == expected[1..2]);
    }

    #[test]
    fn late_storage_enqueue_still_pins_the_buffer_after_issue_and_release() {
        let handle = hand_out(&Range {
            kind: Kind::Whole, texinfo: 0, class: 0, desc: [0; 14], first: 0,
            size: 64, cpu_read: true, shifted: false, content: None,
        });
        let at = read_into(handle, 0, 64) as usize;
        issued(handle);
        assert!(reads_pending(handle));
        let first = destination(at, 32);
        let Destination::Buffer(hold) = &first else { panic!("missing first storage hold") };
        let memory = Arc::downgrade(&hold.memory);
        release(handle);
        landed(first, true);
        // A subsequent enqueue is the first point at which the storage
        // queue acquires a reference to the second half.
        let last = destination(at + 32, 32);
        let Destination::Buffer(hold) = &last else { panic!("late enqueue lost the registration") };
        assert!(Arc::ptr_eq(&memory.upgrade().unwrap(), &hold.memory));
        landed(last, false);
        assert!(memory.upgrade().is_none());
    }

    #[test]
    fn read_pool_reuses_exact_sizes_clears_short_write_gaps_and_yields_to_pressure() {
        const NORMAL: bool = false;
        const LOW: bool = true;
        let pool = ReadPool::default();
        let dirty = vec![0xBC; 64].into_boxed_slice();
        let address = dirty.as_ptr();
        pool.recycle(dirty, NORMAL);
        let other = pool.zeroed(63);
        assert_ne!(other.as_ptr(), address);
        let clean = pool.zeroed(64);
        assert_eq!(clean.as_ptr(), address);
        assert_eq!(&*clean, &[0; 64]);
        for _ in 0..=ReadPool::SLOTS {
            pool.recycle(vec![1; 16].into_boxed_slice(), NORMAL);
        }
        assert_eq!(pool.0.lock().unwrap().len(), ReadPool::SLOTS);
        pool.recycle(clean, LOW);
        assert!(pool.0.lock().unwrap().is_empty());
        pool.recycle(vec![0; ReadPool::LIMIT].into_boxed_slice(), NORMAL);
        pool.recycle(other, NORMAL);
        assert_eq!(pool.0.lock().unwrap().len(), 1);
    }

    #[test]
    fn partial_array_reads_select_only_intersecting_slices_and_rebase_levels() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 256, height: 128, depth: 6, mips: 3,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_4KB_S,
        }).unwrap();
        let stride = layout.slice_size;
        assert_eq!(read_slices(&layout, stride, 2 * stride), 1..2);
        assert_eq!(read_slices(&layout, stride - 1, 2 * stride + 1), 0..3);
        assert_eq!(read_slices(&layout, layout.size, u64::MAX), 6..6);
        let mut tiled = vec![0; layout.size as usize];
        let rows: Vec<_> = (0..256 * 128 * 4).map(|i| (i ^ (i >> 10)) as u8).collect();
        layout.tile(&mut tiled, 0, 3, &rows, 1024, rows.len()).unwrap();
        let start = 3 * stride + layout.mips[0].offset;
        let bytes = &tiled[start as usize..(4 * stride) as usize];
        let part = relocated(&layout, 3, start, bytes.len() as u64);
        let mut got = vec![0; rows.len()];
        part.detile(bytes, 0, 0, &mut got, 1024, rows.len()).unwrap();
        assert!(got == rows);
    }

    #[test]
    fn prefix_rebuild_holds_the_tail_and_stops_before_larger_levels() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let desc = Desc {
            dimension: Dimension::Tex2d, width: 1024, height: 1024, depth: 1, mips: 11,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S,
        };
        let layout = Layout::new(&desc).unwrap();
        assert!(prefix_storage(&layout, 0).is_empty());
        let mut full = vec![0; layout.size as usize];
        for len in [32, 65536, 65537, layout.size as usize] {
            let mut prefix = prefix_storage(&layout, len);
            if len <= 65536 {
                assert_eq!(prefix.len(), 65536);
                assert!(prefix.len() < full.len());
            }
            for (level, m) in layout.mips.iter().enumerate() {
                let pitch = m.width as usize * 4;
                let rows = vec![level as u8 + 1; pitch * m.height as usize];
                layout.tile(&mut full, level as u32, 0, &rows, pitch, rows.len()).unwrap();
                if m.offset < len as u64 {
                    layout.tile(&mut prefix, level as u32, 0, &rows, pitch, rows.len()).unwrap();
                }
            }
            assert!(prefix[..len] == full[..len]);
        }
    }

    #[test]
    fn unsent_image_uses_upload_footprints_in_level_order() {
        let footprint = |offset, pitch| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { RowPitch: pitch, Depth: 1, ..Default::default() },
        };
        let mut level = [(2, footprint(0, 2)), (6, footprint(4, 2))];
        let copies = [(6, footprint(0, 3)), (2, footprint(8, 4))];
        upload_footprints(&mut level, &copies).unwrap();

        let mapped = [21, 22, 0, 23, 24, 0, 0, 0, 11, 12, 0, 0, 13, 14];
        // SAFETY: both remapped footprints are within `mapped`.
        let image = unsafe { tight(mapped.as_ptr(), &level, 2, 2) };
        assert_eq!(image, [11, 12, 13, 14, 21, 22, 23, 24]);
        assert_eq!(upload_footprints(&mut level, &copies[..1]), Err(2));
    }
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's chunks, title addresses and bytes): the 4 KiB pages of the
/// streaming arena that lie wholly inside the ranges of the loaded
/// textures handed out on this thread since its last place, ranges that
/// touch taken as one, sorted and apart. A range is taken only while its
/// handle lives and when it lies inside one of the chunks and the arena;
/// the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const SMALL: usize = 4096;
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips(|m| notes.iter().map(|&(h, ..)| record(m, h).is_ok_and(|r| r.loaded.is_some())).collect());
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), live) in notes.iter().zip(live) {
        if !crate::pager::in_arena(at, len.max(1)) {
            add(OUTSIDE_ARENA, 1);
            add(OUTSIDE_BYTES, len as u64);
            continue;
        }
        if !live || !chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n) {
            add(NOTES_UNUSED, 1);
            continue;
        }
        ranges.push((at, at + len));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let noted: usize = merged.iter().map(|&(a, b)| b - a).sum();
    let pages: Vec<(usize, usize)> = merged
        .into_iter()
        .filter_map(|(a, b)| {
            let (a, b) = (a.next_multiple_of(SMALL), b / SMALL * SMALL);
            (a < b).then_some((a, b))
        })
        .collect();
    let given: usize = pages.iter().map(|&(a, b)| b - a).sum();
    add(SHARED_BYTES, (noted - given) as u64);
    pages
}

/// Bytes of loaded textures' pages given up since the start ([`given_up`]),
/// in every build.
static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The pages [`placed_pages`] gave were given up to the system: `discarded`
/// bytes by `DiscardVirtualMemory`, `reset` by `MEM_RESET`, `refused` by
/// neither (said once).
pub(crate) fn given_up(discarded: u64, reset: u64, refused: u64) {
    GIVEN_UP.fetch_add(discarded + reset, Relaxed);
    add(DISCARDED_BYTES, discarded);
    add(RESET_BYTES, reset);
    if refused > 0 {
        premise(NOT_GIVEN, || format!("{refused:#x} bytes of loaded textures' pages the system would not take back"));
    }

    fn insert_synthetic_loaded(prefix: &[u8]) -> u64 {
        let record = Record {
            range: Range {
                kind: Kind::Whole,
                texinfo: 0,
                class: 0,
                desc: [0; 14],
                first: 0,
                size: prefix.len() as u64,
                cpu_read: false,
                shifted: false,
                content: None,
            },
            key: [0; 14],
            shown: None,
            shown_name: None,
            shown_whole: false,
            shown_hashes: None,
            target: 0,
            changes: VecDeque::new(),
            next_change: 0,
            cpu_slices: BTreeMap::new(),
            cpu_image: None,
            loaded: Some(Box::new(Loading {
                field: true,
                told: true,
                objects: 0,
                row_prefix: Some(Arc::from(prefix)),
                ramp: None,
                rebuilt_rows: None,
                object_epoch: 0,
                unsent: None,
                sent: false,
                moved: Default::default(),
            })),
        };
        with_mips(|m| insert(m, record))
    }

    #[test]
    fn rebuilt_rows_cover_a_request_longer_than_the_texture() {
        let handle = insert_synthetic_loaded(&[1, 2, 3, 4]);
        let rows: Arc<[u8]> = Arc::from([5, 6, 7, 8]);
        with_mips(|m| {
            let l = record(m, handle).unwrap().loaded.as_mut().unwrap();
            l.row_prefix = None;
            l.rebuilt_rows = Some(Snapshot { bytes: rows.clone(), stale: false });
        });
        assert!(Arc::ptr_eq(&row_memory(handle, 8).unwrap(), &rows));
        field_names(handle, false);
    }

    #[test]
    fn readbacks_during_object_creation_are_not_cached() {
        let handle = insert_synthetic_loaded(&[1, 2, 3, 4]);
        with_mips(|m| {
            let l = record(m, handle).unwrap().loaded.as_mut().unwrap();
            l.row_prefix = None;
            l.objects = 1;
        });
        let ramp: Arc<[u8]> = Arc::from([5, 6, 7, 8]);
        assert!(Arc::ptr_eq(&ramp_image(handle, || Some(ramp.clone())).unwrap(), &ramp));
        assert_eq!(&*row_memory_with(handle, 4, || Some(vec![9; 4])).unwrap(), &[9; 4]);
        // A refused object releases its reference without invalidating snapshots.
        object_gone(handle);
        assert!(ramp_image(handle, || None).is_none());
        assert!(row_memory_with(handle, 4, || None).is_none());
        field_names(handle, false);
    }

    #[test]
    fn tight_upload_matches_tight_across_alignments_and_tails() {
        #[repr(align(32))]
        struct Aligned([u8; 3 * 256]);
        let data = Aligned(std::array::from_fn(|i| (i % 251) as u8));
        let base = data.0.as_ptr();
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        footprint.Footprint.Depth = 1;
        footprint.Footprint.RowPitch = 256;
        let parts = [(0, footprint)];
        for row_bytes in [64, 212, 12] {
            // SAFETY: the immutable buffer holds three full pitches, each wider than the row.
            unsafe {
                assert_eq!(
                    tight_upload(base, &parts, 3, row_bytes),
                    tight(base, &parts, 3, row_bytes),
                    "row_bytes={row_bytes}",
                );
            }
        }
    }

    fn promote_synthetic(handle: u64) {
        with_mips(|m| {
            let l = record(m, handle).unwrap().loaded.as_mut().unwrap();
            l.objects += 1;
            l.object_epoch += 1;
            l.promoted();
        });
    }

    #[test]
    fn promoted_preserves_row_prefix_as_stale_fallback_until_idle_rebuild() {
        let handle = insert_synthetic_loaded(&[1; 4]);
        let prefix = placed_row_prefix(handle, 4).unwrap();
        assert!(Arc::ptr_eq(&row_memory(handle, 4).unwrap(), &prefix));
        assert!(with_mips(|m| record(m, handle).unwrap().loaded.as_ref().unwrap().rebuilt_rows.is_none()));
        promote_synthetic(handle);
        assert!(placed_row_prefix(handle, 4).is_none());
        assert!(Arc::ptr_eq(&row_memory(handle, 4).unwrap(), &prefix));
        object_gone(handle);
        assert_rows_rebuilt(handle);
        field_names(handle, false);
    }

    fn assert_rows_rebuilt(handle: u64) {
        let mut built = false;
        let fresh = row_memory_with(handle, 4, || {
            built = true;
            Some(vec![8; 4])
        })
        .unwrap();
        assert!(built);
        assert_eq!(&*fresh, &[8; 4]);
        assert!(Arc::ptr_eq(&row_memory_with(handle, 4, || panic!("expected cached rows")).unwrap(), &fresh));
    }

    fn assert_ramp_rebuilt(handle: u64) {
        let fresh: Arc<[u8]> = Arc::from([7; 4]);
        let mut built = false;
        let got = ramp_image(handle, || {
            built = true;
            Some(fresh.clone())
        })
        .unwrap();
        assert!(built);
        assert!(Arc::ptr_eq(&got, &fresh));
    }

    #[test]
    fn failed_readback_retains_snapshots_when_idle_or_after_promotion() {
        let handle = insert_synthetic_loaded(&[1; 8]);
        with_mips(|m| record(m, handle).unwrap().loaded.as_mut().unwrap().row_prefix = None);
        let ramp = ramp_image(handle, || Some(Arc::from([5; 4]))).unwrap();
        let rows = row_memory_with(handle, 4, || Some(vec![6; 4])).unwrap();
        promote_synthetic(handle);
        object_gone(handle);
        for promote in [false, true] {
            let mut attempts = 0;
            let mut fail = || {
                attempts += 1;
                if promote {
                    promote_synthetic(handle);
                    object_gone(handle);
                }
            };
            let image = ramp_image(handle, || {
                fail();
                None
            });
            let prefix = row_memory_with(handle, 4, || {
                fail();
                None
            });
            assert_eq!(attempts, 2);
            assert!(Arc::ptr_eq(&image.unwrap(), &ramp));
            assert!(Arc::ptr_eq(&prefix.unwrap(), &rows));
            assert!(row_memory_with(handle, 8, || None).is_none());
        }
        field_names(handle, false);
    }

    #[test]
    fn failed_readback_cannot_recover_a_released_handle() {
        for ramp in [true, false] {
            let handle = insert_synthetic_loaded(&[1; 4]);
            with_mips(|m| record(m, handle).unwrap().loaded.as_mut().unwrap().row_prefix = None);
            ramp_image(handle, || Some(Arc::from([5; 4]))).unwrap();
            row_memory_with(handle, 4, || Some(vec![6; 4])).unwrap();
            promote_synthetic(handle);
            object_gone(handle);
            let result = if ramp {
                ramp_image(handle, || {
                    field_names(handle, false);
                    None
                })
            } else {
                row_memory_with(handle, 4, || {
                    field_names(handle, false);
                    None
                })
            };
            assert!(result.is_none());
            assert!(!is_loaded(handle));
        }
    }

    #[test]
    fn promoted_snapshot_lifecycle_without_device() {
        let handle = insert_synthetic_loaded(&[1, 2, 3, 4]);
        with_mips(|m| record(m, handle).unwrap().loaded.as_mut().unwrap().row_prefix = None);
        let promote = || promote_synthetic(handle);
        let cached = |ramp: &Arc<[u8]>, rows: &Arc<[u8]>| {
            assert!(Arc::ptr_eq(&ramp_image(handle, || panic!("expected cache hit")).unwrap(), ramp));
            assert!(Arc::ptr_eq(&row_memory_with(handle, 4, || panic!("expected cache hit")).unwrap(), rows));
        };
        let ramp = ramp_image(handle, || Some(Arc::from([5; 4]))).unwrap();
        let rows = row_memory_with(handle, 4, || Some(vec![6; 4])).unwrap();
        // No idle read between the first release and the next promotion.
        promote();
        object_gone(handle);
        promote();
        cached(&ramp, &rows);
        object_gone(handle);
        let fresh_ramp = ramp_image(handle, || Some(Arc::from([7; 4]))).unwrap();
        assert_eq!(&*fresh_ramp, &[7; 4]);
        let fresh_rows = row_memory_with(handle, 4, || Some(vec![8; 4])).unwrap();
        assert_eq!(&*fresh_rows, &[8; 4]);
        cached(&fresh_ramp, &fresh_rows);

        promote();
        promote();
        cached(&fresh_ramp, &fresh_rows);
        object_gone(handle);
        cached(&fresh_ramp, &fresh_rows);
        object_gone(handle);
        assert_ramp_rebuilt(handle);
        assert_rows_rebuilt(handle);

        // Only the epoch distinguishes a completed promotion from an idle handle.
        let cycle = || {
            promote();
            object_gone(handle);
        };
        cycle();
        let stale = ramp_image(handle, || {
            cycle();
            Some(ramp.clone())
        })
        .unwrap();
        assert!(Arc::ptr_eq(&stale, &ramp));
        assert_ramp_rebuilt(handle);
        let stale = row_memory_with(handle, 4, || {
            cycle();
            Some(vec![9; 4])
        })
        .unwrap();
        assert_eq!(&*stale, &[9; 4]);
        assert_rows_rebuilt(handle);
        field_names(handle, false);
    }

    #[test]
    #[ignore = "requires a D3D12 host"]
    fn promoted_objects_keep_snapshots_until_last_release() {
        const LAYOUT_SHADER_RESOURCE: u32 = 6;
        const LAYOUT_COPY_DEST: u32 = 8;
        assert!(crate::host::host().is_some());
        let desc = [3, 0, 0, 0, 4, 0, 4, 1 | (1 << 16), 28, 1, 0, 0, 0, 0];
        let shape = crate::texevents::handle_shape(&desc, 0).unwrap();
        let layout = shape.layout();
        let pixels: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 5 + 3) as u8).collect();
        let mut tiled = vec![0; layout.size as usize];
        layout.tile(&mut tiled, 0, 0, &pixels, 16, pixels.len()).unwrap();
        let handle = hand_out_loaded(&Loaded {
            texture: 0x1001,
            desc,
            memory: tiled.as_ptr() as usize,
            size: layout.size,
            row_prefix_len: 16,
        });
        field_names(handle, true);

        assert_eq!(&*row_memory(handle, 16).unwrap(), &tiled[..16]);
        // Request more than the placement prefix to populate both sources.
        let mut rows = row_memory(handle, 32).unwrap();
        let mut ramp: Arc<[u8]> = Arc::from([1, 2, 3, 4]);
        ramp_image(handle, || Some(ramp.clone())).unwrap();
        for layout in [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_DEST] {
            for _ in 0..2 {
                assert!(matches!(object_asked(handle, &desc, layout), AtHandle::Loaded(..)));
            }
            assert!(placed_row_prefix(handle, 16).is_none());
            for _ in 0..2 {
                assert!(Arc::ptr_eq(&ramp_image(handle, || panic!("expected cache hit")).unwrap(), &ramp));
                assert!(Arc::ptr_eq(&row_memory(handle, 32).unwrap(), &rows));
                object_gone(handle);
            }
            let fresh: Arc<[u8]> = Arc::from([layout as u8; 4]);
            ramp = ramp_image(handle, || Some(fresh.clone())).unwrap();
            assert!(Arc::ptr_eq(&ramp, &fresh));
            assert!(Arc::ptr_eq(&ramp_image(handle, || panic!("expected cache hit")).unwrap(), &fresh));
            let rebuilt = row_memory(handle, 32).unwrap();
            assert!(!Arc::ptr_eq(&rows, &rebuilt));
            assert_eq!(&*rebuilt, &tiled[..32]);
            assert!(Arc::ptr_eq(&row_memory(handle, 32).unwrap(), &rebuilt));
            rows = rebuilt;
        }

        // Force a complete promotion between each reader's lookup and
        // publication, with no scheduler or GPU timing dependency.
        let promote = || {
            assert!(matches!(object_asked(handle, &desc, LAYOUT_SHADER_RESOURCE), AtHandle::Loaded(..)));
            object_gone(handle);
        };
        promote();
        let stale = ramp_image(handle, || {
            promote();
            Some(ramp.clone())
        })
        .unwrap();
        assert!(Arc::ptr_eq(&stale, &ramp));
        assert_ramp_rebuilt(handle);
        let stale = row_memory_with(handle, 32, || {
            promote();
            Some(vec![0xff; 32])
        })
        .unwrap();
        assert_eq!(&*stale, &[0xff; 32]);
        assert_eq!(&*row_memory(handle, 32).unwrap(), &tiled[..32]);
        field_names(handle, false);
    }
}

/// [`GIVEN_UP`].
pub(crate) fn given_up_bytes() -> u64 {
    GIVEN_UP.load(Relaxed)
}

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
const UNKNOWN: usize = 0;
const STALE: usize = 1;
const OTHER_DESC: usize = 2;
const OUTSIDE: usize = 3;
const UNLANDED: usize = 4;
const PLACE: usize = 5;
const NO_CHANGE: usize = 6;
const OTHER_KIND: usize = 7;
const LAYOUT: usize = 8;
const MAPPED: usize = 9;
const ARENA: usize = 10;
const READ_OBJECT: usize = 11;
const NOT_READ: usize = 12;
const NOT_GIVEN: usize = 13;
const KEPT_UNNAMED: usize = 14;
const KEPT_OTHER_DESC: usize = 15;
const KEPT_READ: usize = 16;
const KEPT_DIFFERENT: usize = 17;
const KEPT_NO_BUDGET: usize = 18;
const PREMISES: usize = 19;
const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

// Per-frame counts (diagnostics builds).
const HANDED_WHOLE: usize = 0;
const HANDED_IN_PLACE: usize = 1;
const GROWN: usize = 2;
const SHRUNK: usize = 3;
const RELEASED: usize = 4;
const READS: usize = 5;
const READ_BYTES: usize = 6;
const DETILED_BYTES: usize = 7;
#[cfg(feature = "diagnostics")]
const CARD_COPIES: usize = 8;
#[cfg(feature = "diagnostics")]
const CARD_BYTES: usize = 9;
const VIEWS: usize = 10;
const VIEWS_DEVICE: usize = 11;
const EXCHANGED: usize = 12;
const SLOTS_REMADE: usize = 13;
const OBJECTS_ASKED: usize = 14;
const NO_UPLOAD: usize = 15;
const NOT_DETILED: usize = 16;
const LOADED_HANDED: usize = 17;
const LOADED_RELEASED: usize = 18;
const LOADED_BYTES: usize = 19;
const UNNAMED: usize = 20;
const OBJECTS_MADE: usize = 21;
const IMAGES_UPLOAD: usize = 22;
const IMAGES_CARD: usize = 23;
const WAIT_US: usize = 24;
const DISCARDED_BYTES: usize = 25;
const RESET_BYTES: usize = 26;
const SHARED_BYTES: usize = 27;
const OUTSIDE_ARENA: usize = 28;
const OUTSIDE_BYTES: usize = 29;
const NOTES_UNUSED: usize = 30;
const FROM_SHOWN: usize = 31;
const FROM_KEPT: usize = 32;
const NOT_FOUND: usize = 33;
const READS_SAVED: usize = 34;
const READ_BYTES_SAVED: usize = 35;
const KEPT_ENTERED: usize = 36;
const DROPPED: usize = 37;
const DROPPED_BYTES: usize = 38;
const SUPERSEDED: usize = 39;
const NOT_INDEXED: usize = 40;
const CHECK_COMPARED: usize = 41;
const CHECK_DIFFERENT: usize = 42;
const CHECK_UNCOMPARED: usize = 43;
const COUNTS: usize = 44;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The drain made `n` slots showing a handle again (`Host::texture_send`).
pub(crate) fn remade(n: u64) {
    add(SLOTS_REMADE, n);
}

/// The periodic line, beside the allocator's (`crate::host`): in a
/// diagnostics build the handles' counts per frame; in every build the
/// premises found wrong since the start, when one of the counts moved since
/// the line last said them.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
        let mb = |i: usize| c[i] / 1e6;
        if c.iter().any(|&n| n > 0.0) {
            let (live, buffers) = with_mips(|m| (m.slots.iter().filter(|s| s.record.is_some()).count(), m.buffers.len()));
            tracing::debug!(
                "mip handles per frame: handed out {:.2} whole, {:.2} in place; level sets grown {:.2}, shrunk {:.2}; \
                 released {:.2}; reads into transient buffers {:.2}, {:.2} MB; detiled {:.2} MB (reads with no upload \
                 memory {:.2}, slices not detiled {:.2}); card copies {:.1} subresources, {:.2} MB; views of handles \
                 {:.1}, through device 0x230 {:.2}; textures exchanged {:.2}, slots made again {:.1}; resource \
                 objects asked for at a handle {:.2}; now {live} handles, {buffers} buffers waiting for bytes",
                c[HANDED_WHOLE],
                c[HANDED_IN_PLACE],
                c[GROWN],
                c[SHRUNK],
                c[RELEASED],
                c[READS],
                mb(READ_BYTES),
                mb(DETILED_BYTES),
                c[NO_UPLOAD],
                c[NOT_DETILED],
                c[CARD_COPIES],
                mb(CARD_BYTES),
                c[VIEWS],
                c[VIEWS_DEVICE],
                c[EXCHANGED],
                c[SLOTS_REMADE],
                c[OBJECTS_ASKED],
            );
            let images = c[IMAGES_CARD].max(f64::MIN_POSITIVE);
            tracing::debug!(
                "loaded handles per frame: handed out {:.2}, released {:.2} ({:.2} named by nothing when made); detiled at the place {:.2} MB; resource objects made at a handle {:.2}; level images from upload memory {:.2}, read back from the card {:.2} (waited {:.3} ms each); pages given up {:.3} MB (discarded {:.3}, reset {:.3}); texture bytes on shared pages {:.3} MB; textures outside the arena {:.2} ({:.3} MB); noted textures not taken (released, or outside the place's chunks) {:.2}",
                c[LOADED_HANDED],
                c[LOADED_RELEASED],
                c[UNNAMED],
                mb(LOADED_BYTES),
                c[OBJECTS_MADE],
                c[IMAGES_UPLOAD],
                c[IMAGES_CARD],
                c[WAIT_US] / 1e3 / images,
                mb(DISCARDED_BYTES) + mb(RESET_BYTES),
                mb(DISCARDED_BYTES),
                mb(RESET_BYTES),
                mb(SHARED_BYTES),
                c[OUTSIDE_ARENA],
                mb(OUTSIDE_BYTES),
                c[NOTES_UNUSED],
            );
        }
        let (kept, kept_bytes, stored) = with_mips(|m| (m.store.kept.len(), m.store.kept_bytes, m.store.by_name.len()));
        let found = [FROM_SHOWN, FROM_KEPT, NOT_FOUND, KEPT_ENTERED, DROPPED, CHECK_COMPARED, CHECK_UNCOMPARED];
        if kept > 0 || found.iter().any(|&i| c[i] > 0.0) {
            let card = crate::cardmem::figures().map_or("not reported".to_owned(), |f| {
                let heaps = crate::texheap::bytes().map_or(String::new(), |[heaps, taken]| {
                    format!(
                        "; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                        heaps >> 20,
                        heaps.saturating_sub(taken) >> 20,
                        (f.used + f.reserve()).saturating_sub(f.target()) >> 20
                    )
                });
                format!(
                    "{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){heaps}",
                    f.used >> 20,
                    f.target() >> 20,
                    f.budget >> 20,
                    f.reserve() >> 20
                )
            });
            tracing::debug!(
                "kept mip textures per frame: changes answered from a shown texture {:.2}, from a kept one {:.2}, not \
                 found {:.2}; reads not made {:.2}, {:.2} MB; textures kept {:.2}, dropped for the limit {:.2} ({:.2} \
                 MB), kept ones replaced by a new texture of their name {:.2}, new textures of a name shown elsewhere \
                 (not indexed) {:.2}; the check: pieces compared {:.1}, different {:.2} (expected 0), with nothing to \
                 compare {:.1}; now {kept} kept textures, {:.1} MB, {} shown; the card: {card}",
                c[FROM_SHOWN],
                c[FROM_KEPT],
                c[NOT_FOUND],
                c[READS_SAVED],
                mb(READ_BYTES_SAVED),
                c[KEPT_ENTERED],
                c[DROPPED],
                mb(DROPPED_BYTES),
                c[SUPERSEDED],
                c[NOT_INDEXED],
                c[CHECK_COMPARED],
                c[CHECK_DIFFERENT],
                c[CHECK_UNCOMPARED],
                kept_bytes as f64 / 1e6,
                stored - kept,
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
    // Said when a count moved since the line last said them: the counts
    // only rise, so their sum tells.
    static SAID: AtomicU64 = AtomicU64::new(0);
    let wrong: [u64; PREMISES] = std::array::from_fn(|i| WRONG[i].load(Relaxed));
    let sum: u64 = wrong.iter().sum();
    if sum != SAID.swap(sum, Relaxed) {
        let all: Vec<String> =
            wrong.iter().zip(PREMISE_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
        tracing::warn!("mip handles: premises found wrong since the start (each said once): {}", all.join("; "));
    }
}

/// `LARP_MIPS_AHEAD` (after aptenstudio/larp 7bd608462, whose three
/// `make_ahead_of` tests these begin with).
/// The compaction within a frame's time ([`compact_step`]), with no device: a texture is moved by making
/// its handles show one of another heap.
#[cfg(test)]
mod compact_step_tests {
    use super::*;
    use std::cell::RefCell;

    const SPARSE: [u64; 2] = [70, 71];
    const FULL: u64 = 9;

    pub(super) fn texture(heap: u64) -> Arc<Hosted> {
        let t = Hosted::in_heap_for_test([0; 14], heap);
        t.set_sent(1);
        t
    }

    pub(super) fn shape() -> Arc<Shape> {
        let mut words = [0u32; 14];
        (words[0], words[4], words[6], words[7], words[8], words[9], words[11]) = (3, 64, 64, 1 | (1 << 16), 28, 1, 1);
        crate::texevents::handle_shape(&words, 0).expect("a layout")
    }

    /// A handle that shows `hosted`, which the store has under `name`.
    pub(super) fn show(m: &mut Mips, shape: &Arc<Shape>, hosted: &Arc<Hosted>, name: Option<u32>) -> u64 {
        let name = name.map(|path| Name { path, index: 0, first: 0 });
        if let Some(name) = name {
            m.store
                .by_name
                .entry(name)
                .or_insert_with(|| Stored {
                    hosted: hosted.clone(),
                    key: [0; 14],
                    users: 0,
                    since: 0,
                    bytes: 0,
                    kept_ms: 0,
                    hashes: None,
                })
                .users += 1;
        }
        let range = Range {
            kind: Kind::Whole,
            texinfo: 0,
            class: 0,
            desc: [0; 14],
            first: 0,
            size: 0,
            cpu_read: false,
            shifted: false,
            content: None,
        };
        insert(
            m,
            Record {
                range,
                key: [0; 14],
                shown: Some((0, shape.clone(), hosted.clone())),
                shown_name: name,
                shown_whole: true,
                shown_hashes: None,
                target: 0,
                changes: VecDeque::new(),
                next_change: 0,
                cpu_slices: BTreeMap::new(),
                cpu_image: None,
                loaded: None,
            },
        )
    }

    fn heap_of(m: &mut Mips, handle: u64) -> u64 {
        record_in(&mut m.slots, handle).ok().and_then(|r| r.shown.as_ref().map(|s| s.2.heap())).expect("shown")
    }

    /// The handles whose textures a whole look would move, as it finds them now.
    fn whole_look(m: &Mips) -> BTreeSet<u64> {
        let mut found = Found::default();
        found.look(&m.slots, 0..m.slots.len(), &ranks(&SPARSE));
        found.order(&m.store).into_iter().flat_map(|g| g.handles).collect()
    }

    /// One look that may take `pieces` of the work; the handles moved go to `moved`.
    fn step(m: &mut Mips, pieces: usize, moved: &RefCell<Vec<u64>>) -> Look {
        let mut left = pieces;
        compact_step(
            m,
            || true,
            || Some((SPARSE.to_vec(), 1)),
            || {
                left -= 1;
                left == 0
            },
            |m, g| {
                let new = texture(FULL);
                for &h in &g.handles {
                    record_in(&mut m.slots, h).unwrap().shown.as_mut().unwrap().2 = new.clone();
                }
                if let Some(s) = g.name.and_then(|n| m.store.by_name.get_mut(&n)) {
                    s.hosted = new;
                }
                moved.borrow_mut().extend(&g.handles);
                Moved::To(1)
            },
        )
    }

    /// 1,000 handles in and out of two sparse heaps, some textures shown by two, 40 kept ones.
    fn filled() -> Mips {
        let shape = shape();
        let mut m = Mips::default();
        for i in 0..1_000u32 {
            let heap = if i % 10 == 0 { SPARSE[(i as usize / 10) % 2] } else { FULL };
            let t = texture(heap);
            let name = (i % 20 == 0).then_some(i);
            show(&mut m, &shape, &t, name);
            if i % 40 == 0 {
                show(&mut m, &shape, &t, name);
            }
        }
        for i in 0..40u32 {
            let name = Name { path: 5_000 + i, index: 0, first: 0 };
            let hosted = texture(if i % 2 == 0 { SPARSE[0] } else { FULL });
            let since = u64::from(i) + 1;
            m.store.by_name.insert(name, Stored { hosted, key: [0; 14], users: 0, since, bytes: 1, kept_ms: 0, hashes: None });
            m.store.kept.insert(since, name);
            m.store.kept_bytes += 1;
        }
        m
    }

    /// However little time each look has, what a whole look would move is moved, each once and nothing
    /// else, in as many looks as it takes; the emptier heap's go first.
    #[test]
    fn looks_cut_short_move_in_all_what_a_whole_look_moves() {
        for pieces in [1, 3, 10_000] {
            let mut m = filled();
            let wants = whole_look(&m);
            assert_eq!(wants.len(), 100 + 25);
            let first: BTreeSet<u64> =
                wants.iter().copied().filter(|&h| heap_of(&mut m, h) == SPARSE[0]).collect();
            let moved = RefCell::new(Vec::new());
            let mut looks = 0;
            let end = loop {
                looks += 1;
                let before = moved.borrow().len();
                let end = step(&mut m, pieces, &moved);
                assert!(moved.borrow().len() - before <= (COMPACT_MOST_TEXTURES * 2).min(pieces * 2));
                if end != Look::Left {
                    break end;
                }
                assert!(looks < 1_000, "it ends");
            };
            assert_eq!(end, Look::Through(100), "textures, by {pieces} pieces a look");
            assert!(looks > 1, "48 textures a look at most, whatever the time");
            let moved = moved.into_inner();
            assert_eq!(moved.len(), wants.len(), "each once");
            assert_eq!(moved.iter().copied().collect::<BTreeSet<_>>(), wants);
            assert!(moved[..first.len()].iter().all(|h| first.contains(h)), "by the heaps' places");
            // The kept ones of the sparse heaps went, the others stay; and there is nothing left to do.
            assert_eq!((m.store.kept.len(), m.store.by_name.len()), (20, 50 + 20));
            assert!(m.compacting.is_none() && whole_look(&m).is_empty());
            assert_eq!(step(&mut m, usize::MAX, &RefCell::default()), Look::Through(0), "then the looks rest");
        }
    }

    /// Between the walk and the moves the title goes on: what no longer may be moved is not, and a new
    /// handle's is found by the next walk.
    #[test]
    fn what_changed_since_the_walk_is_asked_again() {
        let shape = shape();
        let mut m = Mips::default();
        let t: Vec<Arc<Hosted>> = (0..6).map(|_| texture(SPARSE[0])).collect();
        let h: Vec<u64> = t.iter().zip(0u32..).map(|(t, i)| show(&mut m, &shape, t, (i % 2 == 1).then_some(i))).collect();
        let moved = RefCell::new(Vec::new());
        // The kept textures, then the handles: found, none moved yet.
        assert_eq!(step(&mut m, 2, &moved), Look::Left);
        assert!(moved.borrow().is_empty() && matches!(&m.compacting, Some(Job { at: At::Moves(o), .. }) if o.len() == 6));
        // 0 shows another texture; 1 has another user; 2 is gone, its place another handle's; 3 is held
        // by a resource object of the layer's; 4 and 5 stay as they are.
        record_in(&mut m.slots, h[0]).unwrap().shown.as_mut().unwrap().2 = texture(FULL);
        m.store.by_name.get_mut(&Name { path: 1, index: 0, first: 0 }).unwrap().users += 1;
        let slot = &mut m.slots[parts(h[2]).unwrap().0 as usize];
        slot.generation += 1;
        let held = |objects| {
            Some(Box::new(Loading {
                field: false,
                told: false,
                objects,
                row_prefix: None,
                ramp: None,
                rebuilt_rows: None,
                object_epoch: 0,
                unsent: None,
                sent: true,
                moved: Default::default(),
            }))
        };
        record_in(&mut m.slots, h[3]).unwrap().loaded = held(1);
        let late = texture(SPARSE[1]);
        let late = show(&mut m, &shape, &late, None);
        assert_eq!(step(&mut m, usize::MAX, &moved), Look::Through(2));
        assert_eq!(moved.borrow().iter().copied().collect::<BTreeSet<_>>(), BTreeSet::from([h[4], h[5]]));
        record_in(&mut m.slots, h[3]).unwrap().loaded = held(0);
        moved.borrow_mut().clear();
        assert_eq!(step(&mut m, usize::MAX, &moved), Look::Through(3));
        let again = moved.borrow().clone();
        assert!(again.contains(&h[3]) && again.contains(&late) && !again.contains(&h[1]), "{again:x?}");
    }

    /// A loaded handle's levels are read from the texture it was moved from until the move's own copy is
    /// on the queue: word of an earlier drain does not end that.
    #[test]
    fn a_moved_texture_is_read_from_its_old_one_until_its_copy_is_sent() {
        let (shape, old, new) = (shape(), texture(SPARSE[0]), Hosted::in_heap_for_test([0; 14], FULL));
        let mut m = Mips::default();
        let h = show(&mut m, &shape, &new, None);
        record_in(&mut m.slots, h).unwrap().loaded = Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            row_prefix: None,
            ramp: None,
            rebuilt_rows: None,
            object_epoch: 0,
            unsent: None,
            sent: true,
            moved: Arc::downgrade(&old),
        }));
        let read = |m: &mut Mips| record_in(&mut m.slots, h).unwrap().loaded.as_ref().unwrap().moved.upgrade();
        mark_sent(&mut m, h);
        assert!(read(&mut m).is_some_and(|t| Arc::ptr_eq(&t, &old)), "an earlier drain's");
        new.set_sent(7);
        mark_sent(&mut m, h);
        assert!(read(&mut m).is_none(), "its own");
    }

    /// With the free space no longer worth it, or no room in a fuller heap, the list goes.
    #[test]
    fn it_ends_with_no_want_of_it_and_with_no_room() {
        let mut m = filled();
        assert_eq!(step(&mut m, 1, &RefCell::default()), Look::Left);
        assert!(m.compacting.is_some());
        assert_eq!(compact_step(&mut m, || false, || unreachable!(), || false, |_, _| unreachable!()), Look::Nothing);
        assert!(m.compacting.is_none());
        let mut asked = 0;
        let end = compact_step(&mut m, || true, || Some((SPARSE.to_vec(), 1)), || false, |_, _| {
            asked += 1;
            Moved::Refused
        });
        assert_eq!((end, asked), (Look::Through(0), COMPACT_MOST_REFUSED));
        assert_eq!(compact_step(&mut m, || true, || Some((Vec::new(), 1)), || false, |_, _| unreachable!()), Look::Nothing);
    }
}

/// What a drain takes of the queue within a time (`crate::texdrain`), with no device.
#[cfg(test)]
mod take_within_tests {
    use super::*;
    use crate::texdrain::Meter;

    fn texture() -> Arc<Hosted> {
        Hosted::refused_for_test([0; 14])
    }

    fn copy(from: &Arc<Hosted>, into: &Arc<Hosted>) -> Op {
        Op::Copy { from: from.clone(), into: into.clone(), subresources: vec![(0, 0)] }
    }

    fn shows(handle: u64, hosted: &Arc<Hosted>) -> Op {
        Op::Shows { handle, hosted: hosted.clone() }
    }

    /// The handles shown, and 0 for each copy.
    fn names(ops: &[Op]) -> Vec<u64> {
        ops.iter().map(|op| if let Op::Shows { handle, .. } = op { *handle } else { 0 }).collect()
    }

    /// A drain whose budget is used once one op that can wait went.
    fn little() -> Meter {
        Meter::for_test(Some(1), false, 1, 1_000)
    }

    #[test]
    fn a_handles_first_texture_goes_and_the_rest_follows_in_order() {
        drop(take());
        let [old, first, a, b, c] = [(); 5].map(|()| texture());
        old.set_sent(1);
        first.drain_marks().set_at_once();
        queue([copy(&old, &a), shows(2, &a), shows(1, &first), copy(&a, &b), shows(3, &b)]);
        let mut meter = little();
        assert_eq!(names(&take_within(&mut meter)), [0, 1], "one that can wait, and the first texture");
        queue([shows(4, &c)]);
        // No budget: all there is, in the order queued.
        let mut meter = Meter::for_test(None, true, 2, 1_000);
        assert_eq!(names(&take_within(&mut meter)), [2, 0, 3, 4]);
        assert!(take().is_empty());
    }

    /// The copies a first texture is made of go with it, however little time there is.
    #[test]
    fn what_a_first_texture_is_copied_from_goes_with_it() {
        drop(take());
        let [x, y, source, first] = [(); 4].map(|()| texture());
        first.drain_marks().set_at_once();
        queue([shows(9, &x), copy(&y, &source), shows(5, &y), copy(&source, &first), shows(1, &first)]);
        let mut meter = little();
        // (9 is the one op a frame that can wait and goes.)
        assert_eq!(names(&take_within(&mut meter)), [9, 0, 0, 1]);
        let mut meter = little();
        assert_eq!(names(&take_within(&mut meter)), [5]);
        // Once a drain has shown it, it is no first texture any more.
        first.set_sent(7);
        queue([shows(9, &x), shows(1, &first)]);
        let mut meter = little();
        assert_eq!(names(&take_within(&mut meter)), [9]);
        drop(take());
    }

    /// With time for all, what a drain takes is what [`take`] does.
    #[test]
    fn with_time_for_all_it_is_the_whole_queue() {
        drop(take());
        let [a, b] = [(); 2].map(|()| texture());
        let ops = || [shows(1, &a), copy(&a, &b), shows(2, &b), shows(1, &b)];
        queue(ops());
        let plain = names(&take());
        queue(ops());
        let mut meter = Meter::for_test(Some(1_000_000_000), false, 1, 1);
        assert_eq!(names(&take_within(&mut meter)), plain);
        assert!(take_within(&mut little()).is_empty());
    }
}

#[cfg(test)]
mod make_ahead_tests {
    use std::cell::Cell;
    use std::sync::{Arc, Weak};

    use super::{Op, make_ahead_of, put, run_heads};

    #[test]
    fn makes_a_live_unsettled_texture_once() {
        let live = Arc::new(5u32);
        let made = Cell::new(Vec::new());
        let ran = make_ahead_of(&Arc::downgrade(&live), |_| false, |v| made.set(vec![*v]));
        assert!(ran);
        assert_eq!(made.take(), vec![5]);
    }

    #[test]
    fn skips_a_texture_let_go_or_already_settled() {
        let calls = Cell::new(0);
        // Let go before the thread reached it: not upgraded, not made.
        let gone = Arc::downgrade(&Arc::new(1u32));
        assert!(!make_ahead_of(&gone, |_| false, |_| calls.set(calls.get() + 1)));
        let never: Weak<u32> = Weak::new();
        assert!(!make_ahead_of(&never, |_| false, |_| calls.set(calls.get() + 1)));
        // Made (or settled unmade) by another maker first.
        let settled = Arc::new(2u32);
        assert!(!make_ahead_of(&Arc::downgrade(&settled), |_| true, |_| calls.set(calls.get() + 1)));
        assert_eq!(calls.get(), 0);
        // Positive control: the same calls on a live, unsettled one make it.
        let live = Arc::new(3u32);
        assert!(make_ahead_of(&Arc::downgrade(&live), |v| *v != 3, |_| calls.set(calls.get() + 1)));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn a_weak_does_not_keep_the_texture_alive() {
        let strong = Arc::new(4u32);
        let weak = Arc::downgrade(&strong);
        drop(strong);
        assert_eq!(weak.strong_count(), 0);
        assert!(!make_ahead_of(&weak, |_| false, |_| panic!("a texture let go is never made")));
    }

    /// One hand-over for each run of ops on one texture, in the queue's
    /// order (a texture named again after another is handed over again; the
    /// thread finds it settled). Fails if neighbours were not merged, or if
    /// different textures were.
    #[test]
    fn one_target_for_each_run_of_ops_on_one_texture() {
        let items = [1, 1, 2, 2, 2, 1, 3];
        let heads: Vec<i32> = run_heads(items.iter(), |a, b| a == b).into_iter().copied().collect();
        assert_eq!(heads, [1, 2, 1, 3]);
        assert!(run_heads(std::iter::empty::<&i32>(), |a, b| a == b).is_empty());
    }

    /// On a real device, the whole path. Off (unset or 0): the ops are
    /// queued, nothing is handed over and the texture stays unmade until a
    /// drain asks. On: the thread makes the texture, with no drain. Fails if
    /// the switch acted when off, or if the thread never made it when on.
    #[test]
    fn off_only_queues_and_on_the_thread_makes_the_texture() {
        // A 64x64 single-mip RGBA8 texture as the title's words (2D, linear layout).
        let mut words = [0u32; 14];
        words[0] = 3;
        words[4] = 64;
        words[6] = 64;
        words[7] = 1 | (1 << 16);
        words[8] = 28;
        words[9] = 1;
        words[11] = 1;
        let texture = || crate::texevents::Hosted::for_test(words).expect("a D3D12 device and a test host texture");
        let shows = |hosted: &Arc<crate::texevents::Hosted>| Op::Shows { handle: 0, hosted: hosted.clone() };
        for off in [None, Some("0")] {
            larp_core::switch::set_override("LARP_MIPS_AHEAD", off);
            let t = texture();
            let mut queued = Vec::new();
            assert_eq!(put(&mut queued, [shows(&t), shows(&t)]), 0, "off ({off:?}): nothing handed over");
            assert_eq!(queued.len(), 2);
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(t.made().is_none(), "off ({off:?}): made by a drain alone");
        }
        larp_core::switch::set_override("LARP_MIPS_AHEAD", Some("1"));
        let t = texture();
        let mut queued = Vec::new();
        assert_eq!(put(&mut queued, [shows(&t), shows(&t)]), 1, "on: handed over once for the run");
        assert_eq!(queued.len(), 2, "the ops are queued as before");
        let began = std::time::Instant::now();
        while t.made().is_none() && began.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(t.made().is_some(), "on: the thread made the texture with no drain");
        // Settled: not handed over again.
        assert_eq!(put(&mut queued, [shows(&t)]), 0);
        // The authoritative maker takes the one made ahead (no second texture).
        let made = t.made().map(|m| windows::core::Interface::as_raw(m));
        let asked = t.texture(crate::texevents::Maker::Drain).map(|m| windows::core::Interface::as_raw(m));
        assert_eq!(made, asked);
        larp_core::switch::set_override("LARP_MIPS_AHEAD", None);
    }
}
