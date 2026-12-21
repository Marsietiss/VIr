//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! **`LARP_RAM_STAGING_SHARE_MB`** ([`share_arena`]; off by default): the
//! users share their idle arenas. Each user keeps its current arena for the
//! run and grows to its own highest need: with `LARP_HEAP_SHARDS=8` there are
//! eleven users, and an arena of 16 MiB stays with each whether it cuts from
//! it or not. With the switch an arena is smaller, one that no piece waits
//! in and whose last submission has finished goes to one pool ([`Spares`])
//! any user takes from before it asks for new memory, a current one too once
//! its user stopped cutting, and what the pool did not need over two sweeps
//! is released (`crate::ramletgo`, not on a frame's thread).
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
const IDLE_MS: u64 = 5_000;
/// With the switch, how long a user's current arena stays with it unused: it
/// goes to the pool, not to the host, so this may be short.
const SHARE_IDLE_MS: u64 = 1_000;
/// Arenas the pool always keeps, so that a burst's first cuts find memory.
const SPARE_FLOOR: usize = 2;
/// The most arenas one sweep (a second) lets go.
const SWEEP_MOST: usize = 16;

/// `LARP_RAM_STAGING_SHARE_MB=<n>`: the arenas' MiB with the switch, 4 (what
/// the largest piece takes) to 16; unset, 0 or not a number: off, 0.
fn share_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n != 0)
        .map_or(0, |n| (n.min(ARENA >> 20) << 20).max(ARENA_PIECE_MOST))
}

/// Control port `staging_share_mb`: bytes, [`LAUNCH`] for the launch value.
static SHARE_LIVE: AtomicU64 = AtomicU64::new(LAUNCH);
const LAUNCH: u64 = u64::MAX;
/// The switch was on at some time: the pool may hold arenas.
static SHARED_ONCE: AtomicBool = AtomicBool::new(false);

/// The bytes of an arena while the users share them, 0 with the switch off.
fn share_arena() -> u64 {
    match SHARE_LIVE.load(Relaxed) {
        LAUNCH => {
            static N: OnceLock<u64> = OnceLock::new();
            *N.get_or_init(|| {
                let n = share_of(std::env::var("LARP_RAM_STAGING_SHARE_MB").ok().as_deref());
                if n != 0 {
                    SHARED_ONCE.store(true, Relaxed);
                    tracing::info!(arena_mb = n >> 20, "RAMHOLD LARP_RAM_STAGING_SHARE_MB on: upload staging arenas shared between their users, unneeded ones let go");
                }
                n
            })
        }
        n => n,
    }
}

/// The control port's `staging_share_mb` (4..=16; 0: off), for one-launch
/// rotation benches; the MiB before. Needs no launch switch.
pub fn set_share_live(value: &str) -> Result<(u64, u64), String> {
    let n: u64 = value.trim().parse().map_err(|_| "staging_share_mb: an arena's MiB, 4..=16, or 0 for off".to_owned())?;
    let was = share_arena();
    let now = share_of(Some(&n.to_string()));
    if now != 0 {
        SHARED_ONCE.store(true, Relaxed);
    }
    SHARE_LIVE.store(now, Relaxed);
    Ok((was >> 20, now >> 20))
}

/// The arenas no user holds, with the switch. Taken with a user's lock held
/// (a push or a pop of it); nothing but the heaps' table is taken under it.
static SPARES: Mutex<Spares<Arena>> = Mutex::new(Spares::new());
/// With the switch, since the start: arenas made, taken from the pool, given
/// to it.
static SHARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Things of one size nobody holds now, and how many of them were not needed.
struct Spares<T> {
    /// Taken from the end.
    idle: Vec<T>,
    /// Of another size than is made now: let go at the next sweep.
    odd: Vec<T>,
    /// The fewest there were since the last sweep, and in the time before it.
    low: usize,
    low_before: usize,
}

impl<T> Spares<T> {
    const fn new() -> Spares<T> {
        Spares { idle: Vec::new(), odd: Vec::new(), low: 0, low_before: 0 }
    }

    fn give(&mut self, item: T, fits: bool) {
        if fits { &mut self.idle } else { &mut self.odd }.push(item);
    }

    fn take(&mut self) -> Option<T> {
        let item = self.idle.pop();
        self.low = self.low.min(self.idle.len());
        item
    }

    /// What goes now: all of it with the switch off; on, those of another
    /// size, and of the rest what was not needed since the sweep before the
    /// last, [`SPARE_FLOOR`] kept. `order` sorts what should go first to the
    /// front (what is taken first is then at the end).
    fn sweep(&mut self, on: bool, order: impl FnOnce(&mut Vec<T>)) -> Vec<T> {
        let mut gone = std::mem::take(&mut self.odd);
        if !on {
            gone.append(&mut self.idle);
            (self.low, self.low_before) = (0, 0);
            return gone;
        }
        order(&mut self.idle);
        let n = self.low.min(self.low_before).saturating_sub(SPARE_FLOOR).min(SWEEP_MOST);
        gone.extend(self.idle.drain(..n));
        self.low_before = self.low - n;
        self.low = self.idle.len();
        gone
    }
}

/// Once a second (`crate::host` `sweep`), after the users gave their idle
/// arenas ([`Staging::trim`]): lets go of what the pool holds unneeded. Those
/// in the emptiest heaps go first and those in the fullest are used first, so
/// that heaps empty. Every arena of the pool passed [`Usage::reusable`] when
/// it was given, and nothing cut from it since: no submission reads it.
pub(crate) fn sweep_spares() {
    let on = share_arena() != 0;
    if !on && !SHARED_ONCE.load(Relaxed) {
        return;
    }
    let gone = SPARES.lock().unwrap_or_else(|e| e.into_inner()).sweep(on, |idle| {
        let keys = crate::heaps::emptiness(idle.iter().map(|a| &a.buffer));
        let mut keyed: Vec<_> = keys.into_iter().zip(idle.drain(..)).collect();
        keyed.sort_by(|a, b| b.0.cmp(&a.0));
        idle.extend(keyed.into_iter().map(|(_, a)| a));
    });
    let bytes = gone.iter().map(|a| a.size).sum();
    crate::ramletgo::let_go(crate::ramletgo::Holder::Staging, bytes, gone.into_iter().map(|a| (None, a.buffer)).collect());
}

/// For the RAM count's line, once the switch was on: the arenas' MiB now (0:
/// off), arenas made, taken from the pool, given to it, and in it now.
pub(crate) fn share_counts() -> Option<[u64; 5]> {
    SHARED_ONCE.load(Relaxed).then(|| {
        let idle = SPARES.lock().unwrap_or_else(|e| e.into_inner()).idle.len() as u64;
        let [made, taken, given] = [0, 1, 2].map(|i: usize| SHARED[i].load(Relaxed));
        [share_arena() >> 20, made, taken, given, idle]
    })
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece<B = ID3D12Resource> {
    pub(crate) buffer: B,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena<B = ID3D12Resource> {
    buffer: B,
    data: *mut u8,
    /// Its bytes: [`ARENA`], or what the switch made it.
    size: u64,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the user that holds the arena.
unsafe impl Send for Arena {}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        self.idle_for(IDLE_MS, finished, now)
    }

    /// Reusable, and seen so `ms` ago or longer with no piece cut since.
    fn idle_for(&mut self, ms: u64, finished: u64, now: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= ms
    }
}

/// A user's arenas.
pub(crate) struct Staging<B = ID3D12Resource> {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena<B>>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            let share = share_arena();
            let pool = (share != 0).then_some(&SPARES);
            if !self.refill(crate::host::finished(), if share != 0 { share } else { ARENA }, pool) {
                return Err(want(false));
            }
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// Takes spare arenas no upload has used for a while. Keep the current
    /// arena ready for the next cut. The caller drops the returned buffers
    /// outside its lock. With the switch the idle ones go to the pool
    /// instead ([`sweep_spares`] lets go of them), and none is returned.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let share = share_arena();
        if share != 0 {
            self.give_idle(finished, now, share, &SPARES);
            return Vec::new();
        }
        if SHARED_ONCE.load(Relaxed) {
            self.give_odd(finished, &SPARES);
        }
        self.trim_own(finished, now)
    }
}

impl<B: Clone> Staging<B> {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging<B> {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// An arena of `size` bytes nothing uses any more is the current one,
    /// cut from its start: one of the user's own, else one of `pool`'s (with
    /// the switch). False, and no arena made current, where there is none.
    /// The user's other reusable ones go to `pool`.
    fn refill(&mut self, finished: u64, size: u64, pool: Option<&Mutex<Spares<Arena<B>>>>) -> bool {
        let own = self
            .arenas
            .iter()
            .position(|a| a.as_ref().is_some_and(|a| a.size == size && a.usage.reusable(finished)));
        if let Some(i) = own {
            self.arenas[i].as_mut().unwrap().used = 0;
            self.current = Some(i);
        }
        let Some(pool) = pool else { return own.is_some() };
        self.give(size, pool, |i, usage| Some(i) != own && usage.reusable(finished));
        if own.is_some() {
            return true;
        }
        let spare = pool.lock().unwrap_or_else(|e| e.into_inner()).take();
        match spare {
            // (Of another size only just after the size was changed live: not
            // taken back, let go with the others of its kind.)
            Some(a) if a.size != size => {
                pool.lock().unwrap_or_else(|e| e.into_inner()).give(a, false);
                false
            }
            Some(a) => {
                SHARED[1].fetch_add(1, Relaxed);
                self.current = Some(self.add(Arena { used: 0, usage: Usage::default(), ..a }));
                true
            }
            None => false,
        }
    }

    /// The arenas `goes` names (by place and use, reusable ones only) go to
    /// `pool`; their places are free for the next arena added. No piece names
    /// such a place: none waits, and a piece taken is not asked for again.
    fn give(&mut self, size: u64, pool: &Mutex<Spares<Arena<B>>>, mut goes: impl FnMut(usize, &mut Usage) -> bool) {
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if slot.as_mut().is_some_and(|a| goes(i, &mut a.usage))
                && let Some(a) = slot.take()
            {
                if self.current == Some(i) {
                    self.current = None;
                }
                SHARED[2].fetch_add(1, Relaxed);
                let fits = a.size == size;
                pool.lock().unwrap_or_else(|e| e.into_inner()).give(a, fits);
            }
        }
    }

    /// With the switch, at the sweep: every reusable arena goes to `pool`,
    /// the current one once it stood unused for [`SHARE_IDLE_MS`].
    fn give_idle(&mut self, finished: u64, now: u64, size: u64, pool: &Mutex<Spares<Arena<B>>>) {
        let current = self.current;
        self.give(size, pool, |i, usage| {
            if Some(i) == current { usage.idle_for(SHARE_IDLE_MS, finished, now) } else { usage.reusable(finished) }
        });
    }

    /// With the switch turned off live, at the sweep: the reusable arenas it
    /// made go to `pool`, which lets go of all it holds.
    fn give_odd(&mut self, finished: u64, pool: &Mutex<Spares<Arena<B>>>) {
        let odd: Vec<bool> = self.arenas.iter().map(|a| a.as_ref().is_some_and(|a| a.size != ARENA)).collect();
        self.give(ARENA, pool, |i, usage| odd[i] && usage.reusable(finished));
    }

    /// `arena` in a free place: which.
    fn add(&mut self, arena: Arena<B>) -> usize {
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(Some(arena));
        } else {
            self.arenas[i] = Some(arena);
        }
        i
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made<B>) -> Result<Piece<B>, Made<B>> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let i = self.add(Arena { buffer: made.buffer, data: made.data, size: made.len, used: 0, usage: Usage::default() });
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.and_then(|i| self.arenas[i].as_ref()).is_some_and(|a| a.used + piece <= a.size)
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece<B> {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.used;
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // (Inside the arena's mapping, `size` bytes.)
        Piece { buffer: a.buffer.clone(), offset: at, data: a.data.wrapping_add(at as usize), arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let usage = &mut self.arenas[i].as_mut().unwrap().usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
        }
    }

    /// [`Staging::trim`] with the switch off.
    fn trim_own(&mut self, finished: u64, now: u64) -> Vec<B> {
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) != self.current && slot.as_mut().is_some_and(|a| a.usage.expired(finished, now)) {
                released.push(slot.take().unwrap().buffer);
            }
        }
        released
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

/// Allocates CPU-written, GPU-read staging memory.
///
/// Under Wine/Proton (`on_wine == true`) while local card memory stays within
/// the placeable budget (`within_budget() == true`, i.e. `cardmem::may_place`,
/// `<= 80%` of the active local VRAM budget), prefers a card-mapped buffer
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR, matching `host::scratch_buffer` and
/// `descriptor::host`) and falls back to a standard `UPLOAD` buffer when
/// unavailable or out of VRAM. In vkd3d-proton (`libs/vkd3d/memory.c`), once
/// any buffer is allocated on `GPU_UPLOAD_HEAP`, automatic `UPLOAD -> ReBAR`
/// promotion is disabled (`has_used_gpu_upload_heap = 1`) and subsequent
/// `UPLOAD` allocations lose `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`; requesting
/// `card_mapped_buffer` directly keeps write-only staging arenas in ReBAR VRAM
/// instead of stranding upload reads across PCIe, while the `cardmem::may_place`
/// guard keeps VRAM-constrained (e.g. 8 GiB) adapters on host `UPLOAD` memory
/// once local usage nears budget.
///
/// On native Windows (`on_wine == false`), keeps the existing `UPLOAD` path
/// unchanged until native Windows ReBAR / 8 GiB VRAM behavior is separately
/// verified.
fn allocate_staging<T>(
    on_wine: bool,
    within_budget: impl FnOnce() -> bool,
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if on_wine && within_budget() {
        try_card().or_else(try_upload)
    } else {
        try_upload()
    }
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let share = share_arena();
        let bytes = match share {
            _ if self.own => self.len,
            0 => ARENA,
            n => n,
        };
        let (buffer, data) = allocate_staging(
            crate::host::on_wine(),
            || crate::cardmem::may_place(bytes),
            || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
            || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
        )?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        if share != 0 && !self.own {
            SHARED[0].fetch_add(1, Relaxed);
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made<B = ID3D12Resource> {
    buffer: B,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0));
        assert!(!usage.expired(12, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 2 * IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, idle_since));
        assert!(!usage.expired(14, idle_since + IDLE_MS - 1));
        assert!(usage.expired(14, idle_since + IDLE_MS));
    }

    #[test]
    fn allocate_staging_gates_card_mapped_on_wine_budget_and_falls_back_to_upload() {
        let mut fallback_called = false;
        let got = allocate_staging(
            true,
            || true,
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some("card_mapped"));
        assert!(!fallback_called, "fallback must not run when card-mapped allocation succeeds");

        let got = allocate_staging(true, || true, || None, || Some("upload"));
        assert_eq!(got, Some("upload"));

        let got: Option<&str> = allocate_staging(true, || true, || None, || None);
        assert_eq!(got, None);

        // Over local VRAM budget under Wine: must skip card-mapped and stay on host UPLOAD.
        let mut card_called = false;
        let got = allocate_staging(
            true,
            || false,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!card_called, "over-budget Wine path must not try card-mapped allocation");

        // Native Windows: must neither query the Wine budget gate nor try card-mapped.
        let mut budget_called = false;
        let mut card_called = false;
        let got = allocate_staging(
            false,
            || {
                budget_called = true;
                true
            },
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some("upload"));
        assert!(!budget_called, "native Windows path must not query the Wine budget gate");
        assert!(!card_called, "native Windows path must not try card-mapped allocation");
    }

    const MB: u64 = 1 << 20;

    fn arena(buffer: u32, size: u64) -> Made<u32> {
        Made { buffer, data: std::ptr::null_mut(), own: false, len: size }
    }

    /// A user's arenas with no host: the buffers are numbers, never written.
    fn user() -> Staging<u32> {
        Staging::new("test", |_, _| {})
    }

    /// A piece of `len` bytes, from what is at hand only.
    fn cut(s: &mut Staging<u32>, len: u64, finished: u64, size: u64, pool: Option<&Mutex<Spares<Arena<u32>>>>) -> Option<Piece<u32>> {
        (s.has_room(len) || s.refill(finished, size, pool)).then(|| s.cut_current(len))
    }

    #[test]
    fn share_is_off_unless_set_and_an_arena_holds_the_largest_piece() {
        for off in [None, Some(""), Some("0"), Some("x"), Some("-4")] {
            assert_eq!(share_of(off), 0, "{off:?}");
        }
        assert_eq!(share_of(Some("1")), ARENA_PIECE_MOST);
        assert_eq!(share_of(Some(" 4 ")), 4 * MB);
        assert_eq!(share_of(Some("8")), 8 * MB);
        assert_eq!(share_of(Some("99999999999")), ARENA);
        assert!(set_share_live("x").is_err());
    }

    #[test]
    fn with_the_switch_off_an_idle_current_arena_stays_with_its_user() {
        let mut s = user();
        let p = s.cut_with(MB, arena(1, ARENA)).ok().unwrap();
        s.taken(p.arena, 5);
        assert!(s.trim_own(5, 0).is_empty());
        assert!(s.trim_own(5, 10 * IDLE_MS).is_empty());
        // Used again from its start once its submission has finished.
        assert_eq!(cut(&mut s, ARENA, 4, ARENA, None).map(|p| p.buffer), None);
        assert_eq!(cut(&mut s, ARENA, 5, ARENA, None).map(|p| (p.buffer, p.offset)), Some((1, 0)));
    }

    /// Must fail if an arena a submission may still read, or one a piece
    /// waits in, could reach the pool: another user would overwrite it.
    #[test]
    fn an_arena_reaches_the_pool_only_with_no_piece_waiting_and_its_last_submission_finished() {
        let pool = Mutex::new(Spares::new());
        let mut a = user();
        let first = a.cut_with(4 * MB, arena(1, 4 * MB)).ok().unwrap();
        let second = a.cut_with(4 * MB, arena(2, 4 * MB)).ok().unwrap();
        assert_eq!((first.arena, second.arena), (Some(0), Some(1)));
        // Both wait: nothing goes, however late.
        a.give_idle(100, 100 * IDLE_MS, 4 * MB, &pool);
        assert!(pool.lock().unwrap().idle.is_empty());
        // Sent by 7 and 8; 7 has finished.
        a.taken(first.arena, 7);
        a.taken(second.arena, 8);
        let mut b = user();
        a.give_idle(6, 0, 4 * MB, &pool);
        assert!(cut(&mut b, MB, 6, 4 * MB, Some(&pool)).is_none());
        a.give_idle(7, 0, 4 * MB, &pool);
        assert_eq!(cut(&mut b, MB, 7, 4 * MB, Some(&pool)).map(|p| (p.buffer, p.offset, p.arena)), Some((1, 0, Some(0))));
        assert!(cut(&mut b, 4 * MB, 7, 4 * MB, Some(&pool)).is_none(), "8 still reads the other");
        // The place left free is the next arena's; the other's is as it was.
        let third = a.cut_with(4 * MB, arena(3, 4 * MB)).ok().unwrap();
        assert_eq!(third.arena, Some(0));
        a.taken(third.arena, 9);
        assert_eq!(a.arenas[1].as_ref().unwrap().usage.sent_in, 8);
    }

    #[test]
    fn a_current_arena_goes_once_its_user_stopped_cutting_and_the_user_cuts_on() {
        let pool = Mutex::new(Spares::new());
        let mut s = user();
        let p = s.cut_with(MB, arena(1, 4 * MB)).ok().unwrap();
        s.taken(p.arena, 1);
        s.give_idle(1, 0, 4 * MB, &pool);
        // Cut again before the time is up: it starts anew.
        let p = cut(&mut s, MB, 1, 4 * MB, Some(&pool)).unwrap();
        assert_eq!(p.offset, MB);
        s.taken(p.arena, 2);
        s.give_idle(2, SHARE_IDLE_MS, 4 * MB, &pool);
        assert_eq!(s.current, Some(0));
        s.give_idle(2, 2 * SHARE_IDLE_MS, 4 * MB, &pool);
        assert_eq!((s.current, pool.lock().unwrap().idle.len()), (None, 1));
        let p = cut(&mut s, MB, 2, 4 * MB, Some(&pool)).unwrap();
        assert_eq!((p.buffer, p.offset), (1, 0));
    }

    #[test]
    fn arenas_of_the_other_size_are_not_used_again_after_a_live_change() {
        let pool = Mutex::new(Spares::new());
        let mut s = user();
        let p = s.cut_with(MB, arena(1, ARENA)).ok().unwrap();
        s.taken(p.arena, 1);
        // On: the 16 MiB one fills up, then goes when it would be used again.
        assert!(cut(&mut s, ARENA, 1, 4 * MB, Some(&pool)).is_none());
        assert_eq!((s.current, pool.lock().unwrap().odd.len()), (None, 1));
        let p = s.cut_with(MB, arena(2, 4 * MB)).ok().unwrap();
        s.taken(p.arena, 2);
        // Off again: the 4 MiB one is not taken for a new start, and goes.
        assert!(cut(&mut s, 4 * MB, 2, ARENA, None).is_none());
        s.give_odd(1, &pool);
        assert_eq!(pool.lock().unwrap().odd.len(), 1);
        s.give_odd(2, &pool);
        assert_eq!((s.current, pool.lock().unwrap().odd.len()), (None, 2));
        assert_eq!(pool.lock().unwrap().sweep(false, |_| {}).len(), 2);
    }

    #[test]
    fn the_pool_lets_go_of_what_two_sweeps_did_not_need() {
        let mut s = Spares::new();
        (0..10).for_each(|i| s.give(i, true));
        assert!(s.sweep(true, |_| {}).is_empty(), "just given");
        assert!(s.sweep(true, |_| {}).is_empty(), "one sweep only");
        // Three taken and given back: seven were not needed.
        let used: Vec<i32> = (0..3).filter_map(|_| s.take()).collect();
        assert_eq!(used, [9, 8, 7]);
        used.into_iter().for_each(|i| s.give(i, true));
        assert_eq!(s.sweep(true, |_| {}), [0, 1, 2, 3, 4]);
        // The floor stays, however long it is not needed.
        for _ in 0..5 {
            s.sweep(true, |_| {});
        }
        assert_eq!(s.idle.len(), SPARE_FLOOR);
        // Run dry: nothing goes for two sweeps after.
        while s.take().is_some() {}
        (0..10).for_each(|i| s.give(i, true));
        assert!(s.sweep(true, |_| {}).is_empty());
        assert!(s.sweep(true, |_| {}).is_empty());
        // Off: all of it.
        assert_eq!(s.sweep(false, |_| {}).len(), 10);
        assert!(s.idle.is_empty());
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {} }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }
}
