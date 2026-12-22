//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`larp_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages and decommitted where it unmapped them: a block's
//! first pages, as many as its chunk's size rounded to 64 KiB (the title
//! maps no more of a block), and a small page, at the hand-out; all of them
//! when the block or the emptied small page goes back to the free ones
//! (one a storage read still writes: when it leaves its rest). So what the
//! process has committed of the arena is what is handed out, and a title
//! or layer access to memory given back faults as it would on the console
//! once the unmap ran, where it read whatever the next owner wrote. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece (the pieces' line counts those reads). A deferred
//! read holds the pieces lock from checking the recorded identity through
//! copying the vertices. A released or reissued piece leaves the rectangles
//! zeroed and counted, even if its old system copy is still readable.
//! This deliberately suppresses stale geometry where the console could
//! read the next owner's bytes after reuse.
//! A read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block adds
//! its chunk's size rounded to 64 KiB at the map's success, a new small
//! page adds 64 KiB, a small page emptied takes it back. A map whose
//! estimate does not fit under `g_mem_stream_pool_budget` is refused and
//! sets `g_mem_stream_starved`. With a lowered budget a new small page must
//! fit alongside the map's blocks. The peak is kept. This module keeps its
//! own count from what it holds, for the frame line beside the title's.
//!
//! **The loan.** A budget [`lower_budget`] lowered holds the title to less
//! than its console gives it, and while the game runs the title copes by
//! its own means (its fit, its pressure levels). It cannot while it holds
//! the game until the streaming around a point is in (its streaming pause,
//! [`STREAMING_PAUSE`] of `g_sys_pause_q`): with the pool full of what it
//! may not give back, nothing it waits for can come in, and
//! `xmem_stream_pressure_frame_update_q` takes that for a deadlock. Once
//! the pool was refused at its highest pressure level with nothing to give
//! back three times, and the requests it watches neither fell in number
//! nor moved since its last look, it breaks into the debugger while the
//! pause is held: `int3`, exception 0x80000003 at title+0x2279daa in build
//! 1.0.2.1, with `al` = 2 (the pause byte) at the break (#1523). So in that
//! pause a hand-out the lowered budget refuses raises the budget instead
//! (a loan, [`Locked::lend`]): by what the hand-out needs and [`LOAN_STEP`]
//! more, up to a ceiling of the pool's use and the card's room under its
//! target, at most the title's own budget ([`loan_ceiling`]), which every
//! new look at the card in the pause may lower ([`Locked::pause_ceiling`]).
//! The ceiling bounds all the pool's growth in the pause: the budget the
//! title sees stands at most at it, never under the use ([`Locked::settle`]),
//! so a hand-out under the lowered budget and the title's own reservations
//! from the pool are held to the card's room too. The budget is settled so as
//! a hand-out starts, again before each of its loans, and as a hand-out or a
//! release ends: a loan is decided against the very ceiling the budget was
//! just held to, and the title gets its lock back with the budget held to the
//! last look read. A look that comes between two hand-outs or releases is
//! taken at the next. A map is one hand-out: its whole estimate is admitted
//! against the ceiling as it starts, and its blocks are not asked about
//! again. A look that takes room while its chunks are handed out holds the
//! budget as the map ends, so the most the use then stands past what that
//! look left is the map's own size: its blocks, and the small pages it made
//! under the budget. A new small page that finds the budget reached asks
//! again, against the ceiling as it is then. Deciding block by block would
//! refuse halfway, and roll back, a map the title waits on in the very pause
//! the loan is for. With no figures of the card nothing is lent and
//! nothing held. A map refused after its loans (a
//! later chunk that finds no room, the arena not open) takes them back
//! ([`Locked::unlend`]): only what is handed out stays lent. Once the pause
//! is over the budget goes back to the lowered one at every hand-out and
//! release: at once where the pause held it under, with the use where it
//! lent past ([`repaid`]), never under the use.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content given up (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`install`]'s question, answered by the storage queue) rests
//! until it does not, and is looked at again before the next block is taken.
//! On a shared small page only the slots still being written rest (upstream
//! #368); they are looked at again before another page of their class is taken.
//! The title's count leaves at the release, as the title's does.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

pub(crate) mod fit;

/// Why a [`FreeSignal`] wait ended, from the condvar result: the wait ended
/// with its predicate false (the generation moved past the starting epoch),
/// or at the backoff deadline with the predicate still true.
///
/// Two limits matter, both verified by removing `notify_all` from
/// `notify_up_to`: after a lost notification the generation has still moved
/// (it is bumped before notifying), and `wait_timeout_while` rechecks the
/// predicate when its inner wait times out, so it then still reports the
/// predicate-false outcome. `WaitEnd` alone therefore cannot distinguish a
/// prompt wake from a lost wake discovered at the deadline. The tests that
/// prove a wake pair it with the bounded exit handshake in `ParkedWaiter`:
/// the waiter parks far longer than the exit bound, so an exit received
/// inside the bound can only have been ended by the predicate change.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WaitEnd {
    /// The wait ended with the predicate false: the generation had moved.
    Freed,
    /// The deadline expired with the predicate still true: the generation
    /// had not moved, so nothing freed this wait's signal.
    Timeout,
}

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
    /// `g_sys_pause_q`, the title's pause reasons (a byte), of which
    /// [`STREAMING_PAUSE`] is the one the loan goes by; 0: none known (no
    /// loan).
    pub pause: usize,
}

/// The bit of `g_sys_pause_q` held while the title holds the game until
/// the streaming around a point is in (module comment, **The loan**).
/// `sys_pause_update_q` holds a bit for each kind of pause request held,
/// bit 1 for kind 2, and the title makes a request of kind 2 at one site
/// only: the wait for the streaming around a point, while some of what it
/// counts there is not in.
pub const STREAMING_PAUSE: u8 = 1 << 1;

/// The least a loan raises the budget by past what its hand-out needs: room
/// for the next hand-outs of the same wait, and for the title's own
/// reservations from the pool (its jobs' pages, which it refuses itself at
/// the budget) without a loan each.
const LOAN_STEP: u64 = 64 << 20;

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// The pool budget the launch asked for, in bytes; 0 for the title's own
/// ([`install`], [`lower_budget`]).
static ASKED: AtomicU64 = AtomicU64::new(0);
/// The title's own pool budget and the one [`lower_budget`] lowered it to,
/// in bytes; both 0 while the title's stands (nothing is lent).
static OWN: AtomicU64 = AtomicU64::new(0);
static LOWERED: AtomicU64 = AtomicU64::new(0);
/// The most the pool may hold in the title's streaming pause held now
/// ([`Locked::pause_ceiling`]), set at the pause's first hand-out or
/// release with figures of the card; 0 while none is set in one.
static CEILING: AtomicU64 = AtomicU64::new(0);
/// The count of looks at the card ([`crate::cardmem::room`]) that
/// [`CEILING`] was last set at.
static CEILING_LOOK: AtomicU64 = AtomicU64::new(0);
/// Loans made since the start ([`Locked::lend`]).
static LOANS: AtomicU64 = AtomicU64::new(0);
/// What was said in the streaming pause held now ([`SAID_LENT`],
/// [`SAID_HELD`], [`SAID_BLIND`]), each once a pause; cleared as it ends.
static PAUSE_SAID: AtomicU8 = AtomicU8::new(0);
const SAID_LENT: u8 = 1;
const SAID_HELD: u8 = 2;
const SAID_BLIND: u8 = 4;
/// Whether a storage read the layer serves, not finished, writes `[at, at +
/// len)` (`larp_hle` dstorage `destination_in_flight`).
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]). No buffer of `crate::rt` that holds
/// ray-tracing structures has a card range that meets it, so a structure's card address is
/// never a prebuilt structure's title address, nor an address the title would rebase as one
/// of its windows'.
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    // Acquire pairs with the Release stores in `open` and `clear_arena` so `ARENA[0]` is visible.
    let size = RESERVED.load(Ordering::Acquire) as u64;
    let base = ARENA[0].load(Relaxed) as u64;
    let Some(end) = base.checked_add(size) else {
        return false;
    };
    size != 0 && at < end && base < at.saturating_add(len.max(1))
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    // Acquire pairs with the Release stores in `open` and `clear_arena` so `ARENA[0]` is visible.
    let size = ARENA[1].load(Ordering::Acquire);
    let base = ARENA[0].load(Relaxed);
    let Some(end) = base.checked_add(size) else {
        return false;
    };
    size != 0 && at >= base && at.checked_add(len).is_some_and(|range_end| range_end <= end)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes a range, `budget` the pool budget the launch asked for in
/// place of the title's ([`lower_budget`]). Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// The pool budget to lower the title's to: the launch's own where it asked
/// for one, else — on a card whose dedicated memory is under 10 GiB — a
/// third of the smaller of that and the process's current card budget,
/// else none (the title's stands). The classification is by the adapter's
/// physical memory, not the process budget (which moves with other
/// processes and `--card-budget`): a large card under pressure is not a
/// small card. The title's budgets are sized for a console's memory and
/// it asks the system nothing, so on an 8 GB card the unasked-for budget
/// streams past what the card can hold beside the title's other memory
/// and the layer's own heaps; a third leaves that memory its room while
/// staying near the 2500 MB the setup guide recommends there.
///
/// The third is held at `floor` at least ([`AUTO_FLOOR`] with
/// `LARP_ELASTIC_BUDGET`, else 0: the third as it was): on a 6 GB card (a process
/// budget of about 5.1 GB) it is about 1.7 GB, and the title cannot fit
/// what it must show in that. It retries the refused loads without end
/// (50 to 125 million refusals a minute on an RTX 3060 Laptop 6 GB, #3080),
/// which burns the CPU and leaves roads, faces and lights unloaded, and
/// the run then ends at `larp-image+0x2279daa`. The same card at 2200 and
/// 2500 MB ran 14 and 31 minutes without that crash, with the card's use
/// past its budget by some hundreds of MB, which the system places in the
/// PC's memory. [`lower_budget`] still only ever lowers.
///
/// A card of 10 GiB or more gets none here: whether the title's budget fits
/// it shows only as the game runs, and [`fit`] lowers it then.
fn auto_stream_budget(asked: u64, process_budget: u64, physical: u64, floor: u64) -> u64 {
    if asked != 0 {
        return asked;
    }
    if physical == 0 || physical >= (10 << 30) {
        return 0;
    }
    let third = (process_budget.min(physical) / 3) & !0xFFFF;
    if third == 0 {
        return 0;
    }
    third.max(floor)
}

/// The least pool budget [`auto_stream_budget`] lowers the title's to
/// (a multiple of 64 KiB).
const AUTO_FLOOR: u64 = 2400 << 20;

/// Where the title's pool budget came from: [`BUDGET_TITLES`] until
/// [`lower_budget`] lowers it, and [`BUDGET_FITTED`] while [`fit`] does.
static BUDGET_FROM: AtomicU8 = AtomicU8::new(BUDGET_TITLES);
const BUDGET_TITLES: u8 = 0;
const BUDGET_ASKED: u8 = 1;
const BUDGET_AUTO: u8 = 2;
const BUDGET_FITTED: u8 = 3;

/// [`BUDGET_FROM`] in words, for the refusal line.
fn budget_from(from: u8) -> &'static str {
    match from {
        BUDGET_ASKED => "asked for at launch",
        BUDGET_AUTO => "automatic for this card's memory",
        BUDGET_FITTED => "fitted to this card as the game runs",
        _ => "the title's own",
    }
}

/// The budget the launch asked for (`larp run --stream-budget`) takes
/// the place of the title's, with the category budgets lowered in its
/// ratio. Where the launch asked for none and the adapter's dedicated
/// memory is under 10 GiB, a third of the smaller of that and the
/// process's card budget is asked for instead ([`auto_stream_budget`]).
///
/// The title's budgets are constants its graphics init sets by the console
/// it sees (`xmem_set_stream_budgets`: the pool's and one for each
/// category), sized for a console's memory; it asks the system nothing.
/// The card's memory the layer takes for streamed textures and buffers
/// follows what the title streams, so a card with less memory than the
/// console needs the title to stream less, and the budgets are the title's
/// own means for that: its fit lowers the level caps of the lowest
/// priority owners of a category that is over its budget, and a hand-out
/// past the pool's is refused. Lowering the pool's alone would refuse
/// loads without telling the fit what to thin, hence the categories.
///
/// Called from [`open`]: the title's init calls the pager's init right
/// after it has set the budgets and has read the pool's for nothing but
/// that call's arguments, and no hand-out comes before it. A budget is a
/// multiple of 64 KiB, as the title counts its use (a small page is
/// refused where the use equals the budget). Only lower: one at or above
/// the title's leaves the title's.
fn lower_budget() {
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    let from = if asked != 0 { BUDGET_ASKED } else { BUDGET_AUTO };
    let source = if asked != 0 { "--stream-budget" } else { "auto for this card's memory" };
    let physical = crate::host::host().map_or(0, |h| h.adapter_memory());
    let process = crate::cardmem::figures().map_or(0, |f| f.budget);
    let floor = if crate::compact::elastic() { AUTO_FLOOR } else { 0 };
    let asked = auto_stream_budget(asked, process, physical, floor);
    if asked == 0 {
        return;
    }
    let t = title();
    // SAFETY: the title's pool budget, eight bytes in its mapped image.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if own == 0 || asked >= own {
        tracing::warn!(
            asked_mb = asked >> 20,
            title_mb = own >> 20,
            "streamed memory: the budget asked for ({}) is not below the title's, which stays",
            source
        );
        return;
    }
    let mut categories = [[0u64; 2]; CATEGORIES];
    for (i, c) in categories.iter_mut().enumerate() {
        let at = (t.categories + i * 8) as *mut u64;
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        unsafe {
            c[0] = at.read_volatile();
            c[1] = ((u128::from(c[0]) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF;
            at.write_volatile(c[1]);
        }
    }
    // SAFETY: the title's pool budget, as above.
    unsafe { (t.budget as *mut u64).write_volatile(asked) };
    OWN.store(own, Relaxed);
    LOWERED.store(asked, Relaxed);
    BUDGET_FROM.store(from, Relaxed);
    if from == BUDGET_AUTO && crate::compact::elastic() {
        let arena = (ARENA[1].load(Relaxed) as u64) & !0xFFFF;
        ELASTIC_MOST.store(own.min(arena).max(asked), Relaxed);
        ELASTIC_BASE.store(asked, Relaxed);
    }
    let mb = |i: usize| categories.iter().map(|c| format!("{:.1}", c[i] as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "streamed memory: the title's pool budget lowered from {} MB to {} MB ({}), its category budgets from {} MB to {} MB",
        own >> 20,
        asked >> 20,
        source,
        mb(0),
        mb(1)
    );
}

/// Whole 64 KiB pages for a non-empty arena reservation that fits `u32` page indices.
fn arena_pages(len: usize) -> Option<u32> {
    let pages = u32::try_from(len / PAGE).ok()?;
    (pages > 0).then_some(pages)
}

fn clear_arena() {
    // Release pairs with Acquire loads of `RESERVED` and `ARENA[1]` in window/arena queries.
    RESERVED.store(0, Ordering::Release);
    ARENA[1].store(0, Ordering::Release);
    ARENA[0].store(0, Relaxed);
    *state() = None;
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let Some(pages) = base.checked_add(len).and_then(|_| arena_pages(len)) else {
        tracing::error!(
            base = format_args!("{base:#x}"),
            len = format_args!("{len:#x}"),
            "streamed memory: the pager arena is empty, exceeds the address space, or exceeds the page limit; it stays closed"
        );
        clear_arena();
        return;
    };
    let arena_len = (pages as usize).saturating_mul(PAGE);
    // Publish `ARENA[0]` before the lengths so Acquire readers of `ARENA[1]` or
    // `RESERVED` see the matching base.
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(arena_len, Ordering::Release);
    RESERVED.store(len, Ordering::Release);
    *state() = Some(State::new(base, pages));
    lower_budget();
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{arena_len:#x}"),
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows)"
    );
    // A structure buffer made before the range was known may meet it (counted).
    crate::rt::window_opened(base as u64, len as u64);
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    clear_arena();
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
    fn set_budget(&self, v: u64) {
        // SAFETY: the title's pool budget, eight bytes in its image; the
        // title reads it under the lock this holds (its own reservations
        // from the pool, `xmem_pool_reserve_q`, take the same lock).
        unsafe { (self.0.budget as *mut u64).write_volatile(v) }
    }
    /// Whether the title holds its streaming pause ([`STREAMING_PAUSE`]).
    fn streaming_pause(&self) -> bool {
        // SAFETY: the title's pause reasons, a byte in its image, written
        // under the title's own lock of its pause requests: a read without
        // it sees the byte before or after a change, either of which is a
        // state the title was in.
        self.0.pause != 0 && unsafe { (self.0.pause as *const u8).read_volatile() } & STREAMING_PAUSE != 0
    }

    /// A hand-out of `asked` bytes does not fit under the budget as the
    /// hand-out's settle left it. The budget is settled again first
    /// ([`Locked::settle`]): a look at the card or a change of the pause
    /// since then is taken before anything is decided, and a loan is decided
    /// against the very ceiling that settle held the budget to, never with
    /// the budget over it (review on #2203). Then true where the hand-out fits
    /// under the budget so settled; in the title's streaming pause, true
    /// where the budget is raised to fit it ([`loan`]); false (the hand-out
    /// is refused) outside the pause, where no budget was lowered, with no
    /// figures of the card, or where it would not fit under the pause's
    /// ceiling ([`Locked::pause_ceiling`]). The first loan of a pause is
    /// said, and a pause with no figures to lend by.
    fn lend(&self, asked: u64) -> bool {
        #[cfg(test)]
        tests::at_lend();
        let pause = self.settle();
        let Some(need) = self.used().checked_add(asked) else {
            return false;
        };
        if need <= self.budget() {
            return true;
        }
        let mb = |b: u64| b >> 20;
        let (ceiling, room) = match pause {
            Pause::Off => return false,
            Pause::Blind => {
                if PAUSE_SAID.fetch_or(SAID_BLIND, Relaxed) & SAID_BLIND == 0 {
                    tracing::info!(
                        "streamed memory: the title holds the game for the streaming around a point and its pool is \
                         full at {} MB, with no figures of the card's memory: nothing is lent in this pause",
                        mb(self.used())
                    );
                }
                return false;
            }
            Pause::Held { ceiling, room } => (ceiling, room),
        };
        let Some(to) = loan(self.used(), asked, self.budget(), ceiling) else {
            return false;
        };
        if PAUSE_SAID.fetch_or(SAID_LENT, Relaxed) & SAID_LENT == 0 {
            tracing::info!(
                budget_mb = mb(self.budget()),
                own_mb = mb(OWN.load(Relaxed)),
                card_room_mb = mb(room),
                "streamed memory: the title holds the game for the streaming around a point and its pool is full at \
                 {} MB: hand-outs past the budget are lent in this pause up to {} MB, its use and the card's room \
                 (so that it does not take the pool for deadlocked)",
                mb(self.used()),
                mb(ceiling)
            );
        }
        self.set_budget(to);
        LOANS.fetch_add(1, Relaxed);
        true
    }

    /// The most the pool may hold in the title's streaming pause
    /// ([`loan_ceiling`]), by the card's `room` at the `look` a settle took
    /// ([`crate::cardmem::room`]): set at the pause's first hand-out or
    /// release with figures of the card, then at every new look lowered to
    /// what that look gives with the use then, never raised and never under
    /// the use. A ceiling of one look would not see the room fall as the
    /// card's other memory grows over a long pause. Taking a look's room
    /// again with the use grown since would count that growth twice before
    /// the card shows it, so only a new look moves the ceiling, and only
    /// down: the pool's own loads, once on the card, take from the room what
    /// they add to the use, and leave the sum where it was.
    fn pause_ceiling(&self, look: u64, room: u64) -> u64 {
        let ceiling = CEILING.load(Relaxed);
        if ceiling != 0 && CEILING_LOOK.load(Relaxed) == look {
            return ceiling;
        }
        let used = self.used();
        let fresh = loan_ceiling(used, OWN.load(Relaxed), Some(room));
        let ceiling = if ceiling == 0 { fresh } else { ceiling.min(fresh).max(used) };
        CEILING.store(ceiling, Relaxed);
        CEILING_LOOK.store(look, Relaxed);
        ceiling
    }

    /// The budget and the count of loans now, for [`Locked::unlend`].
    fn loans(&self) -> (u64, u64) {
        (self.budget(), LOANS.load(Relaxed))
    }

    /// A hand-out refused after loans made for it ([`Locked::lend`]) leaves
    /// nothing handed out: the budget goes back to what it was `before`
    /// them ([`Locked::loans`], taken under the same hold of the lock), and
    /// so does the count of loans. Never under the use: the title's count is
    /// back where it was then, and at most the budget then. The hand-out's
    /// last settle ([`alloc_map`]) then keeps it to the pause as it is by
    /// then.
    fn unlend(&self, before: (u64, u64)) {
        LOANS.store(before.1, Relaxed);
        if self.budget() != before.0 {
            self.set_budget(before.0.max(self.used().saturating_add(0xFFFF) & !0xFFFF));
        }
    }

    /// The budget the title sees, kept to its streaming pause; at every
    /// hand-out and release. In the pause, with a lowered budget and figures
    /// of the card, the budget stands at most at the pause's ceiling, never
    /// under the use ([`Locked::pause_ceiling`]): the card's room bounds all
    /// the pool's growth in the pause, not only what a loan lets past the
    /// lowered budget ([`Locked::lend`]), but also the hand-outs that fit
    /// under it and the title's own reservations from the pool, which it
    /// checks against the budget itself. With no figures the budget is left
    /// as it stands, as without the pause. Once the pause is over the budget
    /// goes back to the lowered one: at once where the pause held it under,
    /// with the use where it lent past ([`repaid`]). Said once a pause where
    /// the pause held the budget under the lowered one, and at the end of a
    /// pause where anything was said in it. The pause byte and the card's
    /// room are read once each, and what was found is given back ([`Pause`]):
    /// a loan is decided by it ([`Locked::lend`]), so by the ceiling the
    /// budget was held to.
    fn settle(&self) -> Pause {
        let lowered = LOWERED.load(Relaxed);
        if lowered == 0 {
            return Pause::Off;
        }
        let budget = self.budget();
        let mb = |b: u64| b >> 20;
        if !self.streaming_pause() {
            if CEILING.load(Relaxed) == 0 && budget == lowered && PAUSE_SAID.load(Relaxed) == 0 {
                return Pause::Off;
            }
            CEILING.store(0, Relaxed);
            if PAUSE_SAID.swap(0, Relaxed) != 0 {
                tracing::info!(
                    loans = LOANS.load(Relaxed),
                    "streamed memory: the title's streaming pause is over with the budget at {} MB (in use {} MB); \
                     it goes back to {} MB{}",
                    mb(budget),
                    mb(self.used()),
                    mb(lowered),
                    if budget > lowered { " as the use falls" } else { "" }
                );
            }
            let to = if budget < lowered { lowered } else { repaid(budget, lowered, self.used()) };
            if to != budget {
                self.set_budget(to);
                if budget > lowered && to == lowered {
                    tracing::info!("streamed memory: the budget lent is back at {} MB", mb(lowered));
                }
            }
            return Pause::Off;
        }
        let (look, room) = crate::cardmem::room();
        let Some(room) = room else {
            return Pause::Blind;
        };
        let ceiling = self.pause_ceiling(look, room);
        let used = self.used();
        // In 64 KiB, as every budget: the ceiling down to one, the use up.
        let held = (ceiling & !0xFFFF).max(used.saturating_add(0xFFFF) & !0xFFFF);
        if budget > held {
            self.set_budget(held);
            if held < lowered && PAUSE_SAID.fetch_or(SAID_HELD, Relaxed) & SAID_HELD == 0 {
                tracing::info!(
                    card_room_mb = mb(room),
                    "streamed memory: the title holds the game for the streaming around a point with {} MB of its \
                     pool in use: its budget stands at {} MB in this pause, under the {} MB asked for, so that the \
                     pool does not grow past the card's room",
                    mb(used),
                    mb(held),
                    mb(lowered)
                );
            }
        }
        Pause::Held { ceiling, room }
    }
}

/// The title's streaming pause as a settle found it ([`Locked::settle`]):
/// what a loan is decided by.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pause {
    /// No budget lowered, or no streaming pause held: nothing is lent.
    Off,
    /// The pause held, with no figures of the card: nothing is lent or held.
    Blind,
    /// The pause held, with the pool's `ceiling` ([`Locked::pause_ceiling`])
    /// that the budget was held to, and the card's `room` at its look.
    Held { ceiling: u64, room: u64 },
}

/// The budget a hand-out of `asked` bytes raises the pool's to while the
/// title holds its streaming pause, with `used` in use: enough for it and
/// [`LOAN_STEP`] more, never under `budget`, and never over `ceiling`, not
/// even where `budget` stands over it (review on #2203: it comes down to the
/// ceiling); `None` where the hand-out would not fit under `ceiling` (it is
/// refused). Multiples of 64 KiB, as the title counts its use: the ceiling
/// is taken down to one first, so a loan is never rounded under what it
/// lends for.
fn loan(used: u64, asked: u64, budget: u64, ceiling: u64) -> Option<u64> {
    let ceiling = ceiling & !0xFFFF;
    let need = used.checked_add(asked)?;
    (need <= ceiling).then(|| (need.saturating_add(LOAN_STEP) & !0xFFFF).max(budget).min(ceiling))
}

/// The most the pool may hold in a streaming pause, at a look at the card:
/// what it holds (`used`, the title's count of all its pages, of the CPU's
/// chunks and of the GPU's) and as much more as the card has `room` for
/// under its target, at most the title's `own` budget; never under `used`,
/// so no page held is taken from the pool. The room is the card's free
/// memory past everything on it, the GPU-backed part of the pool included,
/// so it is added to the use. Never to the budget: the part of the budget
/// over the use holds nothing, on the card or anywhere. A hand-out's kind
/// is not known when the budget is raised for the next ones, so all growth
/// is counted against the room, though the CPU's chunks take none of it.
/// With no figures from the system (`room` `None`) nothing past `used`.
fn loan_ceiling(used: u64, own: u64, room: Option<u64>) -> u64 {
    let Some(room) = room else { return used };
    (own.min(used.saturating_add(room)) & !0xFFFF).max(used)
}

/// The budget once the streaming pause is over, with `used` in use: down
/// to the use (in 64 KiB) or to the `lowered` one, whichever is more, and
/// never up.
fn repaid(budget: u64, lowered: u64, used: u64) -> u64 {
    budget.min(lowered.max(used.saturating_add(0xFFFF) & !0xFFFF))
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed: its chunk's.
    committed: u32,
}

/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
    /// Released slots still being written by storage. Only `used` has owners.
    resting: u16,
}


impl Small {
    fn occupied(self) -> u16 {
        self.used | self.resting
    }

    fn free_run(self) -> u32 {
        let occupied = self.occupied();
        if occupied == u16::MAX { 0 } else { longest_free(occupied).1 }
    }
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        if order > MAX_ORDER {
            return None;
        }
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        if order > MAX_ORDER {
            return;
        }
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them (`MAX_ORDER + 1` when it exceeds `MAX_ORDER`).
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages
        .checked_next_power_of_two()
        .map_or(MAX_ORDER + 1, |p| (p.trailing_zeros() as usize).min(MAX_ORDER + 1))
}

/// Rounds `bytes` up to a 64 KiB multiple, or `None` on `u64` overflow.
fn round64k_checked(bytes: u64) -> Option<u64> {
    bytes.checked_add(0xFFFF).map(|n| n & !0xFFFF)
}

fn round64k(bytes: u64) -> u64 {
    round64k_checked(bytes).unwrap_or(!0xFFFF)
}

struct State {
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle`]).
    resting: Vec<(u32, usize, u32)>,
    /// Shared pages with resting slots, once per page in the matching class.
    resting_small: [Vec<u32>; 2],
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
    /// Pages kept committed after being given back (`LARP_ARENA_KEEP`,
    /// VODKA 682324b, credit the Bandaid authors): one bit per arena page,
    /// plus the total kept page count. Default 0: every given-back page is
    /// decommitted as before.
    kept_bits: Vec<u64>,
    kept: u32,
    /// The host textures the releases let go of, dropped once both locks
    /// are ([`free_map`]; after upstream a53afb44, #489). Those of a refused
    /// map's hand-out, which had none of its own yet, go with the next.
    reap: crate::texevents::UnmapReap,
}

/// Up to this many MB of arena pages given back stay committed instead of
/// being decommitted (`VirtualFree`) and re-committed on the next
/// allocation. `LARP_ARENA_KEEP=<MB>`; DEFAULT 0 (off = today's decommit;
/// the donor defaults 256). The pages are host memory only: nothing the
/// title sees changes.
fn keep_pages() -> u32 {
    static PAGES: OnceLock<u32> = OnceLock::new();
    *PAGES.get_or_init(|| {
        let pages = keep_pages_of(std::env::var("LARP_ARENA_KEEP").ok().as_deref());
        if pages > 0 {
            tracing::info!(
                mb = (u64::from(pages) * PAGE as u64) >> 20,
                "streamed memory: up to {} MB of returned arena pages stay committed (LARP_ARENA_KEEP)",
                (u64::from(pages) * PAGE as u64) >> 20
            );
        }
        pages
    })
}

/// [`keep_pages`]'s parse, apart from the environment so it is testable.
fn keep_pages_of(v: Option<&str>) -> u32 {
    let mb: u64 = v.and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    ((mb.min(1 << 20) << 20) / PAGE as u64) as u32
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    mut written: impl FnMut(u32, usize) -> bool,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written(page, order) {
            i += 1;
        } else {
            // Resting ranges are independent; their order does not affect release.
            resting.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// `LARP_CPU_HELP_MEM` (`crate::cpuhelp`): while available memory is low, the
/// arena pages kept committed (`LARP_ARENA_KEEP`) are decommitted, as they
/// would have been without the switch: they are free pages (their holders
/// gave them back, and no storage read writes them: [`State::give`] rests
/// such a block instead), so nothing reads them. The bytes given back.
pub(crate) fn give_back_kept() -> u64 {
    let mut g = state();
    let Some(s) = g.as_mut() else { return 0 };
    if s.kept == 0 {
        return 0;
    }
    let mut given = 0u64;
    for (page, pages) in kept_runs(&s.kept_bits, s.pages) {
        for p in page..page + pages {
            s.kept_bits[(p / 64) as usize] &= !(1u64 << (p % 64));
        }
        s.kept -= pages;
        State::decommit_at(s.base, page, pages);
        given += u64::from(pages) * PAGE as u64;
    }
    given
}

/// LARP-RAM-CUT-1 (`crate::ramcut`): the arena's committed ranges by what
/// holds them, each sorted by address: GPU chunks (physical chunks, read by
/// the card from their pieces), CPU chunks (resource maps' virtual chunks),
/// and pages kept committed while free (`LARP_ARENA_KEEP`). Blocks resting
/// for a storage read count as GPU chunks (a read still writes them).
pub(crate) fn census_ranges() -> [Vec<(usize, usize)>; 3] {
    let mut out: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let g = state();
    let Some(s) = g.as_ref() else { return out };
    let at = |page: u32| s.base + page as usize * PAGE;
    for (&page, b) in &s.blocks {
        if b.committed == 0 {
            continue;
        }
        let i = if b.kind == Kind::Gpu { 0 } else { 1 };
        out[i].push((at(page), at(page) + b.committed as usize * PAGE));
    }
    for &(page, _, committed) in &s.resting {
        if committed != 0 {
            out[0].push((at(page), at(page) + committed as usize * PAGE));
        }
    }
    for (&page, small) in &s.small {
        let i = if small.gpu { 0 } else { 1 };
        out[i].push((at(page), at(page) + PAGE));
    }
    for (page, pages) in kept_runs(&s.kept_bits, s.pages) {
        out[2].push((at(page), at(page + pages)));
    }
    drop(g);
    for v in &mut out {
        v.sort_unstable();
    }
    out
}

/// The runs of kept pages (first page, pages), pure so it is testable.
fn kept_runs(kept_bits: &[u64], pages: u32) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    let mut p = 0u32;
    while p < pages {
        let word = kept_bits.get((p / 64) as usize).copied().unwrap_or(0);
        if p % 64 == 0 && word == 0 {
            p += 64;
            continue;
        }
        if word & (1u64 << (p % 64)) == 0 {
            p += 1;
            continue;
        }
        let start = p;
        while p < pages && kept_bits.get((p / 64) as usize).is_some_and(|w| w & (1u64 << (p % 64)) != 0) {
            p += 1;
        }
        runs.push((start, p - start));
    }
    runs
}

#[cfg(test)]
mod cpu_help_tests {
    use super::*;

    #[test]
    fn kept_runs_name_exactly_the_kept_pages() {
        let mut bits = vec![0u64; 3];
        let mut kept = 0u32;
        assert!(State::keep_range(&mut bits, &mut kept, 3, 2, 1000));
        assert!(State::keep_range(&mut bits, &mut kept, 62, 5, 1000));
        assert!(State::keep_range(&mut bits, &mut kept, 190, 2, 1000));
        let runs = kept_runs(&bits, 192);
        assert_eq!(runs, vec![(3, 2), (62, 5), (190, 2)]);
        assert_eq!(runs.iter().map(|r| r.1).sum::<u32>(), kept);
        // Must fail: a page that is not kept is never in a run (it may be handed out).
        assert!(!runs.iter().any(|&(p, n)| (p..p + n).contains(&5) || (p..p + n).contains(&61)));
        assert!(kept_runs(&[0, 0], 128).is_empty());
    }
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    crate::stallwatch::lock(4, "pager state", state_held, 0, &STATE)
}

/// The stall-watch's non-blocking probe of the pager's state lock.
fn state_held(_: usize) -> bool {
    matches!(STATE.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        State {
            base,
            pages,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            resting_small: Default::default(),
            counted: 0,
            kept_bits: vec![0; (pages as usize).div_ceil(64)],
            kept: 0,
            reap: Default::default(),
        }
    }

    /// Give back `pages` pages at `page`: keep them committed while the
    /// kept total stays under the limit, else decommit them as before.
    fn let_go_at(
        base: usize,
        kept_bits: &mut [u64],
        kept: &mut u32,
        page: u32,
        pages: u32,
    ) {
        if Self::keep_range(kept_bits, kept, page, pages, keep_pages()) {
            return;
        }
        Self::decommit_at(base, page, pages);
    }

    /// [`State::let_go_at`]'s decision, pure so it is testable: mark the
    /// range kept where the whole of it fits under `limit`; false (the
    /// caller decommits) otherwise. A page already kept is not counted
    /// twice.
    fn keep_range(kept_bits: &mut [u64], kept: &mut u32, page: u32, pages: u32, limit: u32) -> bool {
        if limit == 0 || *kept + pages > limit {
            return false;
        }
        for p in page..page + pages {
            let (w, b) = ((p / 64) as usize, p % 64);
            if let Some(word) = kept_bits.get_mut(w)
                && *word & (1 << b) == 0
            {
                *word |= 1 << b;
                *kept += 1;
            }
        }
        true
    }

    /// Whether every page of the range is kept committed (a hand-out then
    /// needs no `VirtualAlloc`).
    fn all_kept(&self, page: u32, pages: u32) -> bool {
        if self.kept < pages {
            return false;
        }
        for p in page..page + pages {
            let (w, b) = ((p / 64) as usize, p % 64);
            if self.kept_bits.get(w).is_none_or(|word| *word & (1 << b) == 0) {
                return false;
            }
        }
        true
    }

    /// Take the range's pages out of the kept count (they are handed out
    /// again); the pages of it that were kept.
    fn unkeep(&mut self, page: u32, pages: u32) -> u32 {
        if self.kept == 0 {
            return 0;
        }
        let mut taken = 0u32;
        for p in page..page + pages {
            let (w, b) = ((p / 64) as usize, p % 64);
            if let Some(word) = self.kept_bits.get_mut(w)
                && *word & (1 << b) != 0
            {
                *word &= !(1 << b);
                self.kept -= 1;
                taken += 1;
            }
        }
        taken
    }

    fn address(&self, page: u32) -> usize {
        self.base.saturating_add((page as usize).saturating_mul(PAGE))
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = u32::try_from(off / PAGE).ok()?;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `page`. Asks the scheduler's destination index with the allocator's
    /// lock held: counted, with its time.
    fn written(&self, page: u32, order: usize) -> bool {
        Self::written_at(self.base, page, order)
    }

    fn written_at(base: usize, page: u32, order: usize) -> bool {
        let at = base.saturating_add((page as usize).saturating_mul(PAGE));
        let len = u32::try_from(order).ok().and_then(|o| PAGE.checked_shl(o)).unwrap_or(usize::MAX);
        Self::written_bytes(at, len)
    }

    /// Whether a storage read in flight writes any of the `len` bytes at `at`.
    fn written_bytes(at: usize, len: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else { return false };
        let started = std::time::Instant::now();
        let written = f(at, len);
        add(IN_FLIGHT_ASKS, 1);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        written
    }

    /// A block nothing holds any more, its first `committed` pages
    /// committed, goes back to the free ones and its pages to the system,
    /// unless a storage read still writes it: then it rests as it is.
    fn give(&mut self, page: u32, order: usize, committed: u32) {
        if self.written(page, order) {
            self.resting.push((page, order, committed));
            add(RESTED, 1);
        } else {
            Self::let_go_at(self.base, &mut self.kept_bits, &mut self.kept, page, committed);
            self.buddy.give(page, order);
        }
    }

    /// The resting blocks whose reads are done go back to the free ones.
    fn settle(&mut self) {
        let base = self.base;
        let (resting, buddy, kept_bits, kept) =
            (&mut self.resting, &mut self.buddy, &mut self.kept_bits, &mut self.kept);
        settle_resting(
            resting,
            |page, order| Self::written_at(base, page, order),
            |page, order, committed| {
                Self::let_go_at(base, kept_bits, kept, page, committed);
                buddy.give(page, order);
            },
        );
    }

    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed, or all kept committed under
    /// `LARP_ARENA_KEEP`); false if the host refused.
    fn commit(&mut self, page: u32, pages: u32) -> bool {
        if self.all_kept(page, pages) {
            self.unkeep(page, pages);
            return true;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let Some(len) = (pages as usize).checked_mul(PAGE).filter(|&n| n != 0) else {
            return false;
        };
        let Some(at) = (page as usize).checked_mul(PAGE).and_then(|off| self.base.checked_add(off)) else {
            return false;
        };
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if done.is_null() {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        let kept_taken = self.unkeep(page, pages);
        COMMITTED.fetch_add(len as u64 - u64::from(kept_taken) * PAGE as u64, Relaxed);
        true
    }

    fn decommit_at(base: usize, page: u32, pages: u32) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let Some(len) = (pages as usize).checked_mul(PAGE).filter(|&n| n != 0) else {
            return;
        };
        let Some(at) = (page as usize).checked_mul(PAGE).and_then(|off| base.checked_add(off)) else {
            return;
        };
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle`).
        let done = unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0;
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(len as u64, Relaxed);
    }

    /// A block that holds `bytes`, handed out as `kind`: it counts `bytes`
    /// (a multiple of 64 KiB).
    fn block(&mut self, bytes: u64, kind: Kind) -> Option<usize> {
        if bytes == 0 {
            refuse(REFUSED_ROOM, 0);
            return None;
        }
        let order = order_for(bytes);
        if order > MAX_ORDER {
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        }
        let Some(rounded) = round64k_checked(bytes) else {
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        };
        self.settle();
        let Some(page) = self.buddy.take(order) else {
            refuse(REFUSED_ROOM, rounded);
            return None;
        };
        let Some(committed) = u32::try_from(rounded / PAGE as u64).ok() else {
            self.buddy.give(page, order);
            refuse(REFUSED_ROOM, rounded);
            return None;
        };
        if !self.commit(page, committed) {
            self.buddy.give(page, order);
            refuse(REFUSED_ROOM, rounded);
            return None;
        }
        self.blocks.insert(page, Block { order: order as u8, kind, committed });
        self.counted = self.counted.saturating_add(rounded);
        Some(self.address(page))
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: its bytes counted, or None (said) if no such block is live.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"));
            return None;
        };
        if b.kind != kind
            || round64k_checked(bytes).is_none_or(|rounded| rounded == 0 || ((PAGE as u64) << b.order) < rounded)
        {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind,
                PAGE << b.order
            ));
            return None;
        }
        // Lock order: pager then pieces. Finish any deferred vertex copy
        // and invalidate its identity before decommitting or reusing the block.
        crate::pieces::released(address, PAGE << b.order);
        self.blocks.remove(&page);
        self.give(page, b.order as usize, b.committed);
        let committed_bytes = u64::from(b.committed).saturating_mul(PAGE as u64);
        self.counted = self.counted.saturating_sub(committed_bytes);
        crate::rt::released(address, PAGE << b.order);
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = s.free_run() as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// As in [`State::settle`], lock order is title, pager, storage scheduler.
    /// Ask about the span first. Only an overlap needs per-slot queries.
    fn written_slots(&self, page: u32, mask: u16) -> u16 {
        debug_assert_ne!(mask, 0);
        let base = self.address(page);
        let first = mask.trailing_zeros() as usize;
        let end = (u16::BITS - mask.leading_zeros()) as usize;
        // open checked the arena end and all 16 slots lie within this page.
        if !Self::written_bytes(base + first * SLOT, (end - first) * SLOT) {
            return 0;
        }
        if end == first + 1 {
            return mask;
        }
        let mut written = 0;
        for i in first..end {
            let bit = 1 << i;
            if mask & bit != 0 && Self::written_bytes(base + i * SLOT, SLOT) {
                written |= bit;
            }
        }
        written
    }

    fn settle_slots(&mut self, class: usize) {
        let mut pages = std::mem::take(&mut self.resting_small[class]);
        pages.retain(|&page| {
            let mut s = self.small[&page];
            let still = self.written_slots(page, s.resting);
            if still != s.resting {
                s.resting = still;
                self.set_small(page, s);
            }
            still != 0
        });
        self.resting_small[class] = pages;
    }

    fn page_with_run(&self, class: usize, n: u32) -> Option<u32> {
        self.runs[class][n as usize..].iter().filter_map(|run| run.first().copied()).min()
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// leaving room for the blocks charged when the map succeeds.
    /// `checked`: the classes whose resting slots this map's hand-out has
    /// looked at already.
    fn slots_checked(
        &mut self,
        t: &Locked,
        n: u32,
        gpu: bool,
        blocks: u64,
        checked: &mut [bool; 2],
    ) -> Option<usize> {
        if n <= 15 {
            let class = usize::from(gpu);
            let mut found = self.page_with_run(class, n);
            // Avoid the scheduler lock on a hit, and scan at most once per
            // class per map. A shared page never fits all 16 slots.
            if found.is_none() && !checked[class] && !self.resting_small[class].is_empty() {
                checked[class] = true;
                self.settle_slots(class);
                found = self.page_with_run(class, n);
            }
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.occupied(), n).expect("a page indexed by its longest free run has it");
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return Some(self.address(page) + slot as usize * SLOT);
            }
        }
        let asked = u64::from(n) * SLOT as u64;
        // The estimate can share a page between CPU and GPU slots. The
        // actual pages cannot. Charge each new page alongside the map's
        // still uncounted blocks; only a lowered budget may be lent.
        let lowered = LOWERED.load(Relaxed) != 0;
        let fits = blocks.checked_add(PAGE as u64).is_some_and(|charge| {
            t.used().checked_add(charge).is_some_and(|next| next <= t.budget())
                || (lowered && t.lend(charge))
        });
        if !fits {
            refuse(REFUSED_BUDGET, asked);
            return None;
        }
        self.settle();
        let Some(page) = self.buddy.take(0) else {
            refuse(REFUSED_ROOM, asked);
            return None;
        };
        if !self.commit(page, 1) {
            self.buddy.give(page, 0);
            refuse(REFUSED_ROOM, asked);
            return None;
        }
        t.set_used(t.used().saturating_add(PAGE as u64));
        self.counted = self.counted.saturating_add(PAGE as u64);
        self.set_small(page, Small { gpu, used: ((1u32 << n) - 1) as u16, resting: 0 });
        add(SMALL_PAGES, 1);
        Some(self.address(page))
    }

    #[cfg(test)]
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool, blocks: u64) -> Option<usize> {
        self.slots_checked(t, n, gpu, blocks, &mut [false; 2])
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count.
    fn unslot(&mut self, t: &Locked, address: usize, n: u32, what: &str) -> FreedSlots {
        self.unslot_of(t, address, n, what, true)
    }

    /// [`State::unslot`]; slots of a refused map were never `published`, so
    /// no read into them could have started.
    fn unslot_of(&mut self, t: &Locked, address: usize, n: u32, what: &str, published: bool) -> FreedSlots {
        let Some(page) = self.page_of(address) else {
            breach(format_args!("{what}: {address:#x} is outside the arena; nothing is given back"));
            return FreedSlots::default();
        };
        let slot = address
            .checked_sub(self.address(page))
            .and_then(|off| u32::try_from(off / SLOT).ok());
        if n == 0 || address % SLOT != 0 || slot.is_none_or(|s| s.checked_add(n).is_none_or(|end| end > 16)) {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return FreedSlots::default();
        }
        let slot = slot.expect("slot verified above");
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    self.set_small(page, Small { gpu, used: u16::MAX, resting: 0 });
                    add(MADE_SMALL, 1);
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return FreedSlots::default();
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return FreedSlots::default();
        }
        // As in unblock, wait for the copy before publishing free slots.
        crate::pieces::released(address, n as usize * SLOT);
        crate::rt::released(address, n as usize * SLOT);
        s.used &= !mask;
        if s.used != 0 {
            let written = if published { self.written_slots(page, mask) } else { 0 };
            if written != 0 {
                if s.resting == 0 {
                    self.resting_small[usize::from(s.gpu)].push(page);
                }
                s.resting |= written;
                add(RESTED_SLOTS, u64::from(written.count_ones()));
            }
            self.set_small(page, s);
            return FreedSlots::single(s.gpu, s.free_run());
        }
        // The last owner transfers all outstanding reads to the whole-page check.
        if s.resting != 0 {
            self.resting_small[usize::from(s.gpu)].retain(|&p| p != page);
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0, 1);
        t.set_used(t.used().saturating_sub(PAGE as u64));
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        // The title's pager unmaps it for both processors.
        let at = self.address(page);
        self.reap.extend(crate::texevents::unmapped(at, PAGE));
        FreedSlots::single(s.gpu, MAX_REUSABLE_SLOTS as u32)
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

// --- Refusal backoff (larpcity/larp#3746, ported from skuza-oss/vodka
// bcda79b, GPL-3.0-or-later; credit the PR author and the port). ---
//
// The title's streaming threads spin on alloc_map refusals when the pool
// budget or the arena saturates (our slowdown window: 12.2-12.9 GB of a
// 14.7 GB budget after heavy scenes). A burned streaming core steals the
// CCD from the record and defer workers. `LARP_PAGER_BACKOFF=1` (DEFAULT
// OFF = today's spin, byte-identical): after 16 consecutive same-kind
// refusals a thread parks on a condvar for at most 1 ms, woken by the
// generation-epoch free signals below. The refusal RESULTS are unchanged;
// only the waiting between them is.

/// Maximum contiguous slot run that can fit inside an already-charged small
/// page. A 16-slot request always needs a fresh 64 KiB page and therefore
/// waits on [`BUDGET_FREE`] rather than slot releases.
const MAX_REUSABLE_SLOTS: usize = 15;
const REFUSAL_KINDS: usize = 1 + 2 * MAX_REUSABLE_SLOTS;

/// Largest contiguous free slot run left in a small page touched by
/// [`free_map`], split by CPU (`gpu = false`) and GPU (`gpu = true`) class.
#[derive(Clone, Copy, Default)]
struct FreedSlots {
    cpu_run: u32,
    gpu_run: u32,
}

impl FreedSlots {
    fn single(gpu: bool, run: u32) -> Self {
        if gpu {
            Self { cpu_run: 0, gpu_run: run }
        } else {
            Self { cpu_run: run, gpu_run: 0 }
        }
    }

    fn merge(&mut self, other: Self) {
        self.cpu_run = self.cpu_run.max(other.cpu_run);
        self.gpu_run = self.gpu_run.max(other.gpu_run);
    }
}

/// Generation and condvar family woken by [`free_map`] after releasing the
/// title's pager lock.
struct FreeSignal<const N: usize> {
    generations: [AtomicU64; N],
    waiters: [AtomicUsize; N],
    wait: (Mutex<u64>, Condvar),
}

impl<const N: usize> FreeSignal<N> {
    const fn new() -> Self {
        Self {
            generations: [const { AtomicU64::new(0) }; N],
            waiters: [const { AtomicUsize::new(0) }; N],
            wait: (Mutex::new(0), Condvar::new()),
        }
    }

    fn epoch(&self, idx: usize) -> u64 {
        self.generations[idx].load(Ordering::Acquire)
    }

    fn notify_up_to(&self, count: usize) {
        let limit = count.min(N);
        if limit == 0 {
            return;
        }
        let mut last = 0u64;
        for g in &self.generations[..limit] {
            last = g.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        }
        if self.waiters[..limit].iter().any(|w| w.load(Ordering::SeqCst) != 0) {
            let mut guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
            *guard = last;
            self.wait.1.notify_all();
        }
    }

    fn wait_timeout_with_hook(
        &self,
        idx: usize,
        epoch: u64,
        backoff: Duration,
        on_enter_wait: impl FnOnce(),
    ) -> WaitEnd {
        let guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
        let waiter = WaiterGuard::enter(&self.waiters[idx]);
        if self.generations[idx].load(Ordering::SeqCst) == epoch {
            on_enter_wait();
            let (guard, timed_out) = self
                .wait
                .1
                .wait_timeout_while(guard, backoff, |_| self.generations[idx].load(Ordering::Acquire) == epoch)
                .unwrap_or_else(|e| e.into_inner());
            drop(waiter);
            drop(guard);
            if timed_out.timed_out() {
                WaitEnd::Timeout
            } else {
                // Untimed-out means the loop saw the predicate false, i.e.
                // the generation moved. (See [`WaitEnd`] for why this alone
                // does not prove a *prompt* wake.)
                debug_assert_ne!(self.generations[idx].load(Ordering::Acquire), epoch);
                WaitEnd::Freed
            }
        } else {
            drop(waiter);
            drop(guard);
            WaitEnd::Freed
        }
    }
}

static BUDGET_FREE: FreeSignal<1> = FreeSignal::new();
static CPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();
static GPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();

/// What a refused hand-out waited for: the pool budget (a block, or a map's
/// whole estimate), or a free slot run of the chunk's class and size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RefusalKind {
    Budget,
    CpuSlots(u32),
    GpuSlots(u32),
}

impl RefusalKind {
    /// The kind of the chunk a hand-out stopped at: a small chunk waits on
    /// its class's slot-run signal (a freed run may satisfy it with no
    /// budget free; an emptied page advances the budget signal too).
    fn for_failed_chunk(size: u64, gpu: bool) -> Self {
        if size >= BIG {
            return Self::Budget;
        }
        let slots = slots_for(size);
        if slots > MAX_REUSABLE_SLOTS as u32 {
            return Self::Budget;
        }
        if gpu { Self::GpuSlots(slots) } else { Self::CpuSlots(slots) }
    }

    fn slot_index(n: u32) -> usize {
        (n as usize).saturating_sub(1).min(MAX_REUSABLE_SLOTS - 1)
    }

    fn spin_index(self) -> usize {
        match self {
            Self::Budget => 0,
            Self::CpuSlots(n) => 1 + Self::slot_index(n),
            Self::GpuSlots(n) => 1 + MAX_REUSABLE_SLOTS + Self::slot_index(n),
        }
    }

    fn epoch(self) -> u64 {
        match self {
            Self::Budget => BUDGET_FREE.epoch(0),
            Self::CpuSlots(n) => CPU_SLOT_FREE.epoch(Self::slot_index(n)),
            Self::GpuSlots(n) => GPU_SLOT_FREE.epoch(Self::slot_index(n)),
        }
    }

    fn wait_timeout_with_hook(self, epoch: u64, backoff: Duration, on_enter_wait: impl FnOnce()) -> WaitEnd {
        match self {
            Self::Budget => BUDGET_FREE.wait_timeout_with_hook(0, epoch, backoff, on_enter_wait),
            Self::CpuSlots(n) => {
                CPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
            Self::GpuSlots(n) => {
                GPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
        }
    }
}

const REFUSAL_SPIN_THRESHOLD: u32 = 16;
const REFUSAL_BACKOFF: Duration = Duration::from_millis(1);

#[cfg(test)]
thread_local! {
    static TEST_BACKOFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `LARP_PAGER_BACKOFF=1`: the backoff runs. Default off: every refusal
/// path is one cached flag load and the spin is today's.
fn backoff_enabled() -> bool {
    #[cfg(test)]
    if TEST_BACKOFF.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On by default since 21 Dec, `0` turns it off. (Unit tests: asked for only, as their park
        // cases were written; `TEST_BACKOFF` turns it on for one.)
        #[cfg(test)]
        let on = larp_core::switch::on("LARP_PAGER_BACKOFF");
        #[cfg(not(test))]
        let on = larp_core::switch::on_unless_off("LARP_PAGER_BACKOFF");
        if on {
            tracing::info!(
                "streamed memory: a refusal spin gives its core away after {REFUSAL_SPIN_THRESHOLD} in a row (LARP_PAGER_BACKOFF; LARP_REFUSAL_PARK=1 parks it)"
            );
        }
        on
    })
}

fn notify_freed(freed_budget: bool, freed_slots: FreedSlots) {
    if freed_budget {
        BUDGET_FREE.notify_up_to(1);
        CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
    } else {
        CPU_SLOT_FREE.notify_up_to(freed_slots.cpu_run as usize);
        GPU_SLOT_FREE.notify_up_to(freed_slots.gpu_run as usize);
    }
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::RefCell<[RefusalSpin; REFUSAL_KINDS]> = const {
        std::cell::RefCell::new([RefusalSpin { epoch: 0, streak: 0 }; REFUSAL_KINDS])
    };
    static REFUSAL_SPIN_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reset_refusal_spin() {
    if REFUSAL_SPIN_ACTIVE.replace(false) {
        REFUSAL_SPIN.with(|cell| {
            for spin in cell.borrow_mut().iter_mut() {
                spin.streak = 0;
            }
        });
    }
}

/// Moves this thread's streak for `kind` onto the current generation without
/// restoring the burst budget, but only across the caller's own advance.
/// `gen_before` is the generation before this thread's rollback wake: when it
/// still equals the streak's epoch, the only bump is the wake the thread's own
/// undo just raised, and letting that bump reset the streak would leave a tight
/// refusal loop spinning without ever parking. When a free advanced the
/// generation before the wake (`gen_before` past the streak's epoch), that free
/// is progress the streak owes a reset for, so the spin is left untouched and
/// the backoff that follows restores the burst budget. A free concurrent with
/// the wake is absorbed and the streak survives one more burst — the
/// conservative direction for a throttle.
fn rebase_refusal_spin(kind: RefusalKind, gen_before: u64) {
    let epoch = kind.epoch();
    REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[kind.spin_index()];
        if spin.epoch == gen_before {
            spin.epoch = epoch;
        }
    });
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Throttles tight title streaming spin-loops that hammer [`alloc_map`]
/// after the pool budget or arena room is exhausted. Must be called AFTER
/// dropping [`Locked`] and [`state()`]. Every call is counted: parked
/// (budget/slots) or spun, so the frame line's breakdown has no unaccounted
/// refusal (CONDUCTOR admission rule).
fn backoff_refusal_with_hook(kind: RefusalKind, backoff: Duration, on_enter_wait: impl FnOnce()) -> WaitEnd {
    if backoff.is_zero() {
        // No wait was taken, so nothing could have been freed for it.
        return WaitEnd::Timeout;
    }
    let epoch = kind.epoch();
    if !note_refusal(kind, epoch) {
        // Still in the fast burst: nothing was waited for, so nothing was
        // freed for it.
        add(BACKOFF_SPUN, 1);
        return WaitEnd::Timeout;
    }
    add(if kind == RefusalKind::Budget { PARKED_BUDGET } else { PARKED_SLOTS }, 1);
    kind.wait_timeout_with_hook(epoch, backoff, on_enter_wait)
}

/// Counts one refusal of `kind` against this thread's streak at `epoch`,
/// true once the streak is past [`REFUSAL_SPIN_THRESHOLD`].
fn note_refusal(kind: RefusalKind, epoch: u64) -> bool {
    let idx = kind.spin_index();
    let past_threshold = REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak == 0 || spin.epoch != epoch {
            spin.epoch = epoch;
            spin.streak = 1;
            false
        } else {
            spin.streak = spin.streak.saturating_add(1);
            spin.streak > REFUSAL_SPIN_THRESHOLD
        }
    });
    REFUSAL_SPIN_ACTIVE.set(true);
    past_threshold
}

/// [`backoff_refusal_with_hook`] without the hook, reporting how the wait ended.
fn backoff_refusal_with(kind: RefusalKind, backoff: Duration) -> WaitEnd {
    backoff_refusal_with_hook(kind, backoff, || {})
}

/// `LARP_REFUSAL_PARK=1` (or `on`, `true`, `yes`): the in-game refusal path
/// parks past the burst as it did before, for hosts where the yield's core
/// use shows. Read once.
fn refusal_park() -> bool {
    static PARK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PARK.get_or_init(|| {
        std::env::var("LARP_REFUSAL_PARK").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

/// The in-game refusal path: past the burst, give the core away
/// ([`std::thread::yield_now`]) instead of parking, unless
/// [`refusal_park`] asks for the park.
///
/// A timed park is rounded up to the OS timer tick, about 15.6 ms on Windows
/// at the default resolution, not [`REFUSAL_BACKOFF`]. When the title's own
/// frame thread waits on a texture while the pool is full, every refusal then
/// costs a tick: a few hundred of them froze play for 0.5-4 s at a time in a
/// matched LarpBench run (11 freezes over 0.5 s on one route, against none on
/// v1.3.1 and none with the park off). A yield returns at once when nothing
/// else is ready to run, and hands the core to the threads that free memory
/// when something is, so the threshold still eases the core and the lock
/// without the title's thread ever sleeping out a timer tick.
///
/// Nothing at all unless `LARP_PAGER_BACKOFF=1`.
fn backoff_refusal(kind: RefusalKind) {
    if !backoff_enabled() {
        return;
    }
    if refusal_park() {
        backoff_refusal_with(kind, REFUSAL_BACKOFF);
        return;
    }
    // (a yield is counted with the burst's spins: it waits for nothing)
    add(BACKOFF_SPUN, 1);
    if note_refusal(kind, kind.epoch()) {
        std::thread::yield_now();
    }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// In the title's streaming pause the map is decided as a whole as it
/// starts ([`Locked::lend`]): a look that lowers the card's room while its
/// chunks are handed out holds the budget as it ends, so the map stands past
/// that room by at most its own size (the module's "The loan").
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    let t = Locked::take();
    // SAFETY: by the contract.
    let handed = unsafe { alloc_map_locked(&t, map) };
    // However the hand-out ended, the title gets its lock back with the
    // budget settled by the pause and the card's room as they are now: a
    // look or a change of the pause that came while it ran, or loans taken
    // back, are not left to the next hand-out or release (review on #2203).
    t.settle();
    // The title's lock goes back before any wake or backoff: a refused
    // hand-out parks, and must not hold the lock while it does.
    drop(t);
    match handed {
        Handed::Done => {
            reset_refusal_spin();
            true
        }
        Handed::NoArena | Handed::Breach => false,
        Handed::RefusedBudget => {
            backoff_refusal(RefusalKind::Budget);
            false
        }
        Handed::RefusedChunks { kind, freed_budget, freed_slots } => {
            // Rolling back can return charged bytes (a temporary small page
            // emptied on the way back) and slot runs a parked waiter can now
            // use. Wake exactly as `free_map` does for what actually came
            // back, or those waiters sleep out their backoff despite room
            // now existing.
            // The generation before this thread's own wake, so the rebase
            // below can tell the wake's bump from a free that advanced it
            // earlier.
            if !backoff_enabled() {
                return false;
            }
            let gen_before_wake = kind.epoch();
            notify_freed(freed_budget, freed_slots);
            // The wake above is this thread's own undo, not external
            // progress: rebase so the rollback does not restore its own burst
            // budget, but only across the wake's own advance. A free that
            // advanced the generation before the wake is progress the streak
            // owes a reset for; leaving the spin untouched lets the backoff
            // below restore it.
            rebase_refusal_spin(kind, gen_before_wake);
            backoff_refusal(kind);
            false
        }
    }
}

/// How [`alloc_map_locked`] ended, for what [`alloc_map`] does once the
/// title's lock is back.
enum Handed {
    /// The map was handed out.
    Done,
    /// Refused before the arena was opened.
    NoArena,
    /// Refused because the map's header or chunk estimates overflow.
    Breach,
    /// Refused for the title's budget.
    RefusedBudget,
    /// A chunk was refused; what was handed out went back.
    RefusedChunks { kind: RefusalKind, freed_budget: bool, freed_slots: FreedSlots },
}

/// [`alloc_map`] under the title's lock, `t`.
///
/// # Safety
/// As [`alloc_map`].
unsafe fn alloc_map_locked(t: &Locked, map: *mut u8) -> Handed {
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let Some(count) = virtuals.checked_add(physicals) else {
        breach(format_args!("a resource map has an overflowing chunk count; it is refused"));
        return Handed::Breach;
    };
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    // The title's estimate before any hand-out: blocks by their 64 KiB, the
    // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64
    // KiB pages they would fill together.
    let (mut slots, mut blocks) = (0u32, 0u64);
    for i in 0..count {
        let s = size(i);
        if s < BIG {
            // 61,441 bytes take all 16 slots. This page enters the count
            // in slots(), so it must not also be held back as a block.
            let Some(next) = slots.checked_add(((s + 4095) & !4095) as u32) else {
                breach(format_args!("a resource map's small-page estimate overflows; it is refused"));
                return Handed::Breach;
            };
            slots = next;
        } else {
            let Some(rounded) = round64k_checked(s) else {
                breach(format_args!("a resource map chunk size overflows; it is refused"));
                return Handed::Breach;
            };
            let Some(next) = blocks.checked_add(rounded) else {
                breach(format_args!("a resource map's block estimate overflows; it is refused"));
                return Handed::Breach;
            };
            blocks = next;
        }
    }
    let Some(slots_rounded) = slots.checked_add(0xFFFF) else {
        breach(format_args!("a resource map's small-page estimate overflows; it is refused"));
        return Handed::Breach;
    };
    let Some(total) = blocks.checked_add(u64::from(slots_rounded & 0xFFFF_0000)) else {
        breach(format_args!("a resource map's total estimate overflows; it is refused"));
        return Handed::Breach;
    };
    t.settle();
    // As the budget stands before any loan of this map's (for the map, or
    // for a new small page of it): a map refused after them takes them back.
    let before = t.loans();
    if t.used().checked_add(total).is_none_or(|need| need > t.budget()) && !t.lend(total) {
        t.starve();
        refuse(REFUSED_BUDGET, total);
        return Handed::RefusedBudget;
    }
    let mut g = state();
    let Some(st) = g.as_mut() else {
        t.unlend(before);
        breach(format_args!("a resource map's hand-out before the arena was opened; it is refused"));
        return Handed::NoArena;
    };
    let mut done = 0;
    let mut checked = [false; 2];
    for i in 0..count {
        #[cfg(test)]
        tests::at_chunk(i);
        let s = size(i);
        let gpu = i >= virtuals;
        let at = if s < BIG {
            st.slots_checked(t, slots_for(s), gpu, blocks, &mut checked)
        } else {
            st.block(round64k(s), if gpu { Kind::Gpu } else { Kind::Cpu })
        };
        let Some(at) = at else { break };
        // SAFETY: as above.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if done < count {
        let refusal_kind = RefusalKind::for_failed_chunk(size(done), done >= virtuals);
        // What was handed out goes back, the last first; the title's count
        // keeps only what its small pages did.
        let used_before = t.used();
        let mut freed_slots = FreedSlots::default();
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                freed_slots.merge(st.unslot_of(t, at, slots_for(s), "a refused map's hand-out back", false));
            } else {
                // A block handed out in this call was never charged to the
                // title's count (that happens only on success, below), so
                // giving it back changes no used-based signal: the delta
                // below, not this, decides the budget wake.
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock(at, round64k(s), kind, "a refused map's hand-out back");
            }
        }
        let freed_budget = t.used() < used_before;
        // Nothing of the map stays handed out (the title's count is back
        // where it was), and nothing it was lent stays lent, in the pause or
        // out of it (`settle` keeps a loan through the pause).
        t.unlend(before);
        add(REFUSED_MAPS, 1);
        // The wake and the backoff wait for the caller, which first gives the
        // title its lock back ([`alloc_map`]).
        return Handed::RefusedChunks { kind: refusal_kind, freed_budget, freed_slots };
    }
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        if s >= BIG {
            t.set_used(t.used().saturating_add(round64k(s)));
            add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
        } else {
            add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
        }
    }
    t.peak();
    // SAFETY: as above; the title's map takes its first chunk's address as
    // its base (whatever +24 holds when the map is empty).
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    Handed::Done
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    size.checked_add(4095)
        .map_or(16, |rounded| (rounded >> 12).clamp(1, 16) as u32)
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's release before the arena was opened; nothing is given back"));
        return;
    };
    let used_before = t.used();
    let mut freed_slots = FreedSlots::default();
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        freed_slots.merge(trim(st, &t, at, size, kept));
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!("a map with a page count and no virtual chunk; the count is not read"));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            freed_slots.merge(st.unslot(&t, at, slots_for(size), "a map's small chunk"));
            add(if gpu { FREED_SLOTS_GPU } else { FREED_SLOTS_CPU }, 1);
            continue;
        }
        let Some(bytes) = round64k_checked(size) else {
            breach(format_args!("a map's chunk {at:#x}+{size:#x} has an overflowing size; nothing is given back"));
            continue;
        };
        if st.unblock(at, bytes, if gpu { Kind::Gpu } else { Kind::Cpu }, "a map's chunk").is_none() {
            continue;
        }
        t.set_used(t.used().saturating_sub(bytes));
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
        if gpu {
            st.reap.extend(crate::texevents::unmapped(at, bytes as usize));
        }
    }
    let freed_budget = t.used() < used_before;
    let reap = std::mem::take(&mut st.reap);
    t.settle();
    drop(g);
    drop(t);
    reap.reap();
    // Wake the parked refusal spins with NO lock held (LARP_PAGER_BACKOFF).
    if backoff_enabled() {
        notify_freed(freed_budget, freed_slots);
    }
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
fn trim(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16) -> FreedSlots {
    add(TRIMS, 1);
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = size
        .checked_add(4095)
        .map(|rounded| rounded & !0xFFFF)
        .and_then(|rounded| rounded.checked_sub(keep));
    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        if b.order != 0 || gone != Some(0) {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page.
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return FreedSlots::default();
        }
        if kept & 0xF != 0 {
            let Some(trim_at) = at.checked_add(usize::from(kept) << 12) else {
                breach(format_args!("a trim address overflows; the kept slots are not changed"));
                return FreedSlots::default();
            };
            return st.unslot(t, trim_at, 16 - u32::from(kept & 0xF), "a trim");
        }
        return FreedSlots::default();
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    if gone != Some(0) {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        let Some(trim_at) = at.checked_add(usize::from(kept) << 12) else {
            breach(format_args!("a small-trim address overflows; its kept slots are not changed"));
            return FreedSlots::default();
        };
        return st.unslot(t, trim_at, n - u32::from(kept), "a trim of a small chunk");
    }
    FreedSlots::default()
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!("streamed memory: {what} (an invariant of the allocator broken; {} so far)", n + 1);
    } else if n == SAID {
        tracing::error!("streamed memory: further broken invariants are counted in the report only");
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
/// Shared pages' slots given back while a storage read still wrote them.
const RESTED_SLOTS: usize = 20;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a range ([`State::written_bytes`]), and
/// the nanoseconds in them.
const IN_FLIGHT_ASKS: usize = 25;
const IN_FLIGHT_NS: usize = 26;
/// The bytes asked for by the hand-outs refused for the budget and for room
/// (a refused map's estimate; a refused chunk's blocks or slots).
const REFUSED_BUDGET_BYTES: usize = 27;
const REFUSED_ROOM_BYTES: usize = 28;
/// The refusal backoff's breakdown (LARP_PAGER_BACKOFF): every refusal the
/// backoff saw is parked (budget / slots) or spun; parked + spun = the
/// refusals, unaccounted 0 by construction.
const PARKED_BUDGET: usize = 29;
const PARKED_SLOTS: usize = 30;
const BACKOFF_SPUN: usize = 31;
const COUNTS: usize = 32;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);
/// The open streamed arena's `[base, end)` address span, or `None` while
/// closed.
pub(crate) fn arena_range() -> Option<(usize, usize)> {
    // Acquire: pairs with Release store of `ARENA[1]` in `open()` / `close_current_arena_locked()`.
    let len = ARENA[1].load(Ordering::Acquire);
    if len == 0 {
        return None;
    }
    let base = ARENA[0].load(Relaxed);
    let end = base.checked_add(len)?;
    (base != 0 && end > base).then_some((base, end))
}

/// The streamed memory arena's commit figures, for the once-a-minute memory
/// report. Upstream's warm pool and placed-texture decommit have no counterpart
/// in this pager.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Snapshot {
    /// Bytes currently committed inside the arena.
    pub(crate) committed: u64,
    /// Bytes currently handed out to the title (`State::counted`).
    pub(crate) handed_out: u64,
    /// Blocks waiting for in-flight storage reads before reuse/decommit.
    pub(crate) resting_blocks: u64,
    /// Committed bytes held by those resting blocks.
    pub(crate) resting_bytes: u64,
}

/// Reads [`Snapshot`]: the allocator's own figures under `STATE`, held for
/// two field reads and one pass over the resting blocks that sums their
/// bytes, with no call (once a minute, from the memory report's thread),
/// the rest from the counters. Returns `None` while the arena is closed.
pub(crate) fn snapshot() -> Option<Snapshot> {
    let (handed_out, resting_blocks, resting_bytes) = {
        let st = state();
        let st = st.as_ref()?;
        let resting_bytes = st
            .resting
            .iter()
            .fold(0u64, |sum, &(_, _, committed)| sum.saturating_add(u64::from(committed).saturating_mul(PAGE as u64)));
        (st.counted, st.resting.len() as u64, resting_bytes)
    };
    Some(Snapshot {
        committed: COMMITTED.load(Relaxed),
        handed_out,
        resting_blocks,
        resting_bytes,
    })
}

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}

/// A hand-out of `bytes` refused for the reason `i` ([`REFUSED_BUDGET`] or
/// [`REFUSED_ROOM`]): counted, and its bytes summed.
fn refuse(i: usize, bytes: u64) {
    add(i, 1);
    REFUSED_TOTAL.fetch_add(1, Relaxed);
    if i == REFUSED_BUDGET {
        REFUSED_FOR_BUDGET.fetch_add(1, Relaxed);
    }
    add(if i == REFUSED_BUDGET { REFUSED_BUDGET_BYTES } else { REFUSED_ROOM_BYTES }, bytes);
}

/// Hand-outs refused since the start, for any reason: never reset, so a
/// reader takes differences (`crate::cardmem`'s streaming pressure).
static REFUSED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// The streamed pool as the streaming pressure reads it: hand-outs refused
/// since the start (all, and those for the budget), and the title's pool use
/// and budget in bytes. `None` before the arena is open (the title's counters
/// are not known yet).
pub(crate) fn pressure_sample() -> Option<([u64; 2], u64, u64)> {
    if ARENA[1].load(Relaxed) == 0 {
        return None;
    }
    let (used, budget) = title_use();
    Some(([REFUSED_TOTAL.load(Relaxed), REFUSED_FOR_BUDGET.load(Relaxed)], used, budget))
}

/// Hand-outs refused for the title's budget since the start (of
/// [`REFUSED_TOTAL`]).
static REFUSED_FOR_BUDGET: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// The elastic budget.
//
// The budget lowered for a small card ([`lower_budget`]) is what the title's
// streaming holds as it runs; a new scene asks for more at once, while the
// old one's memory is still held. At the budget the title's pager refuses,
// and the title retries until its own fit has let the old scene go: seconds
// of models and textures not there (roads, faces), with the card's memory
// under its target all the while (a drive on a 6 GB card: the pool at 2399
// of 2400 MB, 13,439 refusals in a frame, the card at 2.7 of 4.9 GB). So
// while the title is refused for the budget and the card has room under its
// target, the budget rises by [`ELASTIC_STEP`] a frame, up to the title's own
// budget and the arena; once the refusals have stopped for [`ELASTIC_CALM`]
// frames, or the card is past its target, it goes back down by a step a frame
// toward the lowered one, never under what the pool holds then: a budget
// lowered under the pool's use had the title retry tens of thousands of
// times a frame and shed slowly (`crate::cardmem` module comment), one at its
// use refuses only what is new, as at any budget. Only for the budget set
// automatically for this card: one the launch asked for stands.
//
// The card's use counts the free space in the texture heaps (`crate::texheap`),
// which the pool's next textures are placed in before any heap is made: on a
// 6 GB card the use sat at the target with 170-250 MB of it free there, and
// the budget never rose from its floor while the title was refused tens of
// millions of hand-outs a minute (a report on #4495). That room, less the
// allocator's one spare heap, counts as room under the target.

/// The budget set for this card, and the most the elastic one rises to (the
/// title's own, within the arena); 0: none set, nothing moves.
static ELASTIC_BASE: AtomicU64 = AtomicU64::new(0);
static ELASTIC_MOST: AtomicU64 = AtomicU64::new(0);
/// Refusals for the budget at the last step, and frames since one.
static ELASTIC_SEEN: AtomicU64 = AtomicU64::new(0);
static ELASTIC_CALM_FRAMES: AtomicU64 = AtomicU64::new(0);
const ELASTIC_STEP: u64 = 32 << 20;
const ELASTIC_CALM: u64 = 300;

/// Whether the elastic budget can rise a step: under `most`, with the card's
/// use a step under its target.
fn elastic_grows(budget: u64, most: u64, card: u64, room: u64, target: u64) -> bool {
    card.saturating_sub(room) + ELASTIC_STEP <= target && budget < most
}

/// The most the pool could hold now: its budget, or its use and the card's
/// room under the target where the elastic budget may rise to that.
fn elastic_roof(budget: u64, most: u64, used: u64, card: u64, room: u64, target: u64) -> u64 {
    budget.max(most.min(used + target.saturating_sub(card.saturating_sub(room))))
}

/// For the streaming pressure (`crate::cardmem`): whether the budget rises at
/// a refusal, which is then no shortage, and [`elastic_roof`]. `None`: the
/// budget is not elastic.
pub(crate) fn elastic_room(used: u64, budget: u64, card: u64, room: u64, target: u64) -> Option<(bool, u64)> {
    if ELASTIC_BASE.load(Relaxed) == 0 {
        return None;
    }
    let most = ELASTIC_MOST.load(Relaxed);
    Some((elastic_grows(budget, most, card, room, target), elastic_roof(budget, most, used, card, room, target)))
}

/// The elastic budget's next value: `budget` now, `base` and `most` its
/// bounds, the pool's use `used`, refusals for the budget this frame,
/// `calm` frames without any, and the card's use against its target, of it
/// `room` free in the texture heaps for the pool's next textures.
#[allow(clippy::too_many_arguments)]
fn elastic_next(
    budget: u64,
    base: u64,
    most: u64,
    used: u64,
    refused: u64,
    calm: u64,
    card: u64,
    room: u64,
    target: u64,
) -> u64 {
    if refused > 0 && elastic_grows(budget, most, card, room, target) {
        return (budget + ELASTIC_STEP).min(most);
    }
    if budget > base && refused == 0 && (calm >= ELASTIC_CALM || card > target) {
        // Never under the pool's use, rounded up to a step.
        let floor = base.max(used.div_ceil(ELASTIC_STEP) * ELASTIC_STEP);
        return budget.saturating_sub(ELASTIC_STEP).max(floor).min(budget);
    }
    budget
}

/// One frame's step of the elastic budget (comment above), with the card's
/// use, the free space in the texture heaps and the target: the new budget
/// if it moved.
pub(crate) fn elastic_tick(card: u64, room: u64, target: u64) -> Option<u64> {
    let base = ELASTIC_BASE.load(Relaxed);
    if base == 0 || ARENA[1].load(Relaxed) == 0 {
        return None;
    }
    let total = REFUSED_FOR_BUDGET.load(Relaxed);
    let refused = total.saturating_sub(ELASTIC_SEEN.swap(total, Relaxed));
    let calm = if refused > 0 {
        ELASTIC_CALM_FRAMES.store(0, Relaxed);
        0
    } else {
        ELASTIC_CALM_FRAMES.fetch_add(1, Relaxed) + 1
    };
    let (used, budget) = title_use();
    static SHRINK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let most = ELASTIC_MOST.load(Relaxed);
    let refused = if *SHRINK.get_or_init(|| larp_core::switch::on_unless_off("LARP_ELASTIC_PRESSURE"))
        && card > target && card.saturating_sub(room).saturating_add(ELASTIC_STEP) > target {
        // Unusable slack cannot relieve refusals. Allow the existing bounded
        // shrink step, keeping its base and rounded live-use floor.
        0
    } else { refused };
    let next = elastic_next(budget, base, most, used, refused, calm, card, room, target);
    if next == budget {
        return None;
    }
    let l = Locked::take();
    // SAFETY: the title's pool budget, eight bytes in its image, written
    // under its lock as its pager reads it.
    unsafe { (l.0.budget as *mut u64).write_volatile(next) };
    drop(l);
    ELASTIC_MOVES.fetch_add(1, Relaxed);
    Some(next)
}

/// Steps the elastic budget has taken since the start.
static ELASTIC_MOVES: AtomicU64 = AtomicU64::new(0);

/// The elastic budget in words, for the compaction's line.
pub(crate) fn elastic_words() -> String {
    let base = ELASTIC_BASE.load(Relaxed);
    if base == 0 || ARENA[1].load(Relaxed) == 0 {
        return "on, but no budget was set for this card (10 GiB or more, or one asked for): nothing moves here (LARP_STREAM_FIT fits it as the game runs)".to_owned();
    }
    let (used, budget) = title_use();
    format!(
        "{} MB now ({} to {} MB), {} MB of it used, {} steps",
        budget >> 20,
        base >> 20,
        ELASTIC_MOST.load(Relaxed) >> 20,
        used >> 20,
        ELASTIC_MOVES.load(Relaxed)
    )
}

/// The shortest time between two INFO lines of refused hand-outs.
const REFUSALS_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// Hand-outs refused for the title's budget and for room in the arena: how
/// many, and the bytes they asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Refused {
    budget: u64,
    budget_bytes: u64,
    room: u64,
    room_bytes: u64,
}

/// Hand-outs refused since the last INFO line about them, so a pool held at
/// its budget shows in the log of every build (the frame line below is DEBUG
/// only) without a line each frame (#375).
struct Refusals {
    /// When the last line was said; `None` before the first.
    said: Option<std::time::Instant>,
    sum: Refused,
}

impl Refusals {
    const fn new() -> Self {
        Self {
            said: None,
            sum: Refused { budget: 0, budget_bytes: 0, room: 0, room_bytes: 0 },
        }
    }

    /// Adds the refusals of one report. Returns the refusals to say now and
    /// the time since the last line (`None` for the first), at most once a
    /// [`REFUSALS_EVERY`]; the sums start again from zero once said.
    fn note(
        &mut self,
        now: std::time::Instant,
        r: Refused,
    ) -> Option<(Refused, Option<std::time::Duration>)> {
        let sum = &mut self.sum;
        // Saturating: a garbage estimate must not panic a debug build.
        sum.budget = sum.budget.saturating_add(r.budget);
        sum.budget_bytes = sum.budget_bytes.saturating_add(r.budget_bytes);
        sum.room = sum.room.saturating_add(r.room);
        sum.room_bytes = sum.room_bytes.saturating_add(r.room_bytes);
        if sum.budget == 0 && sum.room == 0 {
            return None;
        }
        let since = self.said.map(|s| now.saturating_duration_since(s));
        if since.is_some_and(|d| d < REFUSALS_EVERY) {
            return None;
        }
        self.said = Some(now);
        Some((std::mem::take(&mut self.sum), since))
    }

    /// Whether refusals are summed but not said yet.
    fn held(&self) -> bool {
        self.sum != Refused::default()
    }
}

/// Whether a report must take [`REFUSALS`]' lock: it has refusals (or their
/// bytes) to add, or some are held for a later line.
fn must_note(r: Refused, held: bool) -> bool {
    held || r != Refused::default()
}

/// The INFO line of the refusals `r` said `since` the last (`None`: since
/// the start), with the title's pool's use and budget in bytes and where
/// the budget came from ([`budget_from`]).
fn refusals_line(
    r: Refused,
    since: Option<std::time::Duration>,
    used: u64,
    budget: u64,
    from: &str,
) -> String {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    let refusals = if r.budget == 1 { "refusal" } else { "refusals" };
    format!(
        "streamed memory: {} {refusals} of {:.1} MB in all for the title's budget and {} of {:.1} MB \
         for room in the arena {since} (in use {:.1} MB of a {:.1} MB budget, {from}); while \
         refused, the title may show lower-detail or missing streamed models and textures",
        r.budget,
        mb(r.budget_bytes),
        r.room,
        mb(r.room_bytes),
        mb(used),
        mb(budget),
    )
}

/// Refusals for the title's budget in one line's period (at least
/// [`REFUSALS_EVERY`]) from which a budget asked for at launch is said to
/// keep the pool full; start-up blips are a few.
const STARVED_REFUSALS: u64 = 10_000;

/// Whether the refusals `r` of one line show the budget asked for at launch
/// ([`BUDGET_ASKED`]) keeping the pool full. Not from the use: a period of
/// millions had more than a MB free. A budget the user did not set never is.
fn starved_by_asked_budget(r: Refused, from: u8) -> bool {
    from == BUDGET_ASKED && r.budget >= STARVED_REFUSALS
}

/// The WARN line, said once, of the refusals `r` said `since` the last under
/// a `budget` (bytes) asked for at launch ([`starved_by_asked_budget`]).
fn starved_line(r: Refused, since: Option<std::time::Duration>, budget: u64) -> String {
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    format!(
        "streamed memory: the title's budget of {} MB was asked for at launch, and {} streamed loads were \
         refused for it {since}; the title asks for them again, so streamed models and textures stay \
         lower-detail or missing. If the card has the memory, raise the Streaming budget (stream_budget \
         in the settings menu, or --stream-budget) or leave it at default",
        budget >> 20,
        r.budget,
    )
}

/// Whether [`starved_line`] was said.
static STARVED_SAID: AtomicBool = AtomicBool::new(false);

static REFUSALS: Mutex<Refusals> = Mutex::new(Refusals::new());
/// [`Refusals::held`] as of the last report, so a report with nothing
/// refused and nothing held skips the lock.
static REFUSALS_HELD: AtomicBool = AtomicBool::new(false);

/// The title's streamed pool's use and budget, in bytes.
fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    unsafe {
        (
            (t.used as *const u64).read_volatile(),
            (t.budget as *const u64).read_volatile(),
        )
    }
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Relaxed) == 0 {
        return;
    }
    let n: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let c: [f64; COUNTS] = n.map(|n| n as f64 / frames);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let refused = Refused {
        budget: n[REFUSED_BUDGET],
        budget_bytes: n[REFUSED_BUDGET_BYTES],
        room: n[REFUSED_ROOM],
        room_bytes: n[REFUSED_ROOM_BYTES],
    };
    let said = if must_note(refused, REFUSALS_HELD.load(Relaxed)) {
        let mut r = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let said = r.note(std::time::Instant::now(), refused);
        REFUSALS_HELD.store(r.held(), Relaxed);
        said
    } else {
        None
    };
    if let Some((r, since)) = said {
        let (used, budget) = title_use();
        let from = BUDGET_FROM.load(Relaxed);
        let words = budget_from(from);
        tracing::info!("{}", refusals_line(r, since, used, budget, words));
        if starved_by_asked_budget(r, from) && !STARVED_SAID.swap(true, Relaxed) {
            tracing::warn!("{}", starved_line(r, since, budget));
        }
    }
    // The backoff's admission breakdown: refusals = parked + spun, no
    // unaccounted path. No line with the switch off (the off path's line is
    // byte-identical); with it on and no refusals, the boot line says the
    // observer is armed and 0 means no events.
    if backoff_enabled() {
        let parked = n[PARKED_BUDGET] + n[PARKED_SLOTS];
        let refusals = parked + n[BACKOFF_SPUN];
        if refusals > 0 {
            tracing::info!(
                "pager backoff (LARP_PAGER_BACKOFF): refusals {refusals} = parked {parked} (budget {}, slots {}) + spun {}, unaccounted 0",
                n[PARKED_BUDGET],
                n[PARKED_SLOTS],
                n[BACKOFF_SPUN],
            );
        }
    }
    // The registry walk and allocator lock below are only for the debug
    // line. Do not stop a title present or streaming worker for a hidden line.
    if !tracing::enabled!(tracing::Level::DEBUG) { return; }
    let (counted, resting, resting_small) = state().as_ref().map_or((0, 0, 0), |s| {
        (s.counted, s.resting.len(), s.resting_small.iter().map(Vec::len).sum::<usize>())
    });
    let (used, budget) = title_use();
    let (textures, texture_bytes, texture_pages) =
        crate::texevents::placed_in(ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64);
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}), shared slots {:.2} (on {} pages now); now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB ({:.1} commits and {:.1} decommits a \
         frame, {:.3} ms in them); {:.1} asks whether a storage read writes a block, {:.3} ms in them; \
         textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        c[RESTED_SLOTS],
        resting_small,
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use std::time::{Duration, Instant};

    /// `LARP_ARENA_KEEP`'s parse: DEFAULT 0 (off = today's decommit), an
    /// asked MB becomes pages, garbage reads as 0, the cap is 1 TiB.
    #[test]
    fn arena_keep_is_off_unless_asked() {
        assert_eq!(keep_pages_of(None), 0);
        assert_eq!(keep_pages_of(Some("")), 0);
        assert_eq!(keep_pages_of(Some("0")), 0);
        assert_eq!(keep_pages_of(Some("garbage")), 0);
        assert_eq!(keep_pages_of(Some("256")), (256 << 20) / PAGE as u32);
        assert_eq!(keep_pages_of(Some(" 64 ")), (64 << 20) / PAGE as u32);
        assert_eq!(keep_pages_of(Some("99999999")), ((1u64 << 40) / PAGE as u64) as u32);
    }

    /// MUST-FAIL case for the off path: with limit 0 nothing is kept, so
    /// every given-back page is decommitted as before. If the default were
    /// the donor's 256 MB, this fails.
    #[test]
    fn the_default_keeps_nothing() {
        let mut bits = vec![0u64; 4];
        let mut kept = 0u32;
        assert!(!State::keep_range(&mut bits, &mut kept, 0, 4, 0));
        assert_eq!(kept, 0);
        assert_eq!(bits, [0; 4]);
    }

    /// The keep path: a range under the limit stays committed (bits set,
    /// counted once), a range over it is refused whole, and a hand-out
    /// takes the pages back out of the count.
    #[test]
    fn kept_pages_are_counted_once_and_taken_back() {
        let mut bits = vec![0u64; 4];
        let mut kept = 0u32;
        assert!(State::keep_range(&mut bits, &mut kept, 0, 4, 8));
        assert_eq!(kept, 4);
        // The same pages again: kept, but not counted twice.
        assert!(State::keep_range(&mut bits, &mut kept, 0, 4, 8));
        assert_eq!(kept, 4);
        // Over the limit: refused whole (the caller decommits).
        assert!(!State::keep_range(&mut bits, &mut kept, 4, 8, 8));
        assert_eq!(kept, 4);
        // A state over the same bits: all_kept and unkeep.
        let mut s = State {
            base: 0,
            pages: 256,
            buddy: Buddy::new(256),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            resting_small: Default::default(),
            counted: 0,
            kept_bits: bits,
            kept,
            reap: Default::default(),
        };
        assert!(s.all_kept(0, 4));
        assert!(!s.all_kept(0, 8), "a page not kept refuses the whole range");
        assert!(!s.all_kept(4, 1));
        assert_eq!(s.unkeep(0, 4), 4);
        assert_eq!(s.kept, 0);
        assert!(!s.all_kept(0, 1));
        assert_eq!(s.unkeep(0, 4), 0, "nothing kept, nothing taken");
    }

    #[test]
    fn the_pools_roof_counts_the_cards_room_and_a_rise_is_no_shortage() {
        const MB: u64 = 1 << 20;
        let (most, target) = (3977 * MB, 6645 * MB);
        // Shrunk to its use with the card under its target: room again.
        let roof = elastic_roof(2400 * MB, most, 2328 * MB, 6186 * MB, 0, target);
        assert_eq!(roof, 2787 * MB);
        assert!(2328 * MB * 1000 / roof < 900);
        // The card at or past its target: the budget alone.
        assert_eq!(elastic_roof(3552 * MB, most, 3537 * MB, 6700 * MB, 0, target), 3552 * MB);
        // Never past the title's own.
        assert_eq!(elastic_roof(3900 * MB, most, 3890 * MB, 5000 * MB, 0, target), most);
        assert!(elastic_grows(3008 * MB, most, 5500 * MB, 0, target));
        assert!(!elastic_grows(most, most, 5500 * MB, 0, target));
        assert!(!elastic_grows(3008 * MB, most, target, 0, target));
    }

    /// The budget follows the pool's use down, so against the budget the pool stays
    /// full after a scene: against what it could hold, the pressure comes off.
    #[test]
    fn the_pressure_comes_off_once_the_elastic_budget_fell_to_the_pools_use() {
        use crate::cardmem::{MOST_PRESSURE, Pressure, Sample};
        const MB: u64 = 1 << 20;
        let (base, most, target) = (2400 * MB, 3977 * MB, 6645 * MB);
        let (used, card) = (2769 * MB, 5900 * MB);
        // What the pressure ends at, the pool's use taken against `full` of the budget.
        let after = |full: &dyn Fn(u64) -> u64| {
            let mut p = Pressure::default();
            while p.level < MOST_PRESSURE {
                p.step(Sample { refused: 1, pool_milli: 1000, card_over: false });
            }
            let mut budget = most;
            for calm in 0..20_000 {
                budget = elastic_next(budget, base, most, used, 0, calm, card, 0, target);
                let pool_milli = used * 1000 / full(budget);
                p.step(Sample { refused: 0, pool_milli, card_over: false });
            }
            (p.level, budget)
        };
        assert_eq!(after(&|budget| budget).1, 2784 * MB);
        assert_eq!(after(&|budget| elastic_roof(budget, most, used, card, 0, target)).0, 0);
        assert_eq!(after(&|budget| budget).0, MOST_PRESSURE);
    }

    #[test]
    fn the_elastic_budget_rises_for_a_scene_while_the_card_has_room_and_never_drops_under_the_use() {
        const MB: u64 = 1 << 20;
        let (base, most) = (2400 * MB, 3968 * MB);
        let target = 4899 * MB;
        // Refused at the budget, the card with room: one step up a frame.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, 2700 * MB, 0, target), base + ELASTIC_STEP);
        // Not past the title's own.
        assert_eq!(elastic_next(most, base, most, most, 500, 0, 2700 * MB, 0, target), most);
        // The card at its target: refused as before, no rise.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, target, 0, target), base);
        // At its target with room in the texture heaps: that room counts.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, target, 200 * MB, target), base + ELASTIC_STEP);
        // Less room than a step: no rise.
        assert_eq!(elastic_next(base, base, most, base, 500, 0, target, ELASTIC_STEP / 2, target), base);
        // Room never lowers it: calm or past the target it goes down as before.
        assert_eq!(elastic_next(3000 * MB, base, most, 1500 * MB, 0, 1, target + MB, 500 * MB, target), 3000 * MB - ELASTIC_STEP);
        // Calm: a step down a frame, toward the lowered budget.
        let raised = 3000 * MB;
        assert_eq!(elastic_next(raised, base, most, 1500 * MB, 0, ELASTIC_CALM, 4000 * MB, 0, target), raised - ELASTIC_STEP);
        // Never under the pool's use (rounded up to a step).
        assert_eq!(elastic_next(raised, base, most, 2990 * MB, 0, ELASTIC_CALM, 4000 * MB, 0, target), raised);
        // The card past its target lowers it without the calm, still not under the use.
        assert_eq!(elastic_next(raised, base, most, 2500 * MB, 0, 1, 5000 * MB, 0, target), raised - ELASTIC_STEP);
        // Not calm yet and the card with room: it stays.
        assert_eq!(elastic_next(raised, base, most, 1500 * MB, 0, 10, 4000 * MB, 0, target), raised);
        // At the lowered budget nothing goes lower.
        assert_eq!(elastic_next(base, base, most, 100 * MB, 0, ELASTIC_CALM, 6000 * MB, 0, target), base);
    }

    #[test]
    fn auto_stream_budget_only_lowers_small_cards_without_an_asked_budget() {
        const MIB: u64 = 1 << 20;
        // An asked-for budget always stands, whatever the card.
        assert_eq!(auto_stream_budget(2000 * MIB, 8 << 30, 8 << 30, AUTO_FLOOR), 2000 * MIB);
        assert_eq!(auto_stream_budget(2000 * MIB, 16 << 30, 16 << 30, AUTO_FLOOR), 2000 * MIB);
        // No ask: a third of the smaller of process budget and the adapter's
        // physical memory, gated on the physical size being under 10 GiB.
        assert_eq!(auto_stream_budget(0, 8 << 30, 8 << 30, AUTO_FLOOR), ((8 << 30) / 3) & !0xFFFF);
        // A third under the floor is raised to it: a 6 GB card's process
        // budget (5226 MB) would give 1742 MB, which the title cannot fit
        // in (#3080); an asked-for budget under it still stands.
        assert_eq!(auto_stream_budget(0, 6 << 30, 8 << 30, AUTO_FLOOR), AUTO_FLOOR);
        assert_eq!(auto_stream_budget(0, 5226 * MIB, 6 << 30, AUTO_FLOOR), AUTO_FLOOR);
        assert_eq!(auto_stream_budget(1500 * MIB, 5226 * MIB, 6 << 30, AUTO_FLOOR), 1500 * MIB);
        assert_eq!(AUTO_FLOOR & 0xFFFF, 0);
        // Without the switch: the third, as before.
        assert_eq!(auto_stream_budget(0, 6 << 30, 8 << 30, 0), 2 << 30);
        // A larger adapter whose process budget currently sits below the
        // gate (pressure, or a low --card-budget) is not a small card.
        assert_eq!(auto_stream_budget(0, 8 << 30, 16 << 30, AUTO_FLOOR), 0);
        assert_eq!(auto_stream_budget(0, 4 << 30, 16 << 30, AUTO_FLOOR), 0);
        // At and above the physical gate, and with either figure unknown,
        // nothing is asked for.
        assert_eq!(auto_stream_budget(0, 10 << 30, 10 << 30, AUTO_FLOOR), 0);
        assert_eq!(auto_stream_budget(0, 16 << 30, 16 << 30, AUTO_FLOOR), 0);
        assert_eq!(auto_stream_budget(0, 0, 0, AUTO_FLOOR), 0);
        assert_eq!(auto_stream_budget(0, 8 << 30, 0, AUTO_FLOOR), 0);
    }

    fn refused(budget: u64, budget_bytes: u64, room: u64, room_bytes: u64) -> Refused {
        Refused { budget, budget_bytes, room, room_bytes }
    }

    #[test]
    fn deferred_rect_read_loses_its_slot_on_partial_free_or_trim() {
        use crate::pieces::test_support::{ADDRESS, PieceRange};
        use crate::pieces::{Reader, readable_piece};

        // Only existing slots may be handed out. A full budget rules out
        // allocating another page even if the free-run index is broken.
        static FULL: AtomicU64 = AtomicU64::new(PAGE as u64);
        static COUNTERS: OnceLock<Title> = OnceLock::new();
        extern "system" fn unlock(_: usize) {}
        let t = Locked(COUNTERS.get_or_init(|| Title {
            lock: 0,
            lock_fn: 0,
            unlock_fn: unlock as *const () as usize,
            used: FULL.as_ptr() as usize,
            budget: FULL.as_ptr() as usize,
            starved: 0,
            peak: 0,
            categories: 0,
            pause: 0,
        }));
        let bytes = vec![0x11u8; 2 * PAGE];
        let base = bytes.as_ptr() as usize;
        let aligned = base.next_multiple_of(PAGE);
        let range = PieceRange::new();
        for trim_block in [false, true] {
            let mut st = State::new(aligned, 1);
            assert_eq!(st.buddy.take(0), Some(0));
            st.counted = PAGE as u64;
            let at = aligned + if trim_block { 15 * SLOT } else { SLOT };
            range.place(&bytes[at - base..at - base + 48]);
            let (from, piece) = readable_piece(ADDRESS, 48, Reader::Rects);
            let piece = piece.expect("the slot has a piece");
            assert_eq!(from as usize, at);
            assert_eq!(piece.with_source(at, 48, || Some(())), Some(()));

            if trim_block {
                st.blocks.insert(0, Block { order: 0, kind: Kind::Cpu, committed: 1 });
                trim(&mut st, &t, aligned, PAGE as u64, 15);
            } else {
                st.set_small(0, Small { gpu: false, used: 0b11, resting: 0 });
                st.unslot(&t, at, 1, "test");
            }
            assert_eq!(st.small[&0].used & 1, 1, "the sibling slot stays live");
            assert_eq!(st.slots(&t, 1, false, 0), Some(at));
            assert_eq!(piece.with_source(at, 48, || Some(())), None);
            assert_eq!(st.counted, PAGE as u64);
        }
    }

    #[test]
    fn settling_resting_entries_reuses_capacity_while_reads_remain_in_flight() {
        let mut resting = Vec::with_capacity(8);
        resting.extend([(1u32, 0usize, 1u32), (2, 0, 1), (3, 0, 1), (4, 0, 1)]);
        let capacity = resting.capacity();
        let mut released = [0u32; 2];
        let mut released_count = 0;

        settle_resting(
            &mut resting,
            |page, _| page % 2 == 0,
            |page, _, _| {
                released[released_count] = page;
                released_count += 1;
            },
        );

        released.sort_unstable();
        assert_eq!(released, [1, 3]);
        assert_eq!(resting.len(), 2);
        assert!(resting.iter().all(|(page, _, _)| page % 2 == 0));
        assert_eq!(resting.capacity(), capacity);

        for _ in 0..32 {
            settle_resting(
                &mut resting,
                |_, _| true,
                |_, _, _| panic!("in-flight entries must remain"),
            );
            assert_eq!(resting.capacity(), capacity);
        }
    }

    #[test]
    fn refusals_quiet_until_a_hand_out_is_refused() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(r.note(t0, Refused::default()), None);
        assert_eq!(r.note(t0 + Duration::from_secs(600), Refused::default()), None);
    }

    #[test]
    fn first_refusal_said_at_once_then_at_most_once_a_period() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(
            r.note(t0, refused(3, 3 << 20, 1, 64 << 10)),
            Some((refused(3, 3 << 20, 1, 64 << 10), None))
        );
        // Within the period: counted and summed, not said.
        assert_eq!(
            r.note(t0 + Duration::from_secs(1), refused(5, 5 << 20, 0, 0)),
            None
        );
        assert_eq!(
            r.note(
                t0 + REFUSALS_EVERY - Duration::from_millis(1),
                refused(2, 8 << 10, 4, 4 << 20)
            ),
            None
        );
        // At the period: the sums since the last line, per reason, and the time since it.
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(7, (5 << 20) + (8 << 10), 4, 4 << 20), Some(REFUSALS_EVERY)))
        );
        // Counts and bytes start again from zero.
        assert_eq!(r.note(t0 + 3 * REFUSALS_EVERY, Refused::default()), None);
        assert_eq!(
            r.note(t0 + 3 * REFUSALS_EVERY, refused(0, 0, 2, 128 << 10)),
            Some((refused(0, 0, 2, 128 << 10), Some(2 * REFUSALS_EVERY)))
        );
    }

    #[test]
    fn refusals_line_says_the_bytes_refused_per_reason() {
        let line = refusals_line(
            refused(12, 48 << 20, 3, 1_258_291),
            Some(REFUSALS_EVERY),
            1998 << 20,
            2000 << 20,
            budget_from(BUDGET_AUTO),
        );
        assert_eq!(
            line,
            "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB \
             for room in the arena in the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, \
             automatic for this card's memory); while refused, the title may show lower-detail or \
             missing streamed models and textures"
        );
        let first = refusals_line(
            refused(1, 64 << 10, 0, 0),
            None,
            0,
            0,
            budget_from(BUDGET_TITLES),
        );
        assert!(first.contains(
            "1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the \
             arena since the start (in use 0.0 MB of a 0.0 MB budget, the title's own)"
        ));
        assert_eq!(budget_from(BUDGET_ASKED), "asked for at launch");
    }

    #[test]
    fn only_an_asked_budget_refusing_thousands_a_period_warns() {
        // The reporter's period (#4320): 28,034,417 refusals under 2600 MB
        // asked for at launch.
        let storm = refused(28_034_417, 4_842_576_000_000, 0, 0);
        assert!(starved_by_asked_budget(storm, BUDGET_ASKED));
        // The user set nothing: the title's own budget, or the automatic one.
        assert!(!starved_by_asked_budget(storm, BUDGET_AUTO));
        assert!(!starved_by_asked_budget(storm, BUDGET_TITLES));
        // A start-up blip, and the boundary.
        for (n, warns) in [(4, false), (9_999, false), (10_000, true)] {
            let r = refused(n, n << 16, 0, 0);
            assert_eq!(starved_by_asked_budget(r, BUDGET_ASKED), warns, "{n}");
        }
        // Refusals for room in the arena are not the budget's.
        let room = refused(0, 0, 1_000_000, 0);
        assert!(!starved_by_asked_budget(room, BUDGET_ASKED));

        let line = starved_line(storm, Some(Duration::from_secs(60)), 2600 << 20);
        assert!(line.contains("2600 MB"), "{line}");
        assert!(line.contains("28034417 streamed loads"), "{line}");
        assert!(line.contains("in the last 60 s"), "{line}");
        assert!(line.contains("stream_budget"), "{line}");
        assert!(line.contains("--stream-budget"), "{line}");
    }

    #[test]
    fn the_lock_is_taken_only_with_refusals_new_or_held() {
        assert!(!must_note(Refused::default(), false));
        assert!(must_note(Refused::default(), true));
        assert!(must_note(refused(0, 0, 1, 0), false));
        // Bytes swapped in the report after their count still go in.
        assert!(must_note(refused(0, 64 << 10, 0, 0), false));
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(!r.held());
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert!(!r.held());
        assert_eq!(r.note(t0, refused(0, 0, 1, 1)), None);
        assert!(r.held());
        assert!(r.note(t0 + REFUSALS_EVERY, Refused::default()).is_some());
        assert!(!r.held());
    }

    #[test]
    fn refusal_sums_saturate() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert_eq!(r.note(t0, refused(1, u64::MAX, 0, 0)), None);
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(1, u64::MAX, 0, 0), Some(REFUSALS_EVERY)))
        );
    }

    // --- Refusal backoff tests (ported from skuza-oss/vodka bcda79b). ---

    static TEST_SERIAL: Mutex<()> = Mutex::new(());
    thread_local! {
        // The pager asks synchronously on the thread doing the hand-out or release.
        static TEST_READS: std::cell::RefCell<Vec<std::ops::Range<usize>>> =
            const { std::cell::RefCell::new(Vec::new()) };
        static TEST_READ_ASKS: Cell<usize> = const { Cell::new(0) };
    }
    static TEST_TITLE_LOCK: AtomicBool = AtomicBool::new(false);
    static TEST_USED: AtomicU64 = AtomicU64::new(0);
    static TEST_BUDGET: AtomicU64 = AtomicU64::new(0);
    static TEST_STARVED: AtomicU8 = AtomicU8::new(0);
    static TEST_PEAK: AtomicU64 = AtomicU64::new(0);
    static TEST_CATEGORIES: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];

    extern "system" fn test_lock(addr: usize) {
        // SAFETY: the test's own flag, installed as the title's lock.
        let flag = unsafe { &*(addr as *const AtomicBool) };
        while flag.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            std::hint::spin_loop();
        }
    }

    extern "system" fn test_unlock(addr: usize) {
        // SAFETY: as test_lock.
        let flag = unsafe { &*(addr as *const AtomicBool) };
        flag.store(false, Ordering::Release);
    }

    struct TestArena {
        base: usize,
    }

    impl TestArena {
        fn open(pages: usize, budget: u64) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
            TEST_TITLE_LOCK.store(false, Ordering::Release);
            TEST_USED.store(0, Relaxed);
            TEST_BUDGET.store(budget, Relaxed);
            TEST_STARVED.store(0, Relaxed);
            TEST_PEAK.store(0, Relaxed);
            // Out of the pause and with nothing lent, whatever a loan test
            // left (#2203's tests share this title).
            T_PAUSE.store(0, Relaxed);
            OWN.store(0, Relaxed);
            LOWERED.store(0, Relaxed);
            CEILING.store(0, Relaxed);
            LOANS.store(0, Relaxed);
            install(
                Title {
                    lock: std::ptr::addr_of!(TEST_TITLE_LOCK) as usize,
                    lock_fn: (test_lock as extern "system" fn(usize)) as usize,
                    unlock_fn: (test_unlock as extern "system" fn(usize)) as usize,
                    used: TEST_USED.as_ptr() as usize,
                    budget: TEST_BUDGET.as_ptr() as usize,
                    starved: TEST_STARVED.as_ptr() as usize,
                    peak: TEST_PEAK.as_ptr() as usize,
                    categories: TEST_CATEGORIES[0].as_ptr() as usize,
                    pause: T_PAUSE.as_ptr() as usize,
                },
                |at, len| TEST_READS.with_borrow(|reads| {
                    TEST_READ_ASKS.set(TEST_READ_ASKS.get() + 1);
                    reads.iter().any(|r| r.start < at.saturating_add(len) && at < r.end)
                }),
                None,
            );
            let len = pages * PAGE;
            // SAFETY: a fresh reservation of the test's own, released in Drop.
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!ptr.is_null(), "VirtualAlloc reserve failed");
            let base = ptr as usize;
            open(base, len);
            Self { base }
        }
    }

    impl Drop for TestArena {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            TEST_READS.with_borrow_mut(Vec::clear);
            *state() = None;
            ARENA[0].store(0, Relaxed);
            ARENA[1].store(0, Relaxed);
            RESERVED.store(0, Relaxed);
            // SAFETY: the reservation TestArena::open made, whole.
            let ok = unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
            assert_ne!(ok, 0, "VirtualFree release failed");
        }
    }

    const WAIT_READY_TIMEOUT: Duration = Duration::from_secs(5);

    /// Bound on the waiter's exit handshake in [`ParkedWaiter::join`], the
    /// mirror of the readiness handshake above. Waiters that must prove a
    /// wake park for 10 seconds, far longer than this bound, so an exit
    /// received within it can only have been ended by the predicate change
    /// (a generation move), never by the backoff expiring; waiters that must
    /// prove *no* wake park for 30-250 ms, far shorter, and exit by Timeout
    /// inside the bound. A lost notification is thus a handshake timeout
    /// panic here, not a silent pass at the waiter's own deadline.
    const WAIT_EXIT_TIMEOUT: Duration = Duration::from_secs(5);

    impl RefusalKind {
        fn waiters(self) -> &'static AtomicUsize {
            match self {
                Self::Budget => &BUDGET_FREE.waiters[0],
                Self::CpuSlots(n) => &CPU_SLOT_FREE.waiters[Self::slot_index(n)],
                Self::GpuSlots(n) => &GPU_SLOT_FREE.waiters[Self::slot_index(n)],
            }
        }

        fn wait_lock(self) -> &'static Mutex<u64> {
            match self {
                Self::Budget => &BUDGET_FREE.wait.0,
                Self::CpuSlots(_) => &CPU_SLOT_FREE.wait.0,
                Self::GpuSlots(_) => &GPU_SLOT_FREE.wait.0,
            }
        }
    }

    struct ParkedWaiter {
        kind: RefusalKind,
        handle: Option<std::thread::JoinHandle<()>>,
        ended_rx: Option<std::sync::mpsc::Receiver<WaitEnd>>,
    }

    impl ParkedWaiter {
        /// How this waiter's wait ended, received from the waiter thread
        /// itself within [`WAIT_EXIT_TIMEOUT`]. For a waiter parked longer
        /// than that bound, receiving [`WaitEnd::Freed`] proves a matching
        /// `free_map` notification woke it promptly: its own deadline is
        /// further away than the bound, and only the predicate change can
        /// end the wait sooner (see [`WaitEnd`] for why the outcome alone,
        /// without the bound, would not prove that). For a short-backoff
        /// waiter, receiving [`WaitEnd::Timeout`] proves nothing freed it.
        fn join(mut self) -> WaitEnd {
            let ended_rx = self.ended_rx.take().expect("waiter already joined");
            let ended = ended_rx
                .recv_timeout(WAIT_EXIT_TIMEOUT)
                .expect("parked waiter did not exit within WAIT_EXIT_TIMEOUT (lost wake, or waiter thread died)");
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
            ended
        }
    }

    impl Drop for ParkedWaiter {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                match self.kind {
                    RefusalKind::Budget => BUDGET_FREE.notify_up_to(1),
                    RefusalKind::CpuSlots(_) => CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                    RefusalKind::GpuSlots(_) => GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                }
                let _ = handle.join();
            }
        }
    }

    fn spawn_parked_waiter(kind: RefusalKind, backoff: Duration) -> ParkedWaiter {
        let waiters_before = kind.waiters().load(Ordering::SeqCst);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let (ended_tx, ended_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            reset_refusal_spin();
            for _ in 0..REFUSAL_SPIN_THRESHOLD {
                let _ = backoff_refusal_with(kind, backoff);
            }
            let ended = backoff_refusal_with_hook(kind, backoff, move || {
                let _ = ready_tx.send(());
            });
            let _ = ended_tx.send(ended);
        });
        let waiter = ParkedWaiter { kind, handle: Some(handle), ended_rx: Some(ended_rx) };
        ready_rx
            .recv_timeout(WAIT_READY_TIMEOUT)
            .expect("waiter should reach condvar wait boundary before timeout");
        // `on_enter_wait` runs while the waiter holds `wait.0` right before
        // `Condvar::wait_timeout_while` atomically releases it and parks. Acquiring
        // `wait.0` proves the waiter reached the condvar wait boundary, and checking
        // `waiters` under `wait.0` verifies it has not already timed out and exited
        // before the test thread resumed.
        let _guard = kind.wait_lock().lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            kind.waiters().load(Ordering::SeqCst),
            waiters_before + 1,
            "waiter exited condvar wait before the test thread acquired the wait-boundary lock"
        );
        waiter
    }

    fn assert_all_waiters_zero() {
        assert_eq!(BUDGET_FREE.waiters[0].load(Ordering::SeqCst), 0);
        assert!(CPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
        assert!(GPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
    }

    fn single_virtual_map(size: u64) -> [u8; 40] {
        let mut map = [0u8; 40];
        map[0] = 1;
        map[1] = 0;
        map[32..40].copy_from_slice(&size.to_le_bytes());
        map
    }

    fn single_physical_map(size: u64) -> [u8; 40] {
        let mut map = [0u8; 40];
        map[0] = 0;
        map[1] = 1;
        map[32..40].copy_from_slice(&size.to_le_bytes());
        map
    }

    fn mixed_small_map(virtual_size: u64, physical_size: u64) -> [u8; 64] {
        let mut map = [0u8; 64];
        map[0] = 1;
        map[1] = 1;
        map[32..40].copy_from_slice(&virtual_size.to_le_bytes());
        map[56..64].copy_from_slice(&physical_size.to_le_bytes());
        map
    }

    fn map_dest(map: &[u8; 40]) -> usize {
        u64::from_le_bytes(map[24..32].try_into().expect("destination slice is 8 bytes")) as usize
    }

    /// MUST-FAIL case for the default: with no `LARP_PAGER_BACKOFF` in the
    /// environment the unit tests' backoff is off (they read it asked for only; the program's
    /// default is on since 21 Dec). Skipped only where the test process itself was launched with
    /// the switch set.
    #[test]
    fn the_tests_backoff_is_off_unless_asked() {
        if std::env::var_os("LARP_PAGER_BACKOFF").is_none() {
            assert!(!backoff_enabled(), "unit tests read the switch asked for only");
        }
    }

    #[test]
    fn shared_slot_waits_for_the_last_storage_read_before_reuse() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        for map in [single_virtual_map, single_physical_map] {
            let arena = TestArena::open(1, 2 * PAGE as u64);
            let mut first = map(SLOT as u64);
            let mut sibling = map(15 * SLOT as u64);
            // SAFETY: each map describes one chunk in the test arena.
            unsafe {
                assert!(alloc_map(first.as_mut_ptr()));
                assert!(alloc_map(sibling.as_mut_ptr()));
                let at = map_dest(&first);
                assert_eq!(at, arena.base);
                assert_eq!(map_dest(&sibling), at + SLOT);
                TEST_READS.with_borrow_mut(|reads| reads.extend([at..at + 1, at + SLOT - 1..at + SLOT]));
                free_map(first.as_mut_ptr());
                assert!(!alloc_map(first.as_mut_ptr()));
                {
                    let g = state();
                    let st = g.as_ref().expect("test arena open");
                    assert_eq!(st.small[&0].resting, 1);
                    assert_eq!(st.small[&0].used, 0xfffe);
                    assert!(st.runs.iter().flatten().all(BTreeSet::is_empty));
                }
                TEST_READS.with_borrow_mut(|reads| reads.truncate(1));
                assert!(!alloc_map(first.as_mut_ptr()));
                TEST_READS.with_borrow_mut(Vec::clear);
                assert!(alloc_map(first.as_mut_ptr()));
                assert_eq!(map_dest(&first), at);
                assert!(state().as_ref().expect("test arena open").resting_small.iter().all(Vec::is_empty));
                free_map(first.as_mut_ptr());
                free_map(sibling.as_mut_ptr());
            }
            assert_eq!(TEST_USED.load(Relaxed), 0);
        }
    }

    #[test]
    fn trim_releases_only_slots_outside_storage_destinations() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // A whole block converted to slots, and a 16-slot small chunk.
        for size in [PAGE as u64, BIG - 1] {
            let arena = TestArena::open(1, 2 * PAGE as u64);
            let at = arena.base;
            let mut prefix = single_virtual_map(size);
            let mut middle = single_virtual_map(12 * SLOT as u64);
            let mut pair = single_virtual_map(2 * SLOT as u64);
            // SAFETY: trim the allocation to its first slot and free only that prefix.
            unsafe {
                assert!(alloc_map(prefix.as_mut_ptr()));
                let boundary = at + 2 * SLOT;
                TEST_READS.with_borrow_mut(|reads| {
                    reads.extend([at + PAGE - 1..at + PAGE, boundary - 1..boundary + 1]);
                });
                prefix[2] = 1;
                free_map(prefix.as_mut_ptr());
                let before = TEST_READ_ASKS.get();
                assert!(alloc_map(middle.as_mut_ptr()));
                assert_eq!(map_dest(&middle), at + 3 * SLOT);
                assert_eq!(TEST_READ_ASKS.get(), before, "a fitting run skips settlement");
                assert!(!alloc_map(pair.as_mut_ptr()));
                TEST_READS.with_borrow_mut(|reads| reads.truncate(1));
                assert!(alloc_map(pair.as_mut_ptr()));
                assert_eq!(map_dest(&pair), at + SLOT);
                assert_eq!(state().as_ref().expect("test arena open").small[&0].resting, 1 << 15);
                TEST_READS.with_borrow_mut(Vec::clear);
                prefix[2] = 0;
                prefix[32..].copy_from_slice(&(SLOT as u64).to_le_bytes());
                free_map(prefix.as_mut_ptr());
                free_map(middle.as_mut_ptr());
                free_map(pair.as_mut_ptr());
            }
            assert_eq!(TEST_USED.load(Relaxed), 0);
        }
    }

    #[test]
    fn refused_map_rolls_back_unpublished_slots_without_asking_storage() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let arena = TestArena::open(1, 2 * PAGE as u64);
        let mut sibling = single_virtual_map(SLOT as u64);
        let mut mixed = mixed_small_map(SLOT as u64, SLOT as u64);
        let mut other = single_virtual_map(15 * SLOT as u64);
        // SAFETY: the CPU chunk fits beside the sibling, the GPU needs another page.
        unsafe {
            assert!(alloc_map(sibling.as_mut_ptr()));
            let before = TEST_READ_ASKS.get();
            assert!(!alloc_map(mixed.as_mut_ptr()));
            assert_eq!(&mixed[24..32], &(arena.base + SLOT).to_le_bytes());
            assert_eq!(TEST_READ_ASKS.get(), before);
            assert!(alloc_map(other.as_mut_ptr()));
            assert_eq!(map_dest(&other), arena.base + SLOT);
            free_map(other.as_mut_ptr());
            assert_eq!(TEST_READ_ASKS.get(), before + 1, "published release checks the range");
            free_map(sibling.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
    }

    #[test]
    fn last_sibling_moves_resting_slots_to_the_whole_page_check() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let arena = TestArena::open(1, 2 * PAGE as u64);
        let mut first = single_virtual_map(SLOT as u64);
        let mut sibling = first;
        let mut whole = single_virtual_map(PAGE as u64);
        // SAFETY: single-chunk maps within the reserved page.
        unsafe {
            assert!(alloc_map(first.as_mut_ptr()));
            assert!(alloc_map(sibling.as_mut_ptr()));
            TEST_READS.with_borrow_mut(|reads| reads.push(arena.base..arena.base + SLOT));
            free_map(first.as_mut_ptr());
            assert_eq!(state().as_ref().expect("test arena open").resting_small[0], [0]);
            free_map(sibling.as_mut_ptr());
            {
                let g = state();
                let st = g.as_ref().expect("test arena open");
                assert!(st.small.is_empty() && st.resting_small[0].is_empty());
                assert_eq!(st.resting, [(0, 0, 1)]);
                assert_eq!(st.counted, 0);
            }
            assert_eq!(TEST_USED.load(Relaxed), 0);
            assert!(!alloc_map(first.as_mut_ptr()));
            assert!(!alloc_map(whole.as_mut_ptr()));
            TEST_READS.with_borrow_mut(Vec::clear);
            assert!(alloc_map(whole.as_mut_ptr()));
            assert_eq!(map_dest(&whole), arena.base);
            assert!(state().as_ref().expect("test arena open").resting.is_empty());
            free_map(whole.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
    }

    #[test]
    fn refusal_backoff_skips_short_bursts_and_parks_only_past_the_threshold() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        reset_refusal_spin();

        // A burst under the threshold never parks: the hook that runs at the
        // wait boundary would say so.
        let parked = Cell::new(false);
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with_hook(RefusalKind::Budget, Duration::from_millis(200), || parked.set(true));
        }
        assert!(!parked.get(), "short bursts must not park");

        // A successful allocation restores the fast burst budget.
        reset_refusal_spin();
        let parked = Cell::new(false);
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with_hook(RefusalKind::Budget, Duration::from_millis(200), || parked.set(true));
        }
        assert!(!parked.get(), "reset_refusal_spin must restore the burst budget");

        // A matching free epoch bump restores the fast burst budget.
        notify_freed(true, FreedSlots::default());
        let parked = Cell::new(false);
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with_hook(RefusalKind::Budget, Duration::from_millis(200), || parked.set(true));
        }
        assert!(!parked.get(), "notify_freed(true, _) must restore the burst budget");

        // Past the threshold it parks: the waiter thread reaches the wait
        // boundary (that is what spawn_parked_waiter proves, with a bounded
        // setup timeout) and then leaves it.
        let waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_millis(30));
        let ended = waiter.join();
        assert_all_waiters_zero();
        // The park is asserted, and so is how it ended: nothing is freed here,
        // so the wait must end by its own backoff expiring. A wake would mean
        // the budget signal moved when nothing freed the budget.
        assert_eq!(ended, WaitEnd::Timeout, "an unwoken park must end by its backoff expiring");
    }

    #[test]
    fn refusal_backoff_wakes_promptly_at_wait_boundary() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        assert_all_waiters_zero();

        // Reaching the boundary is deterministic: spawn_parked_waiter waits
        // for the hook that fires on the way into the wait, and checks the
        // waiter count under the wait lock.
        let waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(10));
        notify_freed(true, FreedSlots::default());

        // The wake is what is asserted, and not just that the thread left: its
        // own backoff is ten seconds, beyond the join's five-second exit
        // bound, so a lost notify cannot pass by expiring. Receiving Freed
        // inside the bound means the generation change ended the wait.
        assert_eq!(
            waiter.join(),
            WaitEnd::Freed,
            "notify_freed(true, _) must wake the parked budget waiter via the generation change"
        );
        assert_all_waiters_zero();
    }

    #[test]
    fn slot_only_free_keeps_budget_backoff_throttled_until_last_slot_empties_page() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, (2 * PAGE) as u64);

        // Allocate two 4 KiB virtual chunks: both land in one 64 KiB small page,
        // leaving 64 KiB of budget headroom (used = 64 KiB, budget = 128 KiB).
        let mut map_a = single_virtual_map(SLOT as u64);
        let mut map_b = single_virtual_map(SLOT as u64);
        // SAFETY: valid 1-virtual-chunk resource maps for the duration of each call.
        assert!(unsafe { alloc_map(map_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(map_b.as_mut_ptr()) });
        assert_eq!(map_dest(&map_a) / PAGE, map_dest(&map_b) / PAGE, "both small chunks must share one 64 KiB page");
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);

        // A 128 KiB map exceeds the 64 KiB remaining budget and is refused.
        let mut map_big = single_virtual_map((2 * PAGE) as u64);
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            // SAFETY: valid 1-virtual-chunk resource map.
            assert!(!unsafe { alloc_map(map_big.as_mut_ptr()) });
        }
        assert_eq!(TEST_STARVED.load(Relaxed), 1);

        // Slot-only free of `map_a` keeps the 64 KiB small page occupied and charged.
        // It must advance `CPU_SLOT_FREE` without advancing `BUDGET_FREE` or `GPU_SLOT_FREE`,
        // and without waking or resetting a budget-refused waiter.
        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let cpu_epoch_before = CPU_SLOT_FREE.epoch(0);
        let gpu_epoch_before = GPU_SLOT_FREE.epoch(0);

        let budget_waiters = RefusalKind::Budget.waiters().load(Ordering::SeqCst);
        let cpu_slot_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(1), Duration::from_secs(10));
        let budget_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_millis(250));

        // SAFETY: `map_a` holds a live 4 KiB allocation from `alloc_map` above.
        unsafe { free_map(map_a.as_mut_ptr()) };

        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64, "partially occupied small page stays charged");
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before, "slot-only free must not advance BUDGET_FREE");
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu_epoch_before, "CPU slot-only free must not advance GPU_SLOT_FREE");
        assert_eq!(CPU_SLOT_FREE.epoch(0), cpu_epoch_before + 1, "CPU slot-only free must advance CPU_SLOT_FREE");

        // The CPU-slot waiter must have been woken by that free: it is the
        // matching kind for the signal the free advanced.
        assert_eq!(
            cpu_slot_waiter.join(),
            WaitEnd::Freed,
            "a CPU slot-only free must wake a parked CpuSlots(1) waiter"
        );

        // The budget waiter is still parked: its epoch did not move and its waiter
        // count says it is in the wait, not out of it. Its own timeout ends it.
        assert_eq!(
            RefusalKind::Budget.waiters().load(Ordering::SeqCst),
            budget_waiters + 1,
            "a slot-only free must leave the parked budget waiter waiting"
        );
        // It was never woken, so it ends by its own backoff expiring: the same
        // conclusion, from a second independent observation.
        assert_eq!(
            budget_waiter.join(),
            WaitEnd::Timeout,
            "a slot-only free must not wake the parked budget waiter"
        );

        // Repeated slot churn on another thread inside the still-charged page must leave
        // the refusing thread's budget refusal streak throttled (not reset to 16 fresh retries).
        let mut map_c = single_virtual_map(SLOT as u64);
        let churner = std::thread::spawn(move || {
            TEST_BACKOFF.set(true);
            for _ in 0..4 {
                // SAFETY: valid 4 KiB map allocated and freed in the already-charged small page.
                assert!(unsafe { alloc_map(map_c.as_mut_ptr()) });
                // SAFETY: as above.
                unsafe { free_map(map_c.as_mut_ptr()) };
            }
        });
        churner.join().expect("churn thread should join");
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before);
        // Still throttled means it parks again: the hook that runs on the way into
        // the wait says so, without a clock.
        let parked = Cell::new(false);
        backoff_refusal_with_hook(RefusalKind::Budget, Duration::from_millis(80), || parked.set(true));
        assert!(parked.get(), "slot-only churn on another thread must not reset the budget refusal streak");

        // Companion case: freeing the last live slot (`map_b`) empties the 64 KiB page,
        // lowers `g_mem_stream_pool_used`, advances `BUDGET_FREE`, and wakes a parked
        // budget waiter immediately.
        let empty_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(10));

        // SAFETY: `map_b` holds the last live slot in the 64 KiB small page.
        unsafe { free_map(map_b.as_mut_ptr()) };

        assert_eq!(TEST_USED.load(Relaxed), 0, "emptying the small page must return charged bytes");
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before + 1, "returning charged bytes must advance BUDGET_FREE");
        assert_eq!(
            empty_waiter.join(),
            WaitEnd::Freed,
            "freeing the last slot must wake a parked budget waiter via the generation change"
        );

        // With 128 KiB free again, the previously budget-refused 128 KiB map now succeeds.
        // SAFETY: valid 1-virtual-chunk 128 KiB map.
        assert!(unsafe { alloc_map(map_big.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        // SAFETY: `map_big` is live.
        unsafe { free_map(map_big.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    #[test]
    fn partial_handout_budget_refusal_stays_throttled_across_unrelated_slot_churn() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        let breaches_before = BREACHES.load(Relaxed);
        // 3 pages (192 KiB) budget: 1 CPU page (15/16 slots pinned) + 1 GPU page (16/16 slots
        // pinned) leaves 64 KiB of budget headroom and 1 free CPU slot.
        let _arena = TestArena::open(6, (3 * PAGE) as u64);

        let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
        let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
        let mut gpu_pinned_b = single_physical_map(SLOT as u64);
        // SAFETY: valid single-chunk maps for the duration of each call.
        assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(
            map_dest(&gpu_pinned_a) / PAGE,
            map_dest(&gpu_pinned_b) / PAGE,
            "both GPU chunks must fill one 64 KiB GPU small page"
        );
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        // Mixed map: 8 KiB virtual (2 CPU slots) + 4 KiB physical (1 GPU slot). Combined
        // estimate rounds to 64 KiB, passing the precheck. The 8 KiB virtual chunk cannot
        // fit in the 1 free CPU slot and takes a temporary CPU page (consuming the 64 KiB
        // headroom); the 4 KiB physical chunk then hits the budget cap (no free GPU slots)
        // and rolls back the temporary CPU page. The loop runs exactly one burst: each
        // failed hand-out rolls back and rebases this thread's streak, so it sits at the
        // threshold when the churn below starts.
        let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            // SAFETY: valid 1-virtual + 1-physical chunk resource map.
            assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        }
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64, "failed mixed hand-out must roll back");

        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let cpu1_epoch_before = CPU_SLOT_FREE.epoch(0);
        let cpu2_epoch_before = CPU_SLOT_FREE.epoch(1);
        let gpu1_epoch_before = GPU_SLOT_FREE.epoch(0);

        let cpu1_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(1), Duration::from_secs(10));
        let gpu1_waiters = RefusalKind::GpuSlots(1).waiters().load(Ordering::SeqCst);
        let gpu1_waiter = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_millis(250));

        // Churning the single remaining slot on the pinned CPU page must wake 1-slot CPU
        // waiters without waking or resetting the mixed map's `GpuSlots(1)` refusal streak.
        let mut map_churn = single_virtual_map(SLOT as u64);
        let churner = std::thread::spawn(move || {
            TEST_BACKOFF.set(true);
            for _ in 0..4 {
                // SAFETY: valid 4 KiB virtual chunk fitting in the pinned CPU page's 1 free slot.
                assert!(unsafe { alloc_map(map_churn.as_mut_ptr()) });
                // SAFETY: as above.
                unsafe { free_map(map_churn.as_mut_ptr()) };
            }
        });
        churner.join().expect("churn thread should join");

        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before, "CPU 1-slot churn must not advance BUDGET_FREE");
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu1_epoch_before, "CPU 1-slot churn must not advance GPU_SLOT_FREE");
        assert_eq!(
            CPU_SLOT_FREE.epoch(1),
            cpu2_epoch_before,
            "CPU 1-slot churn must not advance 2-slot CPU epoch"
        );
        assert!(CPU_SLOT_FREE.epoch(0) > cpu1_epoch_before, "CPU 1-slot churn must advance 1-slot CPU epoch");

        assert_eq!(
            cpu1_waiter.join(),
            WaitEnd::Freed,
            "CPU 1-slot churn must wake a parked CpuSlots(1) waiter"
        );

        // The GPU waiter is still parked: its epoch did not move and its waiter
        // count says it is in the wait, not out of it. Its own timeout ends it.
        assert_eq!(
            RefusalKind::GpuSlots(1).waiters().load(Ordering::SeqCst),
            gpu1_waiters + 1,
            "CPU 1-slot churn must leave the parked GpuSlots(1) waiter waiting"
        );
        assert_eq!(
            gpu1_waiter.join(),
            WaitEnd::Timeout,
            "CPU 1-slot churn must not wake the parked GpuSlots(1) waiter"
        );

        // Still throttled means it parks again: the hook that runs on the way into
        // the wait says so, without a clock.
        let parked = Cell::new(false);
        backoff_refusal_with_hook(RefusalKind::GpuSlots(1), Duration::from_millis(80), || parked.set(true));
        assert!(parked.get(), "unrelated CPU slot churn must not reset the GpuSlots(1) refusal streak");

        // Relevant slot free: releasing 1 GPU slot keeps `used` unchanged yet wakes
        // `GpuSlots(1)` promptly and lets the mixed map succeed.
        let gpu_slot_wake = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_secs(10));
        // SAFETY: `gpu_pinned_b` holds a live 4 KiB GPU slot.
        unsafe { free_map(gpu_pinned_b.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before);
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu1_epoch_before + 1);
        assert_eq!(
            gpu_slot_wake.join(),
            WaitEnd::Freed,
            "freeing a GPU slot must wake a parked GpuSlots(1) waiter"
        );
        // SAFETY: valid mixed map; now succeeds using the 64 KiB headroom + freed GPU slot.
        assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (3 * PAGE) as u64);
        // SAFETY: `mixed` is live.
        unsafe { free_map(mixed.as_mut_ptr()) };

        // Re-fill the GPU small page so `mixed` is blocked again, then verify that freeing
        // budget headroom (emptying the pinned CPU page) also wakes `GpuSlots(1)` promptly
        // and lets `mixed` succeed.
        // SAFETY: valid 4 KiB physical chunk.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);
        // SAFETY: valid mixed map; blocked again with GPU page full and 64 KiB headroom.
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });

        let budget_epoch_before_empty = BUDGET_FREE.epoch(0);
        let gpu_epoch_before_empty = GPU_SLOT_FREE.epoch(0);
        let budget_wake = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_secs(10));
        // SAFETY: `cpu_pinned` holds all live slots of the CPU small page.
        unsafe { free_map(cpu_pinned.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before_empty + 1);
        assert_eq!(GPU_SLOT_FREE.epoch(0), gpu_epoch_before_empty + 1);
        assert_eq!(
            budget_wake.join(),
            WaitEnd::Freed,
            "freeing budget headroom must wake a parked GpuSlots(1) waiter"
        );
        // SAFETY: valid mixed map; now succeeds with 128 KiB budget headroom.
        assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (3 * PAGE) as u64);

        // SAFETY: clean up all live maps.
        unsafe {
            free_map(mixed.as_mut_ptr());
            free_map(gpu_pinned_b.as_mut_ptr());
            free_map(gpu_pinned_a.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    /// A tight streaming loop can refuse the same mixed map forever: every
    /// attempt hands out the headroom page, fails the GPU chunk, and rolls
    /// the page back. The rollback's wake is the loop's own undo, so it must
    /// not restore the loop's burst budget, or the loop never parks and burns
    /// a core; a free that is external progress must still restore it.
    #[test]
    fn tight_mixed_handout_loop_parks_despite_its_own_rollback_wakes() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        let breaches_before = BREACHES.load(Relaxed);
        // 3 pages (192 KiB) budget: 1 CPU page (15/16 slots pinned) + 1 GPU
        // page (16/16 slots pinned) leaves 64 KiB of headroom and 1 free CPU
        // slot. As in the mixed-map tests above.
        let _arena = TestArena::open(6, (3 * PAGE) as u64);

        let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
        let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
        let mut gpu_pinned_b = single_physical_map(SLOT as u64);
        // SAFETY: valid single-chunk maps for the duration of each call.
        assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        // Mixed map: 8 KiB virtual (2 CPU slots) + 4 KiB physical (1 GPU
        // slot). The CPU chunk takes the headroom page, the GPU chunk fails,
        // and the rollback returns the page — its wake advances every
        // generation this loop refuses against.
        let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);
        reset_refusal_spin();
        // Twice the burst plus a margin. Past the threshold every attempt
        // yields instead of parking; nothing frees here, so the count stays
        // deterministic.
        for _ in 0..(2 * REFUSAL_SPIN_THRESHOLD + 16) {
            // SAFETY: valid 1-virtual + 1-physical chunk resource map.
            assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        }
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64, "failed mixed hand-outs must roll back");

        // The loop's own rollbacks never restored its burst budget, so the
        // next refusal is past the threshold and enters the wait. Without the
        // rebase in the rollback path, every attempt resets the streak to one
        // and this never parks.
        let parked = Cell::new(false);
        backoff_refusal_with_hook(RefusalKind::GpuSlots(1), REFUSAL_BACKOFF, || parked.set(true));
        assert!(parked.get(), "a tight refusal loop must park past the threshold despite its own rollback wakes");

        // External progress still restores the burst budget: a free that is
        // not the loop's own undo advances the generation without a rebase,
        // and the next refusal starts a fresh burst instead of parking.
        notify_freed(true, FreedSlots::default());
        let parked_after_free = Cell::new(false);
        backoff_refusal_with_hook(RefusalKind::GpuSlots(1), REFUSAL_BACKOFF, || parked_after_free.set(true));
        assert!(!parked_after_free.get(), "a free that is not the caller's own undo must restore the burst budget");

        // SAFETY: clean up all live maps.
        unsafe {
            free_map(cpu_pinned.as_mut_ptr());
            free_map(gpu_pinned_b.as_mut_ptr());
            free_map(gpu_pinned_a.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    /// This thread's refusal streak for `kind` — the typed counter the burst
    /// budget and the park decision are built from.
    fn refusal_streak(kind: RefusalKind) -> u32 {
        REFUSAL_SPIN.with(|cell| cell.borrow()[kind.spin_index()].streak)
    }

    /// A free that is not the refusing thread's own undo must still reset its
    /// streak, even when the failed hand-out's rollback wake lands on top of
    /// it: the rebase at the rollback site may only carry the streak across
    /// the wake's own advance, not a generation an external free moved
    /// earlier. Otherwise the free's bump is absorbed into the rebase, the
    /// streak keeps growing, and the thread parks on the next refusal without
    /// the budget reset the free owed it (the streak exists to park only
    /// "without a matching [`free_map`] signal before parking").
    #[test]
    fn external_free_between_failed_handouts_resets_the_refusal_streak() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        let breaches_before = BREACHES.load(Relaxed);
        // 3 pages (192 KiB) budget: 1 CPU page (15/16 slots pinned) + 1 GPU
        // page (16/16 slots pinned) leaves 64 KiB of headroom and 1 free CPU
        // slot. As in the tight-loop test above.
        let _arena = TestArena::open(6, (3 * PAGE) as u64);

        let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
        let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
        let mut gpu_pinned_b = single_physical_map(SLOT as u64);
        // SAFETY: valid single-chunk maps for the duration of each call.
        assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        // Mixed map: 8 KiB virtual (2 CPU slots) + 4 KiB physical (1 GPU
        // slot). The CPU chunk takes the headroom page, the GPU chunk fails,
        // and the rollback returns the page; its wake advances the
        // GpuSlots(1) generation on every attempt.
        let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);
        reset_refusal_spin();

        // One uninterrupted burst: the loop's own rollback wakes carry the
        // streak to the threshold without restoring its budget (the control
        // the tight-loop test above keeps).
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            // SAFETY: valid 1-virtual + 1-physical chunk resource map.
            assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        }
        assert_eq!(
            refusal_streak(RefusalKind::GpuSlots(1)),
            REFUSAL_SPIN_THRESHOLD,
            "an uninterrupted refusal loop must grow its streak to the threshold"
        );

        // External progress between attempts: a free that is not the loop's
        // own undo advances the generation the next rollback will wake on.
        notify_freed(true, FreedSlots::default());

        // The next failed hand-out's rollback wake lands on top of that free.
        // The rebase may only cross the wake's own advance, so the free's
        // bump stays visible to the backoff and the streak restarts. If the
        // rebase copied the latest generation unconditionally it would absorb
        // both bumps and the streak would survive at 17, parking the next
        // refusal without the reset the free owed.
        // SAFETY: valid 1-virtual + 1-physical chunk resource map.
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(
            refusal_streak(RefusalKind::GpuSlots(1)),
            1,
            "a free that is not the caller's own undo must reset the streak even when the rollback wake follows it"
        );

        // The restored budget is real, not a one-off: the next attempt grows
        // the burst again, and its own rollback wake carries it.
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(
            refusal_streak(RefusalKind::GpuSlots(1)),
            2,
            "the restored burst must grow again and its own rollback wakes must carry it"
        );

        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64, "failed mixed hand-outs must roll back");

        // SAFETY: clean up all live maps.
        unsafe {
            free_map(cpu_pinned.as_mut_ptr());
            free_map(gpu_pinned_b.as_mut_ptr());
            free_map(gpu_pinned_a.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    /// A refused map's rollback is a release like [`free_map`]: when it
    /// empties the temporary small page it took for an early chunk, the
    /// charged bytes come back and parked waiters must be woken, not left
    /// to sleep out their backoff despite room existing again.
    #[test]
    fn partial_handout_rollback_wakes_waiters_it_makes_room_for() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_BACKOFF.set(true);
        let breaches_before = BREACHES.load(Relaxed);
        // 3 pages (192 KiB) budget: 1 CPU page (15/16 slots pinned) + 1 GPU
        // page (16/16 slots pinned) leaves 64 KiB of headroom and 1 free
        // CPU slot. As in the mixed-map test above.
        let _arena = TestArena::open(6, (3 * PAGE) as u64);

        let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
        let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
        let mut gpu_pinned_b = single_physical_map(SLOT as u64);
        // SAFETY: valid single-chunk maps for the duration of each call.
        assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

        // Mixed map: 8 KiB virtual (2 CPU slots) + 4 KiB physical (1 GPU
        // slot). The 2-slot CPU chunk cannot fit in the 1 free CPU slot, so
        // it takes a temporary CPU page (the 64 KiB headroom); the GPU
        // chunk then hits the budget cap and the hand-out rolls back,
        // emptying that temporary page again.
        let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);

        let budget_epoch_before = BUDGET_FREE.epoch(0);
        let cpu2_epoch_before = CPU_SLOT_FREE.epoch(1);
        let budget_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(10));
        let cpu2_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(2), Duration::from_secs(10));

        reset_refusal_spin();
        // SAFETY: valid 1-virtual + 1-physical chunk resource map.
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });

        // The rollback returned the temporary page whole: charged bytes
        // came back, BUDGET_FREE and the 2-slot CPU run each advanced by
        // one generation, and both parked waiters were woken by it (their
        // own 10-second backoffs are beyond the exit bound, so a lost wake
        // would fail the joins, not pass after expiring).
        assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64, "rollback must return the temporary page");
        assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before + 1, "rollback returning charged bytes must advance BUDGET_FREE");
        assert_eq!(CPU_SLOT_FREE.epoch(1), cpu2_epoch_before + 1, "rollback returning budget headroom must advance the 2-slot CPU epoch");
        assert_eq!(
            budget_waiter.join(),
            WaitEnd::Freed,
            "a partial-handout rollback that returns charged bytes must wake a parked budget waiter"
        );
        assert_eq!(
            cpu2_waiter.join(),
            WaitEnd::Freed,
            "a partial-handout rollback that returns charged bytes must wake a parked CpuSlots(2) waiter"
        );

        // SAFETY: clean up all live maps.
        unsafe {
            free_map(cpu_pinned.as_mut_ptr());
            free_map(gpu_pinned_b.as_mut_ptr());
            free_map(gpu_pinned_a.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_all_waiters_zero();
        assert_eq!(BREACHES.load(Relaxed), breaches_before, "test must not trigger any allocator breaches");
    }

    const MIB: u64 = 1 << 20;

    #[test]
    fn a_loan_fits_the_hand_out_and_a_step_up_to_the_ceiling() {
        // The pool full at a budget of 2000 MB (#1523): a hand-out of 4 MB
        // raises it by what it needs and the step.
        assert_eq!(loan(2000 * MIB, 4 * MIB, 2000 * MIB, 3977 * MIB), Some(2068 * MIB));
        // Near the ceiling: up to it and no further.
        assert_eq!(loan(3950 * MIB, 4 * MIB, 3950 * MIB, 3977 * MIB), Some(3977 * MIB));
        // Past it: refused, as with no loan.
        assert_eq!(loan(3975 * MIB, 4 * MIB, 3975 * MIB, 3977 * MIB), None);
        // Never under the budget.
        assert_eq!(loan(2000 * MIB, 4 * MIB, 3000 * MIB, 3977 * MIB), Some(3000 * MIB));
        // A garbage estimate that overflows is refused.
        assert_eq!(loan(u64::MAX, 1, 0, u64::MAX), None);
        // Review on 487fafd (#2203): a budget over the ceiling (a new look
        // lowered it), with a hand-out that fits under the ceiling: the
        // ceiling, never the budget over it.
        assert_eq!(loan(2000 * MIB, 64 * MIB, 2164 * MIB, 2100 * MIB), Some(2100 * MIB));
        // And past the ceiling, refused.
        assert_eq!(loan(2000 * MIB, 200 * MIB, 2164 * MIB, 2100 * MIB), None);
        // A use and a ceiling off the title's 64 KiB: the ceiling is taken
        // down to 64 KiB first, so a hand-out between the two is refused,
        // never lent a budget rounded under it.
        let k64 = 64 << 10;
        assert_eq!(loan(2000 * MIB + k64 / 2, k64, 2000 * MIB, 2000 * MIB + 7 * k64 / 4), None);
        assert_eq!(loan(2000 * MIB, k64, 2000 * MIB, 2000 * MIB + k64 + 1), Some(2000 * MIB + k64));
    }

    #[test]
    fn the_ceiling_is_the_use_and_the_cards_room_never_the_budget() {
        // #2216: a budget of 2000 MB with 1500 MB in use and 500 MB of room
        // on the card may hold 2000 MB, not the budget and the room (2500).
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, Some(500 * MIB)), 2000 * MIB);
        // The review's second case: with 100 MB of room, 1600 MB, not 2100.
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, Some(100 * MIB)), 1600 * MIB);
        assert_eq!(loan_ceiling(2000 * MIB, 3977 * MIB, Some(700 * MIB)), 2700 * MIB);
        // At most the title's own budget.
        assert_eq!(loan_ceiling(3000 * MIB, 3977 * MIB, Some(2000 * MIB)), 3977 * MIB);
        // No room: what is held, all of it (the CPU's chunks with the GPU's).
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, Some(0)), 1500 * MIB);
        // A use past the title's budget is kept, never cut under.
        assert_eq!(loan_ceiling(4000 * MIB, 3977 * MIB, Some(0)), 4000 * MIB);
        // No figures from the system: nothing past what is held.
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, None), 1500 * MIB);
    }

    #[test]
    fn a_budget_lent_steps_back_with_the_use_and_never_under_it() {
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 2500 * MIB), 2500 * MIB);
        // The use in 64 KiB, as the title counts it.
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 2500 * MIB + 1), 2500 * MIB + 0x10000);
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 1800 * MIB), 2000 * MIB);
        // Never up.
        assert_eq!(repaid(2500 * MIB, 2000 * MIB, 2600 * MIB), 2500 * MIB);
        assert_eq!(repaid(2000 * MIB, 2000 * MIB, 2600 * MIB), 2000 * MIB);
    }

    // A title of statics for the tests that take its lock: its counters,
    // budgets and pause byte, and lock functions that do nothing. Those
    // tests run one at a time ([`title_of_statics`]) and set what they read.
    static T_PAUSE: AtomicU8 = AtomicU8::new(0);

    thread_local! {
        /// What a test does as the next loan starts ([`Locked::lend`]), once:
        /// a look at the card or a change of the pause that comes between a
        /// hand-out's settle and its loan.
        static AT_LEND: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    }

    /// As a loan starts: what a test set for it ([`AT_LEND`]).
    pub(super) fn at_lend() {
        if let Some(f) = AT_LEND.with(|a| a.borrow_mut().take()) {
            f();
        }
    }

    /// `f` runs as the next loan starts, and only then.
    fn at_next_lend(f: impl FnOnce() + 'static) {
        AT_LEND.with(|a| *a.borrow_mut() = Some(Box::new(f)));
    }

    /// Takes back what no loan ran ([`at_next_lend`]); whether there was any.
    fn unarm_lend() -> bool {
        AT_LEND.with(|a| a.borrow_mut().take()).is_some()
    }

    thread_local! {
        /// What a test does as a map's chunk of this index is handed out,
        /// once: a look at the card in the middle of a map.
        static AT_CHUNK: std::cell::RefCell<Option<(usize, Box<dyn FnOnce()>)>> =
            const { std::cell::RefCell::new(None) };
    }

    /// As a map's chunk `i` is handed out: what a test set for it
    /// ([`AT_CHUNK`]).
    pub(super) fn at_chunk(i: usize) {
        let f = AT_CHUNK.with(|a| {
            let mut a = a.borrow_mut();
            if a.as_ref().is_some_and(|(n, _)| *n == i) { a.take().map(|(_, f)| f) } else { None }
        });
        if let Some(f) = f {
            f();
        }
    }

    /// `f` runs as chunk `i` of the next map that has one is handed out, and
    /// only then.
    fn at_next_chunk(i: usize, f: impl FnOnce() + 'static) {
        AT_CHUNK.with(|a| *a.borrow_mut() = Some((i, Box::new(f))));
    }

    /// Takes back what no chunk ran ([`at_next_chunk`]); whether there was
    /// any.
    fn unarm_chunk() -> bool {
        AT_CHUNK.with(|a| a.borrow_mut().take()).is_some()
    }

    /// Installs the title of statics (once), holds the tests that use it
    /// one at a time, and sets its pool at `used` of a budget lowered to
    /// `lowered` from 3977 MB, out of any pause, with nothing lent, and a
    /// look at the card that gives 4 GiB of room.
    pub(super) fn title_of_statics(used: u64, lowered: u64) -> std::sync::MutexGuard<'static, ()> {
        let serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // The same fake title as the arena tests ([`TestArena`]): the title is
        // installed once per test process, by whichever test comes first.
        TEST_TITLE_LOCK.store(false, Ordering::Release);
        let _ = TITLE.set(Title {
            lock: std::ptr::addr_of!(TEST_TITLE_LOCK) as usize,
            lock_fn: (test_lock as extern "system" fn(usize)) as usize,
            unlock_fn: (test_unlock as extern "system" fn(usize)) as usize,
            used: TEST_USED.as_ptr() as usize,
            budget: TEST_BUDGET.as_ptr() as usize,
            starved: TEST_STARVED.as_ptr() as usize,
            peak: TEST_PEAK.as_ptr() as usize,
            categories: TEST_CATEGORIES[0].as_ptr() as usize,
            pause: T_PAUSE.as_ptr() as usize,
        });
        TEST_USED.store(used, Relaxed);
        TEST_BUDGET.store(lowered, Relaxed);
        TEST_STARVED.store(0, Relaxed);
        T_PAUSE.store(0, Relaxed);
        OWN.store(3977 * MIB, Relaxed);
        LOWERED.store(lowered, Relaxed);
        CEILING.store(0, Relaxed);
        LOANS.store(0, Relaxed);
        PAUSE_SAID.store(0, Relaxed);
        unarm_lend();
        unarm_chunk();
        crate::cardmem::set_room(Some(4096 * MIB));
        serial
    }

    #[test]
    fn only_the_streaming_pause_lends_and_the_loan_is_repaid_after_it() {
        let _serial = title_of_statics(2000 * MIB, 2000 * MIB);
        let t = Locked::take();

        // While the game runs, the lowered budget refuses as before.
        assert!(!t.lend(4 * MIB));
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
        // Another kind of pause alone lends nothing.
        T_PAUSE.store(1, Relaxed);
        assert!(!t.lend(4 * MIB));
        // The streaming pause (alone or with the other) lends.
        T_PAUSE.store(STREAMING_PAUSE | 1, Relaxed);
        assert!(t.lend(4 * MIB));
        assert_eq!(TEST_BUDGET.load(Relaxed), 2068 * MIB);
        assert_eq!(CEILING.load(Relaxed), 3977 * MIB);
        TEST_USED.store(2004 * MIB, Relaxed);
        // In the pause nothing is repaid.
        t.settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 2068 * MIB);
        // Over: back to the use, then to the lowered budget as it falls.
        T_PAUSE.store(0, Relaxed);
        t.settle();
        assert_eq!(CEILING.load(Relaxed), 0);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2004 * MIB);
        TEST_USED.store(1900 * MIB, Relaxed);
        t.settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
        // With no budget lowered nothing is lent.
        LOWERED.store(0, Relaxed);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        TEST_USED.store(2000 * MIB, Relaxed);
        assert!(!t.lend(4 * MIB));
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
    }

    /// A resource map of `sizes`, all virtual chunks, as the title lays one
    /// out: the counts at +0 and +1, the chunks' `{source, destination,
    /// size}` from +16.
    fn map_of(sizes: &[u64]) -> Vec<u8> {
        map_of_kinds(sizes, &[])
    }

    /// A resource map of `virtuals` (the CPU's chunks) then `physicals`
    /// (the GPU's).
    fn map_of_kinds(virtuals: &[u64], physicals: &[u64]) -> Vec<u8> {
        let sizes: Vec<u64> = virtuals.iter().chain(physicals).copied().collect();
        let mut map = vec![0u8; 16 + 24 * sizes.len()];
        map[0] = virtuals.len() as u8;
        map[1] = physicals.len() as u8;
        for (i, size) in sizes.iter().enumerate() {
            map[16 + 24 * i + 16..16 + 24 * i + 24].copy_from_slice(&size.to_le_bytes());
        }
        map
    }

    /// In the streaming pause, a map whose estimate is lent for, of which a
    /// small chunk makes a new small page (the title's count up 64 KiB) and
    /// a later chunk finds no room in the arena, is refused with nothing
    /// handed out, and nothing lent either: the budget, the count and the
    /// loans are where they were before the map. Then the arena has room
    /// again for that later chunk alone, which is lent for and stays lent.
    #[test]
    fn a_map_refused_after_its_loan_gives_the_loan_back() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let _serial = title_of_statics(2000 * MIB, 2000 * MIB);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        // An arena of two pages: the small page takes the first, and a block
        // of two pages then finds no room.
        // SAFETY: a new reservation, the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0, "the test's arena was reserved");
        *state() = Some(State::new(base, 2));

        let mut map = map_of(&[4096, 2 * PAGE as u64]);
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(!unsafe { alloc_map(map.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 2000 * MIB, "the small page went back with the map");
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB, "the map's loan went back with it");
        assert_eq!(LOANS.load(Relaxed), 0);
        assert!(state().as_ref().is_some_and(|s| s.small.is_empty() && s.blocks.is_empty()));

        // The block alone fits the arena now: lent for, handed out, kept.
        let mut map = map_of(&[2 * PAGE as u64]);
        // SAFETY: as above.
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 2000 * MIB + 2 * PAGE as u64);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2064 * MIB + 2 * PAGE as u64);
        assert_eq!(LOANS.load(Relaxed), 1);
        // SAFETY: as above.
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 2000 * MIB);

        *state() = None;
        // SAFETY: the test's reservation; nothing in it is handed out now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// The review's case (#2216) end to end, with pages of the CPU in the
    /// use: a budget of three pages with two of them held by a CPU chunk,
    /// and a card with room for one more page. A GPU chunk of two pages
    /// fits the budget and the room (four pages) but not the use and the
    /// room (three): refused, with nothing lent and the CPU's pages kept.
    /// In a pause with room for two pages it is lent for.
    #[test]
    fn a_loan_grows_the_pool_by_the_cards_room_past_its_use_not_its_budget() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let _serial = title_of_statics(0, 3 * page);
        // SAFETY: a new reservation, the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0, "the test's arena was reserved");
        *state() = Some(State::new(base, 4));

        // Out of the pause, two pages of the CPU under the budget of three.
        let mut cpu = map_of_kinds(&[2 * page], &[]);
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(unsafe { alloc_map(cpu.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 2 * page);

        // In the pause, room for one page: two of the GPU's are refused.
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(page));
        let mut gpu = map_of_kinds(&[], &[2 * page]);
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(gpu.as_mut_ptr()) });
        assert_eq!(TEST_BUDGET.load(Relaxed), 3 * page, "nothing was lent past the use and the room");
        assert_eq!(TEST_USED.load(Relaxed), 2 * page, "the CPU's pages are kept");
        assert_eq!(LOANS.load(Relaxed), 0);

        // A ceiling never rises within a pause: the next pause, with room
        // for two pages, lends for it, up to the use and the room.
        T_PAUSE.store(0, Relaxed);
        Locked::take().settle();
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(2 * page));
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 4 * page);
        assert_eq!(TEST_BUDGET.load(Relaxed), 4 * page);
        assert_eq!(LOANS.load(Relaxed), 1);

        // SAFETY: as above, each map handed out once.
        unsafe {
            free_map(gpu.as_mut_ptr());
            free_map(cpu.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        *state() = None;
        // SAFETY: the test's reservation; nothing in it is handed out now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// Over a long pause the card's room can fall as its other memory
    /// grows: a new look lowers the ceiling and a budget lent past it comes
    /// back to it, never under the use; a look with more room does not raise
    /// it again within the pause.
    #[test]
    fn the_pause_ceiling_follows_a_falling_card_room_and_never_rises() {
        let _serial = title_of_statics(2000 * MIB, 2000 * MIB);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(400 * MIB));
        let t = Locked::take();
        assert!(t.lend(100 * MIB));
        assert_eq!(CEILING.load(Relaxed), 2400 * MIB);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2164 * MIB);
        TEST_USED.store(2100 * MIB, Relaxed);

        // The card's other memory took the room: back to the use.
        crate::cardmem::set_room(Some(0));
        t.settle();
        assert_eq!(CEILING.load(Relaxed), 2100 * MIB);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2100 * MIB);
        // Room again: the ceiling stays where it fell in this pause.
        crate::cardmem::set_room(Some(1000 * MIB));
        assert!(!t.lend(64 * MIB));
        assert_eq!(CEILING.load(Relaxed), 2100 * MIB);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2100 * MIB);

        // Over: back down with the use, to the lowered budget.
        T_PAUSE.store(0, Relaxed);
        TEST_USED.store(1900 * MIB, Relaxed);
        t.settle();
        assert_eq!(CEILING.load(Relaxed), 0);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
    }

    /// With no figures of the card's memory, nothing is lent in the pause
    /// and nothing held: the lowered budget stands as before.
    #[test]
    fn with_no_figures_of_the_card_nothing_is_lent() {
        let _serial = title_of_statics(2000 * MIB, 2000 * MIB);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(None);
        let t = Locked::take();
        assert!(!t.lend(4 * MIB));
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
        assert_eq!(LOANS.load(Relaxed), 0);
        // Nor is the budget held under the lowered one.
        TEST_USED.store(1500 * MIB, Relaxed);
        t.settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
    }

    /// The review's case on 62316b7 (#2203): a budget of three pages with
    /// one held by a CPU chunk, and room on the card for one more page. A
    /// GPU chunk of two pages fits the lowered budget (three pages), but in
    /// the pause the budget stands at the use and the room (two pages), and
    /// it is refused with nothing lent and the CPU's page kept. Once the
    /// pause is over the budget is the lowered one again, and in a pause with
    /// room for two pages the chunk goes in under the budget, with no loan.
    #[test]
    fn in_the_pause_a_hand_out_under_the_budget_is_held_to_the_cards_room() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let _serial = title_of_statics(0, 3 * page);
        // SAFETY: a new reservation, the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0, "the test's arena was reserved");
        *state() = Some(State::new(base, 4));

        let mut cpu = map_of_kinds(&[page], &[]);
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(unsafe { alloc_map(cpu.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), page);

        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(page));
        let mut gpu = map_of_kinds(&[], &[2 * page]);
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(gpu.as_mut_ptr()) });
        assert_eq!(TEST_BUDGET.load(Relaxed), 2 * page, "the budget the title sees is the use and the room");
        assert_eq!(TEST_USED.load(Relaxed), page, "the CPU's page is kept");
        assert_eq!(LOANS.load(Relaxed), 0);

        T_PAUSE.store(0, Relaxed);
        Locked::take().settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 3 * page, "back to the lowered budget");
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(2 * page));
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 3 * page);
        assert_eq!(TEST_BUDGET.load(Relaxed), 3 * page);
        assert_eq!(LOANS.load(Relaxed), 0, "under the budget: no loan");

        // SAFETY: as above, each map handed out once.
        unsafe {
            free_map(gpu.as_mut_ptr());
            free_map(cpu.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        *state() = None;
        // SAFETY: the test's reservation; nothing in it is handed out now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn new_small_pages_leave_room_for_the_maps_blocks_and_need_a_whole_page() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let _serial = title_of_statics(0, 2 * page);
        // SAFETY: this test owns the reservation and all the maps below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        *state() = Some(State::new(base, 8));

        // The estimate shares one page between CPU and GPU slots. They
        // need separate pages, and the block is counted only on success.
        let mut mixed = map_of_kinds(&[page, 4096], &[4096]);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(2 * page));
        // SAFETY: complete, writable maps from map_of_kinds.
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2 * page);
        assert_eq!(LOANS.load(Relaxed), 0);
        assert!(state().as_ref().is_some_and(|s| s.blocks.is_empty() && s.small.is_empty() && s.counted == 0));

        // Start another pause with room for the actual third page.
        T_PAUSE.store(0, Relaxed);
        Locked::take().settle();
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(3 * page));
        // SAFETY: as above.
        assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 3 * page);
        assert_eq!(TEST_BUDGET.load(Relaxed), 3 * page);
        assert_eq!(LOANS.load(Relaxed), 1);
        // SAFETY: the successful map belongs to this test.
        unsafe { free_map(mixed.as_mut_ptr()) };
        T_PAUSE.store(0, Relaxed);
        Locked::take().settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 2 * page);

        // A non-page-aligned reservation leaves less than a whole second page.
        TEST_USED.store(page / 4, Relaxed);
        let mut split = map_of_kinds(&[4096], &[4096]);
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(split.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), page / 4);
        assert!(state().as_ref().is_some_and(|s| s.small.is_empty() && s.counted == 0));
        TEST_USED.store(0, Relaxed);
        // A 16-slot chunk and one block fit exactly, in either order.
        for sizes in [[61441, page], [page, 61441]] {
            let mut exact = map_of(&sizes);
            // SAFETY: this test owns both chunks and frees them once.
            unsafe {
                assert!(alloc_map(exact.as_mut_ptr()));
                assert_eq!(TEST_USED.load(Relaxed), 2 * page);
                free_map(exact.as_mut_ptr());
            }
            assert_eq!(TEST_USED.load(Relaxed), 0);
        }
        *state() = None;
        // SAFETY: no pages are still held in the test arena.
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    }

    /// The small pages' side of the same: in the pause with room for two
    /// more pages than the use (one, a CPU chunk's), a map of three chunks
    /// of 36 KiB passes its estimate (two pages, as if they shared them), but
    /// nine slots each do not share a page: the third needs a third new
    /// page, past the budget held at the use and the room. It is refused,
    /// nothing is lent, and the two pages already made go back with the map.
    #[test]
    fn in_the_pause_a_new_small_page_past_the_cards_room_is_refused_and_rolled_back() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let _serial = title_of_statics(0, 10 * page);
        // SAFETY: a new reservation, the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0, "the test's arena was reserved");
        *state() = Some(State::new(base, 8));

        let mut cpu = map_of_kinds(&[page], &[]);
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(unsafe { alloc_map(cpu.as_mut_ptr()) });
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(2 * page));

        let mut small = map_of(&[36 << 10, 36 << 10, 36 << 10]);
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(small.as_mut_ptr()) });
        assert_eq!(TEST_BUDGET.load(Relaxed), 3 * page, "held at the use and the room");
        assert_eq!(TEST_USED.load(Relaxed), page, "the small pages went back with the map");
        assert_eq!(LOANS.load(Relaxed), 0);
        assert!(state().as_ref().is_some_and(|s| s.small.is_empty()));

        // SAFETY: as above.
        unsafe { free_map(cpu.as_mut_ptr()) };
        *state() = None;
        // SAFETY: the test's reservation; nothing in it is handed out now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// Review on 487fafd (#2203): a new look lowers the pause's ceiling
    /// under a budget a loan raised, and before any settle a hand-out that
    /// fits under the new ceiling asks for a loan. The budget is held to the
    /// ceiling first: the hand-out fits there with no loan, and the budget
    /// the title sees is the ceiling, not the budget lent before. A hand-out
    /// past a ceiling lowered again is refused, the budget held to it all
    /// the same.
    #[test]
    fn a_loan_is_decided_with_the_budget_held_to_a_ceiling_a_new_look_lowered() {
        let _serial = title_of_statics(2000 * MIB, 2000 * MIB);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(400 * MIB));
        assert!(Locked::take().lend(100 * MIB));
        assert_eq!(TEST_BUDGET.load(Relaxed), 2164 * MIB);
        assert_eq!(LOANS.load(Relaxed), 1);

        // The card's room falls to 100 MB: a ceiling of 2100 MB, under the
        // budget of 2164 MB, and a hand-out of 64 MB fits under both.
        crate::cardmem::set_room(Some(100 * MIB));
        assert!(Locked::take().lend(64 * MIB));
        assert_eq!(CEILING.load(Relaxed), 2100 * MIB);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2100 * MIB, "held to the ceiling, not left at the budget lent");
        assert_eq!(LOANS.load(Relaxed), 1, "it fits under the ceiling: no loan");

        // Lower again, and a hand-out past it: refused, the budget held.
        crate::cardmem::set_room(Some(50 * MIB));
        assert!(!Locked::take().lend(64 * MIB));
        assert_eq!(CEILING.load(Relaxed), 2050 * MIB);
        assert_eq!(TEST_BUDGET.load(Relaxed), 2050 * MIB);
        assert_eq!(LOANS.load(Relaxed), 1);
    }

    /// The same end to end: a look that takes the card's room comes between
    /// a map's settle and its loan. The loan is decided by it, and the map,
    /// which does not fit, is refused with the budget held to its ceiling,
    /// not left over it for the title's own reservations until the next
    /// hand-out or release. The same where the pause itself begins between
    /// them.
    #[test]
    fn a_look_between_a_maps_settle_and_its_loan_holds_the_budget_it_leaves() {
        let _serial = title_of_statics(1500 * MIB, 2000 * MIB);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        // A map of 600 MB: past the budget, and refused before the arena is
        // asked, so there is none.
        let mut map = map_of(&[600 * MIB]);
        at_next_lend(|| crate::cardmem::set_room(Some(0)));
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(!unsafe { alloc_map(map.as_mut_ptr()) });
        assert!(!unarm_lend(), "the look came as the loan started");
        assert_eq!(CEILING.load(Relaxed), 1500 * MIB, "no room on the card: the use");
        assert_eq!(TEST_BUDGET.load(Relaxed), 1500 * MIB, "the budget the title sees is held to it");
        assert_eq!(TEST_USED.load(Relaxed), 1500 * MIB);
        assert_eq!(LOANS.load(Relaxed), 0);

        // The pause is over, and begins again between the settle and the
        // loan, with room on the card for 300 MB: the map is refused, and the
        // budget held to 1800 MB.
        T_PAUSE.store(0, Relaxed);
        crate::cardmem::set_room(Some(4096 * MIB));
        Locked::take().settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 2000 * MIB);
        at_next_lend(|| {
            T_PAUSE.store(STREAMING_PAUSE, Relaxed);
            crate::cardmem::set_room(Some(300 * MIB));
        });
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(map.as_mut_ptr()) });
        assert!(!unarm_lend(), "the pause began as the loan started");
        assert_eq!(CEILING.load(Relaxed), 1800 * MIB);
        assert_eq!(TEST_BUDGET.load(Relaxed), 1800 * MIB);
        assert_eq!(LOANS.load(Relaxed), 0);
    }

    /// Second pass on 8b8fe71 (#2203): a look that takes the card's room
    /// while a map's chunks are handed out. A map is one hand-out, admitted
    /// whole as it starts, so its blocks are not asked about again: it goes
    /// in, and the use stands past what the look left by the map's own size
    /// at most (here all of it: three blocks of two pages, lent for). The
    /// map's last settle takes the look: the budget is held at the use, and
    /// the next hand-out is refused.
    #[test]
    fn a_look_during_a_map_leaves_it_its_blocks_and_holds_the_next_hand_out() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let _serial = title_of_statics(0, 4 * page);
        // SAFETY: a new reservation, the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 16 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0, "the test's arena was reserved");
        *state() = Some(State::new(base, 16));
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(8 * page));

        // Six pages, past the budget of four: lent for, up to the ceiling of
        // eight; the look comes as the second block is handed out.
        let mut map = map_of(&[2 * page, 2 * page, 2 * page]);
        at_next_chunk(1, || crate::cardmem::set_room(Some(0)));
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        assert!(!unarm_chunk(), "the look came as the second block was handed out");
        assert_eq!(LOANS.load(Relaxed), 1);
        assert_eq!(TEST_USED.load(Relaxed), 6 * page, "the map went in whole");
        assert_eq!(CEILING.load(Relaxed), 6 * page, "no room left by the look: the ceiling stands at the use");
        assert_eq!(TEST_BUDGET.load(Relaxed), 6 * page, "held at the use as the map ended");

        let mut next = map_of(&[page]);
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(next.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 6 * page);
        assert_eq!(LOANS.load(Relaxed), 1);

        // SAFETY: as above.
        unsafe { free_map(map.as_mut_ptr()) };
        *state() = None;
        // SAFETY: the test's reservation; nothing in it is handed out now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// The small pages' side of the same: a new small page that finds the
    /// budget reached asks again, against the ceiling as it is then. With
    /// room for a third page, a map of three chunks of 36 KiB (an estimate of
    /// two pages, three new pages in fact) goes in with a loan for its third
    /// page. In a new pause with the same room, a look that takes it all as
    /// the last chunk is handed out lowers the ceiling to the use: the third
    /// page is refused, and the map with it.
    #[test]
    fn a_new_small_page_after_a_look_during_a_map_asks_again_and_is_refused_past_it() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let _serial = title_of_statics(0, 2 * page);
        // SAFETY: a new reservation, the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0, "the test's arena was reserved");
        *state() = Some(State::new(base, 8));
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(3 * page));

        let mut map = map_of(&[36 << 10, 36 << 10, 36 << 10]);
        // SAFETY: a map of the title's shape, the test's own for the call.
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 3 * page);
        assert_eq!(LOANS.load(Relaxed), 1, "lent for the third page");
        // SAFETY: as above.
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);

        T_PAUSE.store(0, Relaxed);
        Locked::take().settle();
        assert_eq!(TEST_BUDGET.load(Relaxed), 2 * page);
        T_PAUSE.store(STREAMING_PAUSE, Relaxed);
        crate::cardmem::set_room(Some(3 * page));
        at_next_chunk(2, || crate::cardmem::set_room(Some(0)));
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(map.as_mut_ptr()) });
        assert!(!unarm_chunk(), "the look came as the last chunk was handed out");
        assert_eq!(TEST_USED.load(Relaxed), 0, "the two pages made went back with the map");
        assert_eq!(LOANS.load(Relaxed), 1, "nothing lent for it");
        assert_eq!(CEILING.load(Relaxed), 2 * page, "the use as the third page asked, with no room");
        assert_eq!(TEST_BUDGET.load(Relaxed), 2 * page);
        assert!(state().as_ref().is_some_and(|s| s.small.is_empty()));

        *state() = None;
        // SAFETY: the test's reservation; nothing in it is handed out now.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// A small generator for the walk below: xorshift64*, from a seed other
    /// than 0.
    struct Walk(u64);

    impl Walk {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// A chunk's size: one for slots, or one for a block of up to four
        /// pages.
        fn chunk(&mut self) -> u64 {
            let page = PAGE as u64;
            if self.below(2) == 0 { 1 + self.below(BIG - 1) } else { (1 + self.below(4)) * page - self.below(page / 2) }
        }
    }

    /// The pause and the card's room against whatever comes between (review
    /// on #2203): a walk of maps handed out and released, the title's own
    /// reservations from the pool and their release, looks at the card (with
    /// figures or none), and the pause held and let go, some of them as a
    /// loan starts, between a map's settle and its loan. After every
    /// hand-out and release:
    /// - in the pause, with figures, the budget the title sees stands at
    ///   most at the ceiling or the use, and the ceiling at most at the use
    ///   and the room of the last look (the most the pool held since that
    ///   look, any settle that read it saw no more), at most the title's own
    ///   budget; it never rises within a pause;
    /// - out of it, the budget is the lowered one, or steps back to it with
    ///   the use;
    /// - nothing is lent while the pause is not held, nor with no figures;
    /// - a budget a hand-out or a release lowers is never under the use;
    /// - the title's count is what the maps and its own reservations hold,
    ///   and a refused map leaves it, and the loans, as they were.
    #[test]
    fn the_budget_keeps_to_the_pause_and_the_cards_room_whatever_comes_between() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let page = PAGE as u64;
        let up = |b: u64| b.saturating_add(0xFFFF) & !0xFFFF;
        let (start, lowered, own) = (1900 * MIB, 2000 * MIB, 3977 * MIB);
        // What the walks went through: loans, refused maps, budgets held
        // under the lowered one, budgets stepping back after a pause, and
        // looks and pauses that came as a loan started.
        let (mut lent, mut refused, mut held, mut stepping, mut between_looks, mut between_pauses) = (0, 0, 0, 0, 0, 0);
        for seed in [1u64, 2, 3, 1523, 2203, 2216, 0x5EED, 0xC0FFEE] {
            let _serial = title_of_statics(start, lowered);
            // SAFETY: a new reservation, the test's own.
            let base = unsafe { VirtualAlloc(std::ptr::null(), 64 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0, "the test's arena was reserved");
            *state() = Some(State::new(base, 64));
            let mut walk = Walk(seed);
            let mut maps: Vec<Vec<u8>> = Vec::new();
            // The title's own reservations: the use at the start is theirs.
            let mut reserved = start;
            // The room of the last look (`title_of_statics`' at first), the
            // most the pool held since it, the pause's runs (a new one at
            // each change), and the ceiling last seen in a run.
            let mut room = Some(4096 * MIB);
            let mut held_since_look = start;
            let mut run = 0u64;
            let mut last = (u64::MAX, 0u64);
            for step in 0..3000 {
                let (used0, budget0, loans0) = (TEST_USED.load(Relaxed), TEST_BUDGET.load(Relaxed), LOANS.load(Relaxed));
                let paused0 = T_PAUSE.load(Relaxed) & STREAMING_PAUSE != 0;
                let room0 = room;
                // A hand-out or a release ran: the title's count is checked
                // against what is handed out, and the budget against the
                // pause. `between`: something came as one of its loans began.
                let (mut hooked, mut between) = (false, false);
                let mut ok = true;
                match walk.below(16) {
                    0..=5 => {
                        let virtuals: Vec<u64> = (0..walk.below(4)).map(|_| walk.chunk()).collect();
                        let mut physicals: Vec<u64> = (0..walk.below(4)).map(|_| walk.chunk()).collect();
                        if virtuals.is_empty() && physicals.is_empty() {
                            physicals.push(walk.chunk());
                        }
                        // A settle while it runs sees the use with at most
                        // a new small page for each of its small chunks.
                        let small = virtuals.iter().chain(&physicals).filter(|&&s| s < BIG).count() as u64;
                        let mut map = map_of_kinds(&virtuals, &physicals);
                        let (mut look, mut toggle) = (None, false);
                        if walk.below(3) == 0 {
                            if walk.below(2) == 0 {
                                look = Some(if walk.below(8) == 0 { None } else { Some(walk.below(700) * MIB) });
                            }
                            toggle = look.is_none() || walk.below(3) == 0;
                            at_next_lend(move || {
                                if let Some(r) = look {
                                    crate::cardmem::set_room(r);
                                }
                                if toggle {
                                    T_PAUSE.fetch_xor(STREAMING_PAUSE, Relaxed);
                                }
                            });
                            between = !unarm_lend_after(|| {
                                // SAFETY: a map of the title's shape, the test's own for the call.
                                ok = unsafe { alloc_map(map.as_mut_ptr()) };
                            });
                        } else {
                            // SAFETY: as above.
                            ok = unsafe { alloc_map(map.as_mut_ptr()) };
                        }
                        if between {
                            if let Some(r) = look {
                                room = r;
                                held_since_look = used0 + small * page;
                                between_looks += 1;
                            }
                            if toggle {
                                run += 1;
                                between_pauses += 1;
                            }
                        }
                        held_since_look = held_since_look.max(used0 + small * page);
                        if ok {
                            maps.push(map);
                        } else {
                            refused += 1;
                            let at = format!("seed {seed} step {step}: a refused map");
                            assert_eq!(TEST_USED.load(Relaxed), used0, "{at} gave back all it was handed");
                            assert_eq!(LOANS.load(Relaxed), loans0, "{at} gave back its loans");
                        }
                        hooked = true;
                    }
                    6..=8 => {
                        if !maps.is_empty() {
                            let mut map = maps.swap_remove(walk.below(maps.len() as u64) as usize);
                            // SAFETY: a map handed out above, once.
                            unsafe { free_map(map.as_mut_ptr()) };
                            hooked = true;
                        }
                    }
                    9 | 10 => {
                        // The title's own reservation, as `xmem_pool_reserve_q`
                        // makes it: refused past the budget.
                        let ask = (1 + walk.below(640)) * page;
                        let (u, b) = (TEST_USED.load(Relaxed), TEST_BUDGET.load(Relaxed));
                        if u + ask > b {
                            TEST_STARVED.store(1, Relaxed);
                        } else {
                            TEST_USED.store(u + ask, Relaxed);
                            reserved += ask;
                        }
                    }
                    11 => {
                        let back = walk.below(reserved.min(640 * page) / page + 1) * page;
                        TEST_USED.fetch_sub(back, Relaxed);
                        reserved -= back;
                    }
                    12 | 13 => {
                        room = if walk.below(8) == 0 { None } else { Some(walk.below(700) * MIB) };
                        crate::cardmem::set_room(room);
                        held_since_look = TEST_USED.load(Relaxed);
                    }
                    _ => {
                        T_PAUSE.fetch_xor(STREAMING_PAUSE, Relaxed);
                        if walk.below(4) == 0 {
                            // The other kind of pause, which lends nothing.
                            T_PAUSE.fetch_xor(1, Relaxed);
                        }
                        run += 1;
                    }
                }
                held_since_look = held_since_look.max(TEST_USED.load(Relaxed));
                if !hooked {
                    continue;
                }
                let (used, budget, ceiling, loans) =
                    (TEST_USED.load(Relaxed), TEST_BUDGET.load(Relaxed), CEILING.load(Relaxed), LOANS.load(Relaxed));
                let paused = T_PAUSE.load(Relaxed) & STREAMING_PAUSE != 0;
                let at = format!("seed {seed} step {step}: used {used:#x} budget {budget:#x} ceiling {ceiling:#x}");
                let counted = state().as_ref().map_or(0, |s| s.counted);
                assert_eq!(used, reserved + counted, "{at}: the title's count is what is held");
                assert!(budget <= own.max(up(used)), "{at}: past the title's own budget");
                if budget < budget0 {
                    assert!(budget >= up(used.min(used0)), "{at}: lowered under the use");
                }
                if loans > loans0 {
                    lent += 1;
                }
                if !between && !(paused0 && paused) {
                    assert_eq!(loans, loans0, "{at}: lent out of the pause");
                }
                if !between && room0.is_none() {
                    assert_eq!(loans, loans0, "{at}: lent with no figures");
                }
                if paused {
                    let Some(r) = room else { continue };
                    assert!(budget <= (ceiling & !0xFFFF).max(up(used)), "{at}: the budget over the ceiling");
                    let most = (own.min(held_since_look + r) & !0xFFFF).max(held_since_look);
                    assert!(ceiling != 0 && ceiling <= most, "{at}: the ceiling past the use and the room ({most:#x})");
                    if last.0 == run {
                        assert!(ceiling <= last.1, "{at}: the ceiling rose within a pause");
                    }
                    last = (run, ceiling);
                    held += u64::from(budget < lowered);
                } else {
                    assert_eq!(ceiling, 0, "{at}: a ceiling out of the pause");
                    assert!(budget == lowered || (budget > lowered && budget <= up(used)), "{at}: out of the pause");
                    stepping += u64::from(budget > lowered);
                }
            }
            for mut map in maps {
                // SAFETY: the maps handed out above, each once.
                unsafe { free_map(map.as_mut_ptr()) };
            }
            assert_eq!(TEST_USED.load(Relaxed), reserved, "seed {seed}: all the maps gave back what they held");
            assert!(state().as_ref().is_some_and(|s| s.counted == 0 && s.blocks.is_empty() && s.small.is_empty()));
            *state() = None;
            // SAFETY: the test's reservation; nothing in it is handed out now.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        }
        // The walks went through what they are for.
        for (n, what) in [
            (lent, "loans"),
            (refused, "refused maps"),
            (held, "budgets held under the lowered one"),
            (stepping, "budgets stepping back"),
            (between_looks, "looks between a settle and a loan"),
            (between_pauses, "pauses changed between a settle and a loan"),
        ] {
            assert!(n > 0, "no {what} in the walks");
        }
    }

    /// Runs `f`, then takes back what no loan in it ran ([`at_next_lend`]);
    /// whether there was any.
    fn unarm_lend_after(f: impl FnOnce()) -> bool {
        f();
        unarm_lend()
    }

    fn free_map_of(virtuals: &[(usize, u64)]) -> Vec<u8> {
        let mut map = vec![0u8; 16 + 24 * virtuals.len()];
        map[0] = virtuals.len() as u8;
        map[1] = 0;
        for (i, &(dest, size)) in virtuals.iter().enumerate() {
            map[16 + 24 * i + 8..16 + 24 * i + 16].copy_from_slice(&(dest as u64).to_le_bytes());
            map[16 + 24 * i + 16..16 + 24 * i + 24].copy_from_slice(&size.to_le_bytes());
        }
        map
    }

    #[test]
    fn rounding_orders_and_slots_do_not_wrap_on_extreme_sizes() {
        assert_eq!(round64k_checked(0), Some(0));
        assert_eq!(round64k_checked(1), Some(PAGE as u64));
        assert_eq!(round64k_checked(PAGE as u64), Some(PAGE as u64));
        assert_eq!(round64k_checked(PAGE as u64 + 1), Some(2 * PAGE as u64));
        assert_eq!(round64k_checked(u64::MAX - 0xFFFF), Some(u64::MAX - 0xFFFF));
        assert_eq!(round64k_checked(u64::MAX - 0xFFFE), None);
        assert_eq!(round64k_checked(u64::MAX), None);

        assert_eq!(round64k(0), 0);
        assert_eq!(round64k(u64::MAX - 0xFFFE), u64::MAX & !0xFFFF);
        assert_eq!(round64k(u64::MAX), u64::MAX & !0xFFFF);

        assert_eq!(order_for(0), 0);
        assert_eq!(order_for(1), 0);
        assert_eq!(order_for(PAGE as u64), 0);
        assert_eq!(order_for(PAGE as u64 + 1), 1);
        assert_eq!(order_for((PAGE as u64) << MAX_ORDER), MAX_ORDER);
        assert_eq!(order_for(((PAGE as u64) << MAX_ORDER) + 1), MAX_ORDER + 1);
        assert_eq!(order_for(u64::MAX), MAX_ORDER + 1);

        assert_eq!(slots_for(0), 1);
        assert_eq!(slots_for(SLOT as u64), 1);
        assert_eq!(slots_for(SLOT as u64 + 1), 2);
        assert_eq!(slots_for(61441), 16);
        assert_eq!(slots_for(u64::MAX), 16);
    }

    #[test]
    fn buddy_and_state_reject_invalid_orders_and_zero_byte_blocks() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut buddy = Buddy::new(8);
        assert_eq!(buddy.take(MAX_ORDER + 1), None);
        buddy.give(0, MAX_ORDER + 1);
        assert_eq!(buddy.take(0), Some(0));

        let mut st = State::new(0x1_0000, 8);
        assert_eq!(st.block(0, Kind::Cpu), None);
        assert_eq!(st.block(u64::MAX, Kind::Cpu), None);
        assert_eq!(st.block(((PAGE as u64) << MAX_ORDER) + 1, Kind::Cpu), None);
        assert!(st.blocks.is_empty());
        assert_eq!(st.buddy.take(3), Some(0));
    }

    #[test]
    fn small_page_budget_gate_refuses_partial_headroom_and_saturates_counts() {
        struct ResetLowered;
        impl Drop for ResetLowered {
            fn drop(&mut self) {
                LOWERED.store(0, Relaxed);
            }
        }

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, 2 * PAGE as u64);
        let _reset_lowered = ResetLowered;
        reset_refusal_spin();

        let mut small_a = single_virtual_map(SLOT as u64);
        let mut gpu_small = single_physical_map(SLOT as u64);

        // SAFETY: valid single-chunk maps for the duration of each call.
        assert!(unsafe { alloc_map(small_a.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);

        // At budget minus 32 KiB, `State::slots` reuses an existing small page
        // without changing `used`, while allocating a new small page is refused.
        let near_cap = 2 * PAGE as u64 - PAGE as u64 / 2;
        TEST_USED.store(near_cap, Relaxed);
        {
            let t = Locked::take();
            let mut g = state();
            let st = g.as_mut().expect("test arena open");
            let reused = st.slots(&t, 1, false, 0).expect("existing CPU small page should be reused");
            assert_eq!(TEST_USED.load(Relaxed), near_cap);
            assert_eq!(st.slots(&t, 1, true, 0), None);
            assert_eq!(TEST_USED.load(Relaxed), near_cap);
            st.unslot(&t, reused, 1, "test slot reuse cleanup");
            assert_eq!(TEST_USED.load(Relaxed), near_cap);
        }
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(gpu_small.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), near_cap);

        // Above budget must also refuse a new small page.
        TEST_USED.store(3 * PAGE as u64, Relaxed);
        // SAFETY: as above.
        assert!(!unsafe { alloc_map(gpu_small.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 3 * PAGE as u64);

        // Positive control: exact 64 KiB remaining admits the new small page.
        TEST_USED.store(PAGE as u64, Relaxed);
        // SAFETY: as above.
        assert!(unsafe { alloc_map(gpu_small.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 2 * PAGE as u64);

        // Emptying a small page or freeing a block below 64 KiB saturates `used` at 0.
        TEST_USED.store(PAGE as u64 / 2, Relaxed);
        // SAFETY: `small_a` holds a live slot in the CPU small page.
        unsafe { free_map(small_a.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        // SAFETY: `gpu_small` is live.
        unsafe { free_map(gpu_small.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);

        let mut block = single_virtual_map(PAGE as u64);
        // SAFETY: valid 1-page block map.
        assert!(unsafe { alloc_map(block.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        TEST_USED.store(PAGE as u64 / 2, Relaxed);
        // SAFETY: `block` is live.
        unsafe { free_map(block.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);

        // Near u64::MAX, `State::slots` refuses instead of overflowing `used + PAGE`
        // in both unlowered and lowered modes.
        TEST_BUDGET.store(u64::MAX, Relaxed);
        TEST_USED.store(u64::MAX - PAGE as u64 / 2, Relaxed);
        {
            let t = Locked::take();
            let mut g = state();
            let st = g.as_mut().expect("test arena open");
            assert_eq!(st.slots(&t, 1, true, 0), None);
            assert_eq!(TEST_USED.load(Relaxed), u64::MAX - PAGE as u64 / 2);
            LOWERED.store(u64::MAX, Relaxed);
            assert_eq!(st.slots(&t, 1, true, 0), None);
            assert_eq!(TEST_USED.load(Relaxed), u64::MAX - PAGE as u64 / 2);
        }

        reset_refusal_spin();
        assert_eq!(BREACHES.load(Relaxed), breaches_before);
    }

    #[test]
    fn unlowered_small_page_budget_counts_uncommitted_blocks() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, 2 * PAGE as u64);
        reset_refusal_spin();

        // The estimate is exactly 128 KiB: one 64 KiB block and two small
        // chunks whose slots round to one page. In reality CPU and GPU small
        // chunks need separate pages, so the second page must be refused.
        let mut map = map_of_kinds(&[PAGE as u64, SLOT as u64], &[SLOT as u64]);
        // SAFETY: map is live for the duration of the call.
        assert!(!unsafe { alloc_map(map.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 0, "the partial map is rolled back");
        assert_eq!(TEST_BUDGET.load(Relaxed), 2 * PAGE as u64, "unlowered budget is not lent");
        assert_eq!(TEST_STARVED.load(Relaxed), 0, "an unlowered budget is not starved");

        // Positive control: the same mixed map must succeed when the budget
        // covers its actual charge (one block plus separate CPU and GPU pages).
        drop(_arena);
        let _arena = TestArena::open(4, 3 * PAGE as u64);
        reset_refusal_spin();
        let mut fitting_map = map_of_kinds(&[PAGE as u64, SLOT as u64], &[SLOT as u64]);
        // SAFETY: fitting_map is live for the duration of the call.
        assert!(unsafe { alloc_map(fitting_map.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), (3 * PAGE) as u64);
        assert_eq!(TEST_BUDGET.load(Relaxed), 3 * PAGE as u64, "unlowered budget is not lent");
        // SAFETY: fitting_map was successfully allocated above.
        unsafe { free_map(fitting_map.as_mut_ptr()) };
        assert_eq!(
            TEST_USED.load(Relaxed),
            0,
            "freeing the positive control returns all charged pages"
        );
        assert_eq!(BREACHES.load(Relaxed), breaches_before);
    }

    #[test]
    fn alloc_map_rejects_overflowing_chunk_estimates_without_wrapping() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, 2 * PAGE as u64);
        reset_refusal_spin();

        let mut max_chunk = single_virtual_map(u64::MAX);
        // SAFETY: valid 1-chunk map with overflowing size.
        assert!(!unsafe { alloc_map(max_chunk.as_mut_ptr()) });
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 1);
        assert_eq!(TEST_STARVED.load(Relaxed), 0);

        let mut sum_overflow = map_of(&[0x8000_0000_0001_0000, 0x8000_0000_0000_0000]);
        // SAFETY: valid 2-chunk map whose block sum overflows u64.
        assert!(!unsafe { alloc_map(sum_overflow.as_mut_ptr()) });
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 2);
        assert_eq!(TEST_STARVED.load(Relaxed), 0);

        let mut total_overflow = map_of(&[0xFFFF_FFFF_FFFF_0000, SLOT as u64]);
        // SAFETY: valid 2-chunk map whose block + small total overflows u64.
        assert!(!unsafe { alloc_map(total_overflow.as_mut_ptr()) });
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 3);
        assert_eq!(TEST_STARVED.load(Relaxed), 0);

        // When `used + total` overflows u64, the budget check refuses and marks starved
        // instead of wrapping below `budget`.
        TEST_USED.store(PAGE as u64, Relaxed);
        TEST_BUDGET.store(2 * PAGE as u64, Relaxed);
        let mut huge_chunk = single_virtual_map(0xFFFF_FFFF_FFFF_0000);
        // SAFETY: valid 1-chunk map.
        assert!(!unsafe { alloc_map(huge_chunk.as_mut_ptr()) });
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 3);
        assert_eq!(TEST_STARVED.load(Relaxed), 1);

        // Positive control: a valid map succeeds once headroom exists.
        TEST_USED.store(0, Relaxed);
        TEST_STARVED.store(0, Relaxed);
        let mut ok_map = single_virtual_map(PAGE as u64);
        // SAFETY: valid 1-page map.
        assert!(unsafe { alloc_map(ok_map.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
        // SAFETY: `ok_map` is live.
        unsafe { free_map(ok_map.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        reset_refusal_spin();
    }

    #[test]
    fn free_map_and_page_of_reject_overflowing_sizes_and_high_addresses() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, 4 * PAGE as u64);

        let mut map_block = single_virtual_map(PAGE as u64);
        let mut map_small = single_virtual_map(SLOT as u64);
        // SAFETY: valid 1-chunk maps.
        assert!(unsafe { alloc_map(map_block.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(map_small.as_mut_ptr()) });
        assert_eq!(TEST_USED.load(Relaxed), 2 * PAGE as u64);

        let block_addr = map_dest(&map_block);
        let small_addr = map_dest(&map_small);

        let mut bad_size = free_map_of(&[(block_addr, u64::MAX)]);
        // SAFETY: valid map buffer for testing rejected free.
        unsafe { free_map(bad_size.as_mut_ptr()) };
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 1);
        assert_eq!(TEST_USED.load(Relaxed), 2 * PAGE as u64);
        assert_eq!(state().as_ref().expect("arena open").blocks.len(), 1);

        let high_addr = small_addr.checked_add(1usize << 48).expect("64-bit address fits +2^48");
        assert_eq!(state().as_ref().expect("arena open").page_of(high_addr), None);
        let mut bad_addr = free_map_of(&[(high_addr, SLOT as u64)]);
        // SAFETY: valid map buffer for testing rejected high-address free.
        unsafe { free_map(bad_addr.as_mut_ptr()) };
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 2);
        assert_eq!(TEST_USED.load(Relaxed), 2 * PAGE as u64);
        assert_eq!(state().as_ref().expect("arena open").small.len(), 1);

        // Positive control: the live allocations free cleanly.
        // SAFETY: both maps are still live.
        unsafe {
            free_map(map_block.as_mut_ptr());
            free_map(map_small.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 2);
        assert!(state().as_ref().is_some_and(|s| s.blocks.is_empty() && s.small.is_empty()));
    }

    #[test]
    fn trim_rejects_overflowing_sizes_addresses_and_oversized_kept() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let breaches_before = BREACHES.load(Relaxed);
        let _arena = TestArena::open(4, 4 * PAGE as u64);

        let mut block_a = single_virtual_map(PAGE as u64);
        let mut block_b = single_virtual_map(PAGE as u64);
        // SAFETY: valid 1-page block maps.
        assert!(unsafe { alloc_map(block_a.as_mut_ptr()) });
        // SAFETY: as above.
        assert!(unsafe { alloc_map(block_b.as_mut_ptr()) });
        let addr_a = map_dest(&block_a);

        {
            let t = Locked::take();
            let mut g = state();
            let st = g.as_mut().expect("arena open");

            trim(st, &t, addr_a, u64::MAX, 1);
            assert_eq!(BREACHES.load(Relaxed), breaches_before + 1);
            assert_eq!(st.blocks.len(), 2);
            assert!(st.small.is_empty());

            trim(st, &t, addr_a, PAGE as u64, 17);
            assert_eq!(BREACHES.load(Relaxed), breaches_before + 2);
            assert_eq!(st.blocks.len(), 2);
            assert!(st.small.is_empty());

            trim(st, &t, usize::MAX - 100, (2 * SLOT) as u64, 1);
            assert_eq!(BREACHES.load(Relaxed), breaches_before + 4);
            assert_eq!(st.blocks.len(), 2);
            assert!(st.small.is_empty());

            // Positive control: valid 8-slot trim converts `block_a` to a small page.
            trim(st, &t, addr_a, PAGE as u64, 8);
            assert_eq!(BREACHES.load(Relaxed), breaches_before + 4);
            assert_eq!(st.blocks.len(), 1);
            assert_eq!(st.small.len(), 1);
            st.unslot(&t, addr_a, 8, "test cleanup");
        }

        // SAFETY: `block_b` is live.
        unsafe { free_map(block_b.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 0);
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 4);
    }

    #[test]
    fn open_and_arena_queries_reject_invalid_and_overflowing_ranges() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};

        struct ArenaGuard(Option<usize>);
        impl Drop for ArenaGuard {
            fn drop(&mut self) {
                clear_arena();
                if let Some(base) = self.0.take() {
                    // SAFETY: `base` was reserved with `VirtualAlloc(..., MEM_RESERVE, ...)`.
                    let ok = unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
                    assert_ne!(ok, 0, "VirtualFree release failed");
                }
            }
        }

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = ArenaGuard(None);
        ASKED.store(0, Relaxed);

        assert_eq!(arena_pages(0), None);
        assert_eq!(arena_pages(PAGE - 1), None);
        assert_eq!(arena_pages(PAGE), Some(1));
        assert_eq!(arena_pages(PAGE + 4096), Some(1));
        let too_many_pages = (u64::from(u32::MAX) + 1) * PAGE as u64;
        if let Ok(len) = usize::try_from(too_many_pages) {
            assert_eq!(arena_pages(len), None);
        }

        open(0x10_0000, 0);
        assert!(!meets_window(0x10_0000, 1));
        assert!(!in_arena(0x10_0000, 1));
        assert!(state().is_none());

        open(0x10_0000, PAGE - 1);
        assert!(!meets_window(0x10_0000, 1));
        assert!(!in_arena(0x10_0000, 1));
        assert!(state().is_none());

        let high = usize::MAX - PAGE + 1;
        open(high, 2 * PAGE);
        assert!(!meets_window(high as u64, 1));
        assert!(!in_arena(high, 1));
        assert!(state().is_none());

        // Guarded against overflowing `ARENA` / `RESERVED` bounds if ever populated.
        ARENA[0].store(high, Relaxed);
        ARENA[1].store(2 * PAGE, Ordering::Release);
        RESERVED.store(2 * PAGE, Ordering::Release);
        assert!(!meets_window((usize::MAX - 10) as u64, 1));
        assert!(!in_arena(usize::MAX - 10, 1));
        clear_arena();

        // Positive control: a valid non-page-multiple reservation exposes whole pages in
        // `in_arena` and full reservation in `meets_window`.
        let len = 2 * PAGE + 4096;
        // SAFETY: reserves `len` bytes of unbacked address space for this test.
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!ptr.is_null(), "VirtualAlloc reserve failed");
        let base = ptr as usize;
        guard.0 = Some(base);
        open(base, len);
        assert!(in_arena(base, 2 * PAGE));
        assert!(!in_arena(base, len));
        assert!(meets_window(base as u64 + 2 * PAGE as u64, 4096));
    }

    #[test]
    fn the_snapshot_follows_what_is_handed_out() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let arena = TestArena::open(4, 16 * PAGE as u64);
        assert!(arena_range().is_some());
        let s0 = snapshot().expect("arena open");
        assert_eq!(s0.handed_out, 0);
        assert_eq!(s0.resting_blocks, 0);

        let mut map = map_of(&[2 * PAGE as u64]);
        // SAFETY: valid test map.
        assert!(unsafe { alloc_map(map.as_mut_ptr()) });
        let s1 = snapshot().expect("arena open");
        assert_eq!(s1.handed_out, 2 * PAGE as u64);

        // SAFETY: live map.
        unsafe { free_map(map.as_mut_ptr()) };
        let s2 = snapshot().expect("arena open");
        assert_eq!(s2.handed_out, 0);

        drop(arena);
        assert!(snapshot().is_none(), "closed arena returns None");
        assert!(arena_range().is_none());
    }
}
