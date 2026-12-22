//! List calls that only write down their arguments (`LARP_DEFER_LISTS=1`);
//! what they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title's render workers spend most of their time inside our
//! translation of its list calls. An xperf at a heavy spot (12/07,
//! larp-r4-720p): six recording threads about 55% busy each, 72% of their
//! time inside larp and the driver below it, 28% in the title's own code;
//! the title's submitting thread hands them a phase of work and waits for
//! all of them (66% of its time), so the frame is that loop, while the rest
//! of a 36-thread processor sits idle. On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a
//! list of ours ([`Recording::back`]) the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), many
//! lists at a time. A submission waits until its lists are translated
//! (`crate::queue` takes the lists of ours in their place).
//!
//! The design is ReVictory's thin lists (`victory_gpu::list::thin`), made
//! for larp's lists without its line of submissions: the title's submitting
//! thread waits at its submission, and translates the list itself if no
//! thread of ours has begun it.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the console's card looks at when the list runs (descriptor heaps,
//! tables, constants, upload memory, indirect arguments) must stay as it is
//! until the list has run. What D3D12 reads at the call is copied at the
//! call: the arrays and structures passed, and the render target, depth and
//! clear views, whose slots may be written again right after. What the
//! title's thread told us just before the call (a table it filled,
//! `crate::tablefill::noted`; a root view's size, `crate::rootsize`) is
//! taken at the call. A rewrite of a global block's table, once a frame,
//! first waits until what was handed over before it is translated
//! ([`drain`]): the rewrite puts a null entry there for a moment.
//!
//! A method not written down here still works: its function reaches the
//! list through `with_state` / `host_list`, which wait until the stream so
//! far is translated and give it the list of ours ([`for_external`]).
//!
//! `LARP_DEFER_LISTS=auto`: lists are written down, and whether threads of
//! ours or the title's own translate them is tried and chosen while the
//! title runs ([`adapt`]).
//!
//! Translating threads: the logical processors less two, at most 8 (the
//! best of 4, 8, 16 and 32 at a heavy spot; more contend inside
//! translation).

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads (384:
/// the best of 128, 384, 1024 and 4096 at a heavy spot).
const CHUNK: usize = 384;

/// `LARP_DEFER_CHUNK=N` (off unless set; 32 to 4096): words per hand-over in place of
/// [`CHUNK`] (TimberPlay's diary took 192 on a 9950X3D). Read once.
fn chunk() -> usize {
    static WORDS: OnceLock<usize> = OnceLock::new();
    *WORDS.get_or_init(|| {
        std::env::var("LARP_DEFER_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (32..=4096).contains(n))
            .unwrap_or(CHUNK)
    })
}

/// Tests: 0 the switch as set, 1 off, 2 on (both are correct, so a test running beside
/// another that sets it sees no difference but speed).
#[cfg(test)]
static TEST_WAKE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `LARP_DEFER_WAKE=waiting` (off unless set): a translated chunk wakes waiters of its list
/// only when one sleeps there (TimberPlay's diary TQ: fewer wake-ups per submission). Read once.
fn wake_waiting_only() -> bool {
    #[cfg(test)]
    match TEST_WAKE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_DEFER_WAKE").is_ok_and(|v| v.trim() == "waiting"))
}

/// Whether the compute lists of the title's are kept whole, to be looked at before their host list
/// is made ([`classify`]; `crate::queues::native`). Without `LARP_DEFER_LISTS` the title's thread
/// translates them where it closes them.
pub(super) fn native_compute(kind: u32) -> bool {
    kind == 2 && crate::queues::native() && crate::host::late() && crate::host::host().is_some()
}

/// The most words a compute list is kept whole for (3 MiB); one longer is a direct list.
const WHOLE_MOST: usize = if cfg!(test) { 4 * CHUNK } else { 1024 * CHUNK };

/// Translating threads with a lock of their own of each table ([`LOCKS`]);
/// more share the last.
const MOST_THREADS: usize = 32;

/// Whether list calls are only written down (`LARP_DEFER_LISTS=1`, with a
/// host device).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_DEFER_LISTS").ok().map(|v| v.trim().to_ascii_lowercase());
        let auto = asked.as_deref() == Some("auto");
        // On by default since 21 Dec (SWITCH-CLEANUP-2): unset, `1` or `on`; `0` turns it off.
        if !(auto || matches!(asked.as_deref(), None | Some("1" | "on"))) {
            return false;
        }
        // Asked for but no host device yet: said, so a tester does not take a run without it
        // for one with it (jfm1894 on #3863; every caller today comes after the device).
        if crate::host::host().is_none() {
            if asked.is_some() {
                tracing::warn!(asked = asked.as_deref(), "LARP_DEFER_LISTS asked for before the host device was made: off for this run");
            }
            return false;
        }
        let _ = AUTO.set(auto);
        start();
        true
    })
}

mod adapt;

/// `LARP_DEFER_LISTS=auto` ([`adapt`]).
static AUTO: OnceLock<bool> = OnceLock::new();
/// Whether threads of ours translate what is handed over now (always with
/// `LARP_DEFER_LISTS=1`; as [`adapt`] decides with `auto`).
static DEFERRING: AtomicBool = AtomicBool::new(true);
static ADAPT: Mutex<Option<adapt::Adapt>> = Mutex::new(None);

fn deferring() -> bool {
    DEFERRING.load(Relaxed)
}

/// A frame the title presented (`crate::host`'s meter): with
/// `LARP_DEFER_LISTS=auto`, tells [`adapt`], which may switch who translates.
pub(crate) fn frame(now: std::time::Instant) {
    if !AUTO.get().copied().unwrap_or(false) {
        return;
    }
    let mut adapt = held(&ADAPT);
    let adapt = adapt.get_or_insert_with(|| {
        tracing::info!("deferred lists (auto): trying threads of ours and the title's own in turn");
        adapt::Adapt::new(now)
    });
    let verdict = adapt.frame(now, crate::draw::drawn());
    DEFERRING.store(adapt.defer(), Relaxed);
    if let Some(v) = verdict {
        tracing::info!(
            ours = v.defer,
            pairs = v.pairs,
            ours_better_in = v.wins,
            score_ours_over_titles = format_args!("{:.3}", v.ratio),
            "deferred lists (auto): {} translate for the next {} s",
            if v.defer { "threads of ours" } else { "the title's threads" },
            adapt::HOLD.as_secs(),
        );
    }
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a title list keeps: the recording being written and its words not
/// handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    /// Nothing is handed over before the close ([`native_compute`]), up to [`WHOLE_MOST`].
    whole: bool,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
    /// Blocks [`allocate_upload`] handed out while nothing was recorded (the
    /// list closed): kept until the next reset, as without the deferral.
    unrecorded: Vec<Vec<u8>>,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

/// Whether a list's words written down so far go to be translated now: not while it is kept whole
/// (`crate::queues::native`), until [`WHOLE_MOST`] of them.
fn hands_over(whole: bool, words: usize) -> bool {
    !whole || words >= WHOLE_MOST
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run
    /// any further (its calls are passed over).
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        let recording = Arc::new(Recording::new(kind));
        self.recording = Some(recording);
        self.whole = native_compute(kind);
        self.unrecorded.clear();
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    /// What is written down so far goes to be translated, unless the list is kept whole.
    fn hand_over(&mut self) {
        if hands_over(self.whole, self.words.len()) {
            self.hand_over_now();
        }
    }

    fn hand_over_now(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        self.whole = false;
        let fresh = held(&WORDS).take().unwrap_or_else(|| Vec::with_capacity(chunk() + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        recording.handed.fetch_add(1, Release);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if !schedule {
            // A thread (of ours, or the title's) is on it and takes this
            // chunk too, in order.
            return;
        }
        // Not deferring: translated here, at once, as without the deferral
        // ([`adapt`]). Not while this thread rewrites a global table: the
        // translation would wait for the rewrite it is inside.
        // (Compute lists kept whole without `LARP_DEFER_LISTS`: no threads of ours. Only with
        // `LARP_NATIVE_COMPUTE_QUEUE`: off, a chunk waits for its submission as before.)
        if (!deferring() || (!on() && crate::queues::native())) && !REWRITING.get() {
            recording.clone().run_guarded();
            return;
        }
        held(&READY).push_back(recording.clone());
        WORK.notify_one();
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        static ELIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ELIDE.get_or_init(|| std::env::var("LARP_THIN_EMPTY").as_deref() == Ok("1"))
            && !larp_tracy::ON && !crate::cardzones::times()
            && let Some(recording) = &self.recording
            && recording.handed.load(Acquire) == 0 && state_only(&self.words)
        {
            let mut inner = held(&recording.inner);
            if !inner.scheduled && inner.back == 0 && inner.chunks.is_empty() {
                inner.closed = true;
                recording.done.store(true, Release);
                drop(inner);
                recording.moved.notify_all();
                self.closed = true;
                self.words.clear();
                return;
            }
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over_now();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Pool> = Mutex::new(Pool::new());

/// The most bytes of streams [`WORDS`] keeps: a stream is usually made with
/// `chunk() + 256` words (5 KiB), so 1,024 of them are 5 MiB. Without a
/// ceiling in bytes, 1,024 streams grown to `16 * CHUNK` words would be kept
/// for good (48 MiB).
const POOL_BYTES: usize = 8 << 20;

/// Streams kept to use again, at most 1,024 and [`POOL_BYTES`].
struct Pool {
    streams: Vec<Vec<u64>>,
    bytes: usize,
}

impl Pool {
    const fn new() -> Self {
        Pool { streams: Vec::new(), bytes: 0 }
    }

    fn take(&mut self) -> Option<Vec<u64>> {
        let s = self.streams.pop()?;
        self.bytes -= s.capacity() * 8;
        Some(s)
    }

    /// Keeps `s` if it fits; else it is freed.
    fn keep(&mut self, mut s: Vec<u64>) {
        let bytes = s.capacity() * 8;
        if self.streams.len() < 1024 && s.capacity() <= 16 * CHUNK && self.bytes + bytes <= POOL_BYTES {
            s.clear();
            self.bytes += bytes;
            self.streams.push(s);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for s in streams {
        words.keep(s);
    }
}

/// Recordings with words to translate, waiting for a thread.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();


/// Lists of ours no recording uses: those whose host list is a direct list, and those whose
/// host list is a compute list (of a title list for a compute queue of the host's,
/// `crate::queues::async_compute`). A list's host side keeps the type it was made with.
static BACKS: [Mutex<Vec<usize>>; 2] = [Mutex::new(Vec::new()), Mutex::new(Vec::new())];

/// Which of [`BACKS`] a list of ours for a title list of `kind` is kept in; `compute`: its
/// recording fits a compute list ([`classify`]).
fn backs_of(kind: u32, compute: bool) -> &'static Mutex<Vec<usize>> {
    &BACKS[usize::from(compute || crate::queues::title_kind(kind) == crate::allocators::COMPUTE)]
}

/// A title list's calls, handed over in chunks, and the list of ours they
/// are made on.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    /// Told when chunks are translated and when it is done.
    moved: Condvar,
    abandoned: AtomicBool,
    /// Chunks handed over, and translated.
    handed: AtomicU64,
    translated: AtomicU64,
    /// A run of mesh prepasses held back, and the state it starts from ([`Held`]).
    held: Mutex<Held>,
    /// Threads asleep in [`Self::wait`] / [`Self::wait_brief`] (counted under `inner`), for
    /// `LARP_DEFER_WAKE=waiting`.
    waiters: AtomicU64,
    /// Tests only: a planted ordering break (two chunks swapped), which
    /// [`order_tests`] must catch.
    #[cfg(test)]
    planted_reorder: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// With [`native_compute`]: what the recording was found to be.
    route: Option<Route>,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            translated: AtomicU64::new(0),
            held: Mutex::default(),
            waiters: AtomicU64::new(0),
            #[cfg(test)]
            planted_reorder: AtomicBool::new(false),
        }
    }

    fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// The list of ours it went to (null: none yet).
    fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Takes it out of [`READY`] if no thread has taken it yet: the caller
    /// translates it ([`Self::run`]).
    fn claim(self: &Arc<Self>) -> bool {
        let mut ready = held(&READY);
        match ready.iter().position(|r| Arc::ptr_eq(r, self)) {
            Some(i) => {
                ready.remove(i);
                true
            }
            None => false,
        }
    }

    /// Waits until the chunks handed over so far are translated (and with
    /// `whole`, until it is done); translates it here if no thread of ours
    /// has taken it.
    fn wait(self: &Arc<Self>, whole: bool) {
        let target = self.handed.load(Acquire);
        loop {
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            if self.claim() {
                let began = crate::pacecount::began();
                self.run_guarded();
                crate::pacecount::translated(began, thread_translates());
                continue;
            }
            let inner = held(&self.inner);
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            // (Timed: a chunk handed after the check is told too, but a
            // claim of ours races the thread that takes it.)
            self.waiters.fetch_add(1, Relaxed);
            let began = crate::pacecount::began();
            let inner = self.moved.wait_timeout(inner, std::time::Duration::from_millis(2));
            self.waiters.fetch_sub(1, Relaxed);
            let ran_out = inner.as_ref().is_ok_and(|(_, slept)| slept.timed_out());
            drop(inner);
            crate::pacecount::slept(began, thread_translates(), ran_out);
        }
    }

    /// One step of [`Self::wait`] of the whole: returns when it is done, has moved, or after a
    /// quarter of a millisecond.
    fn wait_brief(self: &Arc<Self>) {
        if self.done() {
            return;
        }
        if self.claim() {
            let began = crate::pacecount::began();
            self.run_guarded();
            return crate::pacecount::translated(began, thread_translates());
        }
        let inner = held(&self.inner);
        if !self.done() {
            self.waiters.fetch_add(1, Relaxed);
            let began = crate::pacecount::began();
            let inner = self.moved.wait_timeout(inner, std::time::Duration::from_micros(250));
            self.waiters.fetch_sub(1, Relaxed);
            let ran_out = inner.as_ref().is_ok_and(|(_, slept)| slept.timed_out());
            drop(inner);
            crate::pacecount::slept(began, thread_translates(), ran_out);
        }
    }

    fn run_guarded(self: &Arc<Self>) {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run())).is_err() {
            crate::host::fail(format_args!("a thread that translates lists panicked"));
        }
    }

    /// Translates what there is.
    fn run(self: &Arc<Self>) {
        // A run of mesh prepasses held back across chunks ([`translate`]): made before this
        // thread lets go of the recording, so a caller that waits for the stream so far finds
        // it made.
        let mut held_state = held(&self.held);
        let held_state = &mut *held_state;
        let mut last_back: This = std::ptr::null();
        // Chunks translated while a run is held: counted translated ([`Recording::wait`]) only
        // once the run is made.
        let mut held_chunks = 0u64;
        loop {
            let next = {
                let mut inner = held(&self.inner);
                // (Planted, once: the second chunk waiting before the first, once
                // the first chunk, its reset, is translated and before the last.)
                #[cfg(test)]
                let next = if self.translated.load(Acquire) >= 1
                    && inner.chunks.len() >= 3
                    && self.planted_reorder.swap(false, Relaxed)
                {
                    inner.chunks.remove(1)
                } else {
                    inner.chunks.pop_front()
                };
                #[cfg(not(test))]
                let next = inner.chunks.pop_front();
                match next {
                    Some(chunk) => {
                        let mut compute = false;
                        if inner.back == 0 {
                            let mut loose = false;
                            if native_compute(self.kind) {
                                let mut route = placed(&chunk, |p| crate::pipeline::hashes(p));
                                loose = begun_loose(route, chunk.len(), crate::queuefold::builds());
                                if loose {
                                    route = Route::Loose;
                                }
                                compute = route.native();
                                inner.route = Some(route);
                            }
                            let back = back_list(self.kind, compute || loose);
                            if compute || loose {
                                super::set_loose(back, loose);
                            }
                            inner.back = back as usize;
                        }
                        Some((chunk, inner.back as This, compute))
                    }
                    None if held_state.run.is_empty() => {
                        inner.scheduled = false;
                        self.moved.notify_all();
                        return;
                    }
                    None => None,
                }
            };
            let Some((chunk, mut back, compute)) = next else {
                let kept = flush_run(last_back, held_state, &self.abandoned);
                held(&self.inner).kept.extend(kept);
                self.translated.fetch_add(std::mem::take(&mut held_chunks), Release);
                self.moved.notify_all();
                continue;
            };
            // (A global table is read under [`reading`], at each draw.)
            let closed = if compute {
                // The whole recording, with nothing a compute list may not do but what only its
                // translation shows: then it is made again, on a direct list.
                match translate_native(back, &chunk, &self.abandoned) {
                    Some(closed) => {
                        if closed && held(&self.inner).route == Some(Route::Idle) {
                            for part in super::host_lists_of(back) {
                                part.mark_binding_only();
                            }
                        }
                        closed
                    }
                    None => {
                        let old = std::mem::replace(&mut back, back_list(self.kind, false));
                        {
                            let mut inner = held(&self.inner);
                            inner.back = back as usize;
                            inner.route = Some(Route::Replayed);
                        }
                        return_back(old as usize);
                        translate(back, &chunk, &self.abandoned, Some(&mut *held_state)).1
                    }
                }
            } else {
                translate(back, &chunk, &self.abandoned, Some(&mut *held_state)).1
            };
            last_back = back;
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            held_chunks += 1;
            inner.kept.extend(std::mem::take(&mut held_state.kept));
            if held_state.run.is_empty() {
                self.translated.fetch_add(std::mem::take(&mut held_chunks), Release);
            }
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                drop(inner);
                give_back(kept);
                self.moved.notify_all();
            } else {
                // `LARP_DEFER_WAKE=waiting`: a chunk's end wakes only a thread asleep on this list
                // (`waiters` is counted and read under `inner`, held here, so none is missed).
                if !wake_waiting_only() || self.waiters.load(Relaxed) != 0 {
                    self.moved.notify_all();
                }
                drop(inner);
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                super::close(inner.back as This);
            }
            return_back(inner.back);
        }
    }
}

/// Keeps `back`, a list of ours nobody uses, closed, for [`back_list`].
fn return_back(back: usize) {
    const BACKS_MOST: usize = 256;
    let keep = {
        // SAFETY: a list of ours nobody uses.
        let list = unsafe { &*(back as *const List) };
        let mut backs = held(backs_of(list.kind, list.native));
        (backs.len() < BACKS_MOST).then(|| backs.push(back)).is_some()
    };
    if !keep {
        // SAFETY: `back_list` made it with `Box::into_raw`; nobody uses it.
        unsafe { drop(Box::from_raw(back as *mut List)) };
    }
}

/// A list of ours, closed (opened by its stream's first call, a reset); `compute`: for a recording
/// that fits a compute list.
fn back_list(kind: u32, compute: bool) -> This {
    if let Some(back) = held(backs_of(kind, compute)).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::back_list_boxed(kind, compute)).cast_const().cast()
}

thread_local! {
    /// This thread is one of ours that translates.
    static TRANSLATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn thread_translates() -> bool {
    TRANSLATOR.get()
}

fn threads() -> usize {
    let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
    // All but two, at most 8 (the best of 4, 8, 16 and 32 at a heavy spot
    // on 36 logical CPUs, round 7; more contend inside translation). Up to 12
    // logical CPUs all but two: on 6 cores / 12 threads 10 beat 8 in every
    // pair and 12 tied 10, and 4 lost the whole gain (larpcity/larp#2837).
    let most = if cpus <= 12 { 10 } else { 8 };
    cpus.saturating_sub(2).clamp(1, most)
}

static TRANSLATOR_MASK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn translation_processors(mask: usize) {
    TRANSLATOR_MASK.store(mask, Release);
}

fn place_translator(worker: usize) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetThreadAffinityMask,
    };
    let mask = TRANSLATOR_MASK.load(Acquire);
    if mask == 0 {
        return;
    }
    let mut allowed = 0usize;
    let mut system = 0usize;
    // SAFETY: pseudo-handles refer to this process and this dedicated thread only.
    let placed = unsafe {
        GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) != 0
            && mask != allowed && mask & allowed == mask && mask & system == mask
            && SetThreadAffinityMask(GetCurrentThread(), mask) != 0
    };
    if placed {
        tracing::info!(worker, mask, "deferred list worker: smaller L3 affinity active (LARP_LIST_WORKER_SMALL_CCD=1)");
    } else {
        tracing::warn!(worker, mask, allowed, "deferred list worker affinity refused; this translator remains unbound");
    }
}

/// Live list-worker placement (control port `list_worker_ccd`, one-launch rotation benches):
/// the smaller-L3 mask the placement module offers, the mask asked now (0: as launched) and its
/// generation. Each worker applies a change before its next recording.
static LIVE_SMALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LIVE_MASK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LIVE_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn live_small_offer(mask: usize) {
    LIVE_SMALL.store(mask, Release);
}

/// `small`: the deferred list workers move to the smaller L3; else back to their launch placement.
pub(super) fn live_small(small: bool) -> Result<bool, String> {
    let offer = LIVE_SMALL.load(Acquire);
    if offer == 0 {
        return Err("list_worker_ccd: no smaller L3 was found at the start (LARP_CORES=fast or ccd)".into());
    }
    let was = LIVE_MASK.swap(if small { offer } else { 0 }, AcqRel) != 0;
    LIVE_GEN.fetch_add(1, AcqRel);
    Ok(was)
}

/// A worker's part of [`live_small`]: `seen` its last generation, `launch` its mask before the first move.
fn live_apply(worker: usize, seen: &mut u64, launch: &mut usize) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
    let generation = LIVE_GEN.load(Acquire);
    if generation == *seen {
        return;
    }
    *seen = generation;
    let want = LIVE_MASK.load(Acquire);
    let mask = if want != 0 { want } else { *launch };
    if mask == 0 {
        return;
    }
    // SAFETY: the pseudo-handle refers to this dedicated thread only.
    let before = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
    if before == 0 {
        tracing::warn!(worker, mask, "deferred list worker: live placement refused");
    } else if *launch == 0 {
        *launch = before;
    }
}

fn start() {
    let n = threads();
    for i in 0..n {
        let worker = move || {
            TRANSLATOR.set(true);
            SHARD.set(i.min(MOST_THREADS - 1));
            place_translator(i);
            crate::host::list_first_thread();
            let (mut seen, mut launch) = (0u64, 0usize);
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        if let Some(r) = ready.pop_front() {
                            break r;
                        }
                        ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner());
                    }
                };
                live_apply(i, &mut seen, &mut launch);
                recording.run_guarded();
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("larp-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "deferred lists: a thread less to translate them");
        }
    }
    tracing::info!(threads = n, "deferred lists: list calls are written down and translated by threads of ours (LARP_DEFER_LISTS=1, or auto: as tried)");
}

/// The front of a title list whose calls are written down.
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Whether `this` is a title list whose calls are written down.
pub(crate) fn is_front(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: an object whose first field is its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast() || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

/// The list of ours to use for `this` now, for a call made outside the
/// stream (a method not written down, an upscaler's or a ray tracing
/// build's recording): what was handed over before is translated first, so
/// the call takes its place in order. `this` itself if it is not a title
/// list written down; null if it has no recording.
pub(crate) fn for_external(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let front = front(this);
    front.hand_over_now();
    let Some(recording) = front.recording.clone() else {
        return std::ptr::null();
    };
    recording.wait(false);
    recording.back()
}

/// The list a submission of `this` will name in its place ([`submitted`]):
/// the list of ours of its recording so far (no wait), else `this`.
pub(crate) fn submitted_as(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    match &front(this).recording {
        Some(recording) => recording.back(),
        None => this,
    }
}

/// With `LARP_LIST_FIRST=1` (`crate::host::list_first`), for a submission about to wait for the
/// `pending` recordings: those still queued are moved ahead of every other, in the
/// submission's order, and this thread translates queued ones itself until none is left
/// (the rest are being translated). After VODKA's batch drain (skuza-oss/vodka, GPL-3.0).
fn translate_first(pending: &[Arc<Recording>]) {
    move_first(&mut *held(&READY), pending, Arc::ptr_eq);
    loop {
        let queued = {
            let mut ready = held(&READY);
            let at = ready.iter().position(|r| pending.iter().any(|p| Arc::ptr_eq(r, p)));
            at.and_then(|at| ready.remove(at))
        };
        let Some(recording) = queued else { return };
        recording.run_guarded();
    }
}

/// [`translate_first`]'s first step: those of `pending` still in `ready` moved ahead of every
/// other, in `pending`'s order (the submission's); the others keep theirs.
fn move_first<T>(ready: &mut VecDeque<T>, pending: &[T], same: impl Fn(&T, &T) -> bool) {
    for wanted in pending.iter().rev() {
        if let Some(at) = ready.iter().position(|r| same(r, wanted))
            && let Some(found) = ready.remove(at)
        {
            ready.push_front(found);
        }
    }
}

/// The lists of ours for the title lists of a submission, in order, each
/// translated to its end (lists not written down as they are).
pub(crate) fn submitted(lists: &[This]) -> Vec<This> {
    if crate::host::list_first() {
        let mut pending = Vec::new();
        for &l in lists.iter().filter(|&&l| is_front(l)) {
            let front = front(l);
            front.close();
            front.submitted = true;
            pending.extend(front.recording.clone().filter(|r| !r.done()));
        }
        if !pending.is_empty() {
            translate_first(&pending);
        }
    }
    let mut out = Vec::with_capacity(lists.len());
    for &l in lists {
        if !is_front(l) {
            out.push(l);
            continue;
        }
        let front = front(l);
        front.close();
        front.submitted = true;
        let Some(recording) = front.recording.clone() else { continue };
        if !recording.done() {
            recording.wait(true);
        }
        let (back, route) = {
            let inner = held(&recording.inner);
            (inner.back as This, inner.route)
        };
        if !back.is_null() {
            if let Some(route) = route {
                ROUTES[route as usize].fetch_add(1, Relaxed);
            }
            out.push(back);
        }
    }
    out
}

/// The title lists of a submission that may go in parts (`crate::sendearly`): [`submitted`] list
/// by list. All are closed and marked submitted at once, as there.
pub(crate) struct Parts<'a>(&'a [This]);

impl<'a> Parts<'a> {
    pub(crate) fn of(lists: &'a [This]) -> Self {
        let mut pending = Vec::new();
        for &l in lists.iter().filter(|&&l| is_front(l)) {
            let front = front(l);
            front.close();
            front.submitted = true;
            pending.extend(front.recording.clone().filter(|r| !r.done()));
        }
        // (`LARP_LIST_FIRST`: only its order; this thread translates in `wait`.)
        if crate::host::list_first() && !pending.is_empty() {
            move_first(&mut *held(&READY), &pending, Arc::ptr_eq);
        }
        Parts(lists)
    }

    fn recording(&self, i: usize) -> Option<&Arc<Recording>> {
        let l = self.0[i];
        if is_front(l) { front(l).recording.as_ref() } else { None }
    }

    /// Whether list `i` is translated to its end (a list not written down is).
    pub(crate) fn done(&self, i: usize) -> bool {
        self.recording(i).is_none_or(|r| r.done())
    }

    /// The chunks of calls list `i` holds; a list not written down counts as one.
    pub(crate) fn chunks(&self, i: usize) -> u64 {
        self.recording(i).map_or(1, |r| r.handed.load(Acquire))
    }

    /// Waits until list `i` is done; with `brief` for its next chunk or a quarter of a
    /// millisecond. Translates it here if no thread of ours has taken it.
    pub(crate) fn wait(&self, i: usize, brief: bool) {
        let Some(recording) = self.recording(i) else { return };
        if brief { recording.wait_brief() } else { recording.wait(true) }
    }

    /// The lists of ours for lists `range`, all done, as [`submitted`] returns them.
    pub(crate) fn lists(&self, range: std::ops::Range<usize>) -> Vec<This> {
        range
            .filter_map(|i| {
                if !is_front(self.0[i]) {
                    return Some(self.0[i]);
                }
                self.recording(i).map(|r| r.back()).filter(|back| !back.is_null())
            })
            .collect()
    }
}

/// Before the title rewrites a global block's table (once a frame): while the
/// returned guard lives, each persistent table this thread writes is kept from
/// the draws being translated, from its first write on ([`table_writing`]).
/// The caller lets one rewrite run at a time (the front end's lock): a rewrite
/// takes tables' locks in the order it writes them. (Waiting first for
/// everything handed over to be translated cost the title's threads ~119 ms a
/// frame at a heavy spot.)
pub(crate) fn drain() -> Option<Rewriting> {
    on().then(Rewriting::begin)
}

/// The title's persistent tables: 62 global blocks, two frame halves each. A
/// set of them is a `u128`; more tables would share locks.
const TABLES: usize = 128;

/// Per persistent table, a lock per translating thread (and one for the
/// others), each on its own cache line: a draw being translated reads a table
/// under its thread's ([`reading`]); a rewrite takes them all. With one lock
/// for all tables every draw stayed out of any rewrite: in a trace of a heavy
/// spot, seven or eight of eight translating threads stood at it a quarter of
/// the time a submission waited for them. A draw holds one table's lock at a
/// time and waits for no other, so a rewrite may take them in any order.
#[repr(align(64))]
struct Shard(std::sync::RwLock<()>);
const SHARDS: usize = MOST_THREADS + 1;
static LOCKS: [[Shard; SHARDS]; TABLES] = [const { [const { Shard(std::sync::RwLock::new(())) }; SHARDS] }; TABLES];

/// The locks a table has in use: one for each translating thread and one for
/// the others.
fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| threads().min(MOST_THREADS) + 1)
}

thread_local! {
    /// This thread's lock of each table.
    static SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_THREADS) };
    /// A rewrite is under way on this thread (what it hands over then goes to
    /// threads of ours, whatever [`adapt`] says), the tables it has locked,
    /// and their locks.
    static REWRITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOCKED: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
    static HELD: std::cell::RefCell<Vec<std::sync::RwLockWriteGuard<'static, ()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A rewrite of a global table under way on this thread (not `Send`: the locks
/// it takes are the thread's).
pub(crate) struct Rewriting(std::marker::PhantomData<*const ()>);

impl Rewriting {
    fn begin() -> Self {
        REWRITING.set(true);
        Rewriting(std::marker::PhantomData)
    }
}

impl Drop for Rewriting {
    fn drop(&mut self) {
        REWRITING.set(false);
        LOCKED.set(0);
        HELD.with_borrow_mut(Vec::clear);
    }
}

/// Whether this thread is rewriting a global table.
pub(crate) fn rewriting() -> bool {
    REWRITING.get()
}

/// Persistent table `i` is about to be written on this thread: in a rewrite,
/// no draw reads it until the rewrite ends.
pub(crate) fn table_writing(i: u32) {
    if i as usize >= TABLES {
        // Tables past the locks' count share them (more waiting, no lock missed): said once.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(table = i, locks = TABLES, "deferred lists: a table past the lock count; it shares a lock"));
    }
    let table = i as usize % TABLES;
    if !REWRITING.get() || LOCKED.get() >> table & 1 != 0 {
        return;
    }
    HELD.with_borrow_mut(|held| {
        held.extend(LOCKS[table][..lanes()].iter().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner())));
    });
    LOCKED.set(LOCKED.get() | 1 << table);
}

/// Around a draw's reading of persistent table `i` (`crate::draw`), with
/// calls written down: not while it is rewritten.
pub(crate) fn reading(i: u32) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if !on() {
        return None;
    }
    let lane = SHARD.get().min(lanes() - 1);
    Some(LOCKS[i as usize % TABLES][lane].0.read().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------
// The words of a call.

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title
/// calls, and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        #[derive(Clone, Copy)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            let words = [$(Word::word($a)),*];
            front(this).put(Plain::$op as u64, &words);
            name_plain(Plain::$op as u64, &words);
        })*
        /// Whether `op` was one of them; made on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);

fn state_only(mut stream: &[u64]) -> bool {
    while let Some((&word, args)) = stream.split_first() {
        let op = word & 0xffff;
        if !matches!(op, RESET | VIEWPORTS | SCISSORS | BLEND_FACTOR | HEAPS |
            COMPUTE_CONSTANTS | GRAPHICS_CONSTANTS | INDEX_BUFFER | VERTEX_BUFFERS | ROOT_VIEW)
            && op != Plain::COMPUTE_CONSTANT as u64 && op != Plain::GRAPHICS_CONSTANT as u64 {
            return false;
        }
        let Some(rest) = args.get((word >> 16) as usize..) else { return false };
        stream = rest;
    }
    true
}

#[test]
fn thin_state_only_rejects_work_and_truncation() {
    assert!(state_only(&[RESET | 1 << 16, 0, HEAPS]));
    assert!(!state_only(&[RESET | 1 << 16, 0, BARRIER]));
    assert!(!state_only(&[TARGETS]));
    assert!(!state_only(&[RESET | 1 << 16]));
}
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const TABLE: u64 = after(17);
const ROOT_VIEW: u64 = after(18);
/// Tests only: a call that notes its words where [`order_tests`] reads them,
/// in the order the stream is translated.
#[cfg(test)]
const PROBE: u64 = after(100);
// after(19) .. after(21): UAV clears and discards, recorded where the list has them (not in this line:
// its list table leaves those methods unimplemented, so they are not written down).

/// What a compute list's recording is, for the queue it runs on (`crate::queues::native`): the first
/// two go on a compute list, the others on a direct one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    /// Dispatches, barriers, value writes and waits a compute list takes as they are.
    Native,
    /// Bindings alone.
    Idle,
    /// Handed over before its close: a call made outside the stream (an upscaler's, a ray tracing
    /// build's), or longer than [`WHOLE_MOST`].
    Early,
    /// A call only a direct list takes.
    Graphics,
    /// A legacy barrier it does not take as it is ([`Detail`]).
    Legacy,
    /// An indirect execution that is no dispatch or not valid ([`Detail`]).
    Indirect,
    /// A copy: its textures may be in layouts of the graphics stages.
    Copy,
    /// Begun on a compute list and made again on a direct one ([`translate_native`]).
    Replayed,
    /// A compute list would take it; `LARP_COMPUTE_ON_GRAPHICS` wants it on the graphics queue
    /// ([`placed`]).
    Asked,
    /// [`Self::Early`], on a compute list all the same (`LARP_NATIVE_COMPUTE_RT`, [`begun_loose`]).
    Loose,
}

impl Route {
    fn native(self) -> bool {
        matches!(self, Self::Native | Self::Idle)
    }
}

/// Why a legacy barrier or an indirect execution keeps a list from a compute list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Detail {
    IndirectGraphics,
    IndirectInvalid,
    Payload,
    Split,
    Alias,
    Unknown,
    Resource,
    Twin,
    TextureUav,
    State,
}

/// Compute title lists submitted since the last report, by [`Route`], and what kept lists of the two
/// kinds with one from a compute list, by [`Detail`].
static ROUTES: [AtomicU64; Route::Loose as usize + 1] = [const { AtomicU64::new(0) }; Route::Loose as usize + 1];
static DETAILS: [AtomicU64; Detail::State as usize + 1] = [const { AtomicU64::new(0) }; Detail::State as usize + 1];

/// The report's line of [`Route`]s, per frame (`crate::queues::native_line`).
pub(crate) fn report_routes(frames: f64) {
    let [native, idle, early, graphics, legacy, indirect, copy, replayed, asked, loose] =
        ROUTES.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let [i_graphics, i_invalid, payload, split, alias, unknown, resource, twin, uav, state] =
        DETAILS.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "native compute lists per frame: on a compute list {:.1} ({idle:.1} of them bindings alone, {loose:.1} by LARP_NATIVE_COMPUTE_RT); on a direct one: \
         handed over early {early:.1}, graphics calls {graphics:.1}, legacy barriers {legacy:.1} (payload {payload:.1}, \
         split {split:.1}, alias {alias:.1}, unknown {unknown:.1}, resource {resource:.1}, twin {twin:.1}, texture UAV \
         {uav:.1}, states {state:.1}), indirect {indirect:.1} (graphics {i_graphics:.1}, not valid {i_invalid:.1}), \
         copies {copy:.1}, made again {replayed:.1}, by LARP_COMPUTE_ON_GRAPHICS {asked:.1}",
        native + idle + loose,
    );
}

/// `LARP_NATIVE_COMPUTE_RT` (`on`): whether a recording of [`placed`]'s `route`, `len` words so far, goes
/// on a compute list though more of it follows. Only one handed over early for a call made outside
/// the stream (`crate::rt`'s builds), with nothing before it a compute list does not take. It cannot
/// be made again, the call being recorded into the list itself, so what follows is converted for the
/// compute list as `LARP_ASYNC_COMPUTE=1` converts all of it ([`super::set_loose`]).
fn begun_loose(route: Route, len: usize, on: bool) -> bool {
    let loose = on && route == Route::Early && len < WHOLE_MOST;
    static SAID: AtomicBool = AtomicBool::new(false);
    if loose && !SAID.swap(true, Relaxed) {
        tracing::info!(
            "compute builds: ACTED: first compute list with work of ours in it kept on the compute queue (LARP_NATIVE_COMPUTE_RT=1){}",
            larp_core::switch::default_note("LARP_NATIVE_COMPUTE_RT")
        );
    }
    loose
}

/// [`classify`]'s answer for `words`, but [`Route::Asked`] for a list a compute list would take that
/// sets a program `LARP_COMPUTE_ON_GRAPHICS` names (`crate::queuefold`): made as a direct list like any
/// other that is none for a compute list. `hashes`: a title pipeline's.
fn placed<'a, I: Iterator<Item = &'a str>>(words: &[u64], hashes: impl Fn(This) -> I) -> Route {
    let route = classify(words);
    if route != Route::Native || !crate::queuefold::picking() {
        return route;
    }
    let mut at = words;
    while let Some((&header, rest)) = at.split_first() {
        let Some((args, remaining)) = rest.split_at_checked((header >> 16) as usize) else { break };
        at = remaining;
        if header & 0xffff == Plain::SET_PIPELINE as u64
            && let Some(&pipeline) = args.first()
            && pipeline != 0
            && crate::queuefold::wanted(hashes(pipeline as This))
        {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!("compute on graphics: ACTED: first compute list made for the graphics queue (LARP_COMPUTE_ON_GRAPHICS)");
            }
            return Route::Asked;
        }
    }
    route
}

/// What `words`, a compute list's recording as first handed over, is. A list cannot change its type
/// after its reset, so only a whole recording (it ends with its close) says that nothing later in it
/// needs the graphics queue. Anything not known here goes on a direct list. (Upstream #530 to #532.)
fn classify(mut words: &[u64]) -> Route {
    #[cfg(feature = "diagnostics")]
    if crate::passrec::on() {
        // (Its copies inside title lists need the graphics queue.)
        return Route::Graphics;
    }
    let blocked = |why: Detail, route: Route| {
        DETAILS[why as usize].fetch_add(1, Relaxed);
        route
    };
    let mut route = Route::Idle;
    while let Some((&header, rest)) = words.split_first() {
        let Some((args, remaining)) = rest.split_at_checked((header >> 16) as usize) else { return Route::Early };
        words = remaining;
        let op = header & 0xffff;
        let one_of = |ops: &[Plain]| ops.iter().any(|&plain| plain as u64 == op);
        match op {
            CLOSE if words.is_empty() => return route,
            RESET | UPLOAD | HEAPS | COMPUTE_CONSTANTS => {}
            TABLE | ROOT_VIEW if args.first().is_some_and(|v| v & 1 != 0) => {}
            BARRIER_GROUPS if compute_groups(args) => route = Route::Native,
            BARRIER => match compute_legacy(args) {
                Ok(()) => route = Route::Native,
                Err(why) => return blocked(why, Route::Legacy),
            },
            _ if op == Plain::EXECUTE_INDIRECT as u64 => match compute_indirect(args) {
                Ok(()) => route = Route::Native,
                Err(why) => return blocked(why, Route::Indirect),
            },
            _ if op == COPY_TEXTURE
                || one_of(&[Plain::COPY_BUFFER, Plain::COPY_RESOURCE, Plain::COPY_RESOURCE_X, Plain::COPY_MEMORY]) =>
            {
                return Route::Copy;
            }
            _ if one_of(&[Plain::COMPUTE_CONSTANT, Plain::COMPUTE_VIEW, Plain::SET_PIPELINE, Plain::SYNC_CACHE]) => {}
            _ if one_of(&[
                Plain::DISPATCH,
                Plain::DISPATCH_X,
                Plain::WRITE32,
                Plain::WRITE64,
                Plain::WAIT_VALUE,
                Plain::WAIT_VALUE64,
                Plain::SYNC_WAIT,
            ]) =>
            {
                route = Route::Native;
            }
            _ => return Route::Graphics,
        }
    }
    Route::Early
}

/// Whether a compute list takes every barrier of a kept [`barrier_groups`] call as it is.
fn compute_groups(args: &[u64]) -> bool {
    let [n, 1, rest @ ..] = args else { return false };
    let Some((heads, mut records)) = rest.split_at_checked(*n as usize) else { return false };
    for &head in heads {
        let kind = head as u32;
        let Some(size) = group_record_size(kind) else { return false };
        for _ in 0..(head >> 32) {
            let Some((record, tail)) = records.split_at_checked(size.div_ceil(8)) else { return false };
            if !crate::barriers::compute::title_record(kind, record) {
                return false;
            }
            records = tail;
        }
    }
    records.is_empty()
}

/// A kept [`super::execute_indirect`]: a dispatch whose records and count lie in their buffers.
fn compute_indirect(words: &[u64]) -> Result<(), Detail> {
    let invalid = Detail::IndirectInvalid;
    let &[signature, max, arguments, offset, count, count_offset] = words else { return Err(invalid) };
    let max = u32::try_from(max).map_err(|_| invalid)?;
    let (stride, args) = crate::signature::layout(signature as This).ok_or(invalid)?;
    let bytes = super::indirect_record_bytes(args, stride, max.max(1)).ok_or(invalid)?;
    if super::host_argument(args[0][0]) != 2 {
        return Err(Detail::IndirectGraphics);
    }
    // (None to run: done without a look at its buffers.)
    if max != 0
        && (bytes > u64::from(u32::MAX)
            || super::indirect_address(arguments as This, offset, bytes).is_none()
            || (count != 0 && super::indirect_address(count as This, count_offset, 4).is_none()))
    {
        return Err(invalid);
    }
    Ok(())
}

/// Whether a compute list takes a legacy transition between `states` as it is: one it names of a
/// buffer or a texture, a read and a write never together.
fn compute_transition(states: [u32; 2], buffer: bool) -> bool {
    // Unordered access, the non-pixel shader read, the copies; for buffers constants and indirect
    // arguments too.
    const TEXTURE: u32 = 0x8 | 0x40 | 0x400 | 0x800;
    const BUFFER: u32 = TEXTURE | 0x1 | 0x200;
    let mask = if buffer { BUFFER } else { TEXTURE };
    states.into_iter().all(|s| s & !mask == 0 && (s & 0x408 == 0 || s.is_power_of_two()))
        && (buffer || states.into_iter().all(|s| crate::barriers::compute::every_queue(crate::barriers::state_layout(s))))
}

/// A kept legacy [`barrier`] call: whether a compute list takes all of it as it is.
fn compute_legacy(words: &[u64]) -> Result<(), Detail> {
    for b in Barrier::decode(words).ok_or(Detail::Payload)? {
        if b.flags != 0 {
            return Err(Detail::Split);
        }
        match b.kind {
            1 => return Err(Detail::Alias),
            2 if b.first.is_null() => continue,
            0 | 2 => {}
            _ => return Err(Detail::Unknown),
        }
        if !crate::resource::is_resource(b.first) {
            return Err(Detail::Resource);
        }
        let buffer = crate::resource::buffer_bytes(b.first).is_some();
        let texture = if buffer {
            None
        } else {
            let (_, desc) = crate::resource::texture_memory(b.first).ok_or(Detail::Resource)?;
            if crate::resource::depth_and_unordered(b.first) {
                return Err(Detail::Twin);
            }
            if b.kind == 2 {
                return Err(Detail::TextureUav);
            }
            Some(desc)
        };
        if b.kind == 0 {
            let states = [(b.second >> 32) as u32, b.last as u32];
            if !compute_transition(states, buffer) {
                return Err(Detail::State);
            }
            if (states[0] | states[1]) & 0x8 != 0 && texture.is_some_and(|desc| desc.flags() & 0x4 == 0) {
                return Err(Detail::TextureUav);
            }
        }
    }
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A render target or depth view's record: as large as `RtvRecord` (the
/// title's view slots are 128 bytes apart).
const RECORD: usize = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a view slot the title passes (larger than a record).
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<crate::descriptor::RtvRecord>(),
            )
        };
    }
    words
}

// ---------------------------------------------------------------------------
// The methods that write their calls down.

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // `LARP_OPT_RECORD_PRIORITY`: the title's recording thread (the replay
    // below runs on ours and calls `reset_on`, which raises nothing).
    super::recording_priority();
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

/// A block handed out by [`allocate_upload`]: ours until the list of ours
/// takes it (its stream's `UPLOAD`).
struct Upload(Vec<u8>, u64, u64);

/// As [`super::allocate_upload`]: the block is made now (the title writes
/// it at once); the list of ours keeps it and its state is told its range
/// in order.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let f = front(this);
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    if f.closed || f.recording.is_none() {
        // Not null: without the deferral a block is handed out whatever the
        // list's state, and the title reads through what it is given.
        f.unrecorded.push(block);
        return place;
    }
    // (Moving the vector keeps its heap block where it is.)
    let upload = Box::new(Upload(block, place as u64, size));
    f.put(UPLOAD, &[Box::into_raw(upload) as u64]);
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
        if crate::cpuhelp::tex_mode() != crate::cpuhelp::TexMode::Off {
            // SAFETY: the title passes `count` barriers.
            for b in unsafe { std::slice::from_raw_parts(barriers, count as usize) } {
                // A transition's and a UAV barrier's resource; an aliasing
                // barrier's resource after.
                match b.kind {
                    0 | 2 => crate::cpuhelp::texture_named(b.first),
                    1 => crate::cpuhelp::texture_named(b.second as usize as This),
                    _ => {}
                }
            }
        }
    }
    0
}

/// CPU-HELP-2 (`crate::cpuhelp` `texture_named`): the textures a call
/// written down names, told on the title's thread so their host copies can
/// be made ahead of the call's translation. Resource copies and resolves
/// here; barriers and texture copies at their own calls.
#[inline]
fn name_plain(op: u64, words: &[u64]) {
    // WARMFIRST (`LARP_LOAD_AHEAD`): a pipeline set is queued on the workers if it is not made,
    // ahead of the draw a thread of ours translates later. Off: one load.
    if op == Plain::SET_PIPELINE as u64 {
        if let Some(&w) = words.first() {
            crate::pipeline::load_ahead(w as usize as This);
        }
        return;
    }
    let (a, b) = if op == Plain::COPY_RESOURCE as u64 || op == Plain::COPY_RESOURCE_X as u64 {
        (0, 1)
    } else if op == Plain::RESOLVE as u64 {
        (0, 2)
    } else {
        return;
    };
    if crate::cpuhelp::tex_mode() == crate::cpuhelp::TexMode::Off {
        return;
    }
    for i in [a, b] {
        if let Some(&w) = words.get(i) {
            crate::cpuhelp::texture_named(w as usize as This);
        }
    }
}

/// `D3D12_BARRIER_GROUP` as the title builds it (`crate::barriers`): its
/// records' size by kind (global, texture, buffer).
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<Group>() == 16);
fn group_record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}
/// The most groups and records a call has (as `crate::barriers` reads them).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

/// The groups and their records copied: `(count, carried)`, then per group
/// its kind and count, then the records. Not carried (a group of a kind
/// unknown, too many): null groups, which `crate::barriers` takes as a full
/// barrier.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let carried = !groups.is_null() && count > 0 && count <= MOST_GROUPS && {
        // SAFETY: the title passes `count` groups.
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        gs.iter().all(|g| {
            group_record_size(g.kind).is_some() && (g.count == 0 || (!g.records.is_null() && g.count <= MOST_RECORDS))
        })
    };
    if !carried {
        front(this).put(BARRIER_GROUPS, &[u64::from(count), 0]);
        return;
    }
    // SAFETY: as above.
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    let mut heads: Vec<u64> = Vec::with_capacity(gs.len());
    let mut blobs: Vec<&[u8]> = Vec::with_capacity(gs.len());
    for g in gs {
        heads.push(u64::from(g.kind) | u64::from(g.count) << 32);
        let size = group_record_size(g.kind).unwrap_or(0);
        blobs.push(bytes_of(g.records, size * g.count as usize));
    }
    let mut args = vec![u64::from(count), 1];
    args.extend_from_slice(&heads);
    front(this).put_with(BARRIER_GROUPS, &args, &blobs);
    // CPU-HELP-2: the textures the texture barriers name (record bytes 24..32,
    // `crate::barriers` `TextureRecord::resource`).
    if crate::cpuhelp::tex_mode() != crate::cpuhelp::TexMode::Off {
        for g in gs.iter().filter(|g| g.kind == 1) {
            for i in 0..g.count as usize {
                // SAFETY: the title passes `count` texture records of 64 bytes.
                let resource = unsafe { g.records.add(i * 64 + 24).cast::<usize>().read_unaligned() };
                crate::cpuhelp::texture_named(resource as This);
            }
        }
    }
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}

/// A table bound: with the layout of the fill this thread made just before
/// (`crate::tablefill::noted`, taken now: it is this thread's).
fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let noted = crate::tablefill::noted(handle);
    front(this).put(
        TABLE,
        &[u64::from(compute) | u64::from(noted.is_some()) << 1 | u64::from(slot) << 32, handle, noted.unwrap_or(0)],
    );
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}

/// A root shader resource or unordered access view: with the size the
/// engine's setter stored on this thread (`crate::rootsize`, taken now).
fn root_view(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size_at_call(compute, uav, slot, address);
    front(this).put(ROOT_VIEW, &[u64::from(compute) | u64::from(slot) << 32, address, size]);
}
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    root_view(this, true, false, slot, address);
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    root_view(this, false, false, slot, address);
}
extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    root_view(this, true, true, slot, address);
}
extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    root_view(this, false, true, slot, address);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views 128 bytes apart.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    if crate::cpuhelp::tex_mode() != crate::cpuhelp::TexMode::Off {
        // SAFETY: both checked non-null; the title passes copy locations.
        let (d, s) = unsafe { ((*dst).resource, (*src).resource) };
        crate::cpuhelp::texture_named(d);
        crate::cpuhelp::texture_named(s);
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

// ---------------------------------------------------------------------------
// Runs of mesh prepasses (`LARP_MESH_PREPASS`).

/// What the thread translating a recording keeps for runs of mesh prepasses: the run held
/// back, and the graphics state the stream has set before it, as the last call of each kind
/// (to set it again before a run's second pass).
#[derive(Default)]
struct Held {
    run: Vec<u64>,
    /// The pipeline the run's last set names (null: none set in the run).
    run_pipeline: usize,
    /// Mesh dispatches in the run (at most [`RUN_DRAWS`]), and the pages of records they may
    /// take (at most [`RUN_PAGES`]: an indirect one's groups counted [`INDIRECT_GROUPS`]).
    draws: u32,
    pages: u32,
    /// The last call (header and words) that set each [`Key::Call`].
    calls: std::collections::HashMap<u64, Vec<u64>>,
    /// The graphics root constants set, by `slot << 32 | dword`.
    constants: std::collections::HashMap<u64, u32>,
    /// The slots `constants` has dwords of.
    constant_slots: std::collections::HashSet<u64>,
    /// Streams made of held runs, to be kept like chunks (commands may name places in them).
    kept: Vec<Vec<u64>>,
}

/// What state a call sets, for [`Held`].
enum Key {
    /// Graphics state set whole by one call, by its key.
    Call(u64),
    /// Graphics root constants.
    Constants,
    /// Compute state (no draw of a run reads it).
    Compute,
    /// No state of these.
    Not,
}

/// The most mesh dispatches of a held run: well under the prepass table's slots
/// (`larp_shader::emit::PREPASS_SLOTS`, given out a dispatch at a time), which a run's
/// second pass reads after all of its first.
const RUN_DRAWS: u32 = crate::draw::PREPASS_RUN_DRAWS;
/// The most pages of records a held run may take (counted as [`Held::pages`] counts them): a
/// quarter of the ring (`crate::draw::prepass_ring`), which its second pass reads after all of
/// its first.
const RUN_PAGES: u32 = 32 * 1024;
/// The groups an indirect mesh dispatch is counted (known to the card only; the title's direct
/// ones take ten on average).
const INDIRECT_GROUPS: u32 = 16;

const KEY_VIEW: u64 = 1 << 40;
const KEY_TABLE: u64 = 2 << 40;

/// [`Key`] of the call `op` (words `w`).
fn key(op: u64, w: &[u64]) -> Key {
    let first = w.first().copied().unwrap_or(0);
    let single = [
        Plain::SET_PIPELINE as u64,
        Plain::TOPOLOGY as u64,
        Plain::STENCIL_REF as u64,
        Plain::DEPTH_BOUNDS as u64,
        Plain::QUAD_MASK as u64,
        VIEWPORTS,
        SCISSORS,
        BLEND_FACTOR,
        HEAPS,
        INDEX_BUFFER,
        TARGETS,
    ];
    if single.contains(&op) {
        return Key::Call(op);
    }
    match op {
        n if n == Plain::GRAPHICS_VIEW as u64 => Key::Call(KEY_VIEW | first & 0xffff_ffff),
        n if n == Plain::GRAPHICS_CONSTANT as u64 || n == GRAPHICS_CONSTANTS => Key::Constants,
        ROOT_VIEW | TABLE if first & 1 != 0 => Key::Compute,
        ROOT_VIEW => Key::Call(KEY_VIEW | first >> 32),
        TABLE => Key::Call(KEY_TABLE | first >> 32),
        n if n == Plain::COMPUTE_CONSTANT as u64 || n == Plain::COMPUTE_VIEW as u64 || n == COMPUTE_CONSTANTS => {
            Key::Compute
        }
        _ => Key::Not,
    }
}

/// The dwords `(slot << 32 | dword, value)` a graphics constants call `op` (words `w`) sets.
fn constants_set(op: u64, w: &[u64]) -> Vec<(u64, u32)> {
    let at = |k: usize| w.get(k).copied().unwrap_or(0);
    if op == Plain::GRAPHICS_CONSTANT as u64 {
        // (slot, value, offset)
        return vec![((at(0) & 0xffff_ffff) << 32 | at(2) & 0xffff_ffff, at(1) as u32)];
    }
    let (slot, offset, count) = (at(0) & 0xffff_ffff, at(0) >> 32, at(1) as usize);
    (0..count)
        .map(|i| (slot << 32 | (offset + i as u64) & 0xffff_ffff, (at(2 + i / 2) >> (32 * (i % 2))) as u32))
        .collect()
}

impl Held {
    /// Not in vfrcp's: a graphics root slot holds one kind (a view, a table or constants), the
    /// last set. What an older call set there of another kind is no longer the state, and is
    /// not set again before a run's second pass.
    fn slot_is(&mut self, slot: u64, kind: u64) {
        for other in [KEY_VIEW, KEY_TABLE] {
            if other != kind {
                self.calls.remove(&(other | slot));
            }
        }
        if kind != 0 && self.constant_slots.remove(&slot) {
            self.constants.retain(|d, _| d >> 32 != slot);
        }
    }

    /// Whether the value before the run of every dword a graphics constants call sets is known
    /// (else the run ends before it, as for a state call of an unknown value).
    fn constants_known(&self, op: u64, w: &[u64]) -> bool {
        constants_set(op, w).iter().all(|(d, _)| self.constants.contains_key(d))
    }

    /// The call `op` (words `w`) was made outside a run: what it set is the state a run
    /// starts from.
    fn note(&mut self, op: u64, w: &[u64]) {
        if op == RESET {
            self.calls.clear();
            self.constants.clear();
            self.constant_slots.clear();
            return;
        }
        match key(op, w) {
            Key::Call(k) => {
                if k >= KEY_VIEW {
                    self.slot_is(k & 0xffff_ffff, k & !0xffff_ffff);
                }
                let call = self.calls.entry(k).or_default();
                call.clear();
                call.push(op | (w.len() as u64) << 16);
                call.extend_from_slice(w);
                // (a pipeline set puts the quad mask back)
                if k == Plain::SET_PIPELINE as u64 {
                    self.calls.remove(&(Plain::QUAD_MASK as u64));
                }
            }
            Key::Constants => {
                let slot = w.first().copied().unwrap_or(0) & 0xffff_ffff;
                self.slot_is(slot, 0);
                self.constant_slots.insert(slot);
                self.constants.extend(constants_set(op, w));
            }
            Key::Compute | Key::Not => {}
        }
    }

    /// The calls that set again the state a held run starts from, where the run changes it:
    /// heaps and pipeline first (the quad mask after the pipeline), the constants last.
    fn restore(&self) -> Vec<u64> {
        let mut touched: Vec<u64> = Vec::new();
        let mut dwords: Vec<u64> = Vec::new();
        let mut k = 0;
        while k < self.run.len() {
            let (op, len) = (self.run[k] & 0xffff, (self.run[k] >> 16) as usize);
            let w = &self.run[k + 1..(k + 1 + len).min(self.run.len())];
            match key(op, w) {
                Key::Call(key) if !touched.contains(&key) => touched.push(key),
                Key::Constants => dwords.extend(constants_set(op, w).into_iter().map(|(d, _)| d)),
                _ => {}
            }
            k += 1 + len;
        }
        let pipeline = Plain::SET_PIPELINE as u64;
        let quad = Plain::QUAD_MASK as u64;
        touched.sort_by_key(|&key| match key {
            HEAPS => 0,
            k if k == pipeline => 1,
            _ => 2,
        });
        if touched.contains(&pipeline) && !touched.contains(&quad) {
            touched.insert(touched.iter().position(|&k| k == pipeline).map_or(0, |p| p + 1), quad);
        }
        let mut out = Vec::new();
        for key in touched {
            if let Some(call) = self.calls.get(&key) {
                out.extend_from_slice(call);
            }
        }
        dwords.sort_unstable();
        dwords.dedup();
        for d in dwords {
            if let Some(&value) = self.constants.get(&d) {
                out.extend_from_slice(&[GRAPHICS_CONSTANTS | 3 << 16, d >> 32 | (d & 0xffff_ffff) << 32, 1, u64::from(value)]);
            }
        }
        out
    }
}

#[cfg(test)]
mod held_tests {
    use super::*;

    fn note(h: &mut Held, op: u64, w: &[u64]) {
        h.note(op, w);
    }

    fn run(h: &mut Held, op: u64, w: &[u64]) {
        h.run.push(op | (w.len() as u64) << 16);
        h.run.extend_from_slice(w);
    }

    fn calls(words: &[u64]) -> Vec<(u64, Vec<u64>)> {
        let (mut out, mut k) = (Vec::new(), 0);
        while k < words.len() {
            let len = (words[k] >> 16) as usize;
            out.push((words[k] & 0xffff, words[k + 1..k + 1 + len].to_vec()));
            k += 1 + len;
        }
        out
    }

    /// Before a run's second pass: only what the run changes is set again, to the last value
    /// before it, the heaps first, the quad mask after the pipeline.
    #[test]
    fn a_held_run_restores_what_it_changes() {
        let mut h = Held::default();
        let (pipeline, quad) = (Plain::SET_PIPELINE as u64, Plain::QUAD_MASK as u64);
        note(&mut h, pipeline, &[11]);
        note(&mut h, quad, &[0xff]);
        note(&mut h, HEAPS, &[1, 5]);
        note(&mut h, TABLE, &[3 << 32, 0x1000, 0]);
        note(&mut h, TABLE, &[4 << 32, 0x4000, 0]);
        note(&mut h, Plain::GRAPHICS_CONSTANT as u64, &[6, 77, 2]);
        note(&mut h, Plain::STENCIL_REF as u64, &[9]);
        run(&mut h, TABLE, &[3 << 32, 0x2000, 0]);
        run(&mut h, pipeline, &[12]);
        run(&mut h, HEAPS, &[1, 6]);
        run(&mut h, Plain::GRAPHICS_CONSTANT as u64, &[6, 78, 2]);
        let made = calls(&h.restore());
        assert_eq!(
            made,
            vec![
                (HEAPS, vec![1, 5]),
                (pipeline, vec![11]),
                (quad, vec![0xff]),
                (TABLE, vec![3 << 32, 0x1000, 0]),
                (GRAPHICS_CONSTANTS, vec![6 | 2 << 32, 1, 77]),
            ]
        );
        // A pipeline set puts the quad mask back: none to set again.
        note(&mut h, pipeline, &[13]);
        assert!(!h.calls.contains_key(&quad));
    }

    /// A slot that changes its kind keeps only the last one's value, so a run that would change
    /// the kind again ends instead of setting a stale one before its second pass.
    #[test]
    fn a_slot_holds_the_kind_last_set() {
        let mut h = Held::default();
        let constants = Plain::GRAPHICS_CONSTANT as u64;
        note(&mut h, Plain::GRAPHICS_VIEW as u64, &[3, 0x9000]);
        assert!(h.calls.contains_key(&(KEY_VIEW | 3)));
        note(&mut h, TABLE, &[3 << 32, 0x1000, 0]);
        assert!(h.calls.contains_key(&(KEY_TABLE | 3)) && !h.calls.contains_key(&(KEY_VIEW | 3)));
        assert!(!h.constants_known(constants, &[3, 1, 0]));
        note(&mut h, constants, &[3, 1, 0]);
        assert!(h.constants_known(constants, &[3, 2, 0]) && !h.constants_known(constants, &[3, 2, 1]));
        assert!(!h.calls.contains_key(&(KEY_TABLE | 3)));
        note(&mut h, Plain::GRAPHICS_VIEW as u64, &[3, 0x9000]);
        assert!(!h.constants_known(constants, &[3, 2, 0]));
    }
}

/// What a call is to a run of mesh prepasses being held ([`run_part`]).
enum Part {
    /// Held: a mesh dispatch of a listed program, its record's pages a group.
    Mesh(u32),
    /// Held: (in a run) state that a draw takes.
    Held,
    /// It ends the run (made first, [`flush_run`]) and is made as before.
    Ends,
}

/// `LARP_MESH_PREPASS_DRAWS=1`: draws of programs not prepassed stay inside a held run.
fn draws_in_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MESH_PREPASS_DRAWS").is_ok_and(|v| v.trim() == "1"))
}

/// Whether `op` may be a mesh dispatch.
fn is_mesh(op: u64) -> bool {
    op == Plain::DISPATCH_MESH as u64 || op == Plain::DISPATCH_MESH_X as u64 || op == Plain::EXECUTE_INDIRECT as u64
}

/// [`Part`] of the call `op` (words `w`), with `held` so far on `list`.
fn run_part(op: u64, w: &[u64], list: This, held: &Held) -> Part {
    let run = &held.run;
    if is_mesh(op) || op == Plain::DRAW as u64 || op == Plain::DRAW_INDEXED as u64 {
        // The pipeline the call draws with: the run's last set, else the list's.
        let mut pipeline: This = held.run_pipeline as This;
        if pipeline.is_null() {
            super::with_state(list, |_, s| pipeline = s.current_pipeline());
        }
        let Some(p) = crate::pipeline::host_pipeline(pipeline) else { return Part::Ends };
        // (a compute pipeline: an indirect dispatch)
        if p.compute {
            return Part::Ends;
        }
        // The experimental route admits only one plain mesh indirect record.
        // Its GPU admission kernel sends out-of-bound work to the original shader.
        if crate::prepass_recovery::on() {
            if op != Plain::EXECUTE_INDIRECT as u64 || !p.mesh
                || w.get(1).copied() != Some(1)
                || !matches!(crate::signature::layout(w[0] as This), Some((12, [[10, ..]])))
            {
                return Part::Ends;
            }
            return crate::pipeline::prepass_pipelines(pipeline)
                .and_then(|(_, _, f)| crate::prepass_recovery::group_pages_valid(f.layout.group_pages()).then_some(Part::Mesh(f.layout.group_pages())))
                .unwrap_or(Part::Ends);
        }
        // Unrouted GPU-produced counts are not proven allocation bounds.
        if op == Plain::EXECUTE_INDIRECT as u64 && p.mesh {
            return Part::Ends;
        }
        if is_mesh(op)
            && p.mesh
            && let Some((_, _, forms)) = crate::pipeline::prepass_pipelines(pipeline)
        {
            return Part::Mesh(forms.layout.group_pages());
        }
        // Another draw in a run, with `LARP_MESH_PREPASS_DRAWS=1`: drawn in its place by the
        // run's second pass (the first's compute forms write only the prepass buffer, which no
        // draw reads but the thin ones). Off by default: with it, wider lists showed artifacts.
        return if run.is_empty() || !draws_in_runs() { Part::Ends } else { Part::Held };
    }
    if run.is_empty() {
        return Part::Ends;
    }
    match key(op, w) {
        // (quad masked draws are not prepassed)
        Key::Call(k) if k == Plain::QUAD_MASK as u64 => Part::Ends,
        // State whose value before the run is known (set again before its second pass).
        Key::Call(k) if held.calls.contains_key(&k) => Part::Held,
        Key::Call(_) | Key::Not => Part::Ends,
        Key::Constants if held.constants_known(op, w) => Part::Held,
        Key::Constants => Part::Ends,
        Key::Compute => Part::Held,
    }
}

/// Makes the held run of mesh prepasses on `list`: its calls once with each mesh dispatch's
/// compute form alone (`crate::draw::PrepassPass::Compute`), one wait for all of them, the state
/// the run started from set again and its calls again with the thin draws (`Thin`). Its calls
/// are then noted ([`Held::note`]); the streams made, to keep like chunks, are given back.
fn flush_run(list: This, held: &mut Held, abandoned: &AtomicBool) -> Vec<Vec<u64>> {
    use crate::draw::PrepassPass;
    held.draws = 0;
    held.pages = 0;
    held.run_pipeline = 0;
    if held.run.is_empty() || list.is_null() {
        held.run.clear();
        return Vec::new();
    }
    let mut second = held.restore();
    let calls = std::mem::take(&mut held.run);
    second.extend_from_slice(&calls);
    if crate::prepass_recovery::on() {
        super::with_state(list, |l, s| s.set_prepass_pass(l, PrepassPass::Admit));
        translate(list, &calls, abandoned, None);
    }
    super::with_state(list, |l, s| s.set_prepass_pass(l, PrepassPass::Compute));
    translate(list, if crate::prepass_recovery::on() { &second } else { &calls }, abandoned, None);
    super::with_state(list, |l, s| s.set_prepass_pass(l, PrepassPass::Thin));
    translate(list, &second, abandoned, None);
    if crate::prepass_recovery::on() {
        // `LARP_MESH_PREPASS_BOUNDED`: the dispatches the batch's full page counter refused
        // (always its last ones) run as the next batch, after every draw of this one.
        super::with_state(list, |_, s| s.set_prepass_round(1));
        for pass in [PrepassPass::Admit, PrepassPass::Compute, PrepassPass::Thin] {
            super::with_state(list, |l, s| s.set_prepass_pass(l, pass));
            translate(list, &second, abandoned, None);
        }
    }
    super::with_state(list, |l, s| s.set_prepass_pass(l, PrepassPass::Both));
    let mut k = 0;
    while k < calls.len() {
        let (op, len) = (calls[k] & 0xffff, (calls[k] >> 16) as usize);
        held.note(op, &calls[k + 1..(k + 1 + len).min(calls.len())]);
        k += 1 + len;
    }
    vec![calls, second]
}

// ---------------------------------------------------------------------------
// The calls made of the words.

/// Makes the calls of a stream on `list`: how many, and whether the last
/// one closed it. A recording let go of passes its calls over (all but
/// its reset and close, and the upload blocks it took).
fn translate(list: This, stream: &[u64], abandoned: &AtomicBool, held: Option<&mut Held>) -> (u64, bool) {
    translate_as(list, stream, abandoned, held, false)
}

/// Makes the calls of `stream`, a whole recording, on `list`, one with a compute list: whether the
/// last one closed it. `None` where a use in it can only be on a direct list: nothing of it is left
/// in `list`, and the stream still holds its upload blocks, for the list it is made on instead.
fn translate_native(list: This, stream: &[u64], abandoned: &AtomicBool) -> Option<bool> {
    let (_, closed) = translate_as(list, stream, abandoned, None, true);
    if super::direct_only(list) {
        super::discard_back(list, closed);
        return None;
    }
    // SAFETY: a list of ours, which this thread translates.
    let back = unsafe { &mut *list.cast_mut().cast::<List>() };
    take_uploads(stream, &mut back.uploads.lock().unwrap_or_else(|e| e.into_inner()));
    Some(closed)
}

/// The upload blocks named by `stream`, whose calls were made with `trial`, go to `uploads`.
fn take_uploads(mut stream: &[u64], uploads: &mut Vec<Vec<u8>>) {
    while let Some((&head, rest)) = stream.split_first() {
        let Some((w, after)) = rest.split_at_checked((head >> 16) as usize) else { return };
        stream = after;
        if head & 0xffff == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once; the calls were made of a borrow of it.
            let Upload(block, ..) = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            uploads.push(block);
        }
    }
}

/// [`translate`]; with `trial` the upload blocks stay the stream's, and it ends at the first use that
/// can only be on a direct list ([`translate_native`]).
fn translate_as(
    list: This,
    stream: &[u64],
    abandoned: &AtomicBool,
    mut held: Option<&mut Held>,
    trial: bool,
) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = abandoned.load(Acquire);
    while i < stream.len() {
        if trial && super::direct_only(list) {
            break;
        }
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let whole = &stream[i..(i + 1 + len).min(stream.len())];
        let w = &stream[i + 1..(i + 1 + len).min(stream.len())];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = abandoned.load(Acquire);
        }
        if op == UPLOAD && trial {
            // SAFETY: made by `allocate_upload`; the stream keeps it.
            let Upload(_, place, size) = unsafe { &*(w[0] as *const Upload) };
            // SAFETY: a list of ours, which this thread translates.
            let back = unsafe { &*list.cast::<List>() };
            if back.host.is_some() && !skip {
                back.state.lock().unwrap_or_else(|e| e.into_inner()).upload_block(*place, *size);
            }
            continue;
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let Upload(block, place, size) = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours, which this thread translates.
            let back = unsafe { &mut *list.cast_mut().cast::<List>() };
            back.uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
            if back.host.is_some() && !skip {
                back.state.lock().unwrap_or_else(|e| e.into_inner()).upload_block(place, size);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        // `LARP_MESH_PREPASS`: mesh dispatches of a listed program with only state set between
        // them are held back as a run, made in two passes at its end ([`flush_run`]).
        if let Some(held) = held.as_deref_mut()
            && crate::pipeline::prepass_on()
        {
            match run_part(op, w, list, held) {
                Part::Mesh(group_pages) => {
                    if crate::prepass_recovery::on() {
                        // GPU-side atomic page-budget admission bounds arena usage
                        // exactly per batch, so CPU only caps draw count per batch.
                        if held.draws >= crate::prepass_recovery::MAX_BATCH_DRAWS {
                            let kept = flush_run(list, held, abandoned);
                            held.kept.extend(kept);
                        }
                        held.draws += 1;
                        held.run.extend_from_slice(whole);
                        continue;
                    }
                    let groups = if op == Plain::EXECUTE_INDIRECT as u64 {
                        INDIRECT_GROUPS
                    } else {
                        (w.first().copied().unwrap_or(0) as u32).min(larp_shader::emit::PREPASS_GROUPS)
                    };
                    let pages = groups.saturating_mul(group_pages);
                    if held.draws >= RUN_DRAWS || held.draws > 0 && held.pages.saturating_add(pages) > RUN_PAGES {
                        let kept = flush_run(list, held, abandoned);
                        held.kept.extend(kept);
                    }
                    held.draws += 1;
                    held.pages = held.pages.saturating_add(pages);
                    held.run.extend_from_slice(whole);
                    continue;
                }
                Part::Held => {
                    if op == Plain::SET_PIPELINE as u64 {
                        held.run_pipeline = w.first().copied().unwrap_or(0) as usize;
                    }
                    held.run.extend_from_slice(whole);
                    continue;
                }
                Part::Ends if !held.run.is_empty() => {
                    let kept = flush_run(list, held, abandoned);
                    held.kept.extend(kept);
                }
                Part::Ends => {}
            }
            held.note(op, w);
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset_on(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let carried = w.get(1) == Some(&1);
                if !carried {
                    super::barrier_groups(list, n as u32, std::ptr::null());
                    continue;
                }
                let mut groups: Vec<Group> = Vec::with_capacity(n);
                let mut from = 2 + n;
                for k in 0..n {
                    let head = w[2 + k];
                    let (kind, count) = (head as u32, (head >> 32) as u32);
                    let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                    groups.push(Group { kind, count, records: at(w, from, bytes) });
                    from += bytes.div_ceil(8);
                }
                super::barrier_groups(list, n as u32, groups.as_ptr().cast());
            }
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            TABLE => {
                let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                let (handle, layout) = (w[1], noted.then_some(w[2]));
                with_state(list, |_, s| s.set_table_noted(compute, slot, handle, layout));
            }
            ROOT_VIEW => {
                let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                let (address, size) = (w[1], w[2]);
                with_state(list, |_, s| s.set_view(compute, slot, address, size));
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            #[cfg(test)]
            PROBE => {
                if !parts_tests::gate(w) {
                    order_tests::seen(w);
                }
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others
/// with the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 56] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    // (Kept as they are, written here so the table says so: they do not
    // touch the list.)
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

#[cfg(test)]
mod list_first_tests {
    use super::move_first;
    use std::collections::VecDeque;

    /// `LARP_LIST_FIRST` (vfrcp acf8bd5): the recordings a submission waits for go ahead of the
    /// queue in the submission's order; one already taken (not queued) is not put back; the
    /// others keep their order. Must fail: the queue as it was, and the submission's lists in
    /// reverse, are not what comes out.
    #[test]
    fn a_submissions_recordings_go_first_in_its_order() {
        let mut ready: VecDeque<u32> = [1, 2, 3, 4, 5, 6].into();
        move_first(&mut ready, &[5, 2, 9, 3], |a, b| a == b);
        assert_eq!(ready, [5, 2, 3, 1, 4, 6]);
        assert_ne!(ready, [1, 2, 3, 4, 5, 6], "nothing moved");
        assert_ne!(ready, [3, 2, 5, 1, 4, 6], "the submission's order reversed");
        let mut none: VecDeque<u32> = [7, 8].into();
        move_first(&mut none, &[1, 2], |a, b| a == b);
        assert_eq!(none, [7, 8], "nothing of the submission queued: as it was");
        let mut empty: VecDeque<u32> = VecDeque::new();
        move_first(&mut empty, &[1], |a, b| a == b);
        assert!(empty.is_empty());
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn the_pool_keeps_at_most_its_bytes() {
        let mut pool = Pool::new();
        // 1,024 streams grown to the most a stream may be kept at: 48 MiB
        // without the ceiling.
        for _ in 0..1024 {
            pool.keep(Vec::with_capacity(16 * CHUNK));
        }
        assert!(pool.bytes <= POOL_BYTES, "{} bytes kept", pool.bytes);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        // Bigger than a stream is kept at: freed.
        let before = pool.streams.len();
        let mut pool2 = Pool::new();
        pool2.keep(Vec::with_capacity(16 * CHUNK + 1));
        assert!(pool2.streams.is_empty() && pool2.bytes == 0);
        // Taking gives the bytes back, and room for another.
        let s = pool.take().expect("a stream kept");
        assert!(s.is_empty());
        assert_eq!(pool.streams.len(), before - 1);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        pool.keep(s);
        assert_eq!(pool.streams.len(), before);
        assert!(pool.bytes <= POOL_BYTES);
    }

    #[test]
    fn streams_of_the_usual_size_are_kept_as_before() {
        let mut pool = Pool::new();
        for _ in 0..2000 {
            pool.keep(Vec::with_capacity(chunk() + 256));
        }
        // The count, not the bytes, is what stops them (5 MiB < 8 MiB).
        assert_eq!(pool.streams.len(), 1024);
        assert!(pool.bytes <= POOL_BYTES);
        while pool.take().is_some() {}
        assert_eq!(pool.bytes, 0);
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    /// Methods of the list table that a list written down may keep as they
    /// are: they do not touch the list's host side, or only for PIX (a
    /// front list has no host list, so its markers are logged only).
    fn kept_as_is() -> [*const (); 11] {
        [
            super::super::list_query as *const (),
            super::super::list_release as *const (),
            object::parent_device as *const (),
            super::super::list_type as *const (),
            super::super::ignored_state as *const (),
            super::super::driver_hint as *const (),
            super::super::set_marker as *const (),
            super::super::begin_event as *const (),
            super::super::end_event as *const (),
            super::super::insert_gpu_marker as *const (),
            super::super::insert_timing_marker as *const (),
        ]
    }

    /// Every method the list table implements is written down by a list
    /// whose calls are written down, or is one of [`kept_as_is`]: a method
    /// added to the table later and not written down would reach the front
    /// list, which has no host list, and its call would be lost.
    #[test]
    fn every_implemented_list_method_is_written_down_or_kept_on_purpose() {
        let missing = object::d3d12_object(object::missing_table::<LIST, 160>());
        let kept = kept_as_is();
        for newer in [false, true] {
            let plain = super::super::list_table(newer);
            let thin = table(newer);
            for slot in 0..160 {
                if plain[slot] == missing[slot] {
                    assert_eq!(thin[slot], missing[slot], "slot {slot} (newer {newer}) is new in the thin table only");
                    continue;
                }
                if kept.contains(&plain[slot]) {
                    continue;
                }
                assert_ne!(
                    thin[slot], plain[slot],
                    "slot {slot} (newer {newer}): implemented by the list table but not written down (thin::MINE)"
                );
            }
        }
    }
}

#[cfg(test)]
mod table_lock_tests {
    use super::*;

    /// No lock of table `i` is held for writing.
    fn free(i: usize) -> bool {
        LOCKS[i][..lanes()].iter().all(|s| s.0.try_read().is_ok())
    }

    #[test]
    fn a_rewrite_keeps_draws_from_the_tables_it_writes_and_no_others() {
        // Outside a rewrite nothing is taken.
        table_writing(6);
        assert!(free(6));
        let rewrite = Rewriting::begin();
        assert!(free(6) && free(9));
        table_writing(6);
        table_writing(6);
        assert!(!free(6) && free(9));
        // A second table of the same rewrite (a block's setter binding another).
        table_writing(9);
        assert!(!free(6) && !free(9));
        drop(rewrite);
        assert!(free(6) && free(9) && !rewriting());
    }
}

#[cfg(test)]
mod upload_tests {
    use super::super::*;

    pub(super) fn closed_list() -> Box<List> {
        let mut list = Box::new(List {
            object: Object::new(&NEWER_LIST_FUNCTIONS),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            native: false,
            loose: false,
            host: None,
            state: Default::default(),
            earlier: Vec::new(),
            gate: Vec::new(),
            taken: std::sync::atomic::AtomicBool::new(false),
            worked: std::sync::atomic::AtomicBool::new(false),
            syncs: std::sync::atomic::AtomicU32::new(0),
            open_events: std::sync::Mutex::new(OpenEvents::default()),
            thin: thin::Front::default(),
        });
        list.thin.closed = true;
        list
    }

    /// A list closed (or never recorded) still gets a block, aligned and
    /// kept until its next reset, as without the deferral: the title reads
    /// through the pointer it is given.
    #[test]
    fn a_closed_list_still_gets_an_upload_block() {
        let list = closed_list();
        let this: This = (&*list as *const List).cast();
        let place = super::allocate_upload(this, 100, 256);
        assert!(!place.is_null());
        assert_eq!(place as usize % 256, 0);
        // SAFETY: 100 bytes were handed out.
        unsafe { std::ptr::write_bytes(place, 0xab, 100) };
        assert_eq!(list.thin.unrecorded.len(), 1);
        assert!(list.thin.words.is_empty(), "nothing is written down on a closed list");
    }
}

#[cfg(test)]
mod order_tests {
    //! The title-visible order (perf/larp-defer-lists, our port): a title
    //! list's calls are translated in the order it made them, across chunks
    //! and with threads competing to translate, and its submission
    //! ([`Recording::wait`] with `whole`, as [`submitted`] calls it) returns
    //! only once every call is translated, also when no thread of ours took
    //! it. A planted break (two chunks swapped) must be caught.
    use super::*;
    use std::collections::HashMap;

    static SEEN: Mutex<Option<HashMap<u64, Vec<u64>>>> = Mutex::new(None);

    /// A [`PROBE`] call translated: its words are `[tag, sequence]`.
    pub(super) fn seen(w: &[u64]) {
        let mut seen = held(&SEEN);
        seen.get_or_insert_with(HashMap::new).entry(w[0]).or_default().push(w[1]);
    }

    fn taken(tag: u64) -> Vec<u64> {
        held(&SEEN).as_mut().and_then(|m| m.remove(&tag)).unwrap_or_default()
    }

    /// Records `n` probes (many chunks: three words each, `CHUNK` = 384) on a
    /// fresh front, then closes it; `helpers` threads meanwhile keep asking
    /// for what was handed over so far (as an upscaler's call or a method not
    /// written down does, [`for_external`]). Returns the recording.
    fn record(tag: u64, n: u64, helpers: usize, plant: bool) -> Arc<Recording> {
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        let recording = front.recording.clone().expect("begun");
        recording.planted_reorder.store(plant, Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let threads: Vec<_> = (0..helpers)
            .map(|_| {
                let (r, stop) = (recording.clone(), stop.clone());
                std::thread::spawn(move || {
                    while !stop.load(Acquire) {
                        r.wait(false);
                        std::thread::yield_now();
                    }
                })
            })
            .collect();
        for k in 0..n {
            front.put(PROBE, &[tag, k]);
        }
        front.close();
        front.submitted = true;
        stop.store(true, Release);
        for t in threads {
            t.join().unwrap();
        }
        recording
    }

    /// Whether the probes came out as recorded: `Err` names the first place
    /// they did not.
    fn in_order(seen: &[u64], n: u64) -> Result<(), String> {
        if seen.len() as u64 != n {
            return Err(format!("{} of {n} calls translated", seen.len()));
        }
        match seen.iter().enumerate().find(|&(i, &k)| i as u64 != k) {
            Some((i, k)) => Err(format!("call {i} translated as call {k}")),
            None => Ok(()),
        }
    }

    #[test]
    fn a_lists_calls_are_translated_in_order_across_chunks_and_threads() {
        let n = 20 * CHUNK as u64;
        let recording = record(0xa1, n, 3, false);
        // The submission: waits for the whole list (translates the rest here).
        recording.wait(true);
        assert!(recording.done(), "a submission returned before its list was translated");
        assert_eq!(recording.translated.load(Acquire), recording.handed.load(Acquire));
        in_order(&taken(0xa1), n).unwrap();
    }

    #[test]
    fn a_submission_translates_its_list_itself_when_no_thread_took_it() {
        let n = 5 * CHUNK as u64;
        let recording = record(0xa2, n, 0, false);
        // Nothing translated yet: no thread of ours runs in tests.
        assert!(taken(0xa2).is_empty());
        recording.wait(true);
        assert!(recording.done());
        in_order(&taken(0xa2), n).unwrap();
    }

    /// `LARP_SEND_EARLY`'s wait: brief steps while other threads translate end with the whole list
    /// translated in order; with no thread on it, the first step translates it here.
    #[test]
    fn brief_waits_end_with_the_list_translated_in_order() {
        let n = 20 * CHUNK as u64;
        let recording = record(0xa4, n, 3, false);
        let mut steps = 0;
        while !recording.done() {
            recording.wait_brief();
            steps += 1;
            assert!(steps < 100_000, "brief waits never end");
        }
        in_order(&taken(0xa4), n).unwrap();
        let alone = record(0xa5, n, 0, false);
        alone.wait_brief();
        assert!(alone.done(), "a list no thread took is translated by the step");
        in_order(&taken(0xa5), n).unwrap();
        alone.wait_brief();
    }

    /// `LARP_DEFER_WAKE=waiting` on and off: helpers asleep on the list are still woken (or
    /// time out) and the list comes out whole and in order.
    #[test]
    fn wake_only_waiting_keeps_lists_whole_and_in_order() {
        for (mode, tag) in [(1u8, 0xa6u64), (2, 0xa7)] {
            super::TEST_WAKE.store(mode, Relaxed);
            let n = 20 * CHUNK as u64;
            let recording = record(tag, n, 3, false);
            recording.wait(true);
            assert!(recording.done(), "mode {mode}: a submission returned before its list was translated");
            assert_eq!(recording.waiters.load(Relaxed), 0, "mode {mode}: a waiter count was left behind");
            in_order(&taken(tag), n).unwrap_or_else(|e| panic!("mode {mode}: {e}"));
        }
        super::TEST_WAKE.store(0, Relaxed);
    }

    /// The must-fail case: two chunks swapped (planted) must be seen
    /// as out of order by the check above.
    #[test]
    fn a_planted_reorder_of_chunks_is_caught() {
        let n = 5 * CHUNK as u64;
        let recording = record(0xa3, n, 0, true);
        recording.wait(true);
        let seen = taken(0xa3);
        let verdict = in_order(&seen, n);
        assert!(verdict.is_err(), "the order check passed a planted reorder of {} calls", seen.len());
    }
}

#[cfg(test)]
mod async_port_tests {
    use super::{BACKS, backs_of};

    /// VFRCP-ASYNC-PORT-1 (a), a7b1cf0: off, every list of ours is kept in the one pool it
    /// was kept in before (`BACKS[0]`); on, those of the title's compute lists go to their own.
    #[test]
    fn off_keeps_one_pool_for_every_kind() {
        let prev = crate::queues::TEST_ASYNC_COMPUTE.get();
        // (`LARP_NATIVE_COMPUTE_QUEUE=0`: on, the default, it decides and this switch does nothing.)
        let native_was = crate::queues::TEST_NATIVE.replace(Some(false));
        crate::queues::TEST_ASYNC_COMPUTE.set(Some(false));
        for kind in [0u32, 2, 3] {
            assert!(std::ptr::eq(backs_of(kind, false), &BACKS[0]), "off: kind {kind} in the direct pool");
        }
        crate::queues::TEST_ASYNC_COMPUTE.set(Some(true));
        assert!(std::ptr::eq(backs_of(0, false), &BACKS[0]), "on: a direct title list in the direct pool");
        if crate::queues::for_kind(2) == crate::queues::COMPUTE {
            assert!(std::ptr::eq(backs_of(2, false), &BACKS[1]), "on: a compute title list in the compute pool");
        }
        crate::queues::TEST_NATIVE.set(native_was);
        crate::queues::TEST_ASYNC_COMPUTE.set(prev);
    }
}

/// `LARP_NATIVE_COMPUTE_QUEUE` (upstream #530 to #532): what a compute list's recording is, kept whole
/// until its close, and what becomes of it when its translation finds a use for a direct list alone.
#[cfg(test)]
mod native_tests {
    use super::super::*;
    use super::{
        begun_loose, BACKS, BARRIER, BARRIER_GROUPS, CHUNK, CLEAR_DSV, CLEAR_RTV, CLOSE, COPY_TEXTURE, Detail, Front, HEAPS, Plain, RESET, ROOT_VIEW,
        Route, TABLE, TARGETS, UPLOAD, Upload, WHOLE_MOST, backs_of, classify, compute_groups, compute_indirect,
        compute_legacy, hands_over, native_compute, placed, take_uploads, translate_as,
    };
    use std::sync::atomic::{AtomicBool, Ordering::Acquire};

    const DISPATCH: u64 = Plain::DISPATCH as u64;

    /// A title's resource of its own memory (no host device): a buffer or a texture of `flags`.
    fn guest_resource(texture: bool, flags: i32) -> This {
        use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: if texture { D3D12_RESOURCE_DIMENSION_TEXTURE2D } else { D3D12_RESOURCE_DIMENSION_BUFFER },
            Width: 64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Layout: if texture { D3D12_TEXTURE_LAYOUT_UNKNOWN } else { D3D12_TEXTURE_LAYOUT_ROW_MAJOR },
            Format: match (texture, flags) {
                (false, _) => DXGI_FORMAT_UNKNOWN,
                (true, 6) => DXGI_FORMAT_D32_FLOAT,
                _ => DXGI_FORMAT_R8G8B8A8_UNORM,
            },
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAGS(flags),
            ..Default::default()
        };
        let mut raw: This = std::ptr::null();
        let made = crate::resource::create_committed(
            std::ptr::null(),
            std::ptr::from_ref(&heap).cast(),
            0,
            std::ptr::from_ref(&desc).cast(),
            0,
            std::ptr::null(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut raw,
        );
        assert_eq!(made, S_OK);
        raw // (kept to the end of the test process)
    }

    fn stream(op: u64) -> Vec<u64> {
        vec![RESET | 1 << 16, 0, op, CLOSE]
    }

    #[test]
    fn only_a_whole_recording_without_graphics_goes_on_a_compute_list() {
        assert_eq!(classify(&[RESET | 1 << 16, 0, DISPATCH | 3 << 16, 1, 1, 1, CLOSE]), Route::Native);
        assert_eq!(classify(&[RESET | 1 << 16, 0, HEAPS, CLOSE]), Route::Idle);
        assert!(Route::Native.native() && Route::Idle.native());
        // No close: more may follow.
        for early in [&[RESET | 1 << 16, 0, DISPATCH][..], &[RESET | 1 << 16], &[RESET, CLOSE, DISPATCH]] {
            let route = classify(early);
            assert!(!route.native(), "{early:?}: {route:?}");
        }
        for op in [TARGETS, CLEAR_DSV, CLEAR_RTV, Plain::DRAW as u64, Plain::BEGIN_QUERY as u64, super::PROBE] {
            assert_eq!(classify(&stream(op)), Route::Graphics, "op {op}");
        }
        for op in [COPY_TEXTURE, Plain::COPY_BUFFER as u64, Plain::COPY_RESOURCE as u64] {
            assert_eq!(classify(&stream(op)), Route::Copy, "op {op}");
        }
        assert_eq!(classify(&stream(BARRIER)), Route::Legacy);
        assert_eq!(classify(&stream(Plain::EXECUTE_INDIRECT as u64)), Route::Indirect);
        // A table or a view of the compute stage (bit 0), not of the graphics stages.
        for op in [TABLE, ROOT_VIEW] {
            assert_eq!(classify(&[op | 1 << 16, 1, DISPATCH, CLOSE]), Route::Native);
            assert_eq!(classify(&[op | 1 << 16, 0, DISPATCH, CLOSE]), Route::Graphics);
        }
    }

    /// `LARP_COMPUTE_ON_GRAPHICS`: a list with a named program goes on a direct list, no other does, and
    /// with nothing named all go where they went.
    #[test]
    fn a_list_with_a_named_program_is_made_for_the_graphics_queue() {
        let set = Plain::SET_PIPELINE as u64 | 1 << 16;
        let list = |p: u64| [RESET | 1 << 16, 0, set, 7, DISPATCH | 3 << 16, 1, 1, 1, set, p, DISPATCH | 3 << 16, 1, 1, 1, CLOSE];
        let hashes = |p: This| std::iter::once(if p as usize == 8 { "a1f6cdf8874960a9" } else { "0000000000000000" });
        let before = crate::queuefold::TEST_PICKS.replace(Some(&[]));
        assert_eq!(placed(&list(8), hashes), Route::Native, "off");
        crate::queuefold::TEST_PICKS.set(Some(&["a1f6cdf8874960a9"]));
        assert_eq!(placed(&list(8), hashes), Route::Asked);
        assert_eq!(placed(&list(9), hashes), Route::Native);
        assert_eq!(placed(&list(0), hashes), Route::Native);
        assert!(!Route::Asked.native());
        // Bindings alone, and what no compute list takes, stay what they are.
        assert_eq!(placed(&[RESET | 1 << 16, 0, set, 8, CLOSE], hashes), Route::Idle);
        assert_eq!(placed(&[RESET | 1 << 16, 0, set, 8, DISPATCH | 3 << 16, 1, 1, 1], hashes), Route::Early);
        crate::queuefold::TEST_PICKS.set(before);
    }

    /// `LARP_NATIVE_COMPUTE_RT`: a recording handed over for a call outside the stream stays on a compute
    /// list; one that holds a call for a direct list, or got too long, does not; off, none does.
    #[test]
    fn a_list_with_builds_stays_on_a_compute_list() {
        let begun = [RESET | 1 << 16, 0, DISPATCH | 3 << 16, 1, 1, 1];
        assert!(begun_loose(classify(&begun), begun.len(), true));
        assert!(!begun_loose(classify(&begun), begun.len(), false), "off");
        assert!(!begun_loose(classify(&[RESET | 1 << 16, 0, Plain::DRAW as u64]), 3, true));
        assert!(!begun_loose(classify(&[RESET | 1 << 16, 0, DISPATCH, CLOSE]), 4, true), "whole: as it is");
        assert!(!begun_loose(Route::Early, WHOLE_MOST, true));
        assert!(!Route::Loose.native(), "never on trial: it cannot be made again");
    }

    #[test]
    fn barrier_groups_are_looked_at_record_by_record() {
        // (count, whether heads and records follow, the heads (count, kind), the records)
        assert!(compute_groups(&[1, 1, 1 << 32, 0x80_0000_0080, 0]), "compute shading");
        assert!(!compute_groups(&[1, 1, 1 << 32, 0x40_0000_0080, 0]), "pixel shading behind it");
        assert!(!compute_groups(&[1, 1, 1 << 32, 0x80_0000_0080]), "cut short");
        assert!(!compute_groups(&[1, 1, 1 << 32, 0x80_0000_0080, 0, 0]), "words left over");
        assert!(!compute_groups(&[]));
        assert_eq!(classify(&[BARRIER_GROUPS | 5 << 16, 1, 1, 1 << 32, 0x80_0000_0080, 0, CLOSE]), Route::Native);
        assert_eq!(classify(&[BARRIER_GROUPS | 5 << 16, 1, 1, 1 << 32, 0x40_0000_0080, 0, CLOSE]), Route::Graphics);
    }

    #[test]
    fn indirect_dispatches_need_their_records_and_count_inside_their_buffers() {
        let b = guest_resource(false, 0) as u64;
        assert_eq!(compute_indirect(&[0; 5]), Err(Detail::IndirectInvalid));
        assert_eq!(compute_indirect(&[0; 6]), Err(Detail::IndirectInvalid));
        for (kind, expected) in [
            (0, Err(Detail::IndirectGraphics)),
            (1, Err(Detail::IndirectGraphics)),
            (10, Err(Detail::IndirectGraphics)),
            (99, Err(Detail::IndirectInvalid)),
            (2, Ok(())),
            (105, Ok(())),
        ] {
            let signature = crate::signature::test_signature(20, vec![[kind, 0, 0, 0]]);
            let s = std::ptr::from_ref(signature.as_ref()) as u64;
            let args = [s, 3, b, 4, b, 60];
            assert_eq!(compute_indirect(&args), expected, "kind {kind}");
            if expected.is_err() {
                continue;
            }
            let mut words = vec![Plain::EXECUTE_INDIRECT as u64 | 6 << 16];
            words.extend(args);
            words.push(CLOSE);
            assert_eq!(classify(&words), Route::Native);
            words.insert(7, Plain::DRAW as u64);
            assert_eq!(classify(&words), Route::Graphics);
            for (slot, bad) in [
                (1, u64::from(u32::MAX)),
                (1, u64::MAX),
                (2, 0),
                (3, 2),
                (3, 8),
                (3, u64::MAX - 3),
                (5, 1),
                (5, 64),
                (5, u64::MAX - 3),
            ] {
                let mut invalid = args;
                invalid[slot] = bad;
                assert_eq!(compute_indirect(&invalid), Err(Detail::IndirectInvalid), "{invalid:?}");
            }
            assert_eq!(compute_indirect(&[s, 0, 0, 0, 0, 0]), Ok(()), "none to run");
        }
        for (stride, count) in [(8, 1), (13, 1), (24, 2), (12, 0)] {
            let signature = crate::signature::test_signature(stride, vec![[2, 0, 0, 0]; count]);
            let s = std::ptr::from_ref(signature.as_ref()) as u64;
            assert_eq!(compute_indirect(&[s, 1, b, 0, 0, 0]), Err(Detail::IndirectInvalid), "{stride} {count}");
        }
    }

    #[test]
    fn legacy_barriers_are_taken_only_as_they_are() {
        let [b, t, uav, twin] =
            [(false, 0), (true, 0), (true, 4), (true, 6)].map(|(texture, flags)| guest_resource(texture, flags) as u64);
        // (count, then kind and flags, the resource, the state before, the state after)
        assert_eq!(compute_legacy(&[0]), Ok(()));
        assert_eq!(compute_legacy(&[2, 2, 0, 0, 0, 2, b, 0, 0]), Ok(()));
        assert_eq!(compute_legacy(&[2, 0, b, 0x201 << 32, 8, 0, t, 0x40 << 32, 0x400]), Ok(()));
        for state in [0x80, 0xc0, 0x4, 0x408, 0x48, 0x40_0000, 0x8000_0000] {
            assert_eq!(compute_legacy(&[2, 2, b, 0, 0, 0, t, state << 32, 0]), Err(Detail::State), "{state:#x}");
            assert_eq!(compute_legacy(&[1, 0, b, 0, state]), Err(Detail::State), "{state:#x}");
        }
        assert_eq!(compute_legacy(&[1, 0, t, 0, 0x200]), Err(Detail::State));
        assert_eq!(compute_legacy(&[1, 0, twin, 0, 8]), Err(Detail::Twin));
        assert_eq!(compute_legacy(&[1, 2, t, 0, 0]), Err(Detail::TextureUav));
        assert_eq!(compute_legacy(&[1, 1, b, 0, 0]), Err(Detail::Alias));
        assert_eq!(compute_legacy(&[1, 1 << 32, b, 0, 0]), Err(Detail::Split));
        assert_eq!(compute_legacy(&[1, 9, b, 0, 0]), Err(Detail::Unknown));
        // Unordered access needs a texture made for it, going in and coming out.
        assert_eq!(compute_legacy(&[1, 0, t, 0, 8]), Err(Detail::TextureUav));
        assert_eq!(compute_legacy(&[1, 0, t, 8 << 32, 0]), Err(Detail::TextureUav));
        assert_eq!(compute_legacy(&[2, 0, uav, 0, 8, 0, uav, 8 << 32, 0]), Ok(()));
        for bad in [&[][..], &[0, 0], &[1, 2, b, 0], &[u64::MAX]] {
            assert_eq!(compute_legacy(bad), Err(Detail::Payload));
        }
        assert_eq!(classify(&[BARRIER | 1 << 16, 0, Plain::DRAW as u64, CLOSE]), Route::Graphics);
    }

    /// Kept whole, nothing goes to be translated at a chunk's size; past [`WHOLE_MOST`] all does, and
    /// the list is a direct one. Off, a chunk goes as before.
    #[test]
    fn a_list_kept_whole_is_handed_over_at_its_close_or_its_most() {
        // (The decision alone: a real hand-over goes to the translating threads.)
        assert!(hands_over(false, CHUNK), "not kept whole: each chunk, as before");
        assert!(!hands_over(true, CHUNK) && !hands_over(true, WHOLE_MOST - 1), "kept whole: held");
        assert!(hands_over(true, WHOLE_MOST), "at its most it goes, and is no longer kept whole");
    }

    /// Off (the default) no list is kept whole and all lists of ours stay in the one pool.
    #[test]
    fn off_nothing_is_looked_at_and_the_pools_are_as_before() {
        let before = crate::queues::TEST_NATIVE.get();
        // (`LARP_ASYNC_COMPUTE`, on by default since 21 Dec, has compute lists of its own.)
        let async_before = crate::queues::TEST_ASYNC_COMPUTE.replace(Some(false));
        crate::queues::TEST_NATIVE.set(Some(false));
        assert!(!native_compute(2));
        assert!(std::ptr::eq(backs_of(2, false), &BACKS[0]));
        crate::queues::TEST_NATIVE.set(Some(true));
        assert!(!native_compute(0) && !native_compute(3), "compute lists alone");
        assert!(std::ptr::eq(backs_of(2, true), &BACKS[1]));
        assert!(std::ptr::eq(backs_of(2, false), &BACKS[0]), "one for the graphics queue is a direct list");
        crate::queues::TEST_ASYNC_COMPUTE.set(async_before);
        crate::queues::TEST_NATIVE.set(before);
    }

    /// A trial leaves the upload blocks with the stream: at its end they go to the list, once; where a
    /// use asked for a direct list it stops there, and the same stream is made on that one.
    #[test]
    fn uploads_go_to_the_list_the_recording_ends_on() {
        let go = AtomicBool::new(false);
        let upload = |size: usize| Box::into_raw(Box::new(Upload(vec![0; size], 0, size as u64))) as u64;
        let uploads = |list: &mut List| list.uploads.get_mut().unwrap().len();
        let this = |list: &mut List| -> This { std::ptr::from_mut(list).cast_const().cast() };

        // Clean: all of it, the blocks taken afterwards.
        let mut clean = super::upload_tests::closed_list();
        let words = [UPLOAD | 1 << 16, upload(32), CLOSE];
        let (_, closed) = translate_as(this(&mut clean), &words, &go, None, true);
        assert!(closed);
        assert_eq!(uploads(&mut clean), 0);
        take_uploads(&words, clean.uploads.get_mut().unwrap());
        assert_eq!(uploads(&mut clean), 1);

        // Asked for a direct list: it stops at once, and the direct list takes the block.
        let (mut host, _log) = crate::host::pix_test_support::mock_host_list();
        host.kind = crate::allocators::COMPUTE;
        host.set_routed(true);
        host.need_direct();
        let mut compute = super::upload_tests::closed_list();
        compute.host = Some(host);
        assert!(direct_only(this(&mut compute)));
        let words = [UPLOAD | 1 << 16, upload(64), CLOSE];
        let (calls, closed) = translate_as(this(&mut compute), &words, &go, None, true);
        assert_eq!((calls, closed), (0, false));
        assert_eq!(uploads(&mut compute), 0);
        let mut direct = super::upload_tests::closed_list();
        let (_, closed) = translate_as(this(&mut direct), &words, &go, None, false);
        assert!(closed);
        assert_eq!(uploads(&mut direct), 1);
    }
}

/// `LARP_SEND_EARLY` from the title's `ExecuteCommandLists` to the card and back, on the real
/// device: `LARP_DEFER_LISTS` and the switch are read once a process, so each case runs in one
/// of its own.
#[cfg(test)]
mod parts_tests {
    use super::*;
    use std::time::{Duration, Instant};

    const CASE: &str = "LARP_TEST_SEND_EARLY_CASE";
    /// The tag of a [`PROBE`] whose translation stands until [`OPEN`].
    const GATE: u64 = 0x6a7e;
    static OPEN: AtomicBool = AtomicBool::new(false);
    static STANDS: AtomicBool = AtomicBool::new(false);

    /// A [`PROBE`] translated; whether it was the gate's.
    pub(super) fn gate(w: &[u64]) -> bool {
        if w[0] != GATE {
            return false;
        }
        STANDS.store(true, Release);
        let until = Instant::now() + Duration::from_secs(20);
        while !OPEN.load(Acquire) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    fn list(probes: u64, tag: u64) -> usize {
        let (mut allocator, mut list) = (std::ptr::null(), std::ptr::null());
        assert_eq!(super::super::create_allocator(std::ptr::null(), 0, &super::super::ALLOCATOR_IIDS[0], &mut allocator), 0);
        assert_eq!(super::super::new_list(0, allocator, std::ptr::null(), &super::super::LIST_IIDS[0], &mut list), 0);
        assert!(is_front(list), "a written-down list");
        for k in 0..probes {
            front(list).put(PROBE, &[tag, k]);
        }
        list as usize
    }

    /// A bottom-of-pipe write of the list's: a word in title memory plus one.
    fn counts(list: usize, word: &'static AtomicU64) {
        static ONE: u64 = 1;
        let what = super::super::Written::Add((&raw const ONE) as usize);
        super::super::defer_write(for_external(list as This), word.as_ptr() as u64, what, 8);
    }

    fn within(limit: Duration, mut what: impl FnMut() -> bool) -> bool {
        let until = Instant::now() + limit;
        while !what() {
            if Instant::now() > until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// The child's part: a submission of two lists whose second stands in translation.
    fn played(early: bool) {
        static FIRST: AtomicU64 = AtomicU64::new(0);
        let host = crate::host::host().expect("a D3D12 device");
        assert!(crate::host::late() && on() && crate::sendearly::on() == early);
        let desc = [0u64; 2];
        let mut queue = std::ptr::null();
        assert_eq!(crate::queue::create(std::ptr::null(), desc.as_ptr().cast(), &super::super::PAGEABLE_IIDS[0], &mut queue), 0);
        let lists = [list(5 * CHUNK as u64, 1), list(1, GATE)];
        counts(lists[0], &FIRST);
        let submits = {
            let queue = queue as usize;
            std::thread::spawn(move || {
                let lists = lists.map(|l| l as This);
                // SAFETY: the queue's table; slot 10 is ExecuteCommandLists.
                let execute: extern "system" fn(This, u32, *const This) =
                    unsafe { std::mem::transmute(*(*(queue as *const Object)).table().add(10)) };
                execute(queue as This, 2, lists.as_ptr());
            })
        };
        assert!(within(Duration::from_secs(10), || STANDS.load(Acquire)), "the second list is being translated");
        let sent = within(Duration::from_secs(if early { 10 } else { 1 }), || FIRST.load(Acquire) == 1);
        assert_eq!(sent, early, "the first list's write landed while the second stood in translation");
        assert!(!submits.is_finished(), "the title's call returns only with the whole submission sent");
        // (The card's clock notes that the queue is empty, and the stretch has a length.)
        std::thread::sleep(Duration::from_millis(60));
        OPEN.store(true, Release);
        submits.join().unwrap();
        assert!(within(Duration::from_secs(10), || FIRST.load(Acquire) == 1), "the first list ran");
        assert!(within(Duration::from_secs(10), || host.unfinished(crate::queues::GRAPHICS) == 0), "all ran");
        // `LARP_CARD_CLOCK` on the real queue: with the first list run alone the card stood while the
        // second was translated; sent together nothing was on the queue before, so no stretch.
        let (stretches, translating) = crate::dryclock::seen();
        if early {
            assert!(stretches >= 1 && translating >= Duration::from_millis(30), "{stretches} {translating:?}");
        } else {
            assert_eq!(translating, Duration::ZERO);
        }
        // Once: the final part does not name it again.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(FIRST.load(Acquire), 1);
    }

    fn child(case: &str) -> String {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "list::thin::parts_tests::a_dry_card_runs_the_first_list_while_the_second_is_translated", "--nocapture"])
            .env(CASE, case)
            .env("LARP_DEFER_LISTS", "1")
            .env("LARP_SEND_EARLY", case)
            .env("LARP_CARD_CLOCK", "1")
            .output()
            .expect("the test binary started again");
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains("1 passed"), "case {case}: {said}");
        said
    }

    /// On: the first list's write lands while the second list still stands in translation. Off (the
    /// control): it does not, the old wait for all lists.
    #[test]
    fn a_dry_card_runs_the_first_list_while_the_second_is_translated() {
        match std::env::var(CASE).as_deref() {
            Ok("1") => played(true),
            Ok(_) => played(false),
            Err(_) => {
                child("1");
                child("0");
            }
        }
    }
}
