//! The uploads ahead of a submission's lists as part of the submission itself: one mechanism, two
//! switches (PACING-2).
//!
//! The thread that submits did the uploads' work inside the stages a frame waits for: each drain of
//! the textures opened a list, recorded a copy a mip level, closed and sent it, and the small
//! buffer uploads went to the copy queue with a signal of their own, whose fence the same thread
//! then polled (`crate::copywait`; 13 to 17 polls, 1.6 to 2.0 ms, in a long frame of the r144
//! drives). Here the uploads of one submission are commands of one stream ([`Cmd`]), which
//! - a thread of its own records while the submitting thread goes on ([`Front::hand_over`]; what it
//!   has not begun when the submission is ready, the submitting thread records itself, so nothing
//!   ever waits for a thread that does not run);
//! - goes to the graphics queue in the next call that queue gets from the submitting thread
//!   ([`Front::arm`], [`Host::with_front`]): mostly the submission's own lists', else that of a send
//!   of the layer's behind it. A signal of that queue, and a mapping taken out of it, send what is
//!   still armed first ([`Host::front_op`]), so the queue has everything in the order it had it.
//!
//! **`LARP_TEX_DRAIN_IN_PRELUDE`**: the drains of the queued texture uploads (`Host::texture_send`).
//! What goes in a submission, and in which order, is `crate::texdrain`'s and unchanged; so is the
//! order on the card: behind every submission before, ahead of every list of this one. The one
//! thing that may read a texture without a submission of its own (`crate::mips::level_image`) is
//! told of the drain once it is on the queue ([`Front::loaded`]).
//!
//! **`LARP_UPLOAD_PRELUDE`** (the idea is skuza-oss/vodka's `LARP_PRELUDE_UPLOADS`, 8dfa9ed and on):
//! the bytes of buffer objects, taken buffers, pieces and the fed heap that a graphics submission
//! takes with it, when they are few ([`uploads_cap`]), are copied by the submission instead of the
//! copy queue: no list, call and signal there, and no wait for its fence. The order that the copy
//! queue's fence gave is kept by three rules ([`Folded`]):
//! - a compute submission goes behind the last graphics submission that carries uploads, as it goes
//!   behind everything the copy queue was sent (`Host::behind_copies`);
//! - a later copy of the copy queue's that writes or reads bytes such a submission still has to
//!   write goes behind it, or the older bytes would come last;
//! - copies into bytes that an earlier copy of the stream writes go behind a barrier ([`Cmd::Again`]).
//!
//! The first rule can hold the compute queue behind the graphics queue where the copy queue was far
//! ahead of both. A submission (by its place in the frame) whose uploads did that leaves its uploads
//! on the copy queue for [`KEPT_FRAMES`] frames.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, MutexGuard};
use std::time::Instant;

use super::*;
use crate::texdrain::Live;

const TEXTURES: &str = "LARP_TEX_DRAIN_IN_PRELUDE";
const UPLOADS: &str = "LARP_UPLOAD_PRELUDE";
static TEXTURES_ON: Live = Live::new();
static UPLOADS_KB: Live = Live::new();

/// `LARP_UPLOAD_PRELUDE=1`: the most a submission carries, in KB. (Past the bus in about 25 us; the
/// frame's 28 MB of the fed heap stay on the copy queue, which runs beside the graphics queue.)
const UPLOADS_KB_DEFAULT: u64 = 512;
const UPLOADS_KB_MOST: u64 = 64 << 10;

/// The cap a value of `LARP_UPLOAD_PRELUDE` says, in KB; 0: off.
fn uploads_kb(value: Option<&str>) -> Result<u64, String> {
    match value.unwrap_or("").trim() {
        "" | "0" => Ok(0),
        "1" => Ok(UPLOADS_KB_DEFAULT),
        kb => match kb.parse::<u64>() {
            Ok(kb) if kb <= UPLOADS_KB_MOST => Ok(kb),
            _ => Err(format!(
                "0 for off, 1 for submissions of at most {UPLOADS_KB_DEFAULT} KB, or that many KB, 2..={UPLOADS_KB_MOST}"
            )),
        },
    }
}

fn textures_at_launch() -> u64 {
    let on = larp_core::switch::on(TEXTURES);
    if on {
        tracing::info!(
            "{TEXTURES}=1: the texture drains are recorded beside the submitting thread and run at the head of their \
             submission's own call"
        );
    }
    u64::from(on)
}

fn uploads_at_launch() -> u64 {
    match uploads_kb(std::env::var(UPLOADS).ok().as_deref()) {
        Ok(0) => 0,
        Ok(kb) => {
            tracing::info!(
                "{UPLOADS}: buffer uploads of at most {kb} KB run at the head of their graphics submission, not on the \
                 copy queue"
            );
            kb
        }
        Err(wants) => {
            tracing::warn!("{UPLOADS} wants {wants}: off");
            0
        }
    }
}

fn textures_on() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(TEXTURES) {
        return larp_core::switch::on_value(TEXTURES, value.as_deref());
    }
    TEXTURES_ON.get(textures_at_launch) != 0
}

/// `LARP_UPLOAD_PRELUDE`'s cap in force, in bytes; 0: off.
fn uploads_cap() -> u64 {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw(UPLOADS) {
        return uploads_kb(value.as_deref()).unwrap_or(0) << 10;
    }
    UPLOADS_KB.get(uploads_at_launch) << 10
}

/// The control port's `tex_drain_in_prelude`, from the next submission on; what it was.
pub fn set_textures_live(on: bool) -> bool {
    TEXTURES_ON.set(u64::from(on), textures_at_launch) != 0
}

/// The control port's `upload_prelude`, from the next submission on: as the switch's value; the caps
/// before and now, in KB.
pub fn set_uploads_live(value: &str) -> Result<(u64, u64), String> {
    let kb = uploads_kb(Some(value)).map_err(|wants| format!("upload_prelude: {wants}"))?;
    Ok((UPLOADS_KB.set(kb, uploads_at_launch), kb))
}

/// A resource a command names. The stream does not hold it: whoever queued the command gave the
/// resource to be retired with the submission, which ends long after its commands are recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Of(*mut c_void);

// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for Of {}

impl Of {
    fn new(resource: &ID3D12Resource) -> Of {
        Of(resource.as_raw())
    }

    /// # Safety
    /// The resource is alive.
    unsafe fn get(&self) -> &ID3D12Resource {
        // SAFETY: a live interface pointer (the caller's), borrowed as long as `self`.
        unsafe { ID3D12Resource::from_raw_borrowed(&self.0) }.expect("a resource")
    }
}

/// A command of the stream.
#[derive(Clone, Copy)]
enum Cmd {
    /// A texture from one state to another. Neighbours are one barrier call.
    Move(Of, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES),
    /// A texture's subresource from an upload buffer.
    Level { into: Of, level: u32, from: Of, at: D3D12_PLACED_SUBRESOURCE_FOOTPRINT },
    /// A texture's subresource from another's.
    Card { into: Of, level: u32, from: Of, source: u32 },
    /// Bytes of a buffer from an upload buffer.
    Bytes { into: Of, at: u64, from: Of, offset: u64, len: u64 },
    /// Copies behind this write bytes that ones before it write.
    Again,
    /// The moves behind this are another barrier call: they may be of the textures before it.
    Part,
}

/// What a recorded stream is written to: a command list, or a test's notes.
trait Sink {
    fn moves(&mut self, moves: &[(Of, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)]);
    fn copy(&mut self, copy: &Cmd);
    fn again(&mut self) -> windows::core::Result<()>;
}

/// Records `cmds`. Every buffer copied into goes back to the common state at the end, as the end of
/// a call of its own would take it (`seal_copies`): what follows in the same call finds it there.
fn record(cmds: &[Cmd], sink: &mut impl Sink) -> windows::core::Result<()> {
    let mut moves = Vec::new();
    let mut into: Vec<Of> = Vec::new();
    for cmd in cmds {
        if let &Cmd::Move(texture, from, to) = cmd {
            moves.push((texture, from, to));
            continue;
        }
        if !moves.is_empty() {
            sink.moves(&moves);
            moves.clear();
        }
        match cmd {
            Cmd::Again => sink.again()?,
            Cmd::Part => {}
            copy => {
                if let Cmd::Bytes { into: buffer, .. } = copy
                    && into.last() != Some(buffer)
                {
                    into.push(*buffer);
                }
                sink.copy(copy);
            }
        }
    }
    into.sort_unstable();
    into.dedup();
    moves.extend(into.into_iter().map(|b| (b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)));
    if !moves.is_empty() {
        sink.moves(&moves);
    }
    Ok(())
}

/// An open command list of ours.
struct Recorder<'a> {
    list: &'a ID3D12GraphicsCommandList,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

impl Sink for Recorder<'_> {
    fn moves(&mut self, moves: &[(Of, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)]) {
        self.barriers.clear();
        // SAFETY: live resources ([`Of`]), in the states named; an open list this thread alone records.
        unsafe {
            self.barriers.extend(moves.iter().map(|(r, from, to)| transition(r.get(), *from, *to)));
            self.list.ResourceBarrier(&self.barriers);
        }
    }

    fn copy(&mut self, copy: &Cmd) {
        let texture = |of: &Of, level: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: the interface pointer, borrowed: the location never drops it.
            pResource: unsafe { std::mem::transmute_copy(of) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
        };
        // SAFETY: as above; footprints, subresources and ranges inside their resources, as whoever
        // queued the copy worked them out.
        unsafe {
            match copy {
                Cmd::Level { into, level, from, at } => {
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(from),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *at },
                    };
                    self.list.CopyTextureRegion(&texture(into, *level), 0, 0, 0, &from, None);
                }
                Cmd::Card { into, level, from, source } => {
                    self.list.CopyTextureRegion(&texture(into, *level), 0, 0, 0, &texture(from, *source), None);
                }
                Cmd::Bytes { into, at, from, offset, len } => {
                    self.list.CopyBufferRegion(into.get(), *at, from.get(), *offset, *len);
                }
                Cmd::Move(..) | Cmd::Again | Cmd::Part => {}
            }
        }
    }

    fn again(&mut self) -> windows::core::Result<()> {
        let list7 = self.list.cast::<ID3D12GraphicsCommandList7>()?;
        let global = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
        };
        // SAFETY: an open list; the barrier lives until the call returns.
        unsafe { list7.Barrier(&[group]) };
        Ok(())
    }
}

/// Records `cmds` into `list`, open; closed too with `close`.
fn record_list(list: &ID3D12GraphicsCommandList, cmds: &[Cmd], close: bool) -> windows::core::Result<()> {
    record(cmds, &mut Recorder { list, barriers: Vec::new() })?;
    // SAFETY: an open list of ours.
    if close { unsafe { list.Close() } } else { Ok(()) }
}

type Work = Box<dyn FnOnce() -> windows::core::Result<()> + Send>;

/// A part of the stream to record: by whoever takes it first.
struct Job {
    work: Mutex<Option<Work>>,
    ended: Mutex<Option<windows::core::Result<()>>>,
    over: AtomicBool,
    told: Condvar,
}

impl Job {
    fn new(work: impl FnOnce() -> windows::core::Result<()> + Send + 'static) -> Arc<Job> {
        let (ended, over, told) = (Mutex::default(), AtomicBool::new(false), Condvar::new());
        Arc::new(Job { work: Mutex::new(Some(Box::new(work))), ended, over, told })
    }

    /// Records it here unless another thread began to: whether it did.
    fn run(&self) -> bool {
        let Some(work) = self.work.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return false;
        };
        // (One that panics must not leave the submission waiting for good.)
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
            .unwrap_or_else(|_| Err(windows::Win32::Foundation::E_UNEXPECTED.into()));
        *self.ended.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        self.over.store(true, Ordering::Release);
        self.told.notify_all();
        true
    }

    /// Waits for whoever began it.
    fn wait(&self) -> windows::core::Result<()> {
        // (Mostly it is over or nearly: a sleep and its waking take longer.)
        for _ in 0..2_000 {
            if self.over.load(Ordering::Acquire) {
                break;
            }
            std::hint::spin_loop();
        }
        let mut ended = self.ended.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match ended.take() {
                Some(result) => return result,
                None => ended = self.told.wait(ended).unwrap_or_else(|e| e.into_inner()),
            }
        }
    }
}

/// The threads that record: two, so that a burst is not one thread's.
const HELPERS: usize = 2;
static GIVEN: Mutex<VecDeque<Arc<Job>>> = Mutex::new(VecDeque::new());
static GIVE: Condvar = Condvar::new();

fn give(job: Arc<Job>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        for n in 1..=HELPERS {
            let helper = std::thread::Builder::new().name(format!("larp-front-{n}")).spawn(help);
            if let Err(e) = helper {
                // (The submitting thread records what nobody takes.)
                tracing::warn!(error = %e, "uploads ahead of submissions: a recording thread did not start");
            }
        }
    });
    GIVEN.lock().unwrap_or_else(|e| e.into_inner()).push_back(job);
    GIVE.notify_one();
}

fn help() {
    // At the level of the thread that may wait for it (`crate::submitahead`).
    frame_thread();
    list_first_thread();
    loop {
        let job = {
            let mut given = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match given.pop_front() {
                    Some(job) => break job,
                    None => given = GIVE.wait(given).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let _zone = larp_tracy::zone!("uploads ahead of a submission recorded");
        if job.run() {
            add(HELPED, 1);
        }
    }
}

/// The fewest copies worth another thread's waking: under it they are recorded where they are.
const LEAST: usize = 24;
/// The most copies of one list: a burst is recorded by several threads at once.
const MOST: usize = 512;

fn is_copy(cmd: &Cmd) -> bool {
    !matches!(cmd, Cmd::Move(..) | Cmd::Again | Cmd::Part)
}

/// How many of the first commands hold at most `most` copies.
fn cut(cmds: &[Cmd], most: usize) -> usize {
    let mut copies = 0;
    let past = cmds.iter().position(|c| {
        copies += usize::from(is_copy(c));
        copies > most
    });
    past.unwrap_or(cmds.len())
}

/// A stream whose commands are all in, as it waits for the call that takes it.
struct Armed {
    /// Its lists, in order, with who records them.
    jobs: Vec<(ID3D12GraphicsCommandList, Arc<Job>)>,
    /// It carries buffer uploads.
    uploads: bool,
    /// It carries texture drains.
    drained: bool,
}

thread_local! {
    /// The stream that goes ahead of the next lists this thread sends to the graphics queue
    /// ([`Front::arm`]).
    static ARMED_HERE: std::cell::RefCell<Option<Armed>> = const { std::cell::RefCell::new(None) };
}

impl Armed {
    /// The whole stream recorded: its lists, closed, in order. What no thread has begun is recorded
    /// here; then the ones that others record are waited for.
    fn join(self) -> Vec<Option<ID3D12CommandList>> {
        let _zone = larp_tracy::zone!("the uploads' lists joined");
        let _split = crate::latesplit::within(crate::latesplit::Cause::Front);
        let began = Instant::now();
        // (From the end: the helpers take them from the front.)
        for (_, job) in self.jobs.iter().rev() {
            job.run();
        }
        let mut lists = Vec::with_capacity(self.jobs.len() + 8);
        for (list, job) in &self.jobs {
            let recorded = job.wait().and_then(|()| {
                if crate::cardzones::on() {
                    // (The card's times of a list are this thread's: closed behind their last mark.)
                    crate::cardzones::layer_close(list);
                    crate::cardzones::layer_last(list);
                    // SAFETY: an open list of ours, recorded.
                    unsafe { list.Close() }?;
                }
                list.cast::<ID3D12CommandList>()
            });
            match recorded {
                Ok(list) => lists.push(Some(list)),
                Err(e) => fail(format_args!("the uploads ahead of a submission could not be recorded ({e})")),
            }
        }
        let took = began.elapsed();
        if self.drained {
            crate::texdrain::later(took);
        }
        add(LISTS, lists.len() as u64);
        add(WAITED_NS, took.as_nanos() as u64);
        WAITED_MOST.fetch_max(took.as_nanos() as u64, Relaxed);
        lists
    }
}

/// The uploads ahead of one submission.
pub(super) struct Front {
    textures: bool,
    /// The most bytes of buffer uploads it carries; 0: none.
    cap: u64,
    /// Its place among the frame's graphics submissions.
    place: usize,
    cmds: Vec<Cmd>,
    /// The copies among `cmds`.
    copies: usize,
    /// What was handed over, in the stream's order, with its lists.
    jobs: Vec<(Small, Arc<Job>)>,
    /// The drained textures: alive until they are on the queue, for their commands and for those who
    /// read one that was moved (`crate::mips::level_image`).
    held: Vec<Arc<crate::texevents::Hosted>>,
    /// Loaded handles whose uploads are in the stream (`crate::mips::sent`).
    loaded: Vec<u64>,
    /// What the buffer uploads write, by buffer.
    written: FastMap<usize, Spans>,
    armed: bool,
    drained: bool,
}

impl Front {
    /// Nothing goes ahead: every send as without the switches.
    pub(super) fn off() -> Front {
        Front {
            textures: false,
            cap: 0,
            place: 0,
            cmds: Vec::new(),
            copies: 0,
            jobs: Vec::new(),
            held: Vec::new(),
            loaded: Vec::new(),
            written: FastMap::default(),
            armed: false,
            drained: false,
        }
    }

    /// For a submission to host queue `queue`; `late`: it is not waited for; `alone`: it has no list of
    /// the title's or the layer's ([`Host::uploads_alone`]).
    pub(super) fn begin(queue: usize, late: bool, alone: bool) -> Front {
        let mut front = Front::off();
        front.textures = textures_on();
        let cap = uploads_cap();
        // (Off where the copies are on the graphics queue already, or the CPU writes the same card
        // memory beside them; in the merged send alone; and where lists come behind them.)
        if cap != 0
            && late
            && !alone
            && queue == crate::queues::GRAPHICS
            && crate::perf_flags::opt_copy_batch()
            && !crate::donorsw::copy_on_graphics()
            && crate::memcard::feed_direct() == crate::memcard::FeedDirect::Off
        {
            front.cap = cap;
            front.place = folded().place(crate::queue::presented());
        }
        front
    }

    /// Whether the texture drains go into it (`LARP_TEX_DRAIN_IN_PRELUDE`).
    pub(super) fn textures(&self) -> bool {
        self.textures
    }

    /// A texture from one state to another.
    pub(super) fn state(&mut self, texture: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
        self.cmds.push(Cmd::Move(Of::new(texture), from, to));
    }

    /// Subresource `level` of texture `into` from upload buffer `from`.
    pub(super) fn level(
        &mut self,
        into: &ID3D12Resource,
        level: u32,
        from: &ID3D12Resource,
        at: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) {
        self.push(Cmd::Level { into: Of::new(into), level, from: Of::new(from), at });
    }

    /// Subresource `level` of texture `into` from subresource `source` of texture `from`.
    pub(super) fn card(&mut self, into: &ID3D12Resource, level: u32, from: &ID3D12Resource, source: u32) {
        self.push(Cmd::Card { into: Of::new(into), level, from: Of::new(from), source });
    }

    fn push(&mut self, copy: Cmd) {
        self.cmds.push(copy);
        self.copies += 1;
    }

    /// A drain's commands are all in; `textures`: what they name. What is worth it is recorded from
    /// here on by another thread.
    pub(super) fn drained(&mut self, host: &Host, textures: impl IntoIterator<Item = Arc<crate::texevents::Hosted>>) {
        self.held.extend(textures);
        self.cmds.push(Cmd::Part);
        self.drained = true;
        add(DRAINS, 1);
        self.hand_over(host);
    }

    /// A loaded handle's upload is in the stream: told once it is on the queue.
    pub(super) fn loaded(&mut self, handle: u64) {
        self.loaded.push(handle);
    }

    /// Whether a submission's `bytes` of buffer uploads go into the stream.
    pub(super) fn carries(&self, bytes: u64) -> bool {
        if self.cap == 0 || bytes == 0 {
            return false;
        }
        if bytes > self.cap {
            add(TOO_MANY, 1);
            return false;
        }
        if folded().keeps(self.place, crate::queue::presented()) {
            add(KEPT, 1);
            return false;
        }
        true
    }

    /// `copies`, in the order their bytes were taken, go into the stream; false, with nothing done:
    /// one reads a buffer that another writes.
    pub(super) fn uploads(&mut self, host: &Host, copies: &[CopyRef<'_>]) -> bool {
        let into: FastSet<usize> = copies.iter().map(|c| c.to.as_raw() as usize).collect();
        if copies.iter().any(|c| into.contains(&(c.from.as_raw() as usize))) {
            add(READ_WRITTEN, 1);
            return false;
        }
        let info = |i: usize| {
            let c = &copies[i];
            (c.to.as_raw() as usize, c.from.as_raw() as usize, c.at, c.offset, c.len, c.class as usize)
        };
        let mut runs = copy_stream::prepare(copies.len(), info, || copy_runs(copies));
        for run in 0..runs.len() {
            if run > 0 {
                self.cmds.push(Cmd::Again);
                add(AGAIN, 1);
            }
            runs.emit(run, info, true, |i, len| {
                let c = &copies[i];
                let (into, from) = (Of::new(c.to), Of::new(c.from));
                self.cmds.push(Cmd::Bytes { into, at: c.at, from, offset: c.offset, len });
                self.copies += 1;
                add(UPLOADED, 1);
                add(UPLOADED_BYTES, len);
            });
        }
        let mut scratch = Vec::new();
        for c in copies.iter().filter(|c| c.len != 0) {
            self.written.entry(c.to.as_raw() as usize).or_default().add(c.at, c.at + c.len, &mut scratch);
        }
        add(FOLDS, 1);
        add(PIECES, copies.iter().filter(|c| matches!(c.class, CopyClass::Pieces)).count() as u64);
        self.hand_over(host);
        true
    }

    /// What of the stream is worth another thread goes to one.
    fn hand_over(&mut self, host: &Host) {
        while self.copies >= LEAST {
            let rest = self.cmds.split_off(cut(&self.cmds, MOST));
            let cmds = std::mem::replace(&mut self.cmds, rest);
            self.copies = self.cmds.iter().filter(|c| is_copy(c)).count();
            let job = self.job(host, cmds);
            give(job);
        }
    }

    /// A list for `cmds`, and the recording of them.
    fn job(&mut self, host: &Host, cmds: Vec<Cmd>) -> Arc<Job> {
        let Some(small) = host.small_list() else {
            fail(format_args!("no host list for the uploads ahead of a submission"));
        };
        crate::cardzones::layer(&small.1, true, "layer: uploads ahead of a submission");
        add(COPIES, cmds.iter().filter(|c| is_copy(c)).count() as u64);
        let (list, close) = (small.1.clone(), !crate::cardzones::on());
        let job = Job::new(move || record_list(&list, &cmds, close));
        self.jobs.push((small, job.clone()));
        job
    }

    /// Whether there is nothing in it to send.
    fn is_empty(&self) -> bool {
        self.cmds.is_empty() && self.jobs.is_empty()
    }

    /// The commands are all in: the stream goes ahead of the next lists this thread sends to the
    /// graphics queue, in their call ([`Host::with_front`]).
    pub(super) fn arm(&mut self, host: &Host) {
        if self.is_empty() || self.armed {
            return;
        }
        if !self.cmds.is_empty() {
            // (Few: recorded by this thread when the call comes.)
            let cmds = std::mem::take(&mut self.cmds);
            self.copies = 0;
            self.job(host, cmds);
        }
        let jobs = self.jobs.iter().map(|((_, list), job)| (list.clone(), job.clone())).collect();
        let armed = Armed { jobs, uploads: !self.written.is_empty(), drained: self.drained };
        let before = ARMED_HERE.with_borrow_mut(|here| here.replace(armed));
        debug_assert!(before.is_none(), "one submission at a time");
        self.armed = true;
    }

    /// The submission `number` was sent; the first signal on the graphics queue behind the stream is
    /// `mark`.
    pub(super) fn sent(mut self, number: u64, mark: u64) {
        if self.armed && ARMED_HERE.with_borrow(Option::is_some) {
            fail(format_args!("the uploads ahead of a submission were not sent with it"));
        }
        for handle in self.loaded.drain(..) {
            crate::mips::sent(handle);
        }
        for (small, _) in self.jobs.drain(..) {
            keep_small(number, small, Vec::new());
        }
        if !self.written.is_empty() {
            folded().sent(mark, self.place, std::mem::take(&mut self.written));
        }
    }
}

impl Drop for Front {
    fn drop(&mut self) {
        if !self.is_empty() && !std::thread::panicking() {
            fail(format_args!("the uploads ahead of a submission were left out of it"));
        }
    }
}

/// How long a submission's uploads stay on the copy queue once the compute queue had to wait for
/// them, in frames.
const KEPT_FRAMES: u64 = 120;
/// The places of a frame's submissions told apart; the later ones are one.
const PLACES: usize = 128;

/// A graphics submission that carries buffer uploads.
struct Flight {
    /// The graphics queue's fence value behind them.
    mark: u64,
    place: usize,
    written: FastMap<usize, Spans>,
}

/// The buffer uploads in graphics submissions the card may not have run (under the submission lock).
#[derive(Default)]
struct Folded {
    flights: VecDeque<Flight>,
    frame: u64,
    /// Graphics submissions of `frame` so far.
    submissions: usize,
    /// By place: the frame from which its uploads may be carried again.
    kept: Vec<u64>,
    /// The graphics queue's value the copy queue was told to wait for.
    copies_behind: u64,
}

static FOLDED: Mutex<Option<Folded>> = Mutex::new(None);
/// Something is in [`Folded::flights`].
static OUT: AtomicBool = AtomicBool::new(false);

struct FoldedGuard(MutexGuard<'static, Option<Folded>>);

fn folded() -> FoldedGuard {
    let mut guard = FOLDED.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_default();
    FoldedGuard(guard)
}

impl std::ops::Deref for FoldedGuard {
    type Target = Folded;
    fn deref(&self) -> &Folded {
        self.0.as_ref().expect("set by folded()")
    }
}

impl std::ops::DerefMut for FoldedGuard {
    fn deref_mut(&mut self) -> &mut Folded {
        self.0.as_mut().expect("set by folded()")
    }
}

impl Folded {
    /// The place in frame `frame` of a graphics submission that begins.
    fn place(&mut self, frame: u64) -> usize {
        if self.frame != frame {
            (self.frame, self.submissions) = (frame, 0);
        }
        self.submissions += 1;
        (self.submissions - 1).min(PLACES - 1)
    }

    fn keeps(&self, place: usize, frame: u64) -> bool {
        self.kept.get(place).is_some_and(|&until| frame < until)
    }

    fn sent(&mut self, mark: u64, place: usize, written: FastMap<usize, Spans>) {
        self.flights.push_back(Flight { mark, place, written });
    }

    /// The graphics queue has run up to `done`.
    fn landed(&mut self, done: u64) {
        while self.flights.front().is_some_and(|f| f.mark <= done) {
            self.flights.pop_front();
        }
    }

    /// The value of the last submission in the air whose uploads write a byte of `touched` (buffer,
    /// from, to).
    fn meets(&self, touched: impl Iterator<Item = (usize, u64, u64)> + Clone) -> Option<u64> {
        let hit = |f: &&Flight| touched.clone().any(|(b, from, to)| f.written.get(&b).is_some_and(|s| s.meets(from, to)));
        self.flights.iter().rev().find(hit).map(|f| f.mark)
    }

    /// The compute queue was told to wait for the uploads in the air: their submissions leave them on
    /// the copy queue for a while.
    fn held_compute(&mut self, frame: u64) {
        for flight in &self.flights {
            if self.kept.len() <= flight.place {
                self.kept.resize(flight.place + 1, 0);
            }
            self.kept[flight.place] = frame + KEPT_FRAMES;
        }
    }
}

impl FoldedGuard {
    /// Whether anything is in the air, for the ones who look without the lock.
    fn told(&self) {
        OUT.store(!self.flights.is_empty(), Relaxed);
    }
}

impl Drop for FoldedGuard {
    fn drop(&mut self) {
        self.told();
    }
}

/// The bytes `copies` write and read, as (buffer, from, to).
fn touched<'a>(copies: &'a [CopyRef<'a>]) -> impl Iterator<Item = (usize, u64, u64)> + Clone + 'a {
    copies.iter().flat_map(|c| {
        [(c.to.as_raw() as usize, c.at, c.at + c.len), (c.from.as_raw() as usize, c.offset, c.offset + c.len)]
    })
}

impl Host {
    /// `lists`, which this thread sends to host queue `queue` now, behind the stream armed on it, if
    /// there is one ([`Front::arm`]).
    #[inline]
    pub(super) fn with_front(&self, queue: usize, lists: &[Option<ID3D12CommandList>]) -> Option<Vec<Option<ID3D12CommandList>>> {
        if queue != crate::queues::GRAPHICS {
            return None;
        }
        let armed = ARMED_HERE.with_borrow_mut(Option::take)?;
        if armed.uploads {
            // Later bytes than the copy queue's.
            self.behind_copies(crate::queues::GRAPHICS);
        }
        let mut all = armed.join();
        add(if lists.is_empty() { OWN_CALLS } else { TAKEN }, 1);
        all.extend_from_slice(lists);
        Some(all)
    }

    /// Host queue `queue` is about to get an operation that has to be behind the stream armed on this
    /// thread, and is no send of lists: the stream goes in a call of its own.
    #[inline]
    pub(super) fn front_op(&self, queue: usize) {
        if let Some(lists) = self.with_front(queue, &[]) {
            self.exec_leaving(queue, &lists, crate::sendjoin::Leaves::Nothing, Ecl::Layer);
        }
    }

    /// The graphics queue's fence value the card has reached.
    fn graphics_done(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.fences[crate::queues::GRAPHICS].GetCompletedValue() }
    }

    /// The compute queue goes behind the buffer uploads that graphics submissions carry, as it goes
    /// behind the copy queue's ([`Host::behind_copies`]).
    #[inline]
    pub(super) fn compute_behind_uploads(&self) {
        if !OUT.load(Relaxed) {
            return;
        }
        let mark = {
            let mut folded = folded();
            folded.landed(self.graphics_done());
            folded.flights.back().map(|f| f.mark)
        };
        if let Some(mark) = mark
            && self.order(crate::queues::COMPUTE, mark, crate::queues::WHY_SEND)
        {
            add(COMPUTE_WAITS, 1);
            folded().held_compute(crate::queue::presented());
        }
    }

    /// The copy queue is about to be sent `copies`: behind a graphics submission in the air whose
    /// uploads write bytes that they write or read, or the older ones would come last.
    #[inline]
    pub(super) fn copies_behind_uploads(&self, copies: &[CopyRef<'_>]) {
        if !OUT.load(Relaxed) || crate::donorsw::copy_on_graphics() {
            return;
        }
        let mut folded = folded();
        folded.landed(self.graphics_done());
        let Some(mark) = folded.meets(touched(copies)).filter(|&mark| mark > folded.copies_behind) else { return };
        // SAFETY: our queue and the graphics queue's fence, at a value whose signal is on that queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.fences[crate::queues::GRAPHICS], mark) } {
            fail(format_args!("the copy queue could not be told to wait for the uploads of a submission ({e})"));
        }
        folded.copies_behind = mark;
        add(COPY_WAITS, 1);
    }
}

const DRAINS: usize = 0;
const COPIES: usize = 1;
const LISTS: usize = 2;
const HELPED: usize = 3;
const TAKEN: usize = 4;
const OWN_CALLS: usize = 5;
const WAITED_NS: usize = 6;
const FOLDS: usize = 7;
const UPLOADED: usize = 8;
const UPLOADED_BYTES: usize = 9;
const PIECES: usize = 10;
const TOO_MANY: usize = 11;
const KEPT: usize = 12;
const READ_WRITTEN: usize = 13;
const AGAIN: usize = 14;
const COPY_WAITS: usize = 15;
const COMPUTE_WAITS: usize = 16;
const N: usize = 17;
/// Since the last lines.
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static WAITED_MOST: AtomicU64 = AtomicU64::new(0);

fn add(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The two switches' lines, over `frames` frames; `signals`: the copy queue's fence signals in them,
/// `polled_us`: the time its fence was polled. Nothing where neither did anything.
pub(super) fn lines(frames: f64, signals: u64, polled_us: u64) {
    let c: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let most = WAITED_MOST.swap(0, Relaxed);
    if frames <= 0.0 {
        return;
    }
    for line in said(&c, most, frames, (textures_on(), uploads_cap() >> 10), signals, polled_us) {
        tracing::info!("{line}");
    }
}

fn said(
    c: &[u64; N],
    most_ns: u64,
    frames: f64,
    (textures, cap_kb): (bool, u64),
    signals: u64,
    polled_us: u64,
) -> Vec<String> {
    let per = |i: usize| c[i] as f64 / frames;
    let mut lines = Vec::new();
    if c[LISTS] != 0 {
        lines.push(format!(
            "uploads ahead of a submission, a frame ({TEXTURES}={}, {UPLOADS}={cap_kb} KB): texture drains joined into \
             preludes {:.1}; {:.0} copies in {:.1} lists, {:.1} of them recorded by the helpers; {:.1} calls took \
             them along, {:.1} calls of their own; the submitting thread recorded or waited {:.3} ms, at \
             most {:.2}",
            u8::from(textures),
            per(DRAINS),
            per(COPIES),
            per(LISTS),
            per(HELPED),
            per(TAKEN),
            per(OWN_CALLS),
            c[WAITED_NS] as f64 / 1e6 / frames,
            most_ns as f64 / 1e6,
        ));
    }
    if cap_kb != 0 || c[FOLDS] != 0 {
        lines.push(format!(
            "upload_pre a frame: calls_folded={:.1} copies={:.1} bytes={:.0} pieces={:.1} fallback={:.1} (too_many={:.1} \
             compute={:.1} read_written={:.1}) split_rw={:.1} copy_waits={:.2} compute_waits={:.2} copy_signals={:.1} \
             copy_wait_us={:.0}",
            per(FOLDS),
            per(UPLOADED),
            per(UPLOADED_BYTES),
            per(PIECES),
            per(TOO_MANY) + per(KEPT) + per(READ_WRITTEN),
            per(TOO_MANY),
            per(KEPT),
            per(READ_WRITTEN),
            per(AGAIN),
            per(COPY_WAITS),
            per(COMPUTE_WAITS),
            signals as f64 / frames,
            polled_us as f64 / frames,
        ));
    }
    lines
}

#[cfg(test)]
#[path = "front_tests.rs"]
mod tests;
