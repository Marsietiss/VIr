//! Diagnostic inventory of the CPU sources used by pieces::go_up: 32 MiB each,
//! or 16 MiB, written again and let go, with `LARP_RAM_PIECES_LET_GO`.
//! No reuse of its own, no resource ownership in the ledger, no added wait or signal.
//! This is an instrumented run, never a score. A stable QueryWorkingSet sample
//! counts CPU-resident pages, not heap commitment or guaranteed savings.

use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::sync::atomic::{AtomicU64, Ordering::{Relaxed, SeqCst}};

const CAP: usize = 96;
const PAGE: usize = 4096;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_RAM_PIECE_UPLOAD_INVENTORY"))
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct State {
    closed: bool,
    writers: usize,
    queued: usize,
    issued: Option<u64>,
    /// The last signal behind a copy of this life of the slab; those of its
    /// lives before end at `floor` ([`State::reopen`]).
    last_signal: u64,
    floor: u64,
    published: bool,
    refused: bool,
}

impl State {
    fn issue(&mut self, ticket: u64) -> bool {
        if ticket == 0 || ticket == u64::MAX || ticket <= self.last_signal.max(self.floor)
            || self.issued.is_some_and(|p| p != ticket)
        {
            self.refused = true;
            return false;
        }
        let first = self.issued.is_none();
        self.issued = Some(ticket);
        first
    }

    fn signal(&mut self, ticket: u64) {
        if ticket == u64::MAX || self.issued != Some(ticket) {
            self.refused = true;
        } else {
            self.last_signal = ticket;
            self.issued = None;
        }
    }

    /// The slab is written again from its start. Sound only where everything
    /// cut from it before was sent, signalled and let go; else refused.
    fn reopen(&mut self) {
        if !self.closed || self.writers != 0 || self.queued != 0 || self.issued.is_some() {
            self.refused = true;
        }
        self.floor = self.floor.max(self.last_signal);
        self.last_signal = 0;
        self.closed = false;
        self.published = false;
    }

    fn completed(&self, limit: u64) -> bool {
        limit != u64::MAX && !self.refused && self.closed && self.published
            && self.writers == 0 && self.queued == 0 && self.issued.is_none()
            && self.last_signal != 0 && self.last_signal <= limit
    }
}

struct Slab {
    start: usize,
    /// Its own bytes: a buffer beside it in the heap is not its.
    len: usize,
    owners: AtomicU64,
    state: Mutex<(State, u64)>,
}

impl Slab {
    fn edit<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.1 = g.1.saturating_add(1);
        f(&mut g.0)
    }
    fn read(&self) -> (State, u64) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A witness carried only next to a real source reference, not by the sampler.
/// Temporary Upgrades of the metadata Weak are deliberately not owners.
pub(crate) struct Lease(Arc<Slab>);
impl Lease {
    pub(crate) fn close(&self) {
        self.0.edit(|s| s.closed = true);
    }
    /// Its buffer is written again (`crate::pieces::Uploads::cut`): the same
    /// slab, a new life. A walk it falls into sees the slab change, so says
    /// its census is not complete.
    pub(crate) fn reopen(&self) {
        REUSED.fetch_add(1, Relaxed);
        let published = self.0.edit(|s| {
            let published = s.published;
            s.reopen();
            published
        });
        if !published {
            DROPPED_NEVER_PUBLISHED.fetch_add(1, Relaxed);
        }
    }
}
#[cfg(test)]
impl Lease {
    /// A slab outside the ledger.
    pub(crate) fn unlisted(start: usize, len: usize) -> Self {
        Self(Arc::new(Slab { start, len, owners: AtomicU64::new(1), state: Mutex::new((State::default(), 0)) }))
    }
    pub(crate) fn completed(&self, limit: u64) -> bool {
        self.0.read().0.completed(limit)
    }
    pub(crate) fn owners(&self) -> u64 {
        self.0.owners.load(SeqCst)
    }
}
impl Clone for Lease {
    fn clone(&self) -> Self {
        self.0.owners.fetch_add(1, SeqCst);
        Self(self.0.clone())
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.0.owners.fetch_sub(1, SeqCst);
    }
}

static ROWS: Mutex<Vec<Weak<Slab>>> = Mutex::new(Vec::new());
static ISSUED: Mutex<Vec<Weak<Slab>>> = Mutex::new(Vec::new());
static LOST: AtomicU64 = AtomicU64::new(0);
static BIRTHS: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static DROPPED_NEVER_PUBLISHED: AtomicU64 = AtomicU64::new(0);
static DROPPED_UNMATCHED: AtomicU64 = AtomicU64::new(0);

impl Drop for Slab {
    fn drop(&mut self) {
        let p = self.state.get_mut().unwrap_or_else(|e| e.into_inner()).0;
        if !p.published { DROPPED_NEVER_PUBLISHED.fetch_add(1, Relaxed); }
        if p.refused || p.issued.is_some() || p.queued != 0 || p.writers != 0 {
            DROPPED_UNMATCHED.fetch_add(1, SeqCst);
        }
    }
}

fn has_room(rows: &mut Vec<Weak<Slab>>) -> bool {
    rows.retain(|r| r.upgrade().is_some_and(|s| s.owners.load(SeqCst) != 0));
    rows.len() < CAP
}

pub(crate) fn make(start: usize, len: usize) -> Option<Lease> {
    if !on() { return None; }
    if start == 0 || start % PAGE != 0 || start.checked_add(len).is_none() {
        LOST.fetch_add(1, SeqCst);
        return None;
    }
    let mut rows = ROWS.lock().unwrap_or_else(|e| e.into_inner());
    if !has_room(&mut rows) {
        LOST.fetch_add(1, SeqCst);
        return None;
    }
    let slab = Arc::new(Slab { start, len, owners: AtomicU64::new(1), state: Mutex::new((State::default(), 0)) });
    // Account for slabs created across an OS snapshot, even if they end
    // before its after-edge. Capture this under the same ROWS lock.
    BIRTHS.fetch_add(1, SeqCst);
    rows.push(Arc::downgrade(&slab));
    Some(Lease(slab))
}

pub(crate) struct Writer(Option<Lease>);
impl Writer {
    pub(crate) fn new(s: &Lease) -> Self {
        s.0.edit(|p| p.writers += 1);
        Self(Some(s.clone()))
    }
    pub(crate) fn publish(mut self) -> Flight {
        let s = self.0.take().expect("piece writer owns its slab witness");
        s.0.edit(|p| { p.writers -= 1; p.queued += 1; p.published = true; });
        Flight { slab: s, queued: true }
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(s) = &self.0 { s.0.edit(|p| p.writers -= 1); }
    }
}

pub(crate) struct Flight {
    slab: Lease,
    queued: bool,
}
impl Flight {
    /// Mark a real recorded operation as waiting for its exact successful
    /// copy signal. This is not completion. A copy eliminated
    /// because its entire write was overwritten need not join any fence.
    pub(crate) fn drained(&mut self) {
        self.queued = false;
        self.slab.0.edit(|p| p.queued -= 1);
    }
    pub(crate) fn issue(&self, ticket: u64) {
        if self.slab.0.edit(|p| p.issue(ticket)) {
            let mut list = ISSUED.lock().unwrap_or_else(|e| e.into_inner());
            if list.len() < CAP {
                list.push(Arc::downgrade(&self.slab.0));
            } else {
                self.slab.0.edit(|p| p.refused = true);
                LOST.fetch_add(1, SeqCst);
            }
        }
    }
}
#[cfg(test)]
impl Flight {
    /// Its copy went out and the queue signalled `ticket` behind it.
    pub(crate) fn ran(mut self, ticket: u64) -> Self {
        self.slab.0.edit(|p| p.issue(ticket));
        self.drained();
        self.slab.0.edit(|p| p.signal(ticket));
        self
    }
}
impl Drop for Flight {
    fn drop(&mut self) {
        if self.queued {
            self.slab.0.edit(|p| { p.queued -= 1; p.refused = true; });
        }
    }
}

/// Match only a successful copy-queue Signal, not an expected number alone.
pub(crate) fn signalled(ticket: u64) {
    if !on() { return; }
    let mut list = ISSUED.lock().unwrap_or_else(|e| e.into_inner());
    for weak in list.drain(..) {
        if let Some(slab) = weak.upgrade() {
            slab.edit(|s| s.signal(ticket));
        }
    }
}

pub(crate) struct Snapshot {
    items: Vec<(Weak<Slab>, State, u64)>,
    done: u64,
    lost: u64,
    births: u64,
}
pub(crate) fn before(done: u64) -> Snapshot {
    let rows = ROWS.lock().unwrap_or_else(|e| e.into_inner());
    let items = rows.iter().filter_map(|weak| {
        let s = weak.upgrade()?;
        if s.owners.load(SeqCst) == 0 { return None; }
        let (p, ev) = s.read();
        Some((weak.clone(), p, ev))
    }).collect();
    Snapshot { items, done, lost: LOST.load(SeqCst), births: BIRTHS.load(SeqCst) }
}

impl Snapshot {
    /// Logs the census; `complete_census`, `completed` and `resident_bytes`
    /// of the line, `None` where it was refused.
    pub(crate) fn after(self, done: u64, mut resident: impl FnMut(usize, usize) -> usize) -> Option<(bool, usize, usize)> {
        if self.done == u64::MAX || done == u64::MAX || done < self.done {
            tracing::warn!("piece upload inventory: refused (device loss or copy fence reversal)");
            return None;
        }
        let mut raced = 0;
        let mut refused = 0;
        let mut closed = 0;
        let mut writers = 0;
        let mut queued = 0;
        let mut unsignalled = 0;
        let mut signalled = 0;
        let mut waiting_fence = 0;
        let mut never_published = 0;
        let mut published_no_signal = 0;
        let mut completed = 0;
        let mut resident_bytes = 0;
        let mut resident_nonempty_slabs = 0;
        for (weak, p, ev) in self.items {
            let Some(s) = weak.upgrade() else { raced += 1; continue; };
            let pages = resident(s.start, s.start + s.len);
            // Do not admit a generation which died or changed across the OS
            // walk. This Arc owns metadata only; the copy owns the resource.
            if s.owners.load(SeqCst) == 0 || s.read().1 != ev {
                raced += 1;
                continue;
            }
            if p.refused { refused += 1; continue; }
            closed += usize::from(p.closed);
            writers += usize::from(p.writers != 0);
            queued += usize::from(p.queued != 0);
            unsignalled += usize::from(p.issued.is_some());
            signalled += usize::from(p.last_signal != 0);
            waiting_fence += usize::from(p.last_signal > self.done);
            never_published += usize::from(p.closed && !p.published);
            published_no_signal += usize::from(p.closed && p.published && p.writers == 0
                && p.queued == 0 && p.issued.is_none() && p.last_signal == 0);
            if p.completed(self.done) {
                completed += 1;
                resident_bytes += pages * PAGE;
                resident_nonempty_slabs += usize::from(pages != 0);
            }
        }
        let lost_total = self.lost.max(LOST.load(SeqCst));
        let dropped_unmatched = DROPPED_UNMATCHED.load(SeqCst);
        let born_during = BIRTHS.load(SeqCst) != self.births;
        let complete_census = !born_during && raced == 0 && refused == 0
            && lost_total == 0 && dropped_unmatched == 0;
        tracing::info!(
            closed, writers, queued, unsignalled, signalled, waiting_fence, never_published,
            published_no_signal, completed, resident_nonempty_slabs, resident_bytes, raced, refused,
            lost_total, dropped_unmatched, born_during, complete_census, completed_floor = self.done,
            dropped_never_published = DROPPED_NEVER_PUBLISHED.load(Relaxed), reused_total = REUSED.load(Relaxed),
            "piece upload inventory: stages overlap; stable slabs only; completed and resident are diagnostic, not reclaimable bytes"
        );
        Some((complete_census, completed, resident_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SLAB: usize = 32 << 20;
    /// Must fail if a slab written again kept its earlier completion, if a
    /// walk across the reuse called itself complete, or if a 16 MiB buffer
    /// were counted with its neighbour in the heap.
    #[test]
    fn a_slab_written_again_is_counted_by_its_new_life_and_its_own_size() {
        let look = |l: &Lease| {
            let (p, ev) = l.0.read();
            Snapshot { items: vec![(Arc::downgrade(&l.0), p, ev)], done: 4, lost: LOST.load(SeqCst), births: BIRTHS.load(SeqCst) }
        };
        let all = |a: usize, b: usize| (b - a) / PAGE;
        let l = Lease::unlisted(SLAB, SLAB / 2);
        drop(Writer::new(&l).publish().ran(4));
        l.close();
        assert_eq!(look(&l).after(4, all), Some((true, 1, SLAB / 2)));
        let across = look(&l);
        l.reopen();
        assert_eq!(across.after(4, all), Some((false, 0, 0)), "reused during the walk");
        assert_eq!(look(&l).after(4, all), Some((true, 0, 0)), "open again");
        drop(Writer::new(&l).publish().ran(5));
        l.close();
        assert_eq!(look(&l).after(4, all), Some((true, 0, 0)), "the card has not reached 5");
        assert_eq!(Snapshot { done: 5, ..look(&l) }.after(5, all), Some((true, 1, SLAB / 2)));
    }
    #[test]
    fn a_slab_with_anything_outstanding_is_not_opened_again() {
        let full = State { closed: true, published: true, last_signal: 4, ..State::default() };
        let again = |mut p: State| { p.reopen(); p };
        assert!(!again(full).refused);
        assert!(again(State { closed: false, ..full }).refused);
        assert!(again(State { writers: 1, ..full }).refused);
        assert!(again(State { queued: 1, ..full }).refused);
        assert!(again(State { issued: Some(5), ..full }).refused);
        let mut p = again(full);
        assert!(!p.issue(4) && p.refused, "an earlier life's ticket");
    }
    #[test]
    fn owner_limit_and_metadata_only_retention() {
        let new = |start| Arc::new(Slab {
            start, len: SLAB, owners: AtomicU64::new(1), state: Mutex::new((State::default(), 0)),
        });
        let mut rows = Vec::new();
        let mut owners = Vec::new();
        for i in 0..CAP {
            assert!(has_room(&mut rows));
            let s = new((1 + i) * SLAB);
            rows.push(Arc::downgrade(&s));
            owners.push(Lease(s));
        }
        assert_eq!(rows.len(), 96);
        assert!(!has_room(&mut rows), "refuse the 97th live owner");
        let sampled = rows[0].upgrade().unwrap();
        drop(owners.remove(0));
        assert_eq!(sampled.owners.load(SeqCst), 0);
        assert!(has_room(&mut rows), "metadata alone must not occupy a slot");
        assert_eq!(rows.len(), 95);
    }
    #[test]
    fn exact_signal_and_last_fence_are_required() {
        let mut p = State { closed: true, published: true, ..State::default() };
        assert!(p.issue(4));
        assert!(!p.completed(99));
        assert!(!p.issue(4));
        p.signal(4);
        assert!(p.completed(4));
        assert!(p.issue(5));
        p.signal(5);
        assert!(!p.completed(4));
        assert!(p.completed(5));
        assert!(!p.completed(u64::MAX), "device removal is not completion");
        let mut wrong = State { closed: true, published: true, ..State::default() };
        assert!(wrong.issue(7));
        wrong.signal(8);
        assert!(wrong.refused);
        assert!(!wrong.completed(8));
    }
    #[test]
    fn sample_metadata_never_defers_source_end() {
        let arc = Arc::new(Slab { start: PAGE, len: SLAB, owners: AtomicU64::new(1), state: Mutex::new((State::default(), 0)) });
        let owner = Lease(arc.clone());
        let writer = Writer::new(&owner);
        let mut queued = writer.publish();
        assert_eq!(arc.owners.load(SeqCst), 2);
        queued.drained();
        drop(owner);
        assert_eq!(arc.owners.load(SeqCst), 1);
        drop(queued);
        assert_eq!(arc.owners.load(SeqCst), 0);
    }
    #[test]
    fn open_never_published_empty_and_outstanding_phases_are_not_completed() {
        let p = State { closed: true, ..State::default() };
        assert!(!p.completed(9));
        assert!(!State { published: true, ..p }.completed(9), "all inputs discarded");
        let p = State { published: true, last_signal: 9, ..p };
        assert!(p.completed(9));
        assert!(!State { closed: false, ..p }.completed(9));
        assert!(!State { writers: 1, ..p }.completed(9));
        assert!(!State { queued: 1, ..p }.completed(9));
        assert!(!State { issued: Some(10), ..p }.completed(9));
    }
}
