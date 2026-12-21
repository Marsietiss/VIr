//! What the CPU knows of the fed heap's card buffer, for `LARP_FEED_DIRECT`
//! (`crate::memcard`, LARP-MEM-CARD-2). Logic only:
//! `crate::heapfeed` holds one [`Mirror`] under the feed's lock and does the
//! writes and copies.
//!
//! The mirror is the heap's bytes as last announced (queued as a copy or
//! written straight), from the heap's start. Per 4 KiB page it keeps:
//! - whether the page is *known*: its mirror bytes are the bytes the card
//!   buffer holds, or will hold once the copies queued and sent have landed.
//!   A page the card itself may have written (in the card's own ranges now or
//!   at the last flip) is not known until an announcement covers it whole;
//! - the heap copies over it ([`Pending`]): none, queued and not yet sent, or
//!   sent with host submission `n` (landed once `n` has finished).
//!
//! The ordering rules ([`route`]):
//! - write-after-read: a direct write lands at once, in front of every host
//!   submission still running. A CPU store cannot be placed between two
//!   submissions on a queue without the card running dry between them, so
//!   `Ordered` writes straight only when no host submission is unfinished
//!   (`finished >= started`, the order in which the host lands them); else
//!   it queues a copy, as before.
//! - write-after-write: a copy queued (or sent and not landed) over a page
//!   carries older bytes and would land after a direct write of newer ones.
//!   So no direct write touches a page with a copy queued or unlanded.
//! - read-after-write: a submission started after the check must see every
//!   byte of the write: the host takes the feed's lock when it starts one
//!   (`heapfeed::direct_fence`), after `started` went up, and the writer
//!   holds that lock through its writes and a store fence.
//! - bytes the same as the mirror on known pages need nothing: the card
//!   buffer holds them or a copy already carries them.

/// Bytes of a page.
pub(crate) const PAGE: usize = 4096;

/// The heap copies over a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pending {
    None,
    /// Queued, not yet sent.
    Queued,
    /// Sent with host submission `n`.
    Sent(u64),
}

pub(crate) struct Mirror {
    bytes: Vec<u8>,
    known: Vec<bool>,
    pending: Vec<Pending>,
}

fn pages(at: usize, len: usize) -> std::ops::Range<usize> {
    if len == 0 {
        return 0..0;
    }
    at / PAGE..(at + len - 1) / PAGE + 1
}

impl Mirror {
    /// A mirror of `len` bytes, all unknown (nothing went up yet).
    pub(crate) fn new(len: usize) -> Mirror {
        let n = len.div_ceil(PAGE);
        Mirror { bytes: vec![0; len], known: vec![false; n], pending: vec![Pending::None; n] }
    }

    /// The mirror's bytes `[at, at + len)`, to be written by the caller
    /// (the heap's first fill reads title memory straight into it).
    pub(crate) fn slice_mut(&mut self, at: usize, len: usize) -> &mut [u8] {
        &mut self.bytes[at..at + len]
    }

    #[cfg(test)]
    pub(crate) fn slice(&self, at: usize, len: usize) -> &[u8] {
        &self.bytes[at..at + len]
    }

    /// Of `new`, to go at `at`: the span `[from, to)` (heap offsets) that
    /// differs from the mirror or lies on a page not known; `None` if the
    /// card buffer holds or will hold all of it.
    pub(crate) fn changed(&self, at: usize, new: &[u8]) -> Option<(usize, usize)> {
        let old = &self.bytes[at..at + new.len()];
        let mut first = None;
        let mut last = 0;
        let mut p = at;
        while p < at + new.len() {
            let page = p / PAGE;
            let end = ((page + 1) * PAGE).min(at + new.len());
            let (a, b) = (p - at, end - at);
            if !self.known[page] {
                first.get_or_insert(p);
                last = end;
            } else if let Some(i) = old[a..b].iter().zip(&new[a..b]).position(|(x, y)| x != y) {
                first.get_or_insert(p + i);
                let j = old[a..b].iter().zip(&new[a..b]).rposition(|(x, y)| x != y).unwrap_or(i);
                last = p + j + 1;
            }
            p = end;
        }
        first.map(|f| (f, last))
    }

    /// `new` goes up at `at` (written straight or queued): into the mirror;
    /// pages it covers whole become known.
    pub(crate) fn store(&mut self, at: usize, new: &[u8]) {
        self.bytes[at..at + new.len()].copy_from_slice(new);
        self.covered(at, new.len());
    }

    /// The mirror's bytes `[at, at + len)` went up as they are (the first
    /// fill): pages it covers whole become known.
    pub(crate) fn covered(&mut self, at: usize, len: usize) {
        for page in pages(at, len) {
            if page * PAGE >= at && ((page + 1) * PAGE).min(self.bytes.len()) <= at + len {
                self.known[page] = true;
            }
        }
    }

    /// The card may write `[from, to)` (heap offsets): its pages are not known.
    pub(crate) fn forget(&mut self, from: usize, to: usize) {
        let to = to.min(self.bytes.len());
        if from >= to {
            return;
        }
        for page in pages(from, to - from) {
            self.known[page] = false;
        }
    }

    #[cfg(test)]
    pub(crate) fn known(&self, from: usize, to: usize) -> bool {
        pages(from, to.saturating_sub(from)).all(|p| self.known[p])
    }

    /// A copy over `[at, at + len)` is queued.
    pub(crate) fn queued(&mut self, at: usize, len: usize) {
        for page in pages(at, len) {
            self.pending[page] = Pending::Queued;
        }
    }

    /// A copy over `[at, at + len)` went with host submission `n`.
    pub(crate) fn sent(&mut self, at: usize, len: usize, n: u64) {
        for page in pages(at, len) {
            self.pending[page] = Pending::Sent(n);
        }
    }

    /// No copy over `[at, at + len)` is queued or unlanded (`finished`: the
    /// last host submission finished).
    pub(crate) fn copies_clear(&self, at: usize, len: usize, finished: u64) -> bool {
        pages(at, len).all(|p| match self.pending[p] {
            Pending::None => true,
            Pending::Queued => false,
            Pending::Sent(n) => n <= finished,
        })
    }
}

/// Where an announced piece goes ([`route`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Written straight into the card buffer.
    Direct,
    /// Nothing: the card buffer holds or will hold these bytes.
    Same,
    /// A copy, as before, and why.
    Copy(Why),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// `Ordered`: a host submission is unfinished (write-after-read).
    Busy,
    /// A copy over its pages is queued or unlanded (write-after-write).
    CopyPending,
    /// The card buffer is not mapped (no card memory the CPU maps).
    NoMapping,
}

/// The route of a piece whose bytes `changed` from the mirror (or lie on a
/// page not known), under `mode`; `idle`: no host submission unfinished;
/// `clear`: no copy over its pages queued or unlanded; `mapped`: the card
/// buffer is mapped.
pub(crate) fn route(mode: crate::memcard::FeedDirect, changed: bool, idle: bool, clear: bool, mapped: bool) -> Route {
    use crate::memcard::FeedDirect;
    if !changed {
        return Route::Same;
    }
    if !mapped || mode == FeedDirect::Off {
        return Route::Copy(Why::NoMapping);
    }
    if !clear {
        return Route::Copy(Why::CopyPending);
    }
    match mode {
        FeedDirect::Ordered if !idle => Route::Copy(Why::Busy),
        _ => Route::Direct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memcard::FeedDirect;

    fn filled(len: usize) -> Mirror {
        let mut m = Mirror::new(len);
        m.covered(0, len);
        m
    }

    #[test]
    fn changed_spans_only_the_differing_bytes_on_known_pages() {
        let mut m = filled(3 * PAGE);
        let mut new = vec![0u8; 100];
        assert_eq!(m.changed(10, &new), None);
        new[5] = 1;
        new[40] = 2;
        assert_eq!(m.changed(10, &new), Some((15, 51)));
        m.store(10, &new);
        assert_eq!(m.changed(10, &new), None);
        // A page the card may have written: the whole piece on it is changed.
        m.forget(PAGE, PAGE + 1);
        let same = m.slice(PAGE + 8, 16).to_vec();
        assert_eq!(m.changed(PAGE + 8, &same), Some((PAGE + 8, PAGE + 24)));
        // A store that covers the page whole makes it known again; a part does not.
        m.store(PAGE + 8, &same);
        assert!(!m.known(PAGE, 2 * PAGE));
        let whole = vec![7u8; PAGE];
        m.store(PAGE, &whole);
        assert!(m.known(PAGE, 2 * PAGE));
        assert_eq!(m.changed(PAGE, &whole), None);
    }

    #[test]
    fn routes_follow_the_ordering_rules() {
        use Route::*;
        // Same bytes: nothing, whatever else holds.
        assert_eq!(route(FeedDirect::Ordered, false, false, false, true), Same);
        // Switch off or no mapping: a copy as before.
        assert_eq!(route(FeedDirect::Off, true, true, true, true), Copy(Why::NoMapping));
        assert_eq!(route(FeedDirect::Ordered, true, true, true, false), Copy(Why::NoMapping));
        // Ordered: straight only with nothing running and no copy over it.
        assert_eq!(route(FeedDirect::Ordered, true, true, true, true), Direct);
        assert_eq!(route(FeedDirect::Ordered, true, false, true, true), Copy(Why::Busy));
        assert_eq!(route(FeedDirect::Ordered, true, true, false, true), Copy(Why::CopyPending));
        // Title-ordered: running work does not stop it; a copy over it does.
        assert_eq!(route(FeedDirect::TitleOrdered, true, false, true, true), Direct);
        assert_eq!(route(FeedDirect::TitleOrdered, true, false, false, true), Copy(Why::CopyPending));
    }

    #[test]
    fn copies_clear_only_once_landed() {
        let mut m = filled(4 * PAGE);
        assert!(m.copies_clear(0, 4 * PAGE, 0));
        m.queued(PAGE + 10, 20);
        assert!(!m.copies_clear(PAGE, 1, 100));
        assert!(m.copies_clear(0, PAGE, 0));
        m.sent(PAGE + 10, 20, 7);
        assert!(!m.copies_clear(PAGE, 1, 6));
        assert!(m.copies_clear(PAGE, 1, 7));
    }

    /// A model of the card buffer: copies land in queue order when their
    /// submission runs; direct writes land at once. Replays a sequence and
    /// says whether the card ends with the last announced bytes.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Bug {
        None,
        /// Writes straight over a queued or unlanded copy.
        IgnorePending,
        /// Writes straight under a running submission.
        IgnoreBusy,
    }

    struct Card {
        card: Vec<u8>,
        mirror: Mirror,
        /// Copies sent and not landed: (submission, at, bytes).
        flying: Vec<(u64, usize, Vec<u8>)>,
        queued: Vec<(usize, Vec<u8>)>,
        started: u64,
        finished: u64,
        /// The writes that landed while a submission reading the old bytes ran.
        torn: u32,
    }

    impl Card {
        fn new(len: usize) -> Card {
            Card { card: vec![0; len], mirror: filled(len), flying: Vec::new(), queued: Vec::new(), started: 0, finished: 0, torn: 0 }
        }
        /// An announcement under `mode`, with `bug` (a rule broken on purpose).
        fn announce(&mut self, mode: FeedDirect, at: usize, new: &[u8], bug: Bug) {
            let Some((a, b)) = self.mirror.changed(at, new) else { return };
            let part = &new[a - at..b - at];
            let idle = self.finished >= self.started;
            let clear = self.mirror.copies_clear(a, b - a, self.finished);
            let r = route(mode, true, idle || bug == Bug::IgnoreBusy, clear || bug == Bug::IgnorePending, true);
            match r {
                Route::Direct => {
                    if !idle {
                        self.torn += 1;
                    }
                    self.card[a..b].copy_from_slice(part);
                }
                Route::Copy(_) => {
                    self.queued.push((a, part.to_vec()));
                    self.mirror.queued(a, b - a);
                }
                Route::Same => {}
            }
            self.mirror.store(a, part);
        }
        fn submit(&mut self) {
            self.started += 1;
            for (a, bytes) in std::mem::take(&mut self.queued) {
                self.mirror.sent(a, bytes.len(), self.started);
                self.flying.push((self.started, a, bytes));
            }
        }
        /// The card runs submission `finished + 1`: its copies land first.
        fn land_one(&mut self) {
            let n = self.finished + 1;
            for (_, a, bytes) in self.flying.iter().filter(|f| f.0 == n) {
                self.card[*a..*a + bytes.len()].copy_from_slice(bytes);
            }
            self.flying.retain(|f| f.0 != n);
            self.finished = n;
        }
        fn settle(&mut self) {
            self.submit();
            while self.finished < self.started {
                self.land_one();
            }
        }
    }

    /// A copy of old bytes queued while the card is busy, then (card idle,
    /// copy not yet sent) newer bytes over the same range: kept rules give
    /// the newer bytes in the end; a direct write that ignores the queued
    /// copy is overwritten by it, an old version (must fail).
    #[test]
    fn a_queued_copy_never_overwrites_a_newer_direct_write() {
        for (bug, newest) in [(Bug::None, true), (Bug::IgnorePending, false)] {
            let mut c = Card::new(2 * PAGE);
            c.submit(); // a submission running: busy
            c.announce(FeedDirect::Ordered, 100, &[1; 8], bug);
            c.land_one(); // idle now, the copy still queued
            c.announce(FeedDirect::Ordered, 100, &[2; 8], bug);
            c.settle();
            let last = c.card[100..108] == [2; 8];
            assert_eq!(last, newest, "{bug:?}: the card ends with {:?}", &c.card[100..108]);
        }
    }

    /// Write-after-read: with a host submission running, `Ordered` never
    /// writes straight (no torn version under it); ignoring the rule does
    /// (must fail). `TitleOrdered` writes and counts it.
    #[test]
    fn ordered_never_writes_under_a_running_submission() {
        for (bug, clean) in [(Bug::None, true), (Bug::IgnoreBusy, false)] {
            let mut c = Card::new(PAGE);
            c.submit();
            c.announce(FeedDirect::Ordered, 0, &[9; 64], bug);
            assert_eq!(c.torn == 0, clean, "{bug:?}");
            c.settle();
            assert_eq!(&c.card[..64], &[9; 64]);
        }
        let mut c = Card::new(PAGE);
        c.submit();
        c.announce(FeedDirect::TitleOrdered, 0, &[9; 64], Bug::None);
        assert_eq!(c.torn, 1);
    }

    /// Random sequences: under the kept rules the card always ends with the
    /// last announced bytes, and `Ordered` never lands a write under a
    /// running submission.
    #[test]
    fn random_sequences_end_with_the_last_bytes() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for mode in [FeedDirect::Ordered, FeedDirect::TitleOrdered] {
            for _ in 0..200 {
                let mut c = Card::new(4 * PAGE);
                let mut truth = vec![0u8; 4 * PAGE];
                for _ in 0..60 {
                    match next() % 4 {
                        0 => c.submit(),
                        1 if c.finished < c.started => c.land_one(),
                        _ => {
                            let at = (next() % (4 * PAGE as u64 - 64)) as usize;
                            let len = 1 + (next() % 64) as usize;
                            let v = (next() % 4) as u8;
                            let bytes = vec![v; len];
                            truth[at..at + len].copy_from_slice(&bytes);
                            c.announce(mode, at, &bytes, Bug::None);
                        }
                    }
                }
                c.settle();
                assert_eq!(c.card, truth, "{mode:?}");
                if mode == FeedDirect::Ordered {
                    assert_eq!(c.torn, 0);
                }
            }
        }
    }
}
