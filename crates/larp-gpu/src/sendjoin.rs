//! TRANSLATOR-GAPS: `LARP_JOIN_SENDS`, lists sent to one host queue back to back go to it in one
//! `ExecuteCommandLists` call (off unless `=1`: the old path, call for call).
//!
//! Measured 12-13 with the card-time probes on (run n5-measured, 27 windows): the graphics queue
//! stood 0.69 ms a frame between a submission it already had and the list ahead of it, in about
//! 25 stretches a frame, with no wait put on the queue between them: the price of a call
//! boundary, about 28 us each. A title submission reaches the host queue as several calls: lists
//! of our own ahead of it (copies brought up to date, compares, texture uploads, mip handles,
//! indirect and budget passes), each a call of one list, then the title's lists.
//!
//! With the switch a list sent to a queue is held, and everything held goes to the queue in one
//! call, in the order sent, right before the queue's next operation of any other kind: a signal, a
//! wait, tile mappings, a marker, the present. What is relied on:
//!
//! - Host side (D3D12): the lists of one `ExecuteCommandLists` call run in the order of its array,
//!   as the lists of consecutive calls run in the order of the calls. One call of `[a, b]` is the
//!   same work in the same order as a call of `[a]` then a call of `[b]`.
//! - Title side: nothing. A join never reaches across an operation the title can observe: every
//!   title submission ends in a signal of the queue's fence (`Host::signal`), and a signal sends
//!   what is held first. Two title submissions therefore never share a call, so whether the
//!   console flushes at a submission's end (the kit's command-queue page: only with the
//!   common-state promotion flag) is not relied on either way.
//!
//! A queue the card has finished everything on gets a list at once (`idle`): holding it would leave
//! the card standing until the submission's last list is ready. Lists are held only on a thread
//! inside a submission (`Host::submit_locked`), whose end sends whatever is still held: a list sent
//! from anywhere else goes at once, so nothing is ever held longer than one submission's preparing.
//!
//! The joining itself is this file's [`Joiner`], free of the host so its order is tested here
//! (positive control: any run of sends and other operations reaches the queue as the same lists and
//! operations in the same order; negative: a joiner that keeps lists across an operation is caught).

//!
//! # `LARP_JOIN_SENDS_CLOCK` (DRAW-TIME, off unless `=1`, with `LARP_JOIN_SENDS=1` only)
//!
//! `LARP_JOIN_SENDS` alone joins nothing: the card's clock (`Host::card_sent`) signals its own fence
//! behind every one of our sends, and a signal sends what is held (run n112: calls = sends in every
//! line). With this switch the clock's signal is owed while lists are held and given right behind
//! the call that takes them. The clock's value rises only with its signal, so no thread can be given
//! a value to wait for whose lists are still held.
//!
//! One thing the notes above leave out, which did not matter while nothing was joined: a call's end
//! is worth something to D3D12. Buffers and what was promoted from the common state go back to it
//! there, with caches flushed, and "decay does not occur between command lists executed together in
//! the same ExecuteCommandLists call" (Microsoft, Using Resource Barriers). Some lists of ours are
//! made for that (copies into buffers with no barrier behind them, `Host::card_before`). So with
//! this switch a list is followed by another in its call only if its sender says that it leaves
//! nothing to the call's end ([`Leaves::Nothing`]); behind any other the call ends, as before.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `LARP_JOIN_SENDS_CLOCK`: off unless `=1`, and nothing without `LARP_JOIN_SENDS`.
pub(crate) fn clock_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && crate::donorsw::opt_in("LARP_JOIN_SENDS_CLOCK");
        if on {
            tracing::info!(
                "the card's clock signals behind joined sends, not between them, and only lists that leave nothing to \
                 their call's end are followed by others in it (LARP_JOIN_SENDS_CLOCK=1; DRAW-TIME)"
            );
        }
        on
    })
}

/// What the last list of a send leaves to the end of its `ExecuteCommandLists` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Leaves {
    /// Nothing: everything it wrote is behind a barrier of its own, in the state or layout that
    /// later lists name. Another list may follow it in the same call.
    Nothing,
    /// Something, or not known: buffers it wrote go back to the common state at the call's end.
    States,
    /// Its call must end behind it whatever the switches say: an execution scope ends there
    /// (`host::scopes`, upstream #3330), and joining the next send would undo the cut.
    Cut,
}

/// `LARP_JOIN_SENDS`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::donorsw::opt_in("LARP_JOIN_SENDS");
        if on {
            tracing::info!(
                "lists sent to a host queue back to back go to it in one call, ahead of the queue's next signal or wait (LARP_JOIN_SENDS=1; TRANSLATOR-GAPS)"
            );
        }
        on
    })
}

/// Whether the calls are counted for the log ([`line`]): with `LARP_JOIN_SENDS` set to anything,
/// `0` too (the count to compare a joined run with). Unset: nothing is counted and no line is
/// written, as before this file.
pub(crate) fn counted() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("LARP_JOIN_SENDS").is_some())
}

thread_local! {
    /// Whether this thread is inside a submission (`Host::submit_locked`): lists are held only
    /// there, where the submission's own signal is sure to follow and send them.
    static SUBMITTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets whether this thread is inside a submission; what it was.
pub(crate) fn submitting(now: bool) -> bool {
    SUBMITTING.replace(now)
}

/// Whether this thread is inside a submission ([`submitting`]).
pub(crate) fn in_submission() -> bool {
    SUBMITTING.get()
}

/// Lists held for one queue until its next operation of another kind.
#[derive(Debug)]
pub(crate) struct Joiner<T> {
    held: Vec<T>,
    /// The last list held needs its call to end behind it ([`Leaves::States`],
    /// `LARP_JOIN_SENDS_CLOCK`).
    shut: bool,
    /// The card's clock is owed a signal behind what is held (`LARP_JOIN_SENDS_CLOCK`).
    owed: bool,
}

impl<T> Default for Joiner<T> {
    fn default() -> Self {
        Self { held: Vec::new(), shut: false, owed: false }
    }
}

impl<T: Clone> Joiner<T> {
    /// `lists` are sent: held behind what is held, or with `now` (the queue has nothing to run)
    /// given to `call` at once together with what is held. `shut`: nothing may follow them in
    /// their call. `clock` gives the clock's signal if one is owed ([`Joiner::sent`]).
    pub(crate) fn send(&mut self, lists: &[T], shut: bool, now: bool, mut call: impl FnMut(&[T]), mut clock: impl FnMut()) {
        if self.shut {
            self.flush(&mut call, &mut clock);
        }
        // An immediate send with no older work or clock debt never needs
        // ownership of the supplied lists. The callback completes inside
        // this call; a borrowed slice avoids cloning (COM AddRef/Release).
        if now && self.held.is_empty() && !self.owed {
            if !lists.is_empty() {
                call(lists);
            }
            return;
        }
        self.held.extend_from_slice(lists);
        self.shut = shut && !self.held.is_empty();
        if now {
            self.flush(call, clock);
        }
    }

    /// Another operation is about to go to the queue: what is held goes first, in one call, and
    /// the clock's signal behind it if one is owed.
    pub(crate) fn flush(&mut self, call: impl FnOnce(&[T]), clock: impl FnOnce()) {
        if !self.held.is_empty() {
            call(&self.held);
            self.held.clear();
        }
        self.shut = false;
        if std::mem::take(&mut self.owed) {
            clock();
        }
    }

    /// The clock is told of a send: its signal goes to the queue now if nothing is held, else it
    /// is owed behind what is held.
    pub(crate) fn sent(&mut self, clock: impl FnOnce()) {
        if self.held.is_empty() {
            clock();
        } else {
            self.owed = true;
        }
    }

    #[cfg(test)]
    fn held(&self) -> usize {
        self.held.len()
    }
}

/// Counts for the log, both queues: calls made, lists in them, and calls that held more than one
/// send (`LARP_JOIN_SENDS`'s positive control).
static CALLS: AtomicU64 = AtomicU64::new(0);
static LISTS: AtomicU64 = AtomicU64::new(0);
static SENDS: AtomicU64 = AtomicU64::new(0);

/// Notes a send of `lists` lists asked for (held or not).
pub(crate) fn asked(lists: usize) {
    if lists != 0 && counted() {
        SENDS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Notes a call made with `lists` lists.
pub(crate) fn called(lists: usize) {
    if counted() {
        CALLS.fetch_add(1, Ordering::Relaxed);
        LISTS.fetch_add(lists as u64, Ordering::Relaxed);
    }
}

/// The counts since the last take: sends asked for, calls made, lists in them.
pub(crate) fn take() -> (u64, u64, u64) {
    (SENDS.swap(0, Ordering::Relaxed), CALLS.swap(0, Ordering::Relaxed), LISTS.swap(0, Ordering::Relaxed))
}

/// The line the frame report carries: what reached the host queues per frame, read with the
/// card-time probes off (they add the gaps they measure).
pub(crate) fn line(frames: f64) -> Option<String> {
    if !counted() {
        return None;
    }
    let (sends, calls, lists) = take();
    if frames <= 0.0 || calls == 0 {
        return None;
    }
    Some(format!(
        "host queue calls per frame: {:.1} ExecuteCommandLists calls for {:.1} sends of {:.1} lists ({})",
        calls as f64 / frames,
        sends as f64 / frames,
        lists as f64 / frames,
        if on() { "LARP_JOIN_SENDS=1: sends back to back joined" } else { "LARP_JOIN_SENDS=0: a call a send, counted" }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immediate_send_borrows_and_ordered_buffered_send_owns() {
        use std::{cell::{Cell, RefCell}, rc::Rc};
        struct RefCounted(u32, Rc<Cell<usize>>);
        impl Clone for RefCounted {
            fn clone(&self) -> Self {
                self.1.set(self.1.get() + 1);
                Self(self.0, Rc::clone(&self.1))
            }
        }
        let clones = Rc::new(Cell::new(0));
        let input = |n| RefCounted(n, Rc::clone(&clones));
        let log = RefCell::new(Vec::new());
        let push = |lists: &[RefCounted]| log.borrow_mut().push(lists.iter().map(|l| l.0).collect::<Vec<_>>());
        let clock = || log.borrow_mut().push(vec![99]);
        let mut j = Joiner::default();
        let direct = [input(1), input(2), input(1)];
        j.send(&direct, true, true, |lists| {
            assert_eq!(lists.as_ptr(), direct.as_ptr(), "the original slice reaches the callback");
            push(lists);
        }, clock);
        assert_eq!(clones.get(), 0, "plant: extending held before an immediate call clones every list");
        j.send(&[], true, true, |_| panic!("empty list array sent"), unasked);
        j.send(&[input(3)], true, false, push, clock);
        j.sent(clock); // clock owed behind the old, scope-closing lists
        j.send(&[input(4)], false, true, push, clock);
        assert_eq!(clones.get(), 1, "only the genuinely held list needs ownership");
        // A non-shut held send may share a call: this case still owns both.
        j.send(&[input(5)], false, false, push, clock);
        j.sent(clock);
        j.send(&[input(6)], false, true, push, clock);
        assert_eq!(clones.get(), 3);
        assert_eq!(j.held(), 0);
        assert_eq!(log.into_inner(), [vec![1, 2, 1], vec![3], vec![99], vec![4], vec![5, 6], vec![99]]);
    }

    /// What reaches a queue: a call of lists, or another operation (a signal, a wait, ...).
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Reached {
        Call(Vec<u32>),
        Op(u32),
    }

    /// What is asked of a queue: a send of lists (and whether the queue is idle then), or another
    /// operation.
    #[derive(Debug, Clone)]
    enum Asked {
        Send(Vec<u32>, bool),
        Op(u32),
    }

    /// The clock's signal where nothing is ever owed (`LARP_JOIN_SENDS` alone).
    fn unasked() {
        panic!("a clock's signal that nobody owes");
    }

    /// The old path: a call a send.
    fn apart(asked: &[Asked]) -> Vec<Reached> {
        asked
            .iter()
            .map(|a| match a {
                Asked::Send(lists, _) => Reached::Call(lists.clone()),
                Asked::Op(op) => Reached::Op(*op),
            })
            .collect()
    }

    /// Through the joiner. `planted`: an operation does not send what is held first (the error
    /// the order test must catch); what is held at the end goes last.
    fn joined(asked: &[Asked], planted: bool) -> Vec<Reached> {
        let mut out = Vec::new();
        let mut j = Joiner::default();
        for a in asked {
            match a {
                Asked::Send(lists, idle) => j.send(lists, false, *idle, |l| out.push(Reached::Call(l.to_vec())), unasked),
                Asked::Op(op) => {
                    if !planted {
                        j.flush(|l| out.push(Reached::Call(l.to_vec())), unasked);
                    }
                    out.push(Reached::Op(*op));
                }
            }
        }
        j.flush(|l| out.push(Reached::Call(l.to_vec())), unasked);
        assert_eq!(j.held(), 0);
        out
    }

    /// The lists and operations in the order the queue runs them, calls opened up.
    fn order(reached: &[Reached]) -> Vec<Result<u32, u32>> {
        reached
            .iter()
            .flat_map(|r| match r {
                Reached::Call(lists) => lists.iter().map(|&l| Ok(l)).collect::<Vec<_>>(),
                Reached::Op(op) => vec![Err(*op)],
            })
            .collect()
    }

    fn calls(reached: &[Reached]) -> usize {
        reached.iter().filter(|r| matches!(r, Reached::Call(_))).count()
    }

    /// A run of sends and operations from `seed` (a small generator of our own: no clock, no
    /// global state).
    fn run(seed: u64, len: usize) -> Vec<Asked> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut list = 0;
        (0..len)
            .map(|n| {
                if next() % 4 == 0 {
                    Asked::Op(n as u32)
                } else {
                    let lists = (0..1 + next() % 3)
                        .map(|_| {
                            list += 1;
                            list
                        })
                        .collect();
                    Asked::Send(lists, next() % 5 == 0)
                }
            })
            .collect()
    }

    /// Positive control: whatever is asked, the queue runs the same lists and operations in the
    /// same order joined as apart, in no more calls, and in fewer where two sends are back to
    /// back on a busy queue.
    #[test]
    fn joined_sends_reach_the_queue_in_the_order_asked() {
        let mut fewer = 0;
        for seed in 0..400 {
            let asked = run(seed, 60);
            let (a, j) = (apart(&asked), joined(&asked, false));
            assert_eq!(order(&j), order(&a), "seed {seed}");
            assert!(calls(&j) <= calls(&a), "seed {seed}");
            fewer += usize::from(calls(&j) < calls(&a));
        }
        assert!(fewer > 300, "joining saved a call in only {fewer} of 400 runs");
        // The plain cases, by hand.
        let asked = [Asked::Send(vec![1], false), Asked::Send(vec![2, 3], false), Asked::Op(9), Asked::Send(vec![4], false)];
        assert_eq!(joined(&asked, false), [Reached::Call(vec![1, 2, 3]), Reached::Op(9), Reached::Call(vec![4])]);
        // An idle queue is given its list at once, with what was held.
        let asked = [Asked::Send(vec![1], false), Asked::Send(vec![2], true), Asked::Send(vec![3], false), Asked::Op(9)];
        assert_eq!(joined(&asked, false), [Reached::Call(vec![1, 2]), Reached::Call(vec![3]), Reached::Op(9)]);
    }

    /// Negative control: a joiner whose operations do not send what is held first puts lists
    /// behind a signal that was asked for behind them, and the order test sees it.
    #[test]
    fn a_join_across_an_operation_is_caught() {
        let asked = [Asked::Send(vec![1], false), Asked::Op(9), Asked::Send(vec![2], false)];
        assert_eq!(order(&joined(&asked, true)), [Err(9), Ok(1), Ok(2)]);
        assert_ne!(order(&joined(&asked, true)), order(&apart(&asked)));
        let caught = (0..400).filter(|&seed| {
            let asked = run(seed, 60);
            order(&joined(&asked, true)) != order(&apart(&asked))
        });
        assert!(caught.count() > 300, "the planted join is not caught");
    }

    /// What reaches a queue with the card's clock (`LARP_JOIN_SENDS_CLOCK`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Queued {
        Call(Vec<u32>),
        /// The clock's signal of this value.
        Clock(u64),
        Op(u32),
    }

    /// A list sent: its number, what it leaves to its call's end, whether the queue is idle.
    #[derive(Debug, Clone, Copy)]
    enum Step {
        Send(u32, Leaves, bool),
        Op(u32),
    }

    /// The errors the tests below must catch.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Plant {
        None,
        /// The clock's signal goes to the queue at once, ahead of the lists still held.
        ClockFirst,
        /// The clock's value is given out at the send, its signal later: a thread can be told to
        /// wait for a value whose lists are held.
        ValueFirst,
        /// What a list leaves to its call's end is ignored.
        NeverShut,
    }

    /// The clock and its queue, and the newest value a thread could be told to wait for after each
    /// step, with the newest value whose signal is on the queue by then.
    #[derive(Debug, Default)]
    struct Clocked {
        queued: Vec<Queued>,
        given: Vec<(u64, u64)>,
    }

    /// `steps` through the joiner as `Host::exec`, `Host::card_sent` and `Host::queue_op` use it
    /// with the switch on: every send is followed by the clock being told of it.
    fn clocked(steps: &[Step], plant: Plant) -> Clocked {
        use std::cell::{Cell, RefCell};
        let queued = RefCell::new(Vec::new());
        let value = Cell::new(0u64);
        let mut given = Vec::new();
        let mut j = Joiner::default();
        let call = |l: &[u32]| queued.borrow_mut().push(Queued::Call(l.to_vec()));
        let clock = || {
            if plant != Plant::ValueFirst {
                value.set(value.get() + 1);
            }
            queued.borrow_mut().push(Queued::Clock(value.get()));
        };
        let newest = |q: &[Queued]| q.iter().filter_map(|q| if let Queued::Clock(v) = q { Some(*v) } else { None }).max().unwrap_or(0);
        for &step in steps {
            match step {
                Step::Send(list, leaves, idle) => {
                    let shut = leaves == Leaves::States && plant != Plant::NeverShut;
                    j.send(&[list], shut, idle, call, clock);
                    given.push((value.get(), newest(&queued.borrow())));
                    if plant == Plant::ValueFirst {
                        value.set(value.get() + 1);
                    }
                    if plant == Plant::ClockFirst { clock() } else { j.sent(clock) }
                }
                Step::Op(op) => {
                    j.flush(call, clock);
                    queued.borrow_mut().push(Queued::Op(op));
                }
            }
            given.push((value.get(), newest(&queued.borrow())));
        }
        j.flush(call, clock);
        given.push((value.get(), newest(&queued.borrow())));
        assert!(j.held.is_empty() && !j.owed && !j.shut, "something is left behind a submission's end");
        Clocked { queued: queued.into_inner(), given }
    }

    /// Steps from `seed`.
    fn steps(seed: u64) -> Vec<Step> {
        run(seed, 60)
            .into_iter()
            .flat_map(|a| match a {
                Asked::Send(lists, idle) => lists
                    .iter()
                    .map(|&l| Step::Send(l, if l % 3 == 0 { Leaves::States } else { Leaves::Nothing }, idle))
                    .collect(),
                Asked::Op(op) => vec![Step::Op(op)],
            })
            .collect()
    }

    /// Every list in the order sent and every operation in its place.
    fn in_order(steps: &[Step], c: &Clocked) -> bool {
        let asked: Vec<Result<u32, u32>> = steps
            .iter()
            .map(|s| match s {
                Step::Send(l, ..) => Ok(*l),
                Step::Op(op) => Err(*op),
            })
            .collect();
        let ran: Vec<Result<u32, u32>> = c
            .queued
            .iter()
            .flat_map(|q| match q {
                Queued::Call(l) => l.iter().map(|&l| Ok(l)).collect(),
                Queued::Op(op) => vec![Err(*op)],
                Queued::Clock(_) => vec![],
            })
            .collect();
        asked == ran
    }

    /// Every signal of the clock's is behind a call with no other signal of its own between them,
    /// and no list is left without a signal behind it before the queue's next operation.
    fn clock_behind(c: &Clocked) -> bool {
        let mut owed = false;
        for q in &c.queued {
            match q {
                Queued::Call(_) => owed = true,
                Queued::Clock(_) => owed = false,
                Queued::Op(_) if owed => return false,
                Queued::Op(_) => {}
            }
        }
        !owed && !matches!(c.queued.first(), Some(Queued::Clock(_)))
    }

    /// At no moment is there a value to wait for whose signal is not on the queue.
    fn nobody_hangs(c: &Clocked) -> bool {
        c.given.iter().all(|&(told, on_queue)| told <= on_queue)
    }

    /// A list that leaves something to its call's end is the last of its call.
    fn calls_end(steps: &[Step], c: &Clocked) -> bool {
        let leaves = |list: u32| steps.iter().any(|s| matches!(s, Step::Send(l, Leaves::States, _) if *l == list));
        c.queued.iter().all(|q| match q {
            Queued::Call(l) => l[..l.len() - 1].iter().all(|&l| !leaves(l)),
            _ => true,
        })
    }

    const N: Leaves = Leaves::Nothing;
    const S: Leaves = Leaves::States;

    /// The fault and the fix on one submission: three sends of ours, the signal behind them, the
    /// title's list, its signal.
    #[test]
    fn the_clock_signals_behind_joined_sends() {
        use Queued::{Call, Clock, Op};
        let asked = [Step::Send(1, N, false), Step::Send(2, N, false), Step::Send(3, S, false), Step::Op(8), Step::Send(4, S, false), Step::Op(9)];
        let c = clocked(&asked, Plant::None);
        assert_eq!(c.queued, [Call(vec![1, 2, 3]), Clock(1), Op(8), Call(vec![4]), Clock(2), Op(9)]);
        // A list that leaves states ends its call.
        let asked = [Step::Send(1, S, false), Step::Send(2, N, false), Step::Send(3, S, false), Step::Op(9)];
        assert_eq!(clocked(&asked, Plant::None).queued, [Call(vec![1]), Clock(1), Call(vec![2, 3]), Clock(2), Op(9)]);
        // An idle queue gets everything at once.
        let asked = [Step::Send(1, N, false), Step::Send(2, N, true)];
        assert_eq!(clocked(&asked, Plant::None).queued, [Call(vec![1, 2]), Clock(1), Clock(2)]);
        // `LARP_JOIN_SENDS` alone: the clock's signal is an operation, so it sends what is held.
        let alone = [Asked::Send(vec![1], false), Asked::Op(1), Asked::Send(vec![2], false), Asked::Op(2)];
        assert_eq!(calls(&joined(&alone, false)), 2);
    }

    /// Positive control over many runs: order kept, the clock behind its lists, nobody waits for a
    /// value not on the queue, states end with their call, and calls are saved.
    #[test]
    fn joined_behind_the_clock_keeps_order_and_hangs_nobody() {
        let mut fewer = 0;
        for seed in 0..400 {
            let asked = steps(seed);
            let c = clocked(&asked, Plant::None);
            assert!(in_order(&asked, &c), "seed {seed}");
            assert!(clock_behind(&c), "seed {seed}");
            assert!(nobody_hangs(&c), "seed {seed}");
            assert!(calls_end(&asked, &c), "seed {seed}");
            let sends = asked.iter().filter(|s| matches!(s, Step::Send(..))).count();
            fewer += usize::from(c.queued.iter().filter(|q| matches!(q, Queued::Call(_))).count() < sends);
        }
        assert!(fewer > 300, "joining saved a call in only {fewer} of 400 runs");
    }

    /// Negative controls: each planted error is seen by its own check.
    #[test]
    fn a_clock_ahead_of_its_lists_or_a_value_given_early_is_caught() {
        // Three sends held, no operation yet: the case that would hang a waiting thread.
        let held = [Step::Send(1, N, false), Step::Send(2, N, false)];
        assert!(nobody_hangs(&clocked(&held, Plant::None)));
        assert!(!nobody_hangs(&clocked(&held, Plant::ValueFirst)), "a value given out for held lists");
        assert!(!clock_behind(&clocked(&held, Plant::ClockFirst)), "a signal ahead of its lists");
        let left = [Step::Send(3, S, false), Step::Send(4, N, false)];
        assert!(!calls_end(&left, &clocked(&left, Plant::NeverShut)), "a list behind one that needs its call's end");
        let caught = |plant: Plant, good: &dyn Fn(&[Step], &Clocked) -> bool| {
            (0..400).filter(|&seed| !good(&steps(seed), &clocked(&steps(seed), plant))).count()
        };
        assert!(caught(Plant::ValueFirst, &|_, c| nobody_hangs(c)) > 300);
        assert!(caught(Plant::ClockFirst, &|_, c| clock_behind(c)) > 300);
        assert!(caught(Plant::NeverShut, &calls_end) > 300);
    }
}
