//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".
//!
//! Every build has the same places as causes of the submitting thread's time
//! (`crate::latesplit`), for the hitch line.

use std::cell::RefCell;
use crate::latesplit::{self, Cause};
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// What the lists touch, against the other host queue's flights (`Touch`, `graphics_lists`,
    /// `compute_lists`).
    Order,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
    /// Inside `small_and_heap_send`: the fed heap's writes taken and merged (`heapfeed::take_for_send`),
    /// with `LARP_PREP_TIMES=1` only ([`split`]).
    HeapMerge,
    /// Inside `small_and_heap_send`: the copies recorded and sent on the copy queue (`copy_send_refs`),
    /// with `LARP_PREP_TIMES=1` only ([`split`]).
    CopyRecord,
    /// Inside `texture_send`: the mip handles' queued ops taken, what may wait left
    /// (`mips::take_within`), the kept textures' look at the card's memory before.
    TextureOps,
    /// Inside `texture_send`: the ops' textures looked up (made, where nothing made them yet) and
    /// their copies recorded and sent.
    TextureRecord,
    /// Inside `texture_send`: the handles' slots made again, the slots due, the ones made null.
    TextureSlots,
    /// Inside `texture_send`: the placed textures' uploads (`texevents::take`, `texture_drain`).
    TexturePlaced,
    /// The buffer objects the lists used under an open write lock, taken as they are now
    /// (`shadow::object_written`). Until 21 Dec counted as the texture stage.
    ObjectsTaken,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Order => at!("submit: the order between the queues"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
        Place::HeapMerge => at!("submit: the fed heap's writes merged"),
        Place::CopyRecord => at!("submit: copies recorded and sent"),
        Place::TextureOps => at!("texture_send: ops taken"),
        Place::TextureRecord => at!("texture_send: copies recorded"),
        Place::TextureSlots => at!("texture_send: slots made again"),
        Place::TexturePlaced => at!("texture_send: placed textures"),
        Place::ObjectsTaken => at!("submit: buffer objects taken"),
    })
}

/// What the submitting thread's time in `place` counts as, outside the waits and host calls in it.
fn cause(place: Place) -> Cause {
    match place {
        Place::Lock => Cause::SubmissionLock,
        Place::Steps => Cause::Steps,
        Place::Preludes => Cause::Preludes,
        Place::TextureSend => Cause::Textures,
        Place::TextureOps => Cause::TextureOps,
        Place::TextureRecord => Cause::TextureRecord,
        Place::TextureSlots => Cause::TextureSlots,
        Place::TexturePlaced => Cause::TexturePlaced,
        Place::ObjectsTaken => Cause::Objects,
        Place::SmallSend | Place::HeapMerge | Place::CopyRecord => Cause::SmallCopies,
        Place::Sync => Cause::Card,
        Place::Present => Cause::Present,
        Place::Execute => Cause::Send,
        Place::Plan
        | Place::Blocked
        | Place::Sweep
        | Place::Begin
        | Place::AskOnce
        | Place::Flush
        | Place::Snapshots
        | Place::PiecesSend
        | Place::CardBefore
        | Place::Order
        | Place::After
        | Place::Queue
        | Place::Join
        | Place::Most
        | Place::Land
        | Place::Release
        | Place::Signal
        | Place::Wait
        | Place::FrameWait => Cause::Rest,
    }
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    /// The place the clock goes back to ([`clock`]).
    was: Option<Option<u8>>,
    _split: latesplit::Within,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let was = clock::on().then(|| clock::turn(Some(clock::entered(place))));
    let _split = latesplit::within(cause(place));
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, was, _split };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, was, _split }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let was = clock::on().then(|| clock::turn(Some(clock::entered(Place::Lock))));
    let _split = latesplit::within(cause(Place::Lock));
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, was, _split };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, was, _split }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(was) = self.was {
            clock::turn(was);
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if clock::on() {
        clock::turn(Some(clock::entered(place)));
    }
    latesplit::stage(cause(place));
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// With `LARP_PREP_TIMES=1` only, the next part of a place ([`to`]): the copies stage's heap merge
/// and copy recording (vfrcp 5b6e709). Unset, nothing: the profiler's zones are as before.
pub(crate) fn split(place: Place) {
    if clock::on() {
        to(place);
    }
}

/// A wait or host call, a zone until it goes. A host call that takes long is in the hitch line with
/// the caller's place (`crate::slowcalls`), less what a call named inside it takes.
#[track_caller]
pub(crate) fn within(kind: Kind) -> Within {
    let _slow = matches!(kind, Kind::Host).then(|| crate::slowcalls::within("host calls"));
    let _split = match kind {
        // (The part of it that is not the card's: `latesplit::landed_after_card`.)
        Kind::Landings => latesplit::within(Cause::Card),
        Kind::Lock => latesplit::within(Cause::SubmissionLock),
        Kind::Host => latesplit::driver(),
    };
    Within { _slow, since: clock::on().then(|| (kind, std::time::Instant::now())), _zone: zone_within(kind), _split }
}

fn zone_within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
#[track_caller]
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

/// `LARP_PREP_TIMES=1`: the time of each [`Place`] on the threads that submit, by the clock, as a
/// line beside the frame line ([`line`]): a build that is no client of the profiler has no zones.
mod clock {
    use super::{Kind, Place};
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    const PLACES: usize = 40;
    /// Nanoseconds and times entered, by place; then by kind of wait or call inside them.
    static SPENT: [[AtomicU64; 2]; PLACES] = [const { [const { AtomicU64::new(0) }; 2] }; PLACES];
    static INSIDE: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];

    thread_local! {
        static NOW: Cell<Option<(u8, Instant)>> = const { Cell::new(None) };
    }

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = crate::donorsw::opt_in("LARP_PREP_TIMES");
            if on {
                tracing::info!(
                    "a submission's time by stage (LARP_PREP_TIMES=1): a line beside the frame line, the copies stage \
                     split into its heap merge and its copy recording"
                );
            }
            on
        })
    }

    /// This thread goes on in `next` (none: in no place): the place it was in.
    pub(super) fn turn(next: Option<u8>) -> Option<u8> {
        let at = Instant::now();
        let was = NOW.replace(next.map(|place| (place, at)));
        if let Some((place, since)) = was {
            SPENT[usize::from(place) % PLACES][0].fetch_add(at.duration_since(since).as_nanos() as u64, Relaxed);
        }
        was.map(|w| w.0)
    }

    pub(super) fn entered(place: Place) -> u8 {
        SPENT[place as usize % PLACES][1].fetch_add(1, Relaxed);
        place as u8
    }

    pub(super) fn inside(kind: Kind, since: Instant) {
        INSIDE[kind as usize][0].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
        INSIDE[kind as usize][1].fetch_add(1, Relaxed);
    }

    /// The line's name of each place, by its number.
    const NAMES: [&str; 34] = [
        "lock", "plan", "blocked", "sweep", "begin", "watch", "steps", "preludes", "flush", "snapshots", "pieces", "textures",
        "small and heap copies", "card before", "order between queues", "execute", "after", "waited for", "queue call", "join", "most", "land",
        "release", "present", "signal", "wait", "frame wait", "of the copies: heap merge", "of the copies: recording",
        "of the textures: ops taken", "of the textures: recording", "of the textures: slots", "of the textures: placed", "buffer objects taken",
    ];

    pub(super) fn line(frames: f64) {
        let take = |c: &[AtomicU64; 2]| (c[0].swap(0, Relaxed) as f64 / 1e6 / frames, c[1].swap(0, Relaxed) as f64 / frames);
        let mut all: Vec<(f64, f64, &str)> = SPENT.iter().enumerate().map(|(i, c)| { let (ms, n) = take(c); (ms, n, NAMES.get(i).copied().unwrap_or("?")) }).collect();
        all.retain(|a| a.0 >= 0.005);
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let [landings, lock, host] = [0, 1, 2].map(|k| take(&INSIDE[k]));
        tracing::info!(
            "a submission's time by stage (LARP_PREP_TIMES), ms a frame (times): {}; inside them host calls {:.2} ({:.0}), waits for landings {:.2} \
             ({:.0}), for the lock {:.2} ({:.0})",
            all.iter().map(|(ms, n, name)| format!("{name} {ms:.2} ({n:.0})")).collect::<Vec<_>>().join(", "),
            host.0, host.1, landings.0, landings.1, lock.0, lock.1
        );
    }

    #[test]
    fn every_place_has_its_name() {
        assert_eq!((Place::FrameWait as usize, Place::CopyRecord as usize), (26, 28));
        assert_eq!(NAMES.len(), Place::ObjectsTaken as usize + 1);
        assert!(NAMES.len() <= PLACES);
        assert_eq!(NAMES[Place::TextureOps as usize], "of the textures: ops taken");
        assert_eq!(NAMES[Place::ObjectsTaken as usize], "buffer objects taken");
        assert_eq!((Place::Lock as usize, Place::Order as usize, Place::Execute as usize), (0, 14, 15));
        assert_eq!([Kind::Landings as usize, Kind::Lock as usize, Kind::Host as usize], [0, 1, 2]);
    }

    /// vfrcp 5b6e709: the copies stage's heap merge and copy recording are places of their own,
    /// named in the line, each given its own time by the clock. Must fail: the merge's time is
    /// not the copies stage's (the time before the split went to `SmallSend`).
    #[test]
    fn the_copies_stage_splits_into_merge_and_recording() {
        assert_eq!(NAMES[Place::SmallSend as usize], "small and heap copies");
        assert_eq!(NAMES[Place::HeapMerge as usize], "of the copies: heap merge");
        assert_eq!(NAMES[Place::CopyRecord as usize], "of the copies: recording");
        let spent = |p: Place| SPENT[p as usize][0].load(Relaxed);
        let (merge, record, small) = (spent(Place::HeapMerge), spent(Place::CopyRecord), spent(Place::SmallSend));
        let was = turn(Some(entered(Place::SmallSend)));
        turn(Some(entered(Place::HeapMerge)));
        std::thread::sleep(std::time::Duration::from_millis(3));
        turn(Some(entered(Place::SmallSend)));
        turn(Some(entered(Place::CopyRecord)));
        std::thread::sleep(std::time::Duration::from_millis(2));
        turn(Some(entered(Place::SmallSend)));
        turn(was);
        assert!(spent(Place::HeapMerge) - merge >= 3_000_000, "the merge's time");
        assert!(spent(Place::CopyRecord) - record >= 2_000_000, "the recording's time");
        assert!(spent(Place::SmallSend) - small < 2_000_000, "the split parts' time went to the copies stage");
    }
}

/// The line of the stages' times ([`clock`]), for `frames` frames.
pub(crate) fn line(frames: f64) {
    if clock::on() && frames > 0.0 {
        clock::line(frames);
    }
}

/// A wait or host call under way: its zone, and its time ([`clock`]).
pub(crate) struct Within {
    /// (First: ended before the zone and the split are.)
    _slow: Option<crate::slowcalls::Call>,
    _zone: Zone,
    since: Option<(Kind, std::time::Instant)>,
    _split: latesplit::Within,
}

impl Drop for Within {
    fn drop(&mut self) {
        if let Some((kind, since)) = self.since {
            clock::inside(kind, since);
        }
    }
}
