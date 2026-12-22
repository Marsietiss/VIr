//! FIRSTDRAW-1: which of the title's threads create pipelines after the menu's hold, and what else
//! those threads do. Always on: a test of a thread's own byte at the calls that name a role, and a
//! few counters at a creation.
//!
//! Why: the title creates pipelines while an object streams in, up to seconds before its first
//! draw. If the thread that creates them does nothing the frame waits for, the creation could
//! return only once the pipeline is there (`LARP_CREATE_HOLD_MS`, `crate::pipeline`'s
//! `loadahead`), and the title would show what it has meanwhile. No log named that thread so far.
//!
//! The line, every 30 s while it moves, one a thread: its name (`SetThreadDescription`), the
//! roles it was seen in, its creations in the world's load and in play, and in how many frames.
//! A thread seen in no role is not proven to be waited for by nothing: the hold's own line says
//! whether frames went on while it was held.

use std::cell::{Cell, OnceCell};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// It records command lists, submits them, presents, waits for the frame's events.
pub(crate) const RECORDS: u8 = 1;
pub(crate) const SUBMITS: u8 = 2;
pub(crate) const PRESENTS: u8 = 4;
pub(crate) const FRAME_WAIT: u8 = 8;

const SAY_EVERY: Duration = Duration::from_secs(30);
/// The most threads said and kept.
const MOST: usize = 24;

struct Row {
    thread: u32,
    roles: AtomicU8,
    /// Creations before and after the render phases are built, and of the latter those of a
    /// pipeline already made for its blob and let go.
    load: AtomicU32,
    play: AtomicU32,
    let_go: AtomicU32,
    frames: AtomicU32,
    last_frame: AtomicU64,
}

static ROWS: Mutex<Vec<Arc<Row>>> = Mutex::new(Vec::new());

thread_local! {
    static ROLES: Cell<u8> = const { Cell::new(0) };
    static ROW: OnceCell<Arc<Row>> = const { OnceCell::new() };
}

/// This thread of the title does `role`.
#[inline]
pub(crate) fn note(role: u8) {
    if ROLES.get() & role == 0 {
        ROLES.set(ROLES.get() | role);
        ROW.with(|row| row.get().map(|r| r.roles.fetch_or(role, Relaxed)));
    }
}

/// The roles this thread was seen in.
pub(crate) fn roles() -> u8 {
    ROLES.get()
}

/// This thread created a pipeline after the menu's hold, in play (`play`: the render phases are
/// built) or in the world's load; `let_go`: one that was made and released before.
pub(crate) fn created(play: bool, let_go: bool, frame: u64) {
    ROW.with(|row| {
        let row = row.get_or_init(|| {
            let row = Arc::new(Row {
                thread: crate::stall::thread_id(),
                roles: AtomicU8::new(roles()),
                load: AtomicU32::new(0),
                play: AtomicU32::new(0),
                let_go: AtomicU32::new(0),
                frames: AtomicU32::new(0),
                last_frame: AtomicU64::new(u64::MAX),
            });
            let mut rows = ROWS.lock().unwrap_or_else(|e| e.into_inner());
            if rows.len() < MOST {
                rows.push(row.clone());
            }
            row
        });
        if !play {
            row.load.fetch_add(1, Relaxed);
            return;
        }
        row.play.fetch_add(1, Relaxed);
        row.let_go.fetch_add(u32::from(let_go), Relaxed);
        if row.last_frame.swap(frame, Relaxed) != frame {
            row.frames.fetch_add(1, Relaxed);
        }
    });
}

/// What `roles` says in the line.
fn text(roles: u8) -> String {
    let named: Vec<&str> = [(RECORDS, "records lists"), (SUBMITS, "submits"), (PRESENTS, "presents"), (FRAME_WAIT, "waits for frame events")]
        .into_iter()
        .filter_map(|(r, name)| (roles & r != 0).then_some(name))
        .collect();
    if named.is_empty() { "none seen".to_owned() } else { named.join(", ") }
}

/// The lines, when due (the pipelines' progress thread).
pub(crate) fn say_maybe() {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|(t, _)| t.elapsed() < SAY_EVERY) {
        return;
    }
    let rows: Vec<Arc<Row>> = ROWS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let moved = rows.iter().map(|r| u64::from(r.load.load(Relaxed)) + u64::from(r.play.load(Relaxed))).sum();
    if moved == last.map_or(0, |(_, n)| n) {
        return;
    }
    *last = Some((Instant::now(), moved));
    drop(last);
    for r in &rows {
        tracing::info!(
            thread = r.thread,
            name = %crate::stall::name_of(r.thread),
            roles = %text(r.roles.load(Relaxed)),
            in_the_worlds_load = r.load.load(Relaxed),
            in_play = r.play.load(Relaxed),
            of_them_let_go_before = r.let_go.load(Relaxed),
            frames_with_one_in_play = r.frames.load(Relaxed),
            "title thread that creates pipelines after the menu's hold"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a thread of its own: a role noted before and after the first creation is in its row, and
    /// creations are counted by when they came.
    #[test]
    fn a_creating_threads_roles_and_creations_are_counted() {
        std::thread::spawn(|| {
            assert_eq!(roles(), 0);
            note(RECORDS);
            created(false, false, 1);
            created(true, true, 7);
            created(true, false, 7);
            created(true, true, 8);
            note(SUBMITS);
            assert_eq!(roles(), RECORDS | SUBMITS);
            ROW.with(|row| {
                let r = row.get().unwrap();
                assert_eq!(r.roles.load(Relaxed), RECORDS | SUBMITS);
                assert_eq!((r.load.load(Relaxed), r.play.load(Relaxed)), (1, 3));
                assert_eq!((r.let_go.load(Relaxed), r.frames.load(Relaxed)), (2, 2));
            });
        })
        .join()
        .unwrap();
        assert_eq!(roles(), 0, "another thread's");
        assert_eq!(text(0), "none seen");
        assert_eq!(text(RECORDS | FRAME_WAIT), "records lists, waits for frame events");
    }
}
