//! Recorded pad input, `LARP_INPUT_RECORD=<path>`: the pad the title is
//! given, written as a script `LARP_INPUT_SCRIPT` plays as it is (`script`),
//! to replay a run somebody played in runs nobody plays.
//!
//! What is recorded: per poll, after everything is merged, the state of the
//! first connected pad device the title sees: host slot 0 (a real pad, the
//! keyboard and mouse mapping of `mouse` on top, and a script's pad there),
//! else the next host slot, else the keyboard's stand-in pad when no host
//! pad is connected (how mouse and keyboard play without a pad). With input
//! held from the title (the settings overlay, the menu's hold while
//! pipelines are made) that is a pad at rest, as the title has it.
//!
//! Changes only: a button going down or up (`down`/`up`), a stick moved by
//! more than [`STEP`] on either axis from the value last written (both axes
//! are written: `stick l|r <x> <y>`), a trigger moved by more than [`STEP`]
//! (`trigger l|r <v>`). A stick or trigger that comes to rest (0) or to the
//! end of its travel (1 or -1) is written whatever the step. Values are
//! written to 3 decimals and compared with what was written, so jitter
//! around a value writes nothing and a slow drift writes a line each time it
//! has gone [`STEP`] from the last.
//!
//! Times: `<seconds>s` from the process's creation (the script's clock,
//! [`super::script::process_start`]) until the world appears, then
//! `w<seconds>s` from the world's first frame, starting with the state held
//! then: a replay's drive lines up however long its load takes. Times are
//! cut (not rounded) to the millisecond, so a replay polled at the same
//! moments makes each change in the same poll.
//!
//! Cheap and safe: the poll thread only compares and formats; the lines go
//! over a channel to a thread of the recorder's own, which creates the file,
//! writes through a buffer and flushes it every second and at exit
//! (`gameinput::shutdown`). A file that cannot be created or written is
//! said once and the recording stops; play goes on.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::PadState;
use super::script::BUTTONS;

/// How far a stick axis or a trigger moves from the value last written
/// before it is written again.
///
/// Mouse look on the stick (`LARP_MOUSE_CAMERA=stick`; `mouse`'s
/// `smooth_mouse_stick`) gives full deflection at about 800 counts a second
/// and smooths over ~20 ms: at the 8 ms poll one count more or less moves
/// an axis by about 0.04, so a slow, steady turn wobbles by that much from
/// poll to poll. 0.05 drops that wobble, while a held value is never more
/// than 5% of full deflection off what the title had, and a real pad's
/// noise (a few thousandths) never writes a line.
pub(super) const STEP: f32 = 0.05;

/// How often the file is flushed.
const FLUSH_EVERY: Duration = Duration::from_secs(1);

/// When a poll is made, on the clock its line is written in.
#[derive(Clone, Copy, Debug)]
pub(super) enum Stamp {
    /// Since the process was created.
    Start(Duration),
    /// Since the world's first frame.
    World(Duration),
}

/// The pad's changes as script lines.
pub(super) struct Changes {
    step: f32,
    /// The pad as a replay of the lines written so far holds it.
    written: PadState,
    /// The world has come: times are `w` times.
    world: bool,
}

/// `v` to 3 decimals within `low..=1`, with no negative zero.
fn rounded(v: f32, low: f32) -> f32 {
    let v = if v.is_finite() { v } else { 0.0 };
    let r = (v.clamp(low, 1.0) * 1000.0).round() / 1000.0;
    if r == 0.0 { 0.0 } else { r }
}

/// A time cut to the millisecond, as the script reads it.
fn seconds(d: Duration) -> String {
    let ms = d.as_millis();
    format!("{}.{:03}s", ms / 1000, ms % 1000)
}

impl Changes {
    pub(super) fn new() -> Self {
        Self::with_step(STEP)
    }

    pub(super) fn with_step(step: f32) -> Self {
        Changes {
            step,
            written: PadState::default(),
            world: false,
        }
    }

    /// Whether `now` (rounded) is to be written over `was`.
    fn moved(&self, was: f32, now: f32) -> bool {
        now != was && ((now - was).abs() > self.step || now == 0.0 || now.abs() == 1.0)
    }

    /// The lines for `pad` polled at `stamp`, appended to `out`.
    pub(super) fn feed(&mut self, stamp: Stamp, pad: &PadState, out: &mut String) {
        let when = match stamp {
            Stamp::Start(d) => seconds(d),
            Stamp::World(d) => {
                if !self.world {
                    // A replay lets go of everything when the world comes:
                    // what is held now is written again.
                    self.world = true;
                    self.written = PadState::default();
                    let _ = writeln!(
                        out,
                        "# the world: its first frame was {:.3} s ago; from here times count from it",
                        d.as_secs_f64()
                    );
                }
                format!("w{}", seconds(d))
            }
        };
        let changed = pad.buttons ^ self.written.buttons;
        for &(name, bit) in &BUTTONS {
            if changed & bit != 0 {
                let what = if pad.buttons & bit != 0 { "down" } else { "up" };
                let _ = writeln!(out, "{when} {what} {name}");
                self.written.buttons ^= bit;
            }
        }
        for (side, now, was) in [
            ("l", (pad.left_x, pad.left_y), (self.written.left_x, self.written.left_y)),
            ("r", (pad.right_x, pad.right_y), (self.written.right_x, self.written.right_y)),
        ] {
            let now = (rounded(now.0, -1.0), rounded(now.1, -1.0));
            if self.moved(was.0, now.0) || self.moved(was.1, now.1) {
                let _ = writeln!(out, "{when} stick {side} {} {}", now.0, now.1);
                if side == "l" {
                    (self.written.left_x, self.written.left_y) = now;
                } else {
                    (self.written.right_x, self.written.right_y) = now;
                }
            }
        }
        for (side, now, was) in [
            ("l", pad.left_trigger, self.written.left_trigger),
            ("r", pad.right_trigger, self.written.right_trigger),
        ] {
            let now = rounded(now, 0.0);
            if self.moved(was, now) {
                let _ = writeln!(out, "{when} trigger {side} {now}");
                if side == "l" {
                    self.written.left_trigger = now;
                } else {
                    self.written.right_trigger = now;
                }
            }
        }
    }
}

enum Message {
    Lines(String),
    /// Flush, then answer.
    Flush(Sender<()>),
}

/// A recording under way.
pub(super) struct Recorder {
    changes: Changes,
    started: Instant,
    /// To the writer; `None` once the recording stopped.
    send: Option<Sender<Message>>,
}

impl Recorder {
    /// The recorder `value` (the variable's) asks for, its seconds counted
    /// from `started`: none when it is unset or empty.
    pub(super) fn from_var(value: Option<OsString>, started: Instant) -> Option<Recorder> {
        let path = PathBuf::from(value.filter(|v| !v.is_empty())?);
        Some(Recorder::start(path, started))
    }

    fn start(path: PathBuf, started: Instant) -> Recorder {
        let (send, receive) = mpsc::channel();
        tracing::info!(path = %path.display(), "input record: the title's pad is recorded as an input script");
        let spawned = std::thread::Builder::new()
            .name("gameinput: record".into())
            .spawn(move || write(&path, &receive));
        let send = match spawned {
            Ok(_) => Some(send),
            Err(e) => {
                tracing::warn!(%e, "input record: no thread to write with; nothing is recorded");
                None
            }
        };
        Recorder {
            changes: Changes::new(),
            started,
            send,
        }
    }

    /// Whether lines are still written.
    pub(super) fn recording(&self) -> bool {
        self.send.is_some()
    }

    /// A poll at `now`, with the world's first frame presented at `world`
    /// (if yet), gave the title `pad`.
    pub(super) fn poll(&mut self, now: Instant, world: Option<Instant>, pad: &PadState) {
        let Some(send) = &self.send else { return };
        let stamp = match world {
            Some(world) => Stamp::World(now.saturating_duration_since(world)),
            None => Stamp::Start(now.saturating_duration_since(self.started)),
        };
        let mut lines = String::new();
        self.changes.feed(stamp, pad, &mut lines);
        // The writer is gone only after it said why.
        if !lines.is_empty() && send.send(Message::Lines(lines)).is_err() {
            self.send = None;
        }
    }

    /// A sender to flush through, while recording.
    fn sender(&self) -> Option<Sender<Message>> {
        self.send.clone()
    }
}

/// Writes what comes over `receive` to `path`; says once why it stops.
fn write(path: &std::path::Path, receive: &mpsc::Receiver<Message>) {
    let file = match std::fs::File::create(path) {
        Ok(file) => file,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "input record: the file was not made; nothing is recorded");
            return;
        }
    };
    let mut out = std::io::BufWriter::new(file);
    let header = "# LARP_INPUT_RECORD: the title's pad, changes only; replay with LARP_INPUT_SCRIPT=<this file>\r\n\
                  # <seconds>s: since the process started; w<seconds>s: since the world's first frame\r\n";
    let mut result = out.write_all(header.as_bytes());
    while result.is_ok() {
        result = match receive.recv_timeout(FLUSH_EVERY) {
            Ok(Message::Lines(lines)) => out.write_all(lines.replace('\n', "\r\n").as_bytes()),
            Ok(Message::Flush(done)) => {
                let flushed = out.flush();
                let _ = done.send(());
                flushed
            }
            Err(RecvTimeoutError::Timeout) => out.flush(),
            Err(RecvTimeoutError::Disconnected) => {
                let _ = out.flush();
                return;
            }
        };
    }
    if let Err(e) = result {
        tracing::warn!(path = %path.display(), %e, "input record: writing failed; the recording stops here");
    }
}

/// The recording `LARP_INPUT_RECORD` asks for.
static RECORDER: LazyLock<Option<Mutex<Recorder>>> = LazyLock::new(|| {
    let recorder = Recorder::from_var(std::env::var_os("LARP_INPUT_RECORD"), super::script::process_start())?;
    let _ = FLUSH.set(recorder.sender()?);
    Some(Mutex::new(recorder))
});

/// To flush at exit without the recorder's lock.
static FLUSH: OnceLock<Sender<Message>> = OnceLock::new();

/// A poll gave the title `pad` (see the module's text for which pad).
pub(super) fn poll(pad: Option<PadState>) {
    let (Some(recorder), Some(pad)) = (RECORDER.as_ref(), pad) else {
        return;
    };
    super::lock(recorder).poll(Instant::now(), super::script::world(), &pad);
}

/// Writes out what is buffered, waiting at most half a second: at exit.
pub(super) fn finish() {
    if let Some(send) = FLUSH.get() {
        flush(send, Duration::from_millis(500));
    }
}

fn flush(send: &Sender<Message>, wait: Duration) -> bool {
    let (done, flushed) = mpsc::channel();
    send.send(Message::Flush(done)).is_ok() && flushed.recv_timeout(wait).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{A, RIGHT_SHOULDER};

    fn at(ms: u64) -> Stamp {
        Stamp::Start(Duration::from_millis(ms))
    }

    fn right_stick(x: f32) -> PadState {
        PadState {
            right_x: x,
            ..Default::default()
        }
    }

    /// Steady mouse look wobbles by a count's worth a poll: one line. A slow
    /// drift under the step a poll is kept, a line each time it has gone the
    /// step. Negative control: with no step the wobble writes a line a poll,
    /// which the first assertion would catch.
    #[test]
    fn the_step_drops_jitter_but_keeps_a_slow_drift() {
        let jitter = |changes: &mut Changes| {
            let mut out = String::new();
            for i in 0..100u64 {
                let wobble = if i % 2 == 0 { 0.02 } else { -0.02 };
                changes.feed(at(i * 8), &right_stick(0.5 + wobble), &mut out);
            }
            out
        };
        let mut changes = Changes::new();
        let out = jitter(&mut changes);
        assert_eq!(out.lines().count(), 1, "{out}");
        assert_eq!(out, "0.000s stick r 0.52 0\n");
        assert!(jitter(&mut Changes::with_step(0.0)).lines().count() > 50, "the control did not wobble");

        // Drift from there to 0.75 by 0.001 a poll, then rest.
        let mut out = String::new();
        let mut x = 0.52;
        for i in 100..330u64 {
            x += 0.001;
            changes.feed(at(i * 8), &right_stick(x), &mut out);
        }
        let lines = out.lines().count();
        assert!((4..=5).contains(&lines), "{lines} lines for a drift of 0.23: {out}");
        assert!((changes.written.right_x - x).abs() <= STEP, "{} written, {x} held", changes.written.right_x);
        changes.feed(at(330 * 8), &right_stick(0.0), &mut out);
        assert!(out.ends_with("2.640s stick r 0 0\n"), "{out}");
    }

    /// Buttons by name, both axes on a stick line, rest and full travel
    /// whatever the step, `w` times from the world with the held state again.
    #[test]
    fn lines_are_script_steps() {
        let mut changes = Changes::new();
        let mut out = String::new();
        let pad = PadState {
            buttons: A | RIGHT_SHOULDER,
            left_x: -0.3,
            left_y: 0.0004,
            right_trigger: 0.02,
            ..Default::default()
        };
        changes.feed(at(1234), &pad, &mut out);
        let pad2 = PadState {
            buttons: RIGHT_SHOULDER,
            right_trigger: 1.0,
            ..pad
        };
        changes.feed(at(1250), &pad2, &mut out);
        changes.feed(Stamp::World(Duration::from_millis(400)), &pad2, &mut out);
        assert_eq!(
            out,
            "1.234s down A\n1.234s down RIGHT_SHOULDER\n1.234s stick l -0.3 0\n\
             1.250s up A\n1.250s trigger r 1\n\
             # the world: its first frame was 0.400 s ago; from here times count from it\n\
             w0.400s down RIGHT_SHOULDER\nw0.400s stick l -0.3 0\nw0.400s trigger r 1\n"
        );
    }

    #[test]
    fn unset_or_empty_records_nothing() {
        assert!(Recorder::from_var(None, Instant::now()).is_none());
        assert!(Recorder::from_var(Some(OsString::new()), Instant::now()).is_none());
        // And the process's own recorder, with the variable unset in tests.
        if std::env::var_os("LARP_INPUT_RECORD").is_none() {
            assert!(RECORDER.is_none());
            poll(Some(right_stick(1.0)));
            assert!(FLUSH.get().is_none());
        }
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("larp-input-record-{}-{name}", std::process::id()))
    }

    #[test]
    fn a_recording_is_written_and_flushed() {
        let path = scratch("ok.txt");
        let mut recorder = Recorder::start(path.clone(), Instant::now());
        let t0 = Instant::now();
        recorder.poll(t0, None, &right_stick(0.5));
        recorder.poll(t0 + Duration::from_millis(8), Some(t0), &right_stick(0.5));
        assert!(flush(&recorder.sender().expect("recording"), Duration::from_secs(5)));
        let text = std::fs::read_to_string(&path).expect("written");
        let _ = std::fs::remove_file(&path);
        assert!(text.contains("s stick r 0.5 0\r\n"), "{text}");
        assert!(text.contains("w0.008s stick r 0.5 0\r\n"), "{text}");
    }

    /// A file that cannot be made stops the recording; polls go on.
    #[test]
    fn a_bad_path_stops_the_recording_and_play_goes_on() {
        let path = scratch("no-such-folder").join("deeper").join("drive.txt");
        let mut recorder = Recorder::start(path.clone(), Instant::now());
        let t0 = Instant::now();
        let mut i = 0;
        while recorder.recording() && i < 500 {
            // Each poll changes the pad, so each sends.
            recorder.poll(t0 + Duration::from_millis(i * 8), None, &right_stick(if i % 2 == 0 { 1.0 } else { 0.0 }));
            std::thread::sleep(Duration::from_millis(2));
            i += 1;
        }
        assert!(!recorder.recording(), "still recording after {i} polls");
        assert!(!path.exists());
        recorder.poll(t0, None, &right_stick(0.3));
        assert!(recorder.sender().is_none());
    }
}
