//! The host calls (Direct3D and the driver under it) that took long, by name, for the hitch line.
//!
//! The line's split of the submitting thread's time (`crate::latesplit`) says "other driver calls
//! 37.7 (one 37.7)": how long, not which. Here each call says what it is, for what (the resource's
//! size and format, the heap it is made in, how many lists), where in the code it is made and on
//! which thread, on every thread of the layer's and the title's: a call on another thread that ran at
//! the same moment tells a stall of the whole driver from a slow call.
//!
//! A call that contains another named one counts its own part only. Two clock reads a call; what it
//! was for is worked out only for one of [`FROM`] on. Off with `LARP_HITCH_LINE_MS=0`.

use std::cell::Cell;
use std::fmt::Write;
use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The shortest call kept.
pub(crate) const FROM: Duration = Duration::from_millis(1);
/// The most kept between two presents: the longest.
const KEPT: usize = 6;

/// A call that took long.
#[derive(Clone, Debug)]
pub(crate) struct Slow {
    name: &'static str,
    /// What it was for.
    what: String,
    at: &'static Location<'static>,
    thread: String,
    began: Instant,
    /// The part of it in no named call inside it.
    took: Duration,
}

/// The longest since the last present, the longest first, and how many there were in all.
#[derive(Default)]
struct Since {
    longest: Vec<Slow>,
    all: usize,
}

impl Since {
    fn add(&mut self, slow: Slow) {
        self.all += 1;
        let at = self.longest.partition_point(|s| s.took >= slow.took);
        if at < KEPT {
            self.longest.insert(at, slow);
            self.longest.truncate(KEPT);
        }
    }
}

static SINCE: Mutex<Since> = Mutex::new(Since { longest: Vec::new(), all: 0 });
/// Something is in [`SINCE`].
static ANY: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The time of the named calls that ended on this thread since the one around them began.
    static INSIDE: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// A named call under way, until it goes.
#[must_use]
pub(crate) struct Call(Option<Began>);

struct Began {
    name: &'static str,
    at: &'static Location<'static>,
    began: Instant,
    /// [`INSIDE`] of the call around this one, so far.
    around: Duration,
}

impl Call {
    /// It ended: itself if it took long, with `what` it was for (asked only then).
    fn end(&mut self, what: impl FnOnce() -> String) -> Option<Slow> {
        let began = self.0.take()?;
        let all = began.began.elapsed();
        let inside = INSIDE.replace(began.around + all);
        let took = all.saturating_sub(inside);
        if took < FROM {
            return None;
        }
        let thread = std::thread::current();
        Some(Slow {
            name: began.name,
            what: what(),
            at: began.at,
            thread: thread.name().map_or_else(|| format!("{:?}", thread.id()), str::to_owned),
            began: began.began,
            took,
        })
    }
}

impl Call {
    /// It ended here, `what` for: for a call that no closure can hold.
    pub(crate) fn ended(&mut self, what: impl FnOnce() -> String) {
        keep(self.end(what));
    }
}

fn keep(slow: Option<Slow>) {
    if let Some(slow) = slow {
        SINCE.lock().unwrap_or_else(|e| e.into_inner()).add(slow);
        ANY.store(true, Relaxed);
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        keep(self.end(String::new));
    }
}

/// The host call `name` until the guard goes, named with the caller's place in the code.
#[track_caller]
pub(crate) fn within(name: &'static str) -> Call {
    if !crate::hitchline::on() {
        return Call(None);
    }
    let around = INSIDE.replace(Duration::ZERO);
    Call(Some(Began { name, at: Location::caller(), began: Instant::now(), around }))
}

/// `call`, the host call `name`, with `what` it is for (asked only if it took long).
#[track_caller]
pub(crate) fn named<R>(name: &'static str, what: impl FnOnce() -> String, call: impl FnOnce() -> R) -> R {
    let mut under_way = within(name);
    let out = call();
    under_way.ended(what);
    out
}

/// `bytes` in words.
pub(crate) fn size(bytes: u64) -> String {
    if bytes >= 1 << 20 { format!("{:.1} MB", bytes as f64 / 1048576.0) } else { format!("{} KB", bytes.div_ceil(1024)) }
}

/// A resource's description in words, with what holds it (`heap`).
pub(crate) fn resource(
    d: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    heap: &str,
) -> String {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER;
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return format!("buffer of {}, {heap}", size(d.Width));
    }
    format!(
        "texture {}x{}x{}, {} levels, format {}, flags {:#x}, {heap}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    )
}

/// The calls that ended since the last present, and none from here on.
pub(crate) fn take() -> Option<Taken> {
    if !ANY.swap(false, Relaxed) {
        return None;
    }
    let since = std::mem::take(&mut *SINCE.lock().unwrap_or_else(|e| e.into_inner()));
    (since.all != 0).then_some(Taken(since))
}

/// What [`take`] gave.
pub(crate) struct Taken(Since);

/// `; host calls from 1 ms on: …`, in a frame that began at `frame`: the longest first, each with
/// when it began in the frame. `None`: there was none.
pub(crate) fn say(taken: Option<&Taken>, frame: Option<Instant>) -> String {
    let mut t = format!("; host calls from {} ms on: ", FROM.as_millis());
    let Some(Taken(since)) = taken else {
        t.push_str("none");
        return t;
    };
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    for (i, s) in since.longest.iter().enumerate() {
        let file = s.at.file().rsplit(['/', '\\']).next().unwrap_or("?");
        let _ = write!(t, "{}{} {:.1}", if i == 0 { "" } else { ", " }, s.name, ms(s.took));
        if !s.what.is_empty() {
            let _ = write!(t, " [{}]", s.what);
        }
        let _ = write!(t, " at {file}:{} on {}", s.at.line(), s.thread);
        if let Some(frame) = frame {
            // (One that began in the frame before counts in the one it ended in.)
            let from = if s.began >= frame { ms(s.began - frame) } else { -ms(frame - s.began) };
            let _ = write!(t, " from {from:.1}");
        }
    }
    if since.all > since.longest.len() {
        let _ = write!(t, ", and {} more", since.all - since.longest.len());
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slow(name: &'static str, ms: u64, began: Instant) -> Slow {
        let took = Duration::from_millis(ms);
        Slow { name, what: String::new(), at: Location::caller(), thread: "t".into(), began, took }
    }

    #[test]
    fn the_longest_are_kept_the_longest_first() {
        let now = Instant::now();
        let mut since = Since::default();
        for ms in [3, 9, 1, 4, 7, 2, 8, 6, 5] {
            since.add(slow("call", ms, now));
        }
        let kept: Vec<u128> = since.longest.iter().map(|s| s.took.as_millis()).collect();
        assert_eq!((kept, since.all), (vec![9, 8, 7, 6, 5, 4], 9));
    }

    /// The line names the call, what it was for, where and on which thread, and when it began.
    #[test]
    fn the_line_names_the_call() {
        let frame = Instant::now();
        let mut since = Since::default();
        let mut made = slow("CreateHeap", 20, frame + Duration::from_millis(3));
        made.what = "64.0 MB of textures".into();
        let line = made.at.line();
        since.add(made);
        since.add(slow("ExecuteCommandLists", 2, frame));
        since.all += 4;
        let said = say(Some(&Taken(since)), Some(frame));
        assert!(
            said.starts_with(&format!(
                "; host calls from 1 ms on: CreateHeap 20.0 [64.0 MB of textures] at slowcalls.rs:{line} on t from 3.0, \
                 ExecuteCommandLists 2.0 at slowcalls.rs:"
            )),
            "{said}"
        );
        assert!(said.ends_with(" from 0.0, and 4 more"), "{said}");
        // Not read as a count of `crate::hitchline`'s own ("name N ms/count").
        assert!(!said.contains("ms/"));
        assert_eq!(say(None, None), "; host calls from 1 ms on: none");
    }

    /// A long call is kept with the caller's line and thread; a short one is not, and is not asked
    /// what it was for; one around another counts its own part only.
    #[test]
    fn a_long_call_is_kept_and_what_is_inside_it_is_not_counted_twice() {
        let run = || {
            assert!(within("a short one").end(|| unreachable!("asked only if long")).is_none());
            let mut outer = within("the outer");
            let (mut inner, line) = (within("the inner"), line!());
            std::thread::sleep(Duration::from_millis(40));
            let inner = inner.end(|| "for a test".into()).expect("a long one");
            assert_eq!((inner.name, inner.what.as_str(), inner.at.line()), ("the inner", "for a test", line));
            assert_eq!(inner.thread, "slowcalls-test");
            assert!(inner.took >= Duration::from_millis(40));
            std::thread::sleep(Duration::from_millis(3));
            let outer = outer.end(String::new).expect("its own part is long");
            assert!(outer.took >= Duration::from_millis(3));
            assert!(outer.took + inner.took <= outer.began.elapsed(), "the inner one's time is not the outer's too");
            // Next to it, not inside it: nothing is taken off.
            let mut next = within("the next");
            std::thread::sleep(Duration::from_millis(2));
            assert!(next.end(String::new).expect("long").took >= Duration::from_millis(2));
            assert_eq!(named("its value", String::new, || 7), 7);
        };
        std::thread::Builder::new().name("slowcalls-test".into()).spawn(run).unwrap().join().unwrap();
    }

    #[test]
    fn sizes_are_in_words() {
        assert_eq!((size(1), size(65_536), size(5 << 20)), ("1 KB".into(), "64 KB".into(), "5.0 MB".into()));
    }
}
