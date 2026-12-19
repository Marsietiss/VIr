//! PIPELINE-SPEED-1, `LARP_PIPELINE_STREAM=1` (opt-in, read once): graphics pipelines made
//! ahead that no draw of this session has used are let go while the PC's memory is low, and
//! made again in the background before they are needed where that can be foreseen.
//!
//! Why: the keep rules make some 11,000 graphics pipelines resident before the world, of
//! which all listed runs together ever drew about 6,000; each holds driver memory in the
//! process (measured offline, `super::offline`). On a first start that memory met the
//! world's streaming with 0.5 to 1 GB of RAM left, and the PC paged.
//!
//! How, without touching the draw path of a made pipeline: `Pending::made` stays a slot
//! that is set once. With the switch on, a pipeline the keep rules keep before any draw
//! asked for it is put in a second slot, [`super::Pending::held`], under that slot's lock.
//! Its first draw moves it to `made` under the same lock (once a pipeline, a few hundred
//! nanoseconds on the drawing thread; from then on the draw path is the one of today).
//! Only a held pipeline can be let go, so no command list, bound state, memo or raw pointer
//! has ever seen it: nothing reads `held` but the mover, the release and the worker that
//! fills it. A compute pipeline is never held.
//!
//! When: free physical memory under [`Marks::low_mb`] sets the low mark and it is left only
//! over [`Marks::clear_mb`] ([`mark_after`]); never while the title is held at its menu or in
//! the first [`WORLD_GRACE`] of its world; at most [`PER_SECOND`] a second. The reading is
//! this module's own (`GlobalMemoryStatusEx`): the CPU helper's self-test does not move it.
//!
//! Order ([`class_of`]): effect pipelines no listed run ever drew, then the others no listed
//! run drew, then those an earlier run drew that this session has not; in a class the
//! oldest first.
//!
//! The keep rules are not changed: a pipeline they keep while the low mark is set is held
//! like any other and let go in its turn (the youngest of its class last), so the reload
//! knows it and its waits are counted.
//!
//! Back: a pipeline let go stands as one made for its blob and released does today (its
//! first draw asks the workers for it and waits; counted here with its time and key). It is
//! queued again on the workers when a draw first uses a pipeline that precedes it in the
//! first-use order of earlier runs ([`WINDOW`] places), and all of them once the low mark
//! is left. One no listed run ever drew has no place in that order: its first draw under
//! the low mark waits (the risk of this switch).
//!
//! MEM-PRO2 round 5, `LARP_RAM_STREAM_IN_PLAY=2` (the no-wait stream; `=1` is left as it
//! was): pc5-rv47m-tracy (`=1`, low mark 4096) let go 6,161 in 45 s with 4.1-4.2 GB free
//! (the mark was set at 4,087 MB and is left only at 5,632, so the release ran at
//! [`PER_SECOND`] until nothing was held), and 70 draws waited for one let go, 36 over
//! 30 ms, every one of them a pipeline in the first-use order (class 2, drawn by an earlier
//! run): >50 ms frames 21, >100 ms 7 (without the release: 0). With `=2`:
//! - Pace ([`paced_count`]): only while free memory is under the low value itself (not up
//!   to the clear value), and per look only as many as cover the shortfall plus
//!   [`MARGIN_MB`], at the measured MB a pipeline gave back, less what was let go in the last
//!   [`SETTLE`] (the reading lags the release); at most [`PER_SECOND_NO_WAIT`] a second.
//! - Which ([`release_no_wait`]): classes 0 and 1 first (no listed run drew them; in rv47m
//!   none of them was waited for), oldest first. A class-2 pipeline is let go only once the
//!   route of this session is known ([`HOT_MIN`] first uses with a place), and never within
//!   [`KEEP_BEHIND`] places before or [`KEEP_AHEAD`] after a place first used lately (the
//!   last [`HOT_CAP`]): what the route will draw next stays. Those far from the route go
//!   first, the farthest first (the `queued_beside` idea of `LARP_RAM_PIPELINE_IDLE`, with
//!   the first-use order as the locality).
//! - Back ahead ([`first_use_no_wait`]): a draw's first use queues on the workers every one
//!   let go in the same window round its place (so nothing let go is ever inside the window
//!   of a place drawn lately), and those let go within [`SEQ_SPAN`] of it in the order the
//!   workers made them (route locality for pipelines no listed run drew).
//! - A draw never skips: one that still asks for a pipeline let go waits for it as before
//!   (counted). Proof line every 5 s: `draws_waited_last_5s` (must be 0).
//!
//! MEM-PRO2 round 6, `LARP_RAM_STREAM_IN_PLAY=3` (`=1` and `=2` are left as they were):
//! pc5-rv48-tracy (`=2`): draws_waited 0, but 126 let go (27 MB back), spared_near_route
//! ~4,330 (every class-2 one held) and free memory fell to 3.9 GB, under the 4.5 GB the PC
//! pages at. rv47m's 39 pipelines waited for (70 wait lines) are spread over places 58 to
//! 4,227 of the 5,981 in 16 s; against the earlier waits as the route, a window of 32 ahead /
//! 8 behind spares 10 of 38 and 1024/256 spares 36, but 1024/256 round 512 route places
//! spares the whole order: place locality is weak, so `=3` spares the near route narrowly
//! and adds a second, measured predictor (first-use times of earlier plays). With `=3`:
//! - Low value ([`Knobs3::free_mb`], `LARP_RAM_STREAM_FREE_MB`, default 5120; clear value
//!   `LARP_RAM_STREAM_CLEAR_MB`, default 1536 over it): released while free memory is under
//!   it, up to [`MARGIN3_MB`] over it.
//! - Pace: the shortfall at the estimate, at most [`Knobs3::per_s`] a second
//!   (`LARP_RAM_STREAM_PER_S`, default 400; `=2`'s 25 a second covered 3.6 MB/s).
//! - Estimate ([`est_with_driver`]): KB a pipeline gave back by private bytes AND by the
//!   driver's resident rows (`nvwgf2umx.dll`, `crate::ramcut::driver_resident`, walk to walk,
//!   intervals where more were let go than came back), the larger once measured.
//! - Which ([`verdict3`]): classes 0/1 oldest first; class 2 never below
//!   [`Knobs3::core`] places (`LARP_RAM_STREAM_CORE`, default 1024: 12 of rv47m's 39 waits in
//!   17% of the order), never within [`Knobs3::ahead`] after / [`Knobs3::behind`] before a
//!   place first used in the last [`Knobs3::route_s`] seconds (`LARP_RAM_STREAM_AHEAD` 32,
//!   `_BEHIND` 8, `_ROUTE_S` 20), and never one an earlier play first drew from
//!   [`TIME_BEHIND_DS`] before to [`Knobs3::lead_s`] after the play time now
//!   (`LARP_RAM_STREAM_LEAD_S`, default 45). First go those no recorded play drew (farthest
//!   from the route first), then those drawn far ahead in play time (farthest first), then
//!   those drawn long ago in play time.
//! - Back ahead (zero waits): a first use queues every one let go in its route window and
//!   [`SEQ_SPAN`] of make order, and each look queues every one let go whose recorded play
//!   time is from [`TIME_BEHIND_DS`] before to [`Knobs3::prefetch_s`] after now
//!   (`LARP_RAM_STREAM_PREFETCH_S`, default 30) on the workers, ahead of its draw.
//! - History ([`TIMES_FILE`] beside drawn-pipelines.txt, `LARP_RAM_STREAM_TIMES=0` turns it
//!   off): each first use in play is written with its play time (since the world gate), one
//!   section per run; the last [`RUNS_KEPT`] runs are read, the earliest time a key had.
//! - Proof line every 5 s: `draws_waited_last_5s` (must be 0) and `min_free_mb_5s` (must be
//!   5000 or more), `proof_ok`; with route-distance and play-time histograms of every first
//!   use (what a window of each size would have spared) and of every wait.
//!
//! Off: `held` is never filled and nothing here runs but one load where a pipeline is found
//! not made.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Pending;

/// Let go at most this many a second.
pub(super) const PER_SECOND: u64 = 200;
/// Queued again at most this many a second once the low mark is left.
const BACK_PER_SECOND: u64 = 100;
/// No release in the first seconds of the world.
pub(super) const WORLD_GRACE: Duration = Duration::from_secs(20);
/// Places looked ahead in the first-use order at a first use.
pub(super) const WINDOW: usize = 24;
/// The summary line while something happens, at most this often.
const SAY_EVERY: Duration = Duration::from_secs(5);

/// `LARP_RAM_STREAM_IN_PLAY=2`: let go at most this many a second.
pub(super) const PER_SECOND_NO_WAIT: u64 = 25;
/// `=2`: let go to reach this much over the low value, no more.
pub(super) const MARGIN_MB: u64 = 128;
/// `=2`: what was let go this recently counts as not yet seen in the free memory reading.
pub(super) const SETTLE: Duration = Duration::from_secs(2);
/// `=2`: KB a pipeline gives back until enough were let go to measure it (rv47m: 894 MB for
/// 6,161, about 148 KB).
pub(super) const EST_KB_DEFAULT: u64 = 150;
/// `=2`: first-use places kept after one used lately (not let go, made again ahead)...
pub(super) const KEEP_AHEAD: u32 = 1024;
/// ...and before it.
pub(super) const KEEP_BEHIND: u32 = 256;
/// `=2`: the places of the last this many first uses of the session are its route.
pub(super) const HOT_CAP: usize = 512;
/// `=2`: no class-2 pipeline is let go before this many first uses had a place.
pub(super) const HOT_MIN: usize = 32;
/// `=2`: pipelines let go within this many of a first-used one in the workers' make order
/// are made again with it.
pub(super) const SEQ_SPAN: u64 = 8;

/// `=3`: let go to reach this much over the low value.
pub(super) const MARGIN3_MB: u64 = 256;
/// `=3`: the default low value (the PC pages under 4.5 GB free).
pub(super) const FREE_MB_DEFAULT: u64 = 5120;
/// `=3`: a key an earlier play first drew this long (tenths of a second) before the play time
/// now is still spared and brought back (the route may run late).
pub(super) const TIME_BEHIND_DS: u32 = 100;
/// `=3`: the first-use times file, beside drawn-pipelines.txt.
pub(super) const TIMES_FILE: &str = "first-use-times.txt";
/// `=3`: runs of that file read; it is rewritten with these once it holds twice as many.
pub(super) const RUNS_KEPT: usize = 6;
/// `=3`: at most this many queued back by play time a look.
pub(super) const PREFETCH_PER_LOOK: usize = 128;
/// `=3`: the route keeps at most this many first-use places.
const ROUTE3_CAP: usize = 2048;

/// `=3`'s settings (all `LARP_RAM_STREAM_*`: runtime-only by the `LARP_RAM_` prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Knobs3 {
    pub free_mb: u64,
    pub per_s: u64,
    pub ahead: u32,
    pub behind: u32,
    pub route_s: u64,
    pub core: u32,
    pub lead_s: u32,
    pub prefetch_s: u32,
    pub times: bool,
}

impl Knobs3 {
    /// From a lookup of `LARP_RAM_STREAM_<name>` (a number; anything else: the default).
    pub(super) fn from(get: impl Fn(&str) -> Option<String>) -> Knobs3 {
        let n = |name: &str, default: u64| {
            get(name).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        let small = |name: &str, default: u32| n(name, u64::from(default)).min(u64::from(u32::MAX)) as u32;
        Knobs3 {
            free_mb: n("FREE_MB", FREE_MB_DEFAULT).max(1),
            per_s: n("PER_S", 400).max(1),
            ahead: small("AHEAD", 32),
            behind: small("BEHIND", 8),
            route_s: n("ROUTE_S", 20).max(1),
            core: small("CORE", 1024),
            lead_s: small("LEAD_S", 45),
            prefetch_s: small("PREFETCH_S", 30),
            times: get("TIMES").is_none_or(|v| v.trim() != "0"),
        }
    }
}

/// `=3`'s settings, read once.
pub(super) fn knobs3() -> &'static Knobs3 {
    static KNOBS: OnceLock<Knobs3> = OnceLock::new();
    KNOBS.get_or_init(|| Knobs3::from(|name| std::env::var(format!("LARP_RAM_STREAM_{name}")).ok()))
}

/// The low mark's two values, in MB of free physical memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Marks {
    pub low_mb: u64,
    pub clear_mb: u64,
}

/// `LARP_PIPELINE_STREAM_LOW_MB` (default 2048) and `LARP_PIPELINE_STREAM_CLEAR_MB` (default
/// the low value and 1536 more; never less than 512 over it).
pub(super) fn marks_of(low: Option<&str>, clear: Option<&str>) -> Marks {
    let number = |v: Option<&str>| v.and_then(|v| v.trim().parse::<u64>().ok());
    let low_mb = number(low).filter(|&mb| mb > 0).unwrap_or(2048);
    let clear_mb = number(clear).unwrap_or(low_mb + 1536).max(low_mb + 512);
    Marks { low_mb, clear_mb }
}

/// The low mark after a reading: set under the low value, left only from the clear value.
pub(super) fn mark_after(low: bool, free_mb: u64, marks: Marks) -> bool {
    if low {
        free_mb < marks.clear_mb
    } else {
        free_mb < marks.low_mb
    }
}

/// Whether a release may happen now: the low mark set, the title not held, and its world
/// older than [`WORLD_GRACE`].
pub(super) fn may_release(low: bool, hold: bool, world_for: Option<Duration>) -> bool {
    may_release_g(low, hold, world_for, WORLD_GRACE)
}

/// [`may_release`] with the world's grace `grace` (MEM-PRO2 round 7: `=3`'s
/// `LARP_RAM_STREAM_GRACE_S`).
pub(super) fn may_release_g(low: bool, hold: bool, world_for: Option<Duration>, grace: Duration) -> bool {
    low && !hold && world_for.is_some_and(|d| d >= grace)
}

/// MEM-PRO2 round 7: `LARP_RAM_STREAM_GRACE_S=<s>` (with `LARP_RAM_STREAM_IN_PLAY=3` only; unset,
/// non-numeric or >= 20: [`WORLD_GRACE`] as before, the switch is off). Free memory fell
/// 5.2 -> 3.3 GB in the 20 s grace of rv50f while `=3` could not act. With it `=3` may act
/// `s` seconds into the world; until [`WORLD_GRACE`] (the early window) only pipelines that
/// no recorded play drew (tier 3) and the never-drawn classes 0/1 go, so nothing an earlier
/// play drew at the start is let go there.
pub(super) fn grace_of(v: Option<&str>) -> Duration {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
        .filter(|&g| g < WORLD_GRACE)
        .unwrap_or(WORLD_GRACE)
}

/// `=3`'s grace, read once ([`grace_of`]); [`WORLD_GRACE`] unless `=3` is on.
fn grace3() -> Duration {
    static G: OnceLock<Duration> = OnceLock::new();
    *G.get_or_init(|| {
        if !v3() {
            return WORLD_GRACE;
        }
        let g = grace_of(std::env::var("LARP_RAM_STREAM_GRACE_S").ok().as_deref());
        if g < WORLD_GRACE {
            tracing::info!(
                grace_s = g.as_secs(),
                world_grace_s = WORLD_GRACE.as_secs(),
                "MEM-PRO2 LARP_RAM_STREAM_GRACE_S on: =3 acts this many seconds into the world; until \
                 world_grace_s only pipelines no recorded play drew (and never-drawn classes) go"
            );
        }
        g
    })
}

/// In the early window (past [`grace3`], before [`WORLD_GRACE`]) only tier 3 may go.
pub(super) fn early_allows(early: bool, v: Verdict3) -> bool {
    !early || matches!(v, Verdict3::Go(3, _))
}

/// How many may be let go (or queued again) in a look after `since` at `per_second`.
pub(super) fn allowance(since: Duration, per_second: u64) -> u64 {
    (since.as_millis() as u64 * per_second / 1000).min(per_second)
}

/// The release class of a held graphics pipeline, lowest first: 0 an effect pipeline no
/// listed run drew, 1 another no listed run drew, 2 one an earlier run drew.
pub(super) fn class_of(effect: bool, drawn_before: bool) -> u8 {
    match (drawn_before, effect) {
        (false, true) => 0,
        (false, false) => 1,
        (true, _) => 2,
    }
}

/// Whether a held pipeline may be let go at all: never a compute pipeline, and only one
/// whose blob is there to make it from again.
pub(super) fn lets_go(compute: bool, blob: bool) -> bool {
    !compute && blob
}

/// `LARP_PIPELINE_STREAM`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("LARP_PIPELINE_STREAM");
        let on = super::lows_opt_in("LARP_PIPELINE_STREAM", raw.as_deref());
        if on {
            let m = marks();
            tracing::info!(
                low_mb = m.low_mb,
                clear_mb = m.clear_mb,
                per_second = PER_SECOND,
                world_grace_s = WORLD_GRACE.as_secs(),
                "pipelines (LARP_PIPELINE_STREAM): graphics pipelines made ahead that no draw of this session used \
                 are let go while free memory is under low_mb, and made again in the background"
            );
        }
        on
    })
}

/// MEM-PRO2 round 4: `LARP_RAM_STREAM_IN_PLAY=1` (with `LARP_PIPELINE_STREAM`; off
/// unless `1`, read once): the world counts as loaded by `super::world_in_play` (the
/// hold over, the render phases built, 120 frames of play counted by the progress
/// thread) in place of `super::world_loaded`, whose frames only `LARP_ASYNC_PIPELINES`
/// feeds. Without it, the release never starts in our runs (pc5-rv46p-tracy: "the low
/// mark is set" with 8,839 held, and no pipeline let go and no line after). Off: as
/// before.
pub(super) fn in_play() -> bool {
    static IN_PLAY: OnceLock<bool> = OnceLock::new();
    *IN_PLAY.get_or_init(|| {
        let mode = in_play_mode(std::env::var("LARP_RAM_STREAM_IN_PLAY").ok().as_deref());
        let set = mode != 0;
        let in_play = set && on();
        if set {
            tracing::info!(
                stream_on = on(),
                mode,
                "MEM-PRO2 LARP_RAM_STREAM_IN_PLAY on: the stream's release starts once the world is in play \
                 (hold over, render phases built, 120 frames of 500+ draws), without LARP_ASYNC_PIPELINES{}",
                match mode {
                    2 => "; mode 2 (no-wait): paced to the shortfall under low_mb, never what the route draws next \
                          (first-use order window), made again ahead of the draws beside it",
                    3 => "; mode 3 (no-wait, holds LARP_RAM_STREAM_FREE_MB free): paced to the shortfall at the \
                          measured KB (private and driver rows), a narrow recent-route window, a core of the order, \
                          and first-use play times of earlier runs spared and made again ahead",
                    _ => "",
                }
            );
            if mode == 3 {
                let k = knobs3();
                tracing::info!(
                    free_mb = k.free_mb,
                    per_s = k.per_s,
                    ahead = k.ahead,
                    behind = k.behind,
                    route_s = k.route_s,
                    core = k.core,
                    lead_s = k.lead_s,
                    prefetch_s = k.prefetch_s,
                    times = k.times,
                    "MEM-PRO2 LARP_RAM_STREAM_IN_PLAY=3 settings (LARP_RAM_STREAM_*)"
                );
            }
        }
        in_play
    })
}

/// `LARP_RAM_STREAM_IN_PLAY`'s value: 1, 2 or 3; 0 (off) for anything else.
pub(super) fn in_play_mode(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        _ => 0,
    }
}

/// `LARP_RAM_STREAM_IN_PLAY`'s value, read once.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| in_play_mode(std::env::var("LARP_RAM_STREAM_IN_PLAY").ok().as_deref()))
}

/// `LARP_RAM_STREAM_IN_PLAY=2` or `=3` with the stream on (read once): the no-wait
/// bookkeeping (make order, those let go by place) both share.
pub(super) fn no_wait() -> bool {
    static NO_WAIT: OnceLock<bool> = OnceLock::new();
    *NO_WAIT.get_or_init(|| in_play() && mode() >= 2)
}

/// `LARP_RAM_STREAM_IN_PLAY=3` with the stream on (read once).
pub(super) fn v3() -> bool {
    static V3: OnceLock<bool> = OnceLock::new();
    *V3.get_or_init(|| in_play() && mode() == 3)
}

fn marks() -> Marks {
    static MARKS: OnceLock<Marks> = OnceLock::new();
    *MARKS.get_or_init(|| {
        if mode() == 3 {
            // `=3`: its own low value (the PC pages under 4.5 GB; arms set
            // LARP_PIPELINE_STREAM_LOW_MB=4096 for `=1`/`=2`).
            let free = knobs3().free_mb.to_string();
            return marks_of(Some(free.as_str()), std::env::var("LARP_RAM_STREAM_CLEAR_MB").ok().as_deref());
        }
        marks_of(
            std::env::var("LARP_PIPELINE_STREAM_LOW_MB").ok().as_deref(),
            std::env::var("LARP_PIPELINE_STREAM_CLEAR_MB")
                .ok()
                .as_deref(),
        )
    })
}

/// Free physical memory, in MB.
pub(super) fn free_mb() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a structure of the size given.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        GlobalMemoryStatusEx(&mut m);
        m.ullAvailPhys >> 20
    }
}

/// The process's private bytes.
pub(super) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a counters structure of the size given, of this process.
    unsafe {
        let mut p: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(),
            p.cb,
        );
        p.PrivateUsage as u64
    }
}

/// Held pipelines in the order they were made (the oldest first), by class.
static HELD: Mutex<[Vec<Arc<Pending>>; 3]> = Mutex::new([Vec::new(), Vec::new(), Vec::new()]);
/// Pipelines let go and not made again yet, by key.
static GONE: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);
/// How many are in [`GONE`] (read at every first use: 0 ends the look at once).
static GONE_NOW: AtomicU64 = AtomicU64::new(0);

static LOW: AtomicBool = AtomicBool::new(false);
static HELD_EVER: AtomicU64 = AtomicU64::new(0);
static MOVED: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);
static REGAINED_KB: AtomicU64 = AtomicU64::new(0);
static GREW_KB: AtomicU64 = AtomicU64::new(0);
static BACK_AHEAD: AtomicU64 = AtomicU64::new(0);
static BACK_QUEUED: AtomicU64 = AtomicU64::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);
/// Of [`WAITED`], the waits for a pipeline no listed run ever drew: it has no place in the
/// first-use order, so no first use could have brought it back in time (the accepted limit).
static WAITED_NO_LIST: AtomicU64 = AtomicU64::new(0);
static WAITED_NO_LIST_US: AtomicU64 = AtomicU64::new(0);

/// `=2`: the places in the first-use order of the session's last [`HOT_CAP`] first uses.
static HOT: Mutex<VecDeque<u32>> = Mutex::new(VecDeque::new());
/// `=2`: those let go by place and by make order, and each held one's make order. Locked
/// after [`GONE`] where both are; never the other way.
static NEAR: Mutex<Option<Near>> = Mutex::new(None);
/// `=2`: class-2 pipelines spared at the last look for being near the route.
static SPARED: AtomicU64 = AtomicU64::new(0);
/// `=2`: queued again by a first use beside them (place window or make order).
static QUEUED_NEAR: AtomicU64 = AtomicU64::new(0);
static QUEUED_BY_SEQ: AtomicU64 = AtomicU64::new(0);
/// `=2`: let go and not back, of them with a place in the first-use order (class 2).
static GONE_CLASS2: AtomicU64 = AtomicU64::new(0);

/// `=3`: the places first used in the last [`Knobs3::route_s`] seconds, with when.
static ROUTE3: Mutex<VecDeque<(Instant, u32)>> = Mutex::new(VecDeque::new());
/// `=3`: the play's start (the world gate), for first-use play times.
static PLAY_START: OnceLock<Instant> = OnceLock::new();
/// `=3`: first uses in play not yet written to [`TIMES_FILE`] (key, tenths of a second).
static FRESH_TIMES: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
/// `=3`: this run's section header was written.
static TIMES_HEADER: AtomicBool = AtomicBool::new(false);
/// `=3`: class-2 pipelines spared at the last look, by reason.
static SPARED_CORE: AtomicU64 = AtomicU64::new(0);
static SPARED_ROUTE: AtomicU64 = AtomicU64::new(0);
static SPARED_TIME: AtomicU64 = AtomicU64::new(0);
/// `LARP_RAM_STREAM_GRACE_S`: let go in the early window, and spared there for being drawn before.
static EARLY_LET_GO: AtomicU64 = AtomicU64::new(0);
static EARLY_SPARED: AtomicU64 = AtomicU64::new(0);
/// `=3`: queued again by their recorded play time.
static PREFETCHED: AtomicU64 = AtomicU64::new(0);
/// `=3`: the driver rows' drop over walks where more were let go than came back, and how many
/// net were let go then.
static DRV_DROP_KB: AtomicU64 = AtomicU64::new(0);
static DRV_NET: AtomicU64 = AtomicU64::new(0);
/// `=3`: every first use in play by its distance to the recent route ([`dist_bucket`]) and by
/// its play time against the recorded one ([`time_bucket`]); and the same for the waits.
static ROUTE_HIST: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static TIME_HIST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static WAIT_ROUTE_HIST: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static WAIT_TIME_HIST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// `=3`: a first use of one let go, its buckets, for its wait's line.
static WAIT_INFO: Mutex<Option<HashMap<String, (usize, usize)>>> = Mutex::new(None);

/// `=3`: route distance buckets: <=2, <=8, <=32, <=128, <=512, more, no route place.
pub(super) fn dist_bucket(d: Option<u32>) -> usize {
    match d {
        None => 6,
        Some(0..=2) => 0,
        Some(3..=8) => 1,
        Some(9..=32) => 2,
        Some(33..=128) => 3,
        Some(129..=512) => 4,
        Some(_) => 5,
    }
}

/// `=3`: play time buckets (recorded `t` against `now`, tenths of a second): none recorded,
/// within 10 s, 30 s, 60 s, more ahead, more behind.
pub(super) fn time_bucket(t: Option<u32>, now: u32) -> usize {
    let Some(t) = t else { return 0 };
    let d = i64::from(t) - i64::from(now);
    match d.unsigned_abs() {
        0..=100 => 1,
        101..=300 => 2,
        301..=600 => 3,
        _ if d > 0 => 4,
        _ => 5,
    }
}

fn hist(h: &[AtomicU64]) -> String {
    h.iter().map(|c| c.load(Relaxed).to_string()).collect::<Vec<_>>().join("/")
}

/// `=3`: the first-use times of the last `runs_kept` sections (`#run` lines) of the times
/// file: each key's earliest time (tenths of a second), and how many sections were read.
pub(super) fn parse_times(text: &str, runs_kept: usize) -> (HashMap<String, u32>, usize) {
    let mut sections: Vec<Vec<&str>> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("#run") {
            sections.push(Vec::new());
        } else if !line.is_empty() {
            if sections.is_empty() {
                sections.push(Vec::new());
            }
            if let Some(s) = sections.last_mut() {
                s.push(line);
            }
        }
    }
    let from = sections.len().saturating_sub(runs_kept);
    let mut at: HashMap<String, u32> = HashMap::new();
    for s in &sections[from..] {
        for line in s {
            let mut it = line.split_whitespace();
            let (Some(key), Some(t)) = (it.next(), it.next().and_then(|t| t.parse::<u32>().ok())) else {
                continue;
            };
            at.entry(key.to_owned()).and_modify(|e| *e = (*e).min(t)).or_insert(t);
        }
    }
    (at, sections.len() - from)
}

/// `=3`: the last `runs_kept` sections of the times file as text (for its rewrite).
pub(super) fn keep_last_runs(text: &str, runs_kept: usize) -> String {
    let starts: Vec<usize> = text.match_indices("#run").filter(|&(i, _)| i == 0 || text.as_bytes()[i - 1] == b'\n').map(|(i, _)| i).collect();
    match starts.len().checked_sub(runs_kept) {
        Some(skip) if skip > 0 => text[starts[skip]..].to_owned(),
        _ => text.to_owned(),
    }
}

/// `=3`: the times of earlier plays, read once (on the progress thread); `None` off or with
/// no file.
struct Times {
    at: HashMap<String, u32>,
    runs: usize,
}

static TIMES: OnceLock<Option<Times>> = OnceLock::new();

fn times() -> Option<&'static Times> {
    TIMES
        .get_or_init(|| {
            if !knobs3().times {
                return None;
            }
            let path = super::super::blobs::dir()?.join(TIMES_FILE);
            let text = std::fs::read_to_string(&path).ok()?;
            let runs_in_file = text.lines().filter(|l| l.trim_start().starts_with("#run")).count();
            if runs_in_file > 2 * RUNS_KEPT {
                // Rewritten with the runs read (before this run's section is added).
                let _ = std::fs::write(&path, keep_last_runs(&text, RUNS_KEPT));
            }
            let (at, runs) = parse_times(&text, RUNS_KEPT);
            tracing::info!(
                keys = at.len(),
                runs,
                runs_in_file,
                "pipelines (LARP_RAM_STREAM_IN_PLAY=3): first-use play times of earlier runs read ({TIMES_FILE})"
            );
            Some(Times { at, runs })
        })
        .as_ref()
}

/// `=3`: this run's first uses in play to [`TIMES_FILE`] (appended; one `#run` header).
fn flush_times() {
    if !knobs3().times {
        return;
    }
    let fresh = std::mem::take(&mut *FRESH_TIMES.lock().unwrap_or_else(|e| e.into_inner()));
    if fresh.is_empty() {
        return;
    }
    let Some(dir) = super::super::blobs::dir() else { return };
    let mut text = String::with_capacity(fresh.len() * 40 + 8);
    if !TIMES_HEADER.swap(true, Relaxed) {
        text.push_str("#run\n");
    }
    for (key, t) in &fresh {
        text.push_str(key);
        text.push(' ');
        text.push_str(&t.to_string());
        text.push('\n');
    }
    use std::io::Write;
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(TIMES_FILE))
        .and_then(|mut f| f.write_all(text.as_bytes()));
    if let Err(e) = written {
        tracing::warn!(error = %e, "pipelines (LARP_RAM_STREAM_IN_PLAY=3): the first-use times could not be written");
    }
}

/// `=3`: the play time now in tenths of a second, once the world gate passed.
fn play_ds(now: Instant) -> Option<u32> {
    PLAY_START.get().map(|&at| (now.saturating_duration_since(at).as_millis() / 100).min(u128::from(u32::MAX)) as u32)
}

/// `=3`: the route's places of the last `route_s` seconds, sorted, deduplicated.
fn route3_now(now: Instant) -> Vec<u32> {
    let keep = Duration::from_secs(knobs3().route_s);
    let mut r = ROUTE3.lock().unwrap_or_else(|e| e.into_inner());
    while r.front().is_some_and(|&(at, _)| now.saturating_duration_since(at) > keep) {
        r.pop_front();
    }
    let mut hot: Vec<u32> = r.iter().map(|&(_, p)| p).collect();
    drop(r);
    hot.sort_unstable();
    hot.dedup();
    hot
}

/// `=3`: a draw first used `key` (on the drawing thread): its play time is noted for the
/// file, both histograms count it, and its place joins the route. Its place and buckets.
fn note_route3(key: &str) -> (Option<u32>, (usize, usize)) {
    let now = Instant::now();
    let play = play_ds(now);
    let mut tb = 0;
    if let Some(t) = play {
        if knobs3().times {
            FRESH_TIMES.lock().unwrap_or_else(|e| e.into_inner()).push((key.to_owned(), t));
        }
        tb = time_bucket(TIMES.get().and_then(Option::as_ref).and_then(|x| x.at.get(key).copied()), t);
        TIME_HIST[tb].fetch_add(1, Relaxed);
    }
    let place = super::first_use_order().at.get(key).copied();
    let db = match place {
        Some(at) => {
            let keep = Duration::from_secs(knobs3().route_s);
            let mut r = ROUTE3.lock().unwrap_or_else(|e| e.into_inner());
            while r.front().is_some_and(|&(w, _)| now.saturating_duration_since(w) > keep) {
                r.pop_front();
            }
            let d = r.iter().map(|&(_, q)| q.abs_diff(at)).min();
            if r.len() >= ROUTE3_CAP {
                r.pop_front();
            }
            r.push_back((now, at));
            dist_bucket(d)
        }
        None => 6,
    };
    if play.is_some() {
        ROUTE_HIST[db].fetch_add(1, Relaxed);
    }
    (place, (db, tb))
}

#[derive(Default)]
struct Near {
    by_place: BTreeMap<u32, String>,
    by_seq: BTreeMap<u64, String>,
    seq_of: HashMap<String, u64>,
}

impl Near {
    /// Files one let go (`place` in the first-use order, if any).
    fn file(&mut self, key: &str, place: Option<u32>) {
        if let Some(at) = place {
            self.by_place.insert(at, key.to_owned());
        }
        if let Some(&seq) = self.seq_of.get(key) {
            self.by_seq.insert(seq, key.to_owned());
        }
    }

    /// Unfiles one no longer let go.
    fn unfile(&mut self, key: &str, place: Option<u32>) {
        if let Some(at) = place {
            if self.by_place.get(&at).is_some_and(|k| k == key) {
                self.by_place.remove(&at);
            }
        }
        if let Some(&seq) = self.seq_of.get(key) {
            if self.by_seq.get(&seq).is_some_and(|k| k == key) {
                self.by_seq.remove(&seq);
            }
        }
    }
}

/// `=2`: the shortest distance from `place` to a place of `hot` (sorted), in places; `None`
/// with no hot place.
pub(super) fn distance_to_route(place: u32, hot: &[u32]) -> Option<u32> {
    let i = hot.partition_point(|&h| h < place);
    let after = hot.get(i).map(|&h| h - place);
    let before = i.checked_sub(1).map(|j| place - hot[j]);
    match (before, after) {
        (Some(b), Some(a)) => Some(b.min(a)),
        (b, a) => b.or(a),
    }
}

/// `=2`: whether `place` is in the window of a hot place (`hot` sorted): from
/// [`KEEP_BEHIND`] before it to [`KEEP_AHEAD`] after it.
pub(super) fn near_route(place: u32, hot: &[u32]) -> bool {
    near_route_w(place, hot, KEEP_AHEAD, KEEP_BEHIND)
}

/// [`near_route`] with its window: from `behind` before a hot place to `ahead` after it.
pub(super) fn near_route_w(place: u32, hot: &[u32], ahead: u32, behind: u32) -> bool {
    // A hot place h covers [h - behind, h + ahead]: place is covered by an h in
    // [place - ahead, place + behind].
    let lo = place.saturating_sub(ahead);
    let hi = place.saturating_add(behind);
    let i = hot.partition_point(|&h| h < lo);
    hot.get(i).is_some_and(|&h| h <= hi)
}

/// `=2`: how many to let go in a look: none at or over the low value; else enough to cover
/// the shortfall to `low_mb` + [`MARGIN_MB`], less `recent_mb` let go within [`SETTLE`], at
/// `est_kb` a pipeline.
pub(super) fn paced_count(free_mb: u64, low_mb: u64, recent_mb: u64, est_kb: u64) -> u64 {
    paced_count_m(free_mb, low_mb, recent_mb, est_kb, MARGIN_MB)
}

/// [`paced_count`] with its margin over the low value.
pub(super) fn paced_count_m(free_mb: u64, low_mb: u64, recent_mb: u64, est_kb: u64, margin_mb: u64) -> u64 {
    if free_mb >= low_mb {
        return 0;
    }
    let want_mb = (low_mb + margin_mb - free_mb).saturating_sub(recent_mb);
    (want_mb * 1024).div_ceil(est_kb.max(1))
}

/// `=3`: KB a pipeline gave back by the driver's resident rows, once 256 net were let go
/// over walks where the rows were read (50 to 1024 KB); `None` before.
pub(super) fn driver_est_kb(net: u64, drop_kb: u64) -> Option<u64> {
    (net >= 256).then(|| (drop_kb / net).clamp(50, 1024))
}

/// `=3`: the estimate the pace uses: the private-bytes one, or the driver rows' one where it
/// is measured and larger (both are memory the PC gets back; the larger is the one the free
/// memory reading follows).
pub(super) fn est_with_driver(private_kb: u64, driver_kb: Option<u64>) -> u64 {
    driver_kb.map_or(private_kb, |d| d.max(private_kb))
}

/// `=3`: what happens to a held class-2 pipeline at a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict3 {
    /// In the first [`Knobs3::core`] places of the order.
    SpareCore,
    /// In the window of a place first used lately.
    SpareRoute,
    /// An earlier play first drew it about now (from [`TIME_BEHIND_DS`] before to
    /// [`Knobs3::lead_s`] after).
    SpareTime,
    /// May go: the larger (tier, value) first. Tier 3 no recorded play drew it (value: its
    /// distance to the route), 2 drawn far ahead in play time (value: how far), 1 drawn long
    /// ago in play time (value: how long ago).
    Go(u8, u32),
}

/// `=3`: the verdict for a held class-2 pipeline at `place` (in the first-use order) with
/// recorded play time `t`, at play time `play` (tenths of a second), route `hot` (sorted).
pub(super) fn verdict3(place: Option<u32>, t: Option<u32>, play: Option<u32>, hot: &[u32], k: &Knobs3) -> Verdict3 {
    if let Some(at) = place {
        if at < k.core {
            return Verdict3::SpareCore;
        }
        if near_route_w(at, hot, k.ahead, k.behind) {
            return Verdict3::SpareRoute;
        }
    }
    let dist = || place.and_then(|at| distance_to_route(at, hot)).unwrap_or(u32::MAX);
    match (t, play) {
        (None, _) => Verdict3::Go(3, dist()),
        (Some(t), None) => Verdict3::Go(2, t),
        (Some(t), Some(now)) => {
            let lead = k.lead_s.saturating_mul(10);
            if t.saturating_add(TIME_BEHIND_DS) >= now && t <= now.saturating_add(lead) {
                Verdict3::SpareTime
            } else if t > now {
                Verdict3::Go(2, t - now)
            } else {
                Verdict3::Go(1, now - t)
            }
        }
    }
}

/// `=3`: whether recorded play time `t` is due for making again at play time `now`: from
/// [`TIME_BEHIND_DS`] before to `prefetch_s` after.
pub(super) fn due3(t: u32, now: u32, prefetch_s: u32) -> bool {
    t.saturating_add(TIME_BEHIND_DS) >= now && t <= now.saturating_add(prefetch_s.saturating_mul(10))
}

/// `=2`: KB a pipeline gave back, measured once 256 were let go (50 to 1024 KB), else
/// [`EST_KB_DEFAULT`].
pub(super) fn est_kb(let_go: u64, regained_kb: u64) -> u64 {
    if let_go >= 256 && regained_kb > 0 {
        (regained_kb / let_go).clamp(50, 1024)
    } else {
        EST_KB_DEFAULT
    }
}

/// A worker put `p` in its held slot (`class` from [`class_of`]); `again` when it had been
/// let go before: it is back ahead of its first draw. With `candidate` it can be let go
/// (again); one brought back for a foreseen draw is not.
pub(super) fn held(p: &Arc<Pending>, class: u8, again: bool, candidate: bool) {
    if candidate {
        HELD.lock().unwrap_or_else(|e| e.into_inner())[usize::from(class.min(2))].push(p.clone());
    }
    let seq = HELD_EVER.fetch_add(1, Relaxed);
    if no_wait() {
        // The workers' make order (the first one), for the make-order neighbours of a first use.
        let mut near = NEAR.lock().unwrap_or_else(|e| e.into_inner());
        near.get_or_insert_with(Near::default).seq_of.entry(p.key().to_owned()).or_insert(seq);
    }
    if again {
        BACK_AHEAD.fetch_add(1, Relaxed);
        forget_gone(p.key());
    }
}

/// A draw moved a held pipeline to its made slot.
pub(super) fn moved() {
    MOVED.fetch_add(1, Relaxed);
}

fn forget_gone(key: &str) {
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    if gone.as_mut().is_some_and(|gone| gone.remove(key).is_some()) {
        GONE_NOW.fetch_sub(1, Relaxed);
        if no_wait() {
            unfile_near(key);
        }
    }
}

/// `=2`: `key` is no longer let go (called with [`GONE`] locked).
fn unfile_near(key: &str) {
    let place = super::first_use_order().at.get(key).copied();
    if place.is_some() {
        GONE_CLASS2.fetch_sub(1, Relaxed);
    }
    if let Some(near) = NEAR.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        near.unfile(key, place);
    }
}

/// A draw waited `waited` for a pipeline this switch had let go. `made`: it got it in that
/// wait; else the draw was dropped for the frame's budget and asks again at the next frame
/// (`first`: this is its first ask since the pipeline went). A pipeline counts as one wait;
/// the time of every ask is added.
pub(super) fn waited(key: &str, waited: Duration, made: bool, first: bool) {
    let us = waited.as_micros() as u64;
    let foreseeable = super::first_use_order().at.contains_key(key);
    if first && v3() {
        // `=3`: where this one stood when its draw first asked (route distance, play time).
        let info = WAIT_INFO.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(key));
        if let Some((db, tb)) = info {
            WAIT_ROUTE_HIST[db].fetch_add(1, Relaxed);
            WAIT_TIME_HIST[tb].fetch_add(1, Relaxed);
            tracing::info!(
                route_bucket = db,
                time_bucket = tb,
                pipeline = key,
                "pipelines (LARP_RAM_STREAM_IN_PLAY=3): a wait's place (route bucket 0..6 = <=2/<=8/<=32/<=128/<=512/more/none; \
                 time bucket 0..5 = no record/10 s/30 s/60 s/more ahead/more behind)"
            );
        }
    }
    WAITED_US.fetch_add(us, Relaxed);
    if !foreseeable {
        WAITED_NO_LIST_US.fetch_add(us, Relaxed);
    }
    if first {
        WAITED.fetch_add(1, Relaxed);
        if !foreseeable {
            WAITED_NO_LIST.fetch_add(1, Relaxed);
        }
        forget_gone(key);
    }
    if !(first || made) {
        return;
    }
    tracing::info!(
        ms = format_args!("{:.1}", waited.as_secs_f64() * 1000.0),
        made,
        in_the_first_use_order = foreseeable,
        pipeline = key,
        "pipelines (LARP_PIPELINE_STREAM): a draw waited for a pipeline that was let go{}",
        if made {
            ""
        } else {
            " (dropped for the frame's budget; it asks again)"
        }
    );
}

/// A draw first used `key`: pipelines let go that follow it in the first-use order of
/// earlier runs are queued on the workers. Nothing is let go: one load.
pub(super) fn first_use(key: &str) {
    if v3() {
        let (place, buckets) = note_route3(key);
        if GONE_NOW.load(Relaxed) != 0 {
            first_use_v3(key, place, buckets);
        }
        return;
    }
    if no_wait() {
        note_route(key);
    }
    if GONE_NOW.load(Relaxed) == 0 {
        return;
    }
    if no_wait() {
        first_use_no_wait(key);
        return;
    }
    let order = super::first_use_order();
    let Some(&at) = order.at.get(key) else { return };
    let again: Vec<Arc<Pending>> = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        order
            .keys
            .iter()
            .skip(at as usize + 1)
            .take(WINDOW)
            .filter_map(|next| gone.remove(next))
            .collect()
    };
    for p in &again {
        GONE_NOW.fetch_sub(1, Relaxed);
        if p.queue_again(true) {
            BACK_QUEUED.fetch_add(1, Relaxed);
        }
    }
}

/// `=2`: a draw first used `key`: its place joins the route ([`HOT`]).
fn note_route(key: &str) {
    let Some(&at) = super::first_use_order().at.get(key) else { return };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    if hot.len() >= HOT_CAP {
        hot.pop_front();
    }
    hot.push_back(at);
}

/// `=2`: a draw first used `key`: every one let go in the window round its place (see
/// [`near_route`]) and within [`SEQ_SPAN`] of it in the workers' make order is queued on the
/// workers, ahead of its own draw. Held from then on, not let go again this session.
fn first_use_no_wait(key: &str) {
    let order = super::first_use_order();
    let place = order.at.get(key).copied();
    let mut by_seq = 0u64;
    let again: Vec<Arc<Pending>> = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        let mut near = NEAR.lock().unwrap_or_else(|e| e.into_inner());
        let Some(near) = near.as_mut() else { return };
        let mut keys: Vec<String> = Vec::new();
        if let Some(at) = place {
            keys.extend(
                near.by_place
                    .range(at.saturating_sub(KEEP_BEHIND)..=at.saturating_add(KEEP_AHEAD))
                    .map(|(_, k)| k.clone()),
            );
        }
        if let Some(&seq) = near.seq_of.get(key) {
            let before = keys.len();
            keys.extend(
                near.by_seq
                    .range(seq.saturating_sub(SEQ_SPAN)..=seq.saturating_add(SEQ_SPAN))
                    .map(|(_, k)| k.clone())
                    .filter(|k| order.at.get(k).is_none_or(|&at| place.is_none_or(|p| !window_has(p, at)))),
            );
            by_seq = (keys.len() - before) as u64;
        }
        keys.iter()
            .filter_map(|k| {
                let p = gone.remove(k)?;
                let at = order.at.get(k).copied();
                if at.is_some() {
                    GONE_CLASS2.fetch_sub(1, Relaxed);
                }
                near.unfile(k, at);
                Some(p)
            })
            .collect()
    };
    for p in &again {
        GONE_NOW.fetch_sub(1, Relaxed);
        if p.queue_again(true) {
            BACK_QUEUED.fetch_add(1, Relaxed);
            QUEUED_NEAR.fetch_add(1, Relaxed);
        }
    }
    QUEUED_BY_SEQ.fetch_add(by_seq, Relaxed);
}

/// Whether `at` is in the window first-use place `p` makes again ([`KEEP_BEHIND`] before,
/// [`KEEP_AHEAD`] after).
fn window_has(p: u32, at: u32) -> bool {
    window_has_w(p, at, KEEP_AHEAD, KEEP_BEHIND)
}

/// [`window_has`] with its window.
pub(super) fn window_has_w(p: u32, at: u32, ahead: u32, behind: u32) -> bool {
    at >= p.saturating_sub(behind) && at <= p.saturating_add(ahead)
}

/// Takes `keys` out of those let go (with their no-wait filing): the pipelines to queue again.
/// Called with [`GONE`] and [`NEAR`] locked by the caller.
fn take_gone(gone: &mut HashMap<String, Arc<Pending>>, near: &mut Near, keys: &[String]) -> Vec<Arc<Pending>> {
    let order = super::first_use_order();
    keys.iter()
        .filter_map(|k| {
            let p = gone.remove(k)?;
            let at = order.at.get(k).copied();
            if at.is_some() {
                GONE_CLASS2.fetch_sub(1, Relaxed);
            }
            near.unfile(k, at);
            Some(p)
        })
        .collect()
}

/// Queues `again` on the workers as foreseen (held from then on); `extra` counts them too.
fn queue_back(again: &[Arc<Pending>], extra: &AtomicU64) {
    for p in again {
        GONE_NOW.fetch_sub(1, Relaxed);
        if p.queue_again(true) {
            BACK_QUEUED.fetch_add(1, Relaxed);
            extra.fetch_add(1, Relaxed);
        }
    }
}

/// `=3`: a draw first used `key` (at `place`): every one let go in its route window
/// ([`Knobs3::ahead`] after, [`Knobs3::behind`] before) and within [`SEQ_SPAN`] of it in the
/// workers' make order is queued on the workers. If `key` itself was let go, its buckets are
/// kept for its wait's line.
fn first_use_v3(key: &str, place: Option<u32>, buckets: (usize, usize)) {
    let k = knobs3();
    let order = super::first_use_order();
    let mut by_seq = 0u64;
    let again = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        if gone.contains_key(key) {
            WAIT_INFO
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .insert(key.to_owned(), buckets);
        }
        let mut near = NEAR.lock().unwrap_or_else(|e| e.into_inner());
        let Some(near) = near.as_mut() else { return };
        let mut keys: Vec<String> = Vec::new();
        if let Some(at) = place {
            keys.extend(
                near.by_place
                    .range(at.saturating_sub(k.behind)..=at.saturating_add(k.ahead))
                    .map(|(_, key)| key.clone()),
            );
        }
        if let Some(&seq) = near.seq_of.get(key) {
            let before = keys.len();
            keys.extend(
                near.by_seq
                    .range(seq.saturating_sub(SEQ_SPAN)..=seq.saturating_add(SEQ_SPAN))
                    .map(|(_, key)| key.clone())
                    .filter(|key| {
                        order.at.get(key).is_none_or(|&at| place.is_none_or(|p| !window_has_w(p, at, k.ahead, k.behind)))
                    }),
            );
            by_seq = (keys.len() - before) as u64;
        }
        take_gone(gone, near, &keys)
    };
    queue_back(&again, &QUEUED_NEAR);
    QUEUED_BY_SEQ.fetch_add(by_seq, Relaxed);
}

/// `=3`: each look, every one let go whose recorded play time is due ([`due3`]) is queued on
/// the workers ahead of its draw (at most [`PREFETCH_PER_LOOK`]).
fn prefetch_by_time(play: u32) {
    let Some(times) = times() else { return };
    let k = knobs3();
    let again = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        let keys: Vec<String> = gone
            .keys()
            .filter(|key| times.at.get(key.as_str()).is_some_and(|&t| due3(t, play, k.prefetch_s)))
            .take(PREFETCH_PER_LOOK)
            .cloned()
            .collect();
        if keys.is_empty() {
            return;
        }
        let mut near = NEAR.lock().unwrap_or_else(|e| e.into_inner());
        let near = near.get_or_insert_with(Near::default);
        take_gone(gone, near, &keys)
    };
    queue_back(&again, &PREFETCHED);
}

struct State {
    last: Instant,
    world_since: Option<Instant>,
    said: Instant,
    said_counts: [u64; 4],
    /// The low episode's "nothing to let go" line was said.
    nothing_said: bool,
    /// `=2`: let go in the last [`SETTLE`] (when, how many).
    recent: VecDeque<(Instant, u64)>,
    /// `=2`: the proof line's last time and the waits counted then.
    proof_said: Instant,
    proof_waited: u64,
    /// `=3`: the lowest free memory since the last proof line.
    min_free_mb: u64,
    /// `=3`: the driver rows' last walk read (number, bytes) and the let-go / came-back
    /// counts then.
    drv_walk: u64,
    drv_bytes: u64,
    drv_let: u64,
    drv_back: u64,
    /// `=3`: the first-use times' last write.
    times_flushed: Instant,
}

/// `=3`: the estimate in use, the private-bytes one and the driver rows' one.
fn est3() -> (u64, u64, Option<u64>) {
    let private = est_kb(LET_GO.load(Relaxed), REGAINED_KB.load(Relaxed));
    let driver = driver_est_kb(DRV_NET.load(Relaxed), DRV_DROP_KB.load(Relaxed));
    (est_with_driver(private, driver), private, driver)
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Called by the progress thread at each of its looks (every 250 ms). Off: nothing.
pub(super) fn tick(hold: bool, world: bool) {
    if !on() {
        return;
    }
    // Read here, on the progress thread, before a draw needs it.
    let _ = super::first_use_order();
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(|| State {
        last: now,
        world_since: None,
        said: now,
        said_counts: [0; 4],
        nothing_said: false,
        recent: VecDeque::new(),
        proof_said: now,
        proof_waited: 0,
        min_free_mb: u64::MAX,
        drv_walk: 0,
        drv_bytes: 0,
        drv_let: 0,
        drv_back: 0,
        times_flushed: now,
    });
    let since = now - state.last;
    state.last = now;
    if world && state.world_since.is_none() {
        state.world_since = Some(now);
    }
    let free_mb = free_mb();
    let marks = marks();
    let v3 = v3();
    if v3 {
        if let Some(at) = state.world_since {
            let _ = PLAY_START.set(at);
        }
        // Read here, on the progress thread, before a first use or a look needs it.
        let _ = times();
        state.min_free_mb = state.min_free_mb.min(free_mb);
        // The driver rows at each new walk: their drop over a walk where more were let go than
        // came back (made again ahead, or for a draw) is the driver's share of the estimate.
        if let Some((walk, bytes)) = crate::ramcut::driver_resident() {
            if walk != state.drv_walk {
                let let_go = LET_GO.load(Relaxed);
                let back = BACK_AHEAD.load(Relaxed) + WAITED.load(Relaxed);
                if state.drv_walk != 0 {
                    let net = (let_go - state.drv_let).saturating_sub(back - state.drv_back);
                    if net >= 16 {
                        DRV_NET.fetch_add(net, Relaxed);
                        DRV_DROP_KB.fetch_add(state.drv_bytes.saturating_sub(bytes) >> 10, Relaxed);
                    }
                }
                state.drv_walk = walk;
                state.drv_bytes = bytes;
                state.drv_let = let_go;
                state.drv_back = back;
            }
        }
    }
    let was = LOW.load(Relaxed);
    let low = mark_after(was, free_mb, marks);
    if low != was {
        LOW.store(low, Relaxed);
        state.nothing_said = false;
        tracing::info!(
            free_mb,
            low_mb = marks.low_mb,
            clear_mb = marks.clear_mb,
            held_now = held_now(),
            let_go_and_not_back = GONE_NOW.load(Relaxed),
            "pipelines (LARP_PIPELINE_STREAM): the low mark is {}",
            if low {
                "set: unused pipelines are let go"
            } else {
                "left: those let go are queued again"
            }
        );
    }
    let no_wait = no_wait();
    if no_wait {
        while state.recent.front().is_some_and(|&(at, _)| now - at > SETTLE) {
            state.recent.pop_front();
        }
    }
    let world_for = state.world_since.map(|at| now - at);
    let grace = if v3 { grace3() } else { WORLD_GRACE };
    let early = v3 && world_for.is_some_and(|d| d < WORLD_GRACE);
    if may_release_g(low, hold, world_for, grace) {
        let most = if v3 {
            let est = est3().0;
            let recent_mb = state.recent.iter().map(|&(_, n)| n).sum::<u64>() * est / 1024;
            allowance(since, knobs3().per_s).min(paced_count_m(free_mb, marks.low_mb, recent_mb, est, MARGIN3_MB))
        } else if no_wait {
            let est = est_kb(LET_GO.load(Relaxed), REGAINED_KB.load(Relaxed));
            let recent_mb = state.recent.iter().map(|&(_, n)| n).sum::<u64>() * est / 1024;
            allowance(since, PER_SECOND_NO_WAIT).min(paced_count(free_mb, marks.low_mb, recent_mb, est))
        } else {
            allowance(since, PER_SECOND)
        };
        // What the process really got back, read right around the release: the driver may
        // keep some of what it held for a pipeline.
        let before = private_bytes();
        let n = if no_wait {
            if most == 0 {
                0
            } else if v3 {
                release_v3(most, now, early)
            } else {
                release_no_wait(most)
            }
        } else {
            release(most)
        };
        let after = private_bytes();
        if no_wait && n > 0 {
            state.recent.push_back((now, n));
        }
        if n > 0 {
            if after <= before {
                REGAINED_KB.fetch_add((before - after) >> 10, Relaxed);
            } else {
                GREW_KB.fetch_add((after - before) >> 10, Relaxed);
            }
        } else if most > 0 && !state.nothing_said {
            state.nothing_said = true;
            tracing::info!(
                free_mb,
                held_ever = HELD_EVER.load(Relaxed),
                moved_by_draws = MOVED.load(Relaxed),
                let_go = LET_GO.load(Relaxed),
                "pipelines (LARP_PIPELINE_STREAM): memory is low and no pipeline is left to let go (every \
                 held one was drawn, is let go already, or has no blob to come back from)"
            );
        }
    } else if !low && !hold && GONE_NOW.load(Relaxed) > 0 {
        back(allowance(since, BACK_PER_SECOND));
    }
    if v3 {
        // Zero waits: those an earlier play first drew about now are made again ahead.
        if let Some(play) = play_ds(now) {
            if GONE_NOW.load(Relaxed) > 0 {
                prefetch_by_time(play);
            }
        }
        if now - state.times_flushed >= SAY_EVERY {
            state.times_flushed = now;
            flush_times();
        }
    }
    let counts = [
        LET_GO.load(Relaxed),
        BACK_AHEAD.load(Relaxed),
        BACK_QUEUED.load(Relaxed),
        WAITED.load(Relaxed),
    ];
    if counts != state.said_counts && now - state.said >= SAY_EVERY {
        state.said = now;
        state.said_counts = counts;
        tracing::info!(
            let_go = counts[0],
            regained_mb = REGAINED_KB.load(Relaxed) >> 10,
            private_grew_meanwhile_mb = GREW_KB.load(Relaxed) >> 10,
            made_again_ahead = counts[1],
            queued_again = counts[2],
            draws_waited = counts[3],
            draws_waited_ms = format_args!("{:.1}", WAITED_US.load(Relaxed) as f64 / 1000.0),
            of_them_no_list_knows = WAITED_NO_LIST.load(Relaxed),
            of_them_no_list_knows_ms =
                format_args!("{:.1}", WAITED_NO_LIST_US.load(Relaxed) as f64 / 1000.0),
            let_go_and_not_back = GONE_NOW.load(Relaxed),
            held_now = held_now(),
            moved_by_draws = MOVED.load(Relaxed),
            free_mb,
            low,
            "pipelines (LARP_PIPELINE_STREAM): let go and back (regained_mb is the process's private memory \
             measured around each release)"
        );
    }
    // `=3`: the proof line, every 5 s once in play: no draw waited AND free memory held.
    if v3 && state.world_since.is_some() && now - state.proof_said >= SAY_EVERY {
        state.proof_said = now;
        let waited = WAITED.load(Relaxed);
        let last_5s = waited - state.proof_waited;
        state.proof_waited = waited;
        let min_free = state.min_free_mb.min(free_mb);
        state.min_free_mb = u64::MAX;
        let (est, est_private, est_driver) = est3();
        let classes = {
            let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
            [held[0].len(), held[1].len(), held[2].len()]
        };
        let proof_ok = last_5s == 0 && min_free >= 5000;
        tracing::info!(
            draws_waited_last_5s = last_5s,
            min_free_mb_5s = min_free,
            proof_ok,
            free_mb,
            low_mb = marks.low_mb,
            low,
            draws_waited = waited,
            let_go = LET_GO.load(Relaxed),
            let_go_and_not_back = GONE_NOW.load(Relaxed),
            of_them_in_the_first_use_order = GONE_CLASS2.load(Relaxed),
            held_by_class = ?classes,
            spared_core = SPARED_CORE.load(Relaxed),
            spared_route = SPARED_ROUTE.load(Relaxed),
            spared_time = SPARED_TIME.load(Relaxed),
            grace_s = grace3().as_secs(),
            early_window = early,
            early_let_go = EARLY_LET_GO.load(Relaxed),
            early_spared_drawn_before = EARLY_SPARED.load(Relaxed),
            queued_again_beside = QUEUED_NEAR.load(Relaxed),
            of_them_by_make_order = QUEUED_BY_SEQ.load(Relaxed),
            queued_again_by_time = PREFETCHED.load(Relaxed),
            made_again_ahead = BACK_AHEAD.load(Relaxed),
            est_kb = est,
            est_private_kb = est_private,
            est_driver_kb = est_driver.unwrap_or(0),
            driver_measured = est_driver.is_some(),
            driver_mb = crate::ramcut::driver_resident().map_or(0, |(_, b)| b >> 20),
            regained_mb = REGAINED_KB.load(Relaxed) >> 10,
            route_places = ROUTE3.lock().unwrap_or_else(|e| e.into_inner()).len(),
            first_uses_by_route = %hist(&ROUTE_HIST),
            first_uses_by_time = %hist(&TIME_HIST),
            waits_by_route = %hist(&WAIT_ROUTE_HIST),
            waits_by_time = %hist(&WAIT_TIME_HIST),
            history_runs = times().map_or(0, |t| t.runs),
            history_keys = times().map_or(0, |t| t.at.len()),
            play_s = play_ds(now).map_or(0, |d| d / 10),
            "pipelines (LARP_RAM_STREAM_IN_PLAY=3): no-wait stream (proof: draws_waited_last_5s=0 AND min_free_mb_5s>=5000; \
             by_route buckets <=2/<=8/<=32/<=128/<=512/more/none, by_time no record/10 s/30 s/60 s/more ahead/more behind)"
        );
    }
    // `=2`: the proof line, every 5 s once anything was let go or the mark is set.
    if no_wait && !v3 && now - state.proof_said >= SAY_EVERY && (low || LET_GO.load(Relaxed) > 0) {
        state.proof_said = now;
        let waited = WAITED.load(Relaxed);
        let last_5s = waited - state.proof_waited;
        state.proof_waited = waited;
        tracing::info!(
            draws_waited_last_5s = last_5s,
            draws_waited = waited,
            let_go = LET_GO.load(Relaxed),
            let_go_and_not_back = GONE_NOW.load(Relaxed),
            of_them_in_the_first_use_order = GONE_CLASS2.load(Relaxed),
            spared_near_route = SPARED.load(Relaxed),
            queued_again_beside = QUEUED_NEAR.load(Relaxed),
            of_them_by_make_order = QUEUED_BY_SEQ.load(Relaxed),
            made_again_ahead = BACK_AHEAD.load(Relaxed),
            route_places = HOT.lock().unwrap_or_else(|e| e.into_inner()).len(),
            est_kb = est_kb(LET_GO.load(Relaxed), REGAINED_KB.load(Relaxed)),
            regained_mb = REGAINED_KB.load(Relaxed) >> 10,
            free_mb,
            low_mb = marks.low_mb,
            low,
            "pipelines (LARP_RAM_STREAM_IN_PLAY=2): no-wait stream (proof: draws_waited_last_5s must be 0)"
        );
    }
}

fn held_now() -> usize {
    HELD.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(Vec::len)
        .sum()
}

/// Lets go at most `most` held pipelines, by class and age. How many it did.
fn release(most: u64) -> u64 {
    let mut done = 0;
    let mut gone_new = Vec::new();
    {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        for class in held.iter_mut() {
            let mut kept = Vec::new();
            for p in class.drain(..) {
                // One a draw moved meanwhile leaves the list; one past the allowance stays.
                if p.is_made() {
                    continue;
                }
                if done >= most {
                    kept.push(p);
                } else if p.let_go() {
                    done += 1;
                    gone_new.push(p);
                }
            }
            *class = kept;
        }
    }
    if !gone_new.is_empty() {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let gone = gone.get_or_insert_with(HashMap::new);
        for p in gone_new {
            if gone.insert(p.key().to_owned(), p).is_none() {
                GONE_NOW.fetch_add(1, Relaxed);
            }
        }
    }
    LET_GO.fetch_add(done, Relaxed);
    done
}

/// `=2`: lets go at most `most` held pipelines: classes 0 and 1 oldest first, then class 2
/// away from the route only, the farthest first. How many it did.
fn release_no_wait(most: u64) -> u64 {
    let order = super::first_use_order();
    let (hot, route_known) = {
        let ring = HOT.lock().unwrap_or_else(|e| e.into_inner());
        let mut hot: Vec<u32> = ring.iter().copied().collect();
        let known = ring.len() >= HOT_MIN;
        drop(ring);
        hot.sort_unstable();
        hot.dedup();
        (hot, known)
    };
    let mut done = 0;
    let mut spared = 0;
    let mut gone_new: Vec<(Arc<Pending>, Option<u32>)> = Vec::new();
    {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        for (class, list) in held.iter_mut().enumerate() {
            list.retain(|p| !p.is_made());
            if class < 2 {
                let mut kept = Vec::with_capacity(list.len());
                for p in list.drain(..) {
                    if done >= most {
                        kept.push(p);
                    } else if p.let_go() {
                        done += 1;
                        let place = order.at.get(p.key()).copied();
                        gone_new.push((p, place));
                    }
                }
                *list = kept;
                continue;
            }
            // Class 2: a place far from the route goes first; one with no place (drawn
            // before but not in the order) last; one near the route stays.
            let mut far: Vec<(u32, usize)> = Vec::new();
            for (i, p) in list.iter().enumerate() {
                match order.at.get(p.key()) {
                    Some(&at) if near_route(at, &hot) => spared += 1,
                    Some(&at) => far.push((distance_to_route(at, &hot).unwrap_or(u32::MAX), i)),
                    None => far.push((0, i)),
                }
            }
            if !route_known || done >= most {
                continue;
            }
            far.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            // 0 stays, 1 let go, 2 could not be (leaves the list, as in [`release`]).
            let mut out = vec![0u8; list.len()];
            for &(_, i) in &far {
                if done >= most {
                    break;
                }
                if list[i].let_go() {
                    done += 1;
                    out[i] = 1;
                } else {
                    out[i] = 2;
                }
            }
            let mut i = 0;
            list.retain(|p| {
                let what = out[i];
                i += 1;
                if what == 1 {
                    let place = order.at.get(p.key()).copied();
                    gone_new.push((p.clone(), place));
                }
                what == 0
            });
        }
    }
    SPARED.store(spared, Relaxed);
    let mut again = Vec::new();
    if !gone_new.is_empty() {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let gone = gone.get_or_insert_with(HashMap::new);
        // A first use since the route was read above found nothing to bring back for one let
        // go here: one now in the window of the route as it stands is queued again at once.
        let hot_now: Vec<u32> = {
            let mut hot: Vec<u32> = HOT.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect();
            hot.sort_unstable();
            hot.dedup();
            hot
        };
        let mut near = NEAR.lock().unwrap_or_else(|e| e.into_inner());
        let near = near.get_or_insert_with(Near::default);
        for (p, place) in gone_new {
            if place.is_some_and(|at| near_route(at, &hot_now)) {
                again.push(p);
                continue;
            }
            near.file(p.key(), place);
            if gone.insert(p.key().to_owned(), p).is_none() {
                GONE_NOW.fetch_add(1, Relaxed);
                if place.is_some() {
                    GONE_CLASS2.fetch_add(1, Relaxed);
                }
            }
        }
    }
    for p in &again {
        if p.queue_again(true) {
            BACK_QUEUED.fetch_add(1, Relaxed);
            QUEUED_NEAR.fetch_add(1, Relaxed);
        }
    }
    LET_GO.fetch_add(done, Relaxed);
    done
}

/// `=3`: lets go at most `most` held pipelines: classes 0 and 1 oldest first, then class 2 by
/// [`verdict3`] (spared: the core, the recent route, the recorded play time about now). How
/// many it did.
fn release_v3(most: u64, now: Instant, early: bool) -> u64 {
    let k = knobs3();
    let order = super::first_use_order();
    let hot = route3_now(now);
    let play = play_ds(now);
    let times = times();
    let mut done = 0;
    let mut spared = [0u64; 3];
    let mut gone_new: Vec<(Arc<Pending>, Option<u32>)> = Vec::new();
    {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        for (class, list) in held.iter_mut().enumerate() {
            list.retain(|p| !p.is_made());
            if class < 2 {
                let mut kept = Vec::with_capacity(list.len());
                for p in list.drain(..) {
                    if done >= most {
                        kept.push(p);
                    } else if p.let_go() {
                        done += 1;
                        let place = order.at.get(p.key()).copied();
                        gone_new.push((p, place));
                    }
                }
                *list = kept;
                continue;
            }
            let mut go: Vec<((u8, u32), usize)> = Vec::new();
            for (i, p) in list.iter().enumerate() {
                let place = order.at.get(p.key()).copied();
                let t = times.and_then(|x| x.at.get(p.key()).copied());
                match verdict3(place, t, play, &hot, k) {
                    Verdict3::SpareCore => spared[0] += 1,
                    Verdict3::SpareRoute => spared[1] += 1,
                    Verdict3::SpareTime => spared[2] += 1,
                    v @ Verdict3::Go(..) if !early_allows(early, v) => {
                        EARLY_SPARED.fetch_add(1, Relaxed);
                    }
                    Verdict3::Go(tier, value) => go.push(((tier, value), i)),
                }
            }
            if done >= most {
                continue;
            }
            go.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            // 0 stays, 1 let go, 2 could not be (leaves the list, as in [`release`]).
            let mut out = vec![0u8; list.len()];
            for &(_, i) in &go {
                if done >= most {
                    break;
                }
                if list[i].let_go() {
                    done += 1;
                    out[i] = 1;
                } else {
                    out[i] = 2;
                }
            }
            let mut i = 0;
            list.retain(|p| {
                let what = out[i];
                i += 1;
                if what == 1 {
                    let place = order.at.get(p.key()).copied();
                    gone_new.push((p.clone(), place));
                }
                what == 0
            });
        }
    }
    SPARED_CORE.store(spared[0], Relaxed);
    SPARED_ROUTE.store(spared[1], Relaxed);
    SPARED_TIME.store(spared[2], Relaxed);
    let mut again = Vec::new();
    if !gone_new.is_empty() {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let gone = gone.get_or_insert_with(HashMap::new);
        // A first use since the route was read above found nothing to bring back for one let go
        // here: one now in the window of the route as it stands is queued again at once.
        let hot_now = route3_now(Instant::now());
        let mut near = NEAR.lock().unwrap_or_else(|e| e.into_inner());
        let near = near.get_or_insert_with(Near::default);
        for (p, place) in gone_new {
            if place.is_some_and(|at| near_route_w(at, &hot_now, k.ahead, k.behind)) {
                again.push(p);
                continue;
            }
            near.file(p.key(), place);
            if gone.insert(p.key().to_owned(), p).is_none() {
                GONE_NOW.fetch_add(1, Relaxed);
                if place.is_some() {
                    GONE_CLASS2.fetch_add(1, Relaxed);
                }
            }
        }
    }
    for p in &again {
        if p.queue_again(true) {
            BACK_QUEUED.fetch_add(1, Relaxed);
            QUEUED_NEAR.fetch_add(1, Relaxed);
        }
    }
    LET_GO.fetch_add(done, Relaxed);
    if early {
        EARLY_LET_GO.fetch_add(done, Relaxed);
    }
    done
}

/// Queues at most `most` of those let go on the workers again.
fn back(most: u64) {
    let again: Vec<Arc<Pending>> = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gone) = gone.as_mut() else { return };
        let keys: Vec<String> = gone.keys().take(most as usize).cloned().collect();
        let no_wait = no_wait();
        keys.iter()
            .filter_map(|key| {
                let p = gone.remove(key)?;
                if no_wait {
                    unfile_near(key);
                }
                Some(p)
            })
            .collect()
    };
    for p in &again {
        GONE_NOW.fetch_sub(1, Relaxed);
        if p.queue_again(false) {
            BACK_QUEUED.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_marks_have_a_gap() {
        assert_eq!(
            marks_of(None, None),
            Marks {
                low_mb: 2048,
                clear_mb: 3584
            }
        );
        assert_eq!(
            marks_of(Some("1000"), None),
            Marks {
                low_mb: 1000,
                clear_mb: 2536
            }
        );
        // A clear value under the low one, or too near it, is raised to 512 over it.
        assert_eq!(
            marks_of(Some("1000"), Some("900")),
            Marks {
                low_mb: 1000,
                clear_mb: 1512
            }
        );
        assert_eq!(
            marks_of(Some("0"), Some("x")),
            Marks {
                low_mb: 2048,
                clear_mb: 3584
            }
        );
    }

    /// Set under the low value, left only from the clear value; must fail: a reading between
    /// the two changes nothing either way.
    #[test]
    fn the_low_mark_is_set_low_and_left_only_over_the_clear_value() {
        let m = Marks {
            low_mb: 2048,
            clear_mb: 3584,
        };
        assert!(!mark_after(false, 2048, m));
        assert!(mark_after(false, 2047, m));
        assert!(mark_after(true, 3000, m), "between the values: still low");
        assert!(
            !mark_after(false, 3000, m),
            "between the values: still not low"
        );
        assert!(mark_after(true, 3583, m));
        assert!(!mark_after(true, 3584, m));
    }

    /// Never while the title is held, before its world, or in the world's first seconds; and
    /// not without the low mark.
    #[test]
    fn no_release_in_the_hold_or_the_worlds_first_seconds() {
        let old = Some(WORLD_GRACE);
        assert!(may_release(true, false, old));
        assert!(!may_release(false, false, old), "memory is not low");
        assert!(!may_release(true, true, old), "the title is held");
        assert!(!may_release(true, false, None), "no world yet");
        assert!(
            !may_release(true, false, Some(WORLD_GRACE - Duration::from_millis(1))),
            "the world's first seconds"
        );
    }

    #[test]
    fn the_short_grace_is_off_unless_under_twenty_seconds() {
        assert_eq!(grace_of(None), WORLD_GRACE);
        assert_eq!(grace_of(Some("x")), WORLD_GRACE);
        assert_eq!(grace_of(Some("20")), WORLD_GRACE);
        assert_eq!(grace_of(Some("90")), WORLD_GRACE);
        assert_eq!(grace_of(Some(" 4 ")), Duration::from_secs(4));
        let g = grace_of(Some("4"));
        assert!(!may_release_g(true, false, Some(Duration::from_secs(3)), g));
        assert!(may_release_g(true, false, Some(Duration::from_secs(4)), g));
        assert!(!may_release_g(true, false, Some(Duration::from_secs(19)), WORLD_GRACE));
        assert!(!may_release_g(true, true, Some(Duration::from_secs(5)), g), "held");
    }

    #[test]
    fn the_early_window_lets_only_undrawn_go() {
        assert!(early_allows(true, Verdict3::Go(3, 7)));
        assert!(!early_allows(true, Verdict3::Go(2, 7)));
        assert!(!early_allows(true, Verdict3::Go(1, 7)));
        assert!(early_allows(false, Verdict3::Go(1, 7)));
        assert!(early_allows(false, Verdict3::Go(2, 7)));
    }

    #[test]
    fn releases_are_bounded_a_second() {
        assert_eq!(
            allowance(Duration::from_millis(250), PER_SECOND),
            PER_SECOND / 4
        );
        assert_eq!(
            allowance(Duration::from_secs(60), PER_SECOND),
            PER_SECOND,
            "a long gap gives one second's worth"
        );
        assert_eq!(allowance(Duration::ZERO, PER_SECOND), 0);
    }

    /// Effect pipelines no listed run drew first, then the others never drawn, then those an
    /// earlier run drew.
    #[test]
    fn the_order_is_undrawn_effects_then_undrawn_then_drawn_before() {
        assert_eq!(class_of(true, false), 0);
        assert_eq!(class_of(false, false), 1);
        assert_eq!(class_of(false, true), 2);
        assert_eq!(
            class_of(true, true),
            2,
            "an effect pipeline an earlier run drew is not let go first"
        );
    }

    /// Never a compute pipeline, and none without its blob.
    #[test]
    fn compute_pipelines_and_those_without_a_blob_are_never_let_go() {
        assert!(lets_go(false, true));
        assert!(!lets_go(true, true), "a compute pipeline");
        assert!(!lets_go(false, false), "no blob to make it from again");
    }

    /// `LARP_RAM_STREAM_IN_PLAY`: `1`, `2` and `3` only (`=1` and `=2` keep their behaviour);
    /// anything else off.
    #[test]
    fn in_play_takes_one_two_or_three() {
        assert_eq!(in_play_mode(Some("1")), 1);
        assert_eq!(in_play_mode(Some(" 2 ")), 2);
        assert_eq!(in_play_mode(Some("3")), 3);
        for v in [None, Some(""), Some("0"), Some("4"), Some("on")] {
            assert_eq!(in_play_mode(v), 0, "{v:?}");
        }
    }

    fn knobs(pairs: &[(&str, &str)]) -> Knobs3 {
        Knobs3::from(|name| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
    }

    /// `=3`'s defaults: 5120 MB free held, 400 a second, 32 ahead / 8 behind for 20 s, core
    /// 1024, lead 45 s, prefetch 30 s, times on; each settable; must fail: a bad value is not
    /// the default.
    #[test]
    fn v3_knobs_default_and_parse() {
        let d = knobs(&[]);
        assert_eq!(
            d,
            Knobs3 {
                free_mb: 5120,
                per_s: 400,
                ahead: 32,
                behind: 8,
                route_s: 20,
                core: 1024,
                lead_s: 45,
                prefetch_s: 30,
                times: true
            }
        );
        let s = knobs(&[("FREE_MB", "6000"), ("PER_S", "x"), ("AHEAD", " 16 "), ("CORE", "0"), ("TIMES", "0")]);
        assert_eq!(s.free_mb, 6000);
        assert_eq!(s.per_s, 400, "not a number: the default");
        assert_eq!(s.ahead, 16);
        assert_eq!(s.core, 0, "0 turns the core off");
        assert!(!s.times);
        assert_eq!(knobs(&[("PER_S", "0")]).per_s, 1, "never 0 a second");
        // The low value is =3's own: 5120 (not the 4096 the arms give =1/=2), cleared 1536 over.
        assert_eq!(marks_of(Some("5120"), None), Marks { low_mb: 5120, clear_mb: 6656 });
    }

    /// `=3`: rv48 fell to 3.9 GB free: the shortfall to 5120 + 256 is covered at the estimate,
    /// at most 400 a second; none at or over 5120.
    #[test]
    fn v3_pace_covers_the_shortfall_to_five_gb() {
        assert_eq!(paced_count_m(5_120, 5_120, 0, 145, MARGIN3_MB), 0);
        assert_eq!(paced_count_m(6_000, 5_120, 0, 145, MARGIN3_MB), 0);
        let n = paced_count_m(3_916, 5_120, 0, 145, MARGIN3_MB);
        assert_eq!(n, ((5_120 + 256 - 3_916) * 1024u64).div_ceil(145));
        assert!(n > 10_000 / 2, "a real shortfall is thousands, not =2's 25 a second");
        assert_eq!(allowance(Duration::from_millis(250), 400), 100);
        assert_eq!(paced_count(4_087, 4_096, 0, 150), paced_count_m(4_087, 4_096, 0, 150, MARGIN_MB), "=2 unchanged");
    }

    /// `=3`: the driver rows count once measured, the larger estimate wins; must fail: an
    /// unmeasured driver share changes the estimate.
    #[test]
    fn v3_estimate_counts_the_driver_rows() {
        assert_eq!(driver_est_kb(100, 100_000), None, "too few net let go");
        assert_eq!(driver_est_kb(1_000, 290_000), Some(290));
        assert_eq!(driver_est_kb(1_000, 0), Some(50), "floor");
        assert_eq!(est_with_driver(145, None), 145);
        assert_eq!(est_with_driver(145, Some(290)), 290);
        assert_eq!(est_with_driver(145, Some(50)), 145);
    }

    /// `=3`: the core, a narrow recent-route window and the recorded play time about now are
    /// spared; the rest goes, no record first, then far ahead, then long ago. Must fail: the
    /// place one past a window's edge is spared.
    #[test]
    fn v3_verdict_spares_core_route_and_time() {
        let k = knobs(&[]);
        let hot = [3_000u32];
        assert_eq!(verdict3(Some(500), None, Some(0), &hot, &k), Verdict3::SpareCore);
        assert_eq!(verdict3(Some(3_032), None, Some(0), &hot, &k), Verdict3::SpareRoute);
        assert_eq!(verdict3(Some(2_992), None, Some(0), &hot, &k), Verdict3::SpareRoute);
        assert_eq!(verdict3(Some(3_033), None, Some(0), &hot, &k), Verdict3::Go(3, 33));
        assert_eq!(verdict3(Some(2_991), None, Some(0), &hot, &k), Verdict3::Go(3, 9));
        // Play time 600 (60 s): recorded 500..=1050 spared, the rest by how far.
        assert_eq!(verdict3(Some(5_000), Some(500), Some(600), &hot, &k), Verdict3::SpareTime);
        assert_eq!(verdict3(Some(5_000), Some(1_050), Some(600), &hot, &k), Verdict3::SpareTime);
        assert_eq!(verdict3(Some(5_000), Some(1_051), Some(600), &hot, &k), Verdict3::Go(2, 451));
        assert_eq!(verdict3(Some(5_000), Some(499), Some(600), &hot, &k), Verdict3::Go(1, 101));
        // No record before far ahead before long ago.
        let mut v = [Verdict3::Go(1, 900), Verdict3::Go(3, 10), Verdict3::Go(2, 5_000)];
        v.sort_unstable_by(|a, b| match (a, b) {
            (Verdict3::Go(ta, va), Verdict3::Go(tb, vb)) => (tb, vb).cmp(&(ta, va)),
            _ => std::cmp::Ordering::Equal,
        });
        assert_eq!(v, [Verdict3::Go(3, 10), Verdict3::Go(2, 5_000), Verdict3::Go(1, 900)]);
        // Core 0 off: a low place goes.
        assert_eq!(verdict3(Some(500), None, Some(0), &[], &knobs(&[("CORE", "0")])), Verdict3::Go(3, u32::MAX));
        // A first use's window to make again is the window the release spares.
        for at in [2_991u32, 2_992, 3_000, 3_032, 3_033] {
            assert_eq!(window_has_w(3_000, at, k.ahead, k.behind), near_route_w(at, &hot, k.ahead, k.behind), "{at}");
        }
    }

    /// `=3`: made again from 10 s before to `prefetch_s` after the play time now.
    #[test]
    fn v3_due_by_play_time() {
        assert!(due3(600, 600, 30));
        assert!(due3(500, 600, 30));
        assert!(!due3(499, 600, 30));
        assert!(due3(900, 600, 30));
        assert!(!due3(901, 600, 30));
        assert!(due3(0, 0, 0));
    }

    /// `=3`: the times file's last runs, each key's earliest time; and its rewrite keeps the
    /// last runs whole.
    #[test]
    fn v3_times_file_reads_the_last_runs() {
        let text = "#run\na 10\nb 50\n#run\na 30\nc 70\n#run\nb 20\nbad\nd x\n";
        let (at, runs) = parse_times(text, 6);
        assert_eq!(runs, 3);
        assert_eq!(at.get("a"), Some(&10));
        assert_eq!(at.get("b"), Some(&20));
        assert_eq!(at.get("c"), Some(&70));
        assert_eq!(at.get("d"), None, "not a number");
        let (at, runs) = parse_times(text, 2);
        assert_eq!(runs, 2);
        assert_eq!(at.get("a"), Some(&30), "the first run is not read");
        assert_eq!(parse_times("", 6).1, 0);
        assert_eq!(parse_times("k 5\n", 6).0.get("k"), Some(&5), "lines before any header: one run");
        assert_eq!(keep_last_runs(text, 2), "#run\na 30\nc 70\n#run\nb 20\nbad\nd x\n");
        assert_eq!(keep_last_runs(text, 6), text);
    }

    /// `=3`'s histogram buckets.
    #[test]
    fn v3_buckets() {
        assert_eq!(dist_bucket(Some(0)), 0);
        assert_eq!(dist_bucket(Some(2)), 0);
        assert_eq!(dist_bucket(Some(3)), 1);
        assert_eq!(dist_bucket(Some(32)), 2);
        assert_eq!(dist_bucket(Some(128)), 3);
        assert_eq!(dist_bucket(Some(512)), 4);
        assert_eq!(dist_bucket(Some(513)), 5);
        assert_eq!(dist_bucket(None), 6);
        assert_eq!(time_bucket(None, 50), 0);
        assert_eq!(time_bucket(Some(150), 50), 1);
        assert_eq!(time_bucket(Some(0), 300), 2);
        assert_eq!(time_bucket(Some(950), 350), 3);
        assert_eq!(time_bucket(Some(1_000), 300), 4);
        assert_eq!(time_bucket(Some(0), 1_000), 5);
    }

    /// `=2`: a place is spared from KEEP_BEHIND before to KEEP_AHEAD after any hot place; must
    /// fail: one a place past either edge is let go.
    #[test]
    fn near_the_route_is_kept() {
        let hot = [5_000u32, 9_000];
        assert!(near_route(5_000, &hot));
        assert!(near_route(5_000 + KEEP_AHEAD, &hot), "the last place ahead");
        assert!(!near_route(5_000 + KEEP_AHEAD + 1, &hot), "one past the window ahead");
        assert!(near_route(5_000 - KEEP_BEHIND, &hot), "the last place behind");
        assert!(!near_route(5_000 - KEEP_BEHIND - 1, &hot), "one past the window behind");
        assert!(near_route(9_000 - KEEP_BEHIND, &hot));
        assert!(!near_route(100, &hot));
        assert!(!near_route(100, &[]), "no route: nothing near");
        assert!(near_route(0, &[0]));
        assert!(near_route(u32::MAX, &[u32::MAX]));
        // The window a first use makes again is the window the release spares.
        for at in [4_000u32, 4_743, 4_744, 5_000, 6_024, 6_025, 7_000] {
            assert_eq!(window_has(5_000, at), near_route(at, &[5_000]), "{at}");
        }
    }

    #[test]
    fn distance_is_to_the_nearest_route_place() {
        let hot = [100u32, 1_000];
        assert_eq!(distance_to_route(100, &hot), Some(0));
        assert_eq!(distance_to_route(50, &hot), Some(50));
        assert_eq!(distance_to_route(600, &hot), Some(400));
        assert_eq!(distance_to_route(5_000, &hot), Some(4_000));
        assert_eq!(distance_to_route(5, &[]), None);
    }

    /// `=2`: none at or over the low value (rv47n had 4.46 GB free with a 4,096 mark); under
    /// it, only the shortfall plus the margin, less what is still settling.
    #[test]
    fn the_pace_covers_the_shortfall_only() {
        assert_eq!(paced_count(4_096, 4_096, 0, 150), 0);
        assert_eq!(paced_count(4_460, 4_096, 0, 150), 0);
        // rv47m: 4,087 MB free: 9 + 128 MB at 150 KB a pipeline.
        assert_eq!(paced_count(4_087, 4_096, 0, 150), (137 * 1024u64).div_ceil(150));
        assert_eq!(paced_count(4_087, 4_096, 137, 150), 0, "all of it let go and still settling");
        assert_eq!(paced_count(4_087, 4_096, 200, 150), 0);
        assert!(paced_count(4_087, 4_096, 0, 150) < 6_161 / 6, "rv47m let go 6,161");
    }

    #[test]
    fn the_estimate_is_measured_once_enough_went() {
        assert_eq!(est_kb(0, 0), EST_KB_DEFAULT);
        assert_eq!(est_kb(100, 50_000), EST_KB_DEFAULT, "too few to measure");
        assert_eq!(est_kb(6_161, 894 * 1024), 148);
        assert_eq!(est_kb(1_000, 1), 50, "floor");
        assert_eq!(est_kb(1_000, 10_000_000), 1024, "ceiling");
    }

    /// Off: the progress thread's look does nothing (no state, no release, no low mark).
    #[test]
    fn unset_the_look_does_nothing() {
        if std::env::var_os("LARP_PIPELINE_STREAM").is_some() {
            return;
        }
        assert!(!on());
        tick(false, true);
        assert!(STATE.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        assert!(!LOW.load(Relaxed));
        assert_eq!(LET_GO.load(Relaxed), 0);
    }
}
