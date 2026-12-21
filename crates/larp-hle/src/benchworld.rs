//! The world held still for measuring, and its state in the log. Build 1.0.2.1 only, all off by default.
//!
//! - `LARP_BENCH_CLOCK=HH:MM` (or `hold`: the time the save comes with) stops the in-game clock
//!   there, once in play. The clock's update (title+0x15120B0) is asked to stand by the byte the
//!   title's own pause sets, and the time is set by the function the title's scripts set it with.
//! - `LARP_BENCH_WEATHER=<name, number or hold>` forces one weather type as the title's scripts do,
//!   under the title's weather lock (`hold`: the type of the moment play begins).
//! - Either may be `live`: nothing is held until the control port's `set_switch` (`bench_clock`,
//!   `bench_weather`) asks. `LARP_BENCH_CAM` (`crate::benchcam`) stands for that too.
//! - With `LARP_BENCH_POSE` on, a line a second says the clock, the weather and how many
//!   pedestrians, vehicles and objects there are ([`state`]).
//!
//! The title's schedule picks the weather from the date and time, so a held clock alone keeps it
//! but for what runs in real time. Not held: puddles and wetness, cloud and wind movement, the
//! pedestrians and vehicles there are (`LARP_BENCH_NO_TRAFFIC`), scripts.
//!
//! The state changed is the title's own, which it saves: for runs on a copy of a save.
//!
//! Every address is compared with the instructions that use it before the one call is redirected;
//! one difference places nothing.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The clock update's first call (the title's time in ms), and what it calls.
const UPDATE_CALL: usize = 0x0151_20cb;
const UPDATE_CALL_TARGET: usize = 0x005f_2ef0;
/// The clock: eight `i32` (weekday, day, month 0-11, year, hour, minute, second, ms).
const CLOCK: usize = 0x0ab5_cdc0;
/// A byte: the clock stands while it is 1.
const CLOCK_STANDS: usize = 0x092e_0031;
/// `set_time(hour, minute, second)`.
const SET_TIME: usize = 0x0301_3920;
/// The weather now: the type it comes from, the type it goes to (`i32`), how far (`f32`).
const WEATHER_NOW: usize = 0x0ab4_6190;
/// The type forced, -1 none.
const FORCED_TYPE: usize = 0x0ab4_61cc;
/// The types' count and their table (0x38 bytes each, the name's hash first).
const TYPE_COUNT: usize = 0x0ab4_5e80;
const TYPES: usize = 0x0ab4_5eb8;
const TYPE_BYTES: usize = 0x38;
/// `index_of(hash) -> i32`, -1 none.
const TYPE_INDEX: usize = 0x01cd_5210;
/// `force(index, flags)`, and the release of a forced type.
const FORCE_TYPE: usize = 0x0237_1e60;
const RELEASE_TYPE: usize = 0x0237_0e70;
/// The weather lock (recursive), its take and its release.
const WEATHER_LOCK: usize = 0x0ab4_5e60;
const LOCK: usize = 0x4b40;
const UNLOCK: usize = 0x04d9_dab0;
/// The pools of vehicles, pedestrians and objects, and the entity type each holds.
const POOLS: [(usize, u8); 3] = [(0x0abb_e7d0, 2), (0x0abb_e7d8, 3), (0x0abb_e7e0, 4)];

/// What the image must hold: where, the bytes, and what they show.
const SITES: [(usize, &[u8], &str); 18] = [
    (0x0151_20d0, &[0x48, 0x8d, 0x0d, 0xe9, 0xac, 0x64, 0x09], "the update's clock"),
    (0x0151_2138, &[0xe8, 0x53, 0x17, 0xb0, 0x01, 0x84, 0xc0, 0x75, 0x12], "the update's test for a standing clock"),
    (0x0301_3890, &[0x8a, 0x05, 0x9b, 0xc7, 0x2c, 0x06, 0x0a, 0x05, 0xc4, 0x0c, 0xff, 0x04, 0x24, 0x01, 0xc3], "the standing clock's bytes"),
    (SET_TIME, &[0xe9, 0xfb, 0x61, 0xaa, 0xfe], "set time"),
    (0x01ab_9b20, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5, 0xfc, 0x10, 0x05, 0x91, 0x32, 0x0a, 0x09], "set time's body"),
    (0x0237_0fe0, &[0x4c, 0x8d, 0x05, 0xa9, 0x51, 0x7d, 0x08], "the weather now"),
    (FORCE_TYPE, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x39, 0x0d, 0x14, 0x40, 0x7d, 0x08, 0x76, 0x4f], "force a type"),
    (0x0237_1ea7, &[0x89, 0x3d, 0x1f, 0x43, 0x7d, 0x08], "the forced type's write"),
    (RELEASE_TYPE, &[0x48, 0x83, 0xec, 0x28, 0xc5, 0xf0, 0x57, 0xc9, 0xb9, 0xff, 0xff, 0xff, 0xff], "release the type"),
    (TYPE_INDEX, &[0x8b, 0x05, 0xbe, 0x0c, 0xe7, 0x08, 0x48, 0x85, 0xc0, 0x74, 0x1d], "a type's index"),
    (0x01cd_5238, &[0x8b, 0x15, 0x42, 0x0c, 0xe7, 0x08], "the types' count"),
    (0x01cd_5248, &[0x4c, 0x8b, 0x0d, 0x69, 0x0c, 0xe7, 0x08], "the types' table"),
    (0x04c3_9e9e, &[0x48, 0x8d, 0x0d, 0xbb, 0xbf, 0xf0, 0x05], "the weather lock"),
    (0x04c3_9ebd, &[0xe8, 0x7e, 0xac, 0x3c, 0xfb], "the lock call"),
    (0x04c3_9b59, &[0xe9, 0x52, 0x3f, 0x16, 0x00], "the unlock jump"),
    (0x05ad_a8f2, &[0x48, 0x8b, 0x05, 0xe7, 0x3e, 0x0e, 0x05, 0x8b, 0x48, 0x0c], "the objects' pool"),
    (0x05ad_a915, &[0x48, 0x8b, 0x05, 0xbc, 0x3e, 0x0e, 0x05, 0x8b, 0x48, 0x0c], "the pedestrians' pool"),
    (0x05ad_a931, &[0x48, 0x8b, 0x05, 0x98, 0x3e, 0x0e, 0x05, 0x8b, 0x48, 0x0c], "the vehicles' pool"),
];

/// Names tried on the table's hashes for the log; a type not among them is shown by its hash.
const NAMES: [&str; 17] = [
    "EXTRASUNNY", "CLEAR", "CLEARING", "CLOUDS", "OVERCAST", "SMOG", "FOGGY", "RAIN", "DRIZZLE", "THUNDER",
    "HURRICANE", "STORM", "NEUTRAL", "SNOW", "BLIZZARD", "SNOWLIGHT", "HALLOWEEN",
];

/// The image's base once [`SITES`] passed, 0 before; whether the update is hooked.
static BASE: AtomicUsize = AtomicUsize::new(0);
static HOOKED: AtomicBool = AtomicBool::new(false);
static WANTED: Mutex<Wanted> = Mutex::new(Wanted { clock: Clock::Runs, weather: Weather::Title });
/// Something is held or is to be let go: the update's thread looks only then.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// How often the time was set again after something moved it.
static SET_AGAIN: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clock {
    Runs,
    Hold,
    At(u8, u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Weather {
    /// The title's schedule.
    Title,
    Hold,
    Number(u32),
    Hash(u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Wanted {
    clock: Clock,
    weather: Weather,
}

/// The title's hash of a name (Jenkins one at a time, lower case).
fn name_hash(name: &str) -> u32 {
    let mut h = 0u32;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

fn clock_of(value: &str) -> Result<Clock, String> {
    let v = value.trim();
    if matches!(v, "" | "0" | "off" | "live") {
        return Ok(Clock::Runs);
    }
    if v.eq_ignore_ascii_case("hold") {
        return Ok(Clock::Hold);
    }
    v.split_once(':')
        .and_then(|(h, m)| Some((h.parse::<u8>().ok()?, m.parse::<u8>().ok()?)))
        .filter(|&(h, m)| h < 24 && m < 60)
        .map(|(h, m)| Clock::At(h, m))
        .ok_or_else(|| format!("`{v}` is no HH:MM, `hold` or `off`"))
}

/// `0` is a type's number here, so only `off` (or nothing) is off.
fn weather_of(value: &str) -> Result<Weather, String> {
    let v = value.trim();
    if matches!(v, "" | "off" | "live") {
        Ok(Weather::Title)
    } else if v.eq_ignore_ascii_case("hold") {
        Ok(Weather::Hold)
    } else if let Ok(n) = v.parse::<u32>() {
        Ok(Weather::Number(n))
    } else if v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Ok(Weather::Hash(name_hash(v)))
    } else {
        Err(format!("`{v}` is no weather's name or number, `hold` or `off`"))
    }
}

fn wanted() -> std::sync::MutexGuard<'static, Wanted> {
    WANTED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Checks the image and hooks the clock's update where `LARP_BENCH_CLOCK` or `LARP_BENCH_WEATHER`
/// is set, or the bench camera is on; with only `LARP_BENCH_POSE` on, the addresses are checked for [`state`] and nothing is
/// hooked. With none of them nothing is read.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    let set = |name: &str| std::env::var(name).ok().filter(|v| !matches!(v.trim(), "" | "off"));
    let (clock, weather) = (set("LARP_BENCH_CLOCK").filter(|v| v.trim() != "0"), set("LARP_BENCH_WEATHER"));
    let hold = clock.is_some() || weather.is_some() || crate::benchcam::asked();
    if !hold && !larp_core::switch::on("LARP_BENCH_POSE") {
        return;
    }
    let checked = if blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        // SAFETY: the caller's image.
        unsafe { checks(base, size) }
    } else {
        Err("for build 1.0.2.1 only".to_owned())
    };
    if let Err(why) = checked {
        tracing::warn!("bench world: NOTHING CHANGED, no state lines: {why}");
        return;
    }
    BASE.store(base, Release);
    if !hold {
        return;
    }
    match (clock_of(clock.as_deref().unwrap_or("")), weather_of(weather.as_deref().unwrap_or(""))) {
        (Ok(clock), Ok(weather)) => *wanted() = Wanted { clock, weather },
        (Err(why), _) | (_, Err(why)) => {
            tracing::warn!("bench world: NOTHING CHANGED: {why}");
            return;
        }
    }
    // SAFETY: the caller's image, for the test of being in play.
    unsafe { crate::vehicle::know_image(base) };
    // SAFETY: the caller's promise; the five bytes are compared again before they are written.
    match unsafe { callhook::redirect_call(base + UPDATE_CALL, base + UPDATE_CALL_TARGET, on_update) } {
        Ok(()) => {
            HOOKED.store(true, Release);
            let w = *wanted();
            ACTIVE.store(w.clock != Clock::Runs || w.weather != Weather::Title, Release);
            if ACTIVE.load(Acquire) {
                tracing::info!("bench world: CHANGED: in play the clock is {:?} and the weather {:?}", w.clock, w.weather);
            } else {
                tracing::info!("bench world: CHANGED: the clock and the weather are the title's until the control port asks");
            }
        }
        Err(e) => tracing::warn!("bench world: NOTHING CHANGED: {e}"),
    }
}

/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn checks(base: usize, size: usize) -> Result<(), String> {
    if size < CLOCK + 32 || POOLS.iter().any(|p| size < p.0 + 8) {
        return Err("the image is smaller than expected".into());
    }
    for (at, want, what) in SITES {
        // SAFETY: every site lies below the clock, inside the image.
        if unsafe { std::slice::from_raw_parts((base + at) as *const u8, want.len()) } != want {
            return Err(format!("{what}: other bytes at title+{at:#x}"));
        }
    }
    Ok(())
}

/// The control port's `bench_clock`: `HH:MM`, `hold` or `off`, from the clock's next update in play on.
pub(crate) fn set_clock(value: &str) -> Result<String, String> {
    change(|w| Ok(w.clock = clock_of(value)?))
}

/// The control port's `bench_weather`: a name, a number, `hold` or `off`.
pub(crate) fn set_weather(value: &str) -> Result<String, String> {
    change(|w| Ok(w.weather = weather_of(value)?))
}

fn change(f: impl FnOnce(&mut Wanted) -> Result<(), String>) -> Result<String, String> {
    if !HOOKED.load(Acquire) {
        return Err("start with LARP_BENCH_CAM=1, or LARP_BENCH_CLOCK or LARP_BENCH_WEATHER (`live` holds nothing yet), build 1.0.2.1".into());
    }
    let mut w = wanted();
    f(&mut w)?;
    ACTIVE.store(true, Release);
    Ok(format!("clock {:?}, weather {:?}", w.clock, w.weather))
}

/// What the update's thread did so far.
struct Done {
    clock_stands: bool,
    /// The type forced by us.
    forced: Option<u32>,
    /// What [`Done::forced`] was asked as.
    asked: Weather,
    looked: Option<Instant>,
    time_set: Option<Instant>,
}

static DONE: Mutex<Done> =
    Mutex::new(Done { clock_stands: false, forced: None, asked: Weather::Title, looked: None, time_set: None });

/// At the start of the clock's update, on the title's thread that runs it.
unsafe extern "C" fn on_update(_: *mut Regs) {
    if !ACTIVE.load(Acquire) || !crate::vehicle::playing() {
        return;
    }
    let w = *wanted();
    let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: inside the title's clock update; `install` checked what is called and written.
    unsafe {
        hold_clock(BASE.load(Acquire), w.clock, &mut done);
        if done.asked != w.weather || done.looked.is_none_or(|t| t.elapsed() >= Duration::from_secs(1)) {
            done.looked = Some(Instant::now());
            hold_weather(BASE.load(Acquire), w.weather, &mut done);
        }
    }
    if w == (Wanted { clock: Clock::Runs, weather: Weather::Title }) && !done.clock_stands && done.forced.is_none() {
        ACTIVE.store(false, Release);
        // (asked again between the read above and here: look once more)
        if *wanted() != w {
            ACTIVE.store(true, Release);
        }
    }
}

/// # Safety
/// On the thread of the clock's update, with the image [`checks`] passed at `base`.
unsafe fn hold_clock(base: usize, want: Clock, done: &mut Done) {
    // SAFETY: the caller's promise; a byte the title itself writes so.
    let stand = |on: u8| unsafe { ((base + CLOCK_STANDS) as *mut u8).write_volatile(on) };
    if want == Clock::Runs {
        if done.clock_stands {
            stand(0);
            done.clock_stands = false;
            tracing::info!("bench world: the clock runs again");
        }
        return;
    }
    // Every time: a script may have let it run.
    stand(1);
    let now = read_clock(base);
    if !done.clock_stands {
        done.clock_stands = true;
        tracing::info!("bench world: the clock stands, at {:02}:{:02}:{:02}", now[4], now[5], now[6]);
    }
    let Clock::At(hour, minute) = want else { return };
    if (now[4], now[5]) == (i32::from(hour), i32::from(minute))
        || done.time_set.is_some_and(|t| t.elapsed() < Duration::from_secs(1))
    {
        return;
    }
    if done.time_set.replace(Instant::now()).is_some() {
        SET_AGAIN.fetch_add(1, Relaxed);
    }
    // SAFETY: the function the title's scripts set the time with; its bytes were compared.
    unsafe {
        let set: unsafe extern "C" fn(u32, u32, u32) = std::mem::transmute(base + SET_TIME);
        set(hour.into(), minute.into(), 0);
    }
    tracing::info!("bench world: the time set to {hour:02}:{minute:02} (it was {:02}:{:02})", now[4], now[5]);
}

/// # Safety
/// As [`hold_clock`].
unsafe fn hold_weather(base: usize, want: Weather, done: &mut Done) {
    // SAFETY: checked globals of the image.
    let count = unsafe { ((base + TYPE_COUNT) as *const u32).read_volatile() };
    if count == 0 {
        return; // not loaded yet
    }
    if want == Weather::Title {
        if done.forced.take().is_some() {
            // SAFETY: the title's release, its bytes compared.
            unsafe {
                locked(base, || {
                    let release: unsafe extern "C" fn() = std::mem::transmute(base + RELEASE_TYPE);
                    release();
                });
            }
            tracing::info!("bench world: the weather is the title's again");
        }
        done.asked = want;
        return;
    }
    if done.asked != want {
        // SAFETY: checked globals and a function that only looks in the title's tables.
        let index = match want {
            Weather::Number(n) => n,
            Weather::Hash(h) => unsafe {
                let find: unsafe extern "C" fn(u32) -> i32 = std::mem::transmute(base + TYPE_INDEX);
                find(h) as u32
            },
            _ => unsafe { ((base + WEATHER_NOW + 4) as *const i32).read_volatile() as u32 },
        };
        done.asked = want;
        done.forced = (index < count).then_some(index);
        if done.forced.is_none() {
            tracing::warn!("bench world: no weather {want:?} among the {count} types; left as it is. Types: {}", types(base));
        }
    }
    let Some(index) = done.forced else { return };
    // SAFETY: a checked global.
    let forced = unsafe { ((base + FORCED_TYPE) as *const i32).read_volatile() };
    if forced == index as i32 {
        return;
    }
    // SAFETY: the title's function, its bytes compared, the index in range, called as its caller at +0x4C39EDD does.
    unsafe {
        locked(base, || {
            let force: unsafe extern "C" fn(u32, u32) = std::mem::transmute(base + FORCE_TYPE);
            force(index, 1);
        });
    }
    tracing::info!("bench world: the weather forced to {} (forced before: {forced}). Types: {}", type_name(base, index), types(base));
}

/// Runs `inside` under the title's weather lock.
///
/// # Safety
/// As [`hold_clock`].
unsafe fn locked(base: usize, inside: impl FnOnce()) {
    // SAFETY: the title's own lock, its calls compared; it is recursive.
    unsafe {
        let lock: unsafe extern "C" fn(usize) = std::mem::transmute(base + LOCK);
        let unlock: unsafe extern "C" fn(usize) = std::mem::transmute(base + UNLOCK);
        lock(base + WEATHER_LOCK);
        inside();
        unlock(base + WEATHER_LOCK);
    }
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut b = [0; N];
    crate::weather::copy(at, &mut b).then_some(b)
}

fn read_clock(base: usize) -> [i32; 8] {
    let b = read::<32>(base + CLOCK).unwrap_or([0; 32]);
    std::array::from_fn(|i| i32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]))
}

/// `number name`, or the hash where the name is not known.
fn type_name(base: usize, index: u32) -> String {
    let table = read::<8>(base + TYPES).map_or(0, u64::from_le_bytes) as usize;
    let Some(hash) = (table != 0).then(|| read::<4>(table + index as usize * TYPE_BYTES)).flatten().map(u32::from_le_bytes)
    else {
        return format!("{index}");
    };
    match NAMES.iter().find(|n| name_hash(n) == hash) {
        Some(n) => format!("{index} {n}"),
        None => format!("{index} #{hash:08x}"),
    }
}

fn types(base: usize) -> String {
    let count = read::<4>(base + TYPE_COUNT).map_or(0, u32::from_le_bytes).min(64);
    (0..count).map(|i| type_name(base, i)).collect::<Vec<_>>().join(", ")
}

/// How many weather types the title has (`set_weather` takes their numbers from 0); 0 before the
/// image was checked.
pub(crate) fn weathers() -> usize {
    match BASE.load(Acquire) {
        0 => 0,
        base => read::<4>(base + TYPE_COUNT).map_or(0, u32::from_le_bytes).min(64) as usize,
    }
}

/// The clock, the weather and the population as the title has them now.
#[derive(Clone, Debug)]
pub(crate) struct State {
    pub clock: String,
    pub clock_stands: bool,
    pub weather: String,
    pub weather_forced: bool,
    /// Vehicles, pedestrians, objects; none where the pool is not as expected.
    pub counts: [Option<u32>; 3],
    pub time_set_again: u64,
}

/// [`State`], none where the image was not checked ([`install`]).
pub(crate) fn state() -> Option<State> {
    let base = BASE.load(Acquire);
    if base == 0 {
        return None;
    }
    let c = read_clock(base);
    let now = read::<12>(base + WEATHER_NOW)?;
    let word = |i: usize| [now[i], now[i + 1], now[i + 2], now[i + 3]];
    let (from, to, far) = (u32::from_le_bytes(word(0)), u32::from_le_bytes(word(4)), f32::from_le_bytes(word(8)));
    let weather = if from == to {
        type_name(base, to)
    } else {
        format!("{} > {} {:.0}%", type_name(base, from), type_name(base, to), far * 100.0)
    };
    Some(State {
        clock: format!("{}-{:02}-{:02} {:02}:{:02}:{:02}", c[3], c[2] + 1, c[1], c[4], c[5], c[6]),
        clock_stands: read::<1>(base + CLOCK_STANDS).is_some_and(|b| b[0] & 1 != 0),
        weather,
        weather_forced: read::<4>(base + FORCED_TYPE).is_some_and(|b| i32::from_le_bytes(b) >= 0),
        counts: POOLS.map(|(pool, kind)| count(base + pool, kind)),
        time_set_again: SET_AGAIN.load(Relaxed),
    })
}

/// The log's line for [`state`].
pub(crate) fn line() -> Option<String> {
    let s = state()?;
    let n = |i: usize| s.counts[i].map_or("?".to_owned(), |n| n.to_string());
    Some(format!(
        "bench world: {}{}, weather {}{}, vehicles {}, peds {}, objects {}, time set again {}",
        s.clock,
        if s.clock_stands { " stands" } else { "" },
        s.weather,
        if s.weather_forced { " forced" } else { "" },
        n(0),
        n(1),
        n(2),
        s.time_set_again
    ))
}

/// The entities in the pool whose pointer is at `global`: its slots' flags that have the bits of a
/// slot in use. None unless the first one in use is of `kind`.
fn count(global: usize, kind: u8) -> Option<u32> {
    let pool = u64::from_le_bytes(read(global)?) as usize;
    let head = read::<0x34>(pool)?;
    let u32_at = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
    let u64_at = |i: usize| (u64::from(u32_at(i + 4)) << 32 | u64::from(u32_at(i))) as usize;
    let (items, size, slots, flags, used) = (u64_at(0), u32_at(8) as usize, u32_at(0xc) as usize, u64_at(0x28), u32_at(0x30));
    if used == 0 || !(1..=0x4_0000).contains(&size) || !(1..=0x2_0000).contains(&slots) {
        return None;
    }
    let mut raw = vec![0; slots * 4];
    if !crate::weather::copy(flags, &mut raw) {
        return None;
    }
    let mut in_use = raw
        .chunks_exact(4)
        .enumerate()
        .filter(|(_, f)| u32::from_le_bytes([f[0], f[1], f[2], f[3]]) & used == used)
        .map(|(i, _)| i);
    let Some(first) = in_use.next() else { return Some(0) };
    (read::<1>(items + first * size + 0x30)?[0] == kind).then(|| in_use.count() as u32 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_hold_and_off_are_read() {
        assert_eq!(clock_of("12:05"), Ok(Clock::At(12, 5)));
        assert_eq!(clock_of(" hold "), Ok(Clock::Hold));
        for off in ["", "0", "off", "live"] {
            assert_eq!(clock_of(off), Ok(Clock::Runs));
        }
        for bad in ["24:00", "12:60", "12", "-1:00", "noon"] {
            assert!(clock_of(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_weather_is_a_name_or_a_number() {
        assert_eq!(weather_of("0"), Ok(Weather::Number(0)));
        assert_eq!(weather_of("Clear"), Ok(Weather::Hash(name_hash("CLEAR"))));
        assert_eq!(weather_of("hold"), Ok(Weather::Hold));
        assert_eq!(weather_of("off"), Ok(Weather::Title));
        assert!(weather_of("no such").is_err());
    }

    /// Two published values of the hash.
    #[test]
    fn names_hash_as_the_titles_do() {
        assert_eq!(name_hash("a"), 0xca2e_9442);
        assert_eq!(name_hash("adder"), 0xb779_a091);
    }

    #[test]
    fn without_the_hook_nothing_is_asked() {
        assert!(set_clock("12:00").unwrap_err().contains("LARP_BENCH_CLOCK"));
        assert!(!ACTIVE.load(Acquire) && state().is_none() && line().is_none());
    }

    /// Each address used is what an instruction compared in [`SITES`] reaches.
    #[test]
    fn the_sites_reach_the_addresses() {
        let reach = |at: usize, skip: usize, len: usize| {
            let b = SITES.iter().find(|s| s.0 == at).map(|s| &s.1[skip..skip + 4]).unwrap();
            (at as i64 + len as i64 + i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))) as usize
        };
        assert_eq!(reach(0x0151_20d0, 3, 7), CLOCK);
        assert_eq!(reach(0x0151_2138, 1, 5), 0x0301_3890);
        assert_eq!(reach(0x0301_3890, 2, 6), CLOCK_STANDS);
        assert_eq!(reach(SET_TIME, 1, 5), 0x01ab_9b20);
        assert_eq!(reach(0x0237_0fe0, 3, 7), WEATHER_NOW);
        assert_eq!(reach(0x0237_1ea7, 2, 6), FORCED_TYPE);
        assert_eq!(reach(0x01cd_5238, 2, 6), TYPE_COUNT);
        assert_eq!(reach(0x01cd_5248, 3, 7), TYPES);
        assert_eq!(reach(0x04c3_9e9e, 3, 7), WEATHER_LOCK);
        assert_eq!(reach(0x04c3_9ebd, 1, 5), LOCK);
        assert_eq!(reach(0x04c3_9b59, 1, 5), UNLOCK);
        assert_eq!([0x05ad_a931, 0x05ad_a915, 0x05ad_a8f2].map(|at| reach(at, 3, 7)), POOLS.map(|p| p.0));
    }

    /// A pool made here: used slots are counted, another kind of entity is refused.
    #[test]
    #[cfg(windows)]
    fn a_pool_is_counted_by_its_flags() {
        let mut items = vec![0u8; 4 * 0x40];
        items[0x40 + 0x30] = 2;
        let flags = [0u32, 0x8000_0001, 0, 0x8000_0002];
        let mut head = [0u8; 0x38];
        head[..8].copy_from_slice(&(items.as_ptr() as u64).to_le_bytes());
        head[8..12].copy_from_slice(&0x40u32.to_le_bytes());
        head[12..16].copy_from_slice(&4u32.to_le_bytes());
        head[0x28..0x30].copy_from_slice(&(flags.as_ptr() as u64).to_le_bytes());
        head[0x30..0x34].copy_from_slice(&0x8000_0000u32.to_le_bytes());
        let global = head.as_ptr() as u64;
        let at = &raw const global as usize;
        assert_eq!(count(at, 2), Some(2));
        assert_eq!(count(at, 3), None);
    }
}
