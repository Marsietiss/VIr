//! `LARP_BENCH_CAM=1` (off by default): the camera held or flown apart from the player, for measuring
//! runs. F3 begins and ends the free flight and F2 shows a menu ([`menu`]); the control port asks for
//! the same and more (`crate::control`: `get_camera`, `camhold`, `freecam`, `consistent`, `nocine`,
//! `follow`, `clock`, `time_scale`, `set_camera`); with it on, `teleport` and `bench_clock` /
//! `bench_weather` answer too. Build 1.0.2.1 only. Ported from our older tree's free camera
//! (`victory-loader/src/camfly.rs` and what it used, GPL-3.0), which flew with the same build.
//!
//! The title hands its viewport the frame's camera through one call (title+0x4A24896). That call is
//! redirected: with nothing held the camera goes through as it is and is noted, else its place, rows
//! and field of view are replaced, and the title's own copy of it, which culling and the foliage read,
//! with them ([`fly`]). [`hold`] instead turns the title's follow camera back to the wanted angles,
//! [`nocine`] keeps the title's idle camera off, [`follow`] keeps the player near.
//!
//! Every place is compared before the one call is redirected; one difference, another build or the
//! switch off places nothing, starts no thread and writes nothing.

pub(crate) mod fly;
pub(crate) mod follow;
pub(crate) mod hold;
pub(crate) mod menu;
pub(crate) mod nocine;

use std::sync::{LazyLock, OnceLock};
use std::sync::atomic::{
    AtomicU8, AtomicU32, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};

use crate::modules::gameinput::ported;
use crate::vehicle::Seat;

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The one call of the viewport's camera setter `(viewport, camera)`, and the setter.
const CALL: usize = 0x04a2_4896;
const TARGET: usize = 0x0087_4e80;
/// What the image must hold: the call with what stands before it, and the setter's head.
const CALL_BEFORE: usize = 13;
const CALL_BYTES: [u8; 18] =
    [0x48, 0x89, 0xf1, 0x48, 0x89, 0xfa, 0x48, 0x89, 0x86, 0x70, 0x08, 0x00, 0x00, 0xe8, 0xe5, 0x05, 0xe5, 0xfb];
const TARGET_BYTES: [u8; 24] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x90, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24,
    0x80, 0x01, 0x00, 0x00, 0xc5,
];
/// `lea rdx` that names the title's own copy of the camera ([`fly::GLOBAL_RVA`]).
const GLOBAL_LEA: usize = 0x00a8_1b08;
const GLOBAL_LEA_BYTES: [u8; 7] = [0x48, 0x8d, 0x15, 0x31, 0xb4, 0x5a, 0x09];
/// `vmovss xmm6` that reads the title's time scale, and the scale (`f32`, 1: as it is).
const SCALE_READ: usize = 0x014f_c989;
const SCALE_READ_BYTES: [u8; 8] = [0xc5, 0xfa, 0x10, 0x35, 0x63, 0xbf, 0x8d, 0x05];
const SCALE: usize = 0x06dd_88f4;
/// The time scales the port may ask for.
pub(crate) const SCALES: (f64, f64) = (0.1, 2.0);

/// The bench camera's thread: how often while keys fly, how often else and for the slower parts.
const FLY_EVERY: Duration = Duration::from_millis(8);
const EVERY: Duration = Duration::from_millis(35);

/// The time scale's address once its instruction was compared, 0 before; the one asked for (`f32`
/// bits, 0 none), written by the title's thread at its next camera.
static SCALE_AT: AtomicUsize = AtomicUsize::new(0);
static SCALE_ASKED: AtomicU32 = AtomicU32::new(0);
/// The flight keys held ([`FLY_KEYS`], a bit each), as the last poll of the input saw them.
static KEYS: AtomicU8 = AtomicU8::new(0);

/// W, S, D, A, Space, either Ctrl, either Shift: the bit of each virtual key.
const FLY_KEYS: [(u8, u8); 9] =
    [(0x57, 1), (0x53, 2), (0x44, 4), (0x41, 8), (0x20, 16), (0xa2, 32), (0xa3, 32), (0xa0, 64), (0xa1, 64)];

/// The title image's base and size, where the switch is on (of any build).
static IMAGE: OnceLock<(usize, usize)> = OnceLock::new();

pub(crate) fn image() -> Option<(usize, usize)> {
    IMAGE.get().copied()
}

/// Whether `LARP_BENCH_CAM` is on.
pub(crate) fn asked() -> bool {
    larp_core::switch::on("LARP_BENCH_CAM")
}

/// Whether the bench camera's hook is placed.
pub(crate) fn on() -> bool {
    fly::hooked()
}

/// The player as the bench camera's parts look at it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlayerRead {
    /// A pause, map or front end is up, or there is no player yet.
    pub paused: bool,
    pub seat: Seat,
}

/// The player now: none without the hook (the image is not known).
pub(crate) fn player_read() -> Option<PlayerRead> {
    on().then(|| PlayerRead { paused: !crate::vehicle::playing(), seat: crate::vehicle::seat() })
}

/// Places the hook and starts the bench camera's thread if `LARP_BENCH_CAM` is on and the image
/// (BLAKE3 `blake3_hex`) is build 1.0.2.1. Before the other hooks' installs, which ask [`on`].
///
/// # Safety
/// `base` is the mapped title image of `size` bytes and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if !asked() {
        return;
    }
    let _ = IMAGE.set((base, size));
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::warn!("LARP_BENCH_CAM: NOTHING CHANGED: for build 1.0.2.1 only");
        return;
    }
    // SAFETY: the caller's promise.
    if let Err(why) = unsafe { place(base, size) } {
        tracing::warn!("LARP_BENCH_CAM: NOTHING CHANGED: {why}");
        return;
    }
    if !larp_core::switch::on("LARP_CONTROL") {
        tracing::warn!("LARP_BENCH_CAM: LARP_CONTROL is off: only the keys (F3, F2) work, and `nocine` does not");
    }
    let thread = std::thread::Builder::new().name("bench camera".into()).spawn(run);
    if let Err(e) = thread {
        tracing::warn!("LARP_BENCH_CAM: no thread: neither keys, `nocine` nor `follow` work: {e}");
    }
    tracing::info!(
        "LARP_BENCH_CAM: CHANGED: F3 flies the camera, F2 is its menu, the control port has both (consistent {}, the title's copy {}, time scale {})",
        fly::consistent_mode().name(),
        if fly::global_address() != 0 { "found" } else { "NOT found: never written" },
        if SCALE_AT.load(Relaxed) != 0 { "found" } else { "NOT found" },
    );
}

/// The bytes at `base + at` are `want`.
///
/// # Safety
/// `base` is a mapped image that reaches past `at + want.len()`.
unsafe fn same(base: usize, at: usize, want: &[u8]) -> bool {
    // SAFETY: the caller's promise.
    unsafe { std::slice::from_raw_parts((base + at) as *const u8, want.len()) == want }
}

/// # Safety
/// As [`install`], and the image is build 1.0.2.1's by its hash.
unsafe fn place(base: usize, size: usize) -> Result<(), String> {
    if size < fly::GLOBAL_RVA + fly::WIDE {
        return Err("the image is smaller than expected".into());
    }
    for (at, want) in [(CALL - CALL_BEFORE, &CALL_BYTES[..]), (TARGET, &TARGET_BYTES[..])] {
        // SAFETY: both lie below the camera's copy, inside the image.
        if !unsafe { same(base, at, want) } {
            return Err(format!("other bytes at title+{at:#x}"));
        }
    }
    // SAFETY: both instructions lie below the camera's copy, inside the image.
    let (global, scale) =
        unsafe { (same(base, GLOBAL_LEA, &GLOBAL_LEA_BYTES), same(base, SCALE_READ, &SCALE_READ_BYTES)) };
    if !global {
        tracing::warn!(
            "LARP_BENCH_CAM: other bytes at title+{GLOBAL_LEA:#x}: the title's copy of the camera is never written"
        );
    }
    if !scale {
        tracing::warn!("LARP_BENCH_CAM: other bytes at title+{SCALE_READ:#x}: no `time_scale`");
    }
    // SAFETY: the caller's promise; the five bytes are compared again before they are written.
    unsafe { callhook::redirect_call(base + CALL, base + TARGET, on_camera) }.map_err(|e| e.to_string())?;
    // SAFETY: the caller's image, for where the player is and sits.
    unsafe { crate::vehicle::know_image(base) };
    fly::install_consistent(fly::ConsistentMode::On, if global { base + fly::GLOBAL_RVA } else { 0 });
    SCALE_AT.store(if scale { base + SCALE } else { 0 }, Release);
    fly::set_hooked(true);
    Ok(())
}

/// Before the viewport is given its camera (rdx, 0xB0 bytes on the title's stack), on the title's
/// thread: no lock, no allocation, no log.
unsafe extern "C" fn on_camera(regs: *mut Regs) {
    // The FOV rows change the same call's camera (`fov::install` leaves the hook to this one).
    // SAFETY: the same call's saved registers.
    unsafe { crate::fov::making_viewport(regs) };
    // SAFETY: `callhook`'s saved registers.
    let at = unsafe { (*regs).rdx } as usize;
    if at < 0x1_0000 || (at >> 47) != 0 {
        return;
    }
    // SAFETY: the camera the title just made for the setter, which reads 0xA4 bytes of it.
    let frame = unsafe { &mut *(at as *mut [u8; fly::WIDE]) };
    if fly::consistent() {
        consistent(frame);
    } else {
        fly::on_frame((&mut frame[..0x40]).try_into().expect("0x40 of 0x60"));
    }
    fly::note_rendered(frame);
    write_scale();
}

/// The frame with the title's own copy of the camera, of which only what a flight replaces is stored.
fn consistent(frame: &mut [u8; fly::WIDE]) {
    let at = fly::global_address();
    let mut copy = [0u8; fly::WIDE];
    if at != 0 {
        // SAFETY: `place` compared the instruction that names the address, inside the mapped image.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, copy.as_mut_ptr(), fly::WIDE) };
    }
    if fly::on_frame_consistent(frame, (at != 0).then_some(&mut copy)) {
        // SAFETY: as above; plain stores like the title's own, which writes it anew every frame.
        unsafe {
            std::ptr::copy_nonoverlapping(copy.as_ptr(), at as *mut u8, 0x40);
            std::ptr::copy_nonoverlapping(copy.as_ptr().add(fly::FOV_AT), (at + fly::FOV_AT) as *mut u8, 4);
        }
    }
}

/// Writes the time scale asked for, once, where what stands there is one.
fn write_scale() {
    if SCALE_ASKED.load(Relaxed) == 0 {
        return;
    }
    let (at, asked) = (SCALE_AT.load(Acquire), f32::from_bits(SCALE_ASKED.load(Relaxed)));
    // SAFETY: `place` compared the instruction that reads it, inside the mapped image.
    unsafe {
        if at != 0 && scale_ok((at as *const f32).read_volatile()) {
            (at as *mut f32).write_volatile(asked);
        }
    }
    SCALE_ASKED.store(0, Release);
}

fn scale_ok(v: f32) -> bool {
    v.is_finite() && (0.0..=10.0).contains(&v)
}

/// The title's time scale now: none where its place was not found or holds no scale.
pub(crate) fn time_scale() -> Option<f32> {
    let at = SCALE_AT.load(Acquire);
    // SAFETY: as in `write_scale`.
    (at != 0).then(|| unsafe { (at as *const f32).read_volatile() }).filter(|v| scale_ok(*v))
}

/// Asks for a time scale and waits for the title's thread to have written it.
pub(crate) fn set_time_scale(scale: f64) -> Result<f32, String> {
    if !on() || SCALE_AT.load(Acquire) == 0 {
        return Err("no time scale: start with LARP_BENCH_CAM=1 (build 1.0.2.1)".into());
    }
    if !(SCALES.0..=SCALES.1).contains(&scale) {
        return Err(format!("a time scale is a number from {} to {}", SCALES.0, SCALES.1));
    }
    SCALE_ASKED.store((scale as f32).to_bits(), Release);
    let until = Instant::now() + Duration::from_secs(2);
    while SCALE_ASKED.load(Acquire) != 0 {
        if Instant::now() >= until {
            SCALE_ASKED.store(0, Relaxed);
            return Err("the title handed no camera to its viewport for 2 s".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    time_scale().ok_or_else(|| "the place of the title's time scale holds none".into())
}

/// The bench camera's state in a word.
pub(crate) fn mode() -> &'static str {
    match (fly::flying(), fly::by_keys(), hold::engaged()) {
        (true, true, _) => "freecam",
        (true, false, _) => "camhold",
        (false, _, true) => "angles",
        _ => "off",
    }
}

/// What of a place is given; the rest is the camera's as it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Wanted {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub z: Option<f64>,
    /// Radians.
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    /// Degrees, upright.
    pub fov: Option<f32>,
}

impl Wanted {
    /// The whole pose, what is not given taken from `now`.
    fn pose(self, now: Option<fly::Pose>) -> Result<fly::Pose, String> {
        let pose = match (now, self) {
            (Some(n), w) => fly::Pose {
                x: w.x.unwrap_or(n.x),
                y: w.y.unwrap_or(n.y),
                z: w.z.unwrap_or(n.z),
                yaw: w.yaw.unwrap_or(n.yaw),
                pitch: w.pitch.unwrap_or(n.pitch),
            },
            (None, Wanted { x: Some(x), y: Some(y), z: Some(z), yaw: Some(yaw), pitch: Some(pitch), .. }) => {
                fly::Pose { x, y, z, yaw, pitch }
            }
            _ => {
                return Err(
                    "the title's camera was not seen yet: wait for the world, or give x, y, z, yaw and pitch".into()
                );
            }
        };
        if fly::pack(pose.x, pose.y, pose.z).is_none() || !pose.yaw.is_finite() || !pose.pitch.is_finite() {
            return Err("that place lies outside what the title's camera can say".into());
        }
        Ok(pose)
    }
}

/// Holds the camera at `wanted`, moved by the keys and the mouse or (`by_keys` false) by nothing.
/// What is not given is the flight's own, else the title's camera as it was last seen. A refusal
/// changes nothing.
pub(crate) fn begin(wanted: Wanted, by_keys: bool) -> Result<(), String> {
    if !on() {
        return Err("no bench camera: start with LARP_BENCH_CAM=1 (build 1.0.2.1)".into());
    }
    if wanted.fov.is_some() && !fly::consistent() {
        return Err("a field of view is held only with `consistent` on".into());
    }
    let flying = fly::flying();
    let pose = wanted.pose(if flying { fly::pose() } else { fly::seen().map(|s| s.0) })?;
    let fov = wanted.fov.or_else(|| flying.then(fly::pinned_fov).flatten());
    fly::begin(pose, fov, by_keys);
    // The title's follow camera below stays where it looks.
    if !hold::engaged()
        && let Some((h, p)) = hold::observed().angles
    {
        hold::set_persistent(h, p);
        hold::set_engaged(true);
    }
    tracing::info!(
        "bench camera: {} at ({:.2}, {:.2}, {:.2}), yaw {:.2}, pitch {:.2} degrees, field of view {}",
        mode(),
        pose.x,
        pose.y,
        pose.z,
        pose.yaw.to_degrees(),
        pose.pitch.to_degrees(),
        fly::pinned_fov().map_or("the title's".to_owned(), |f| format!("{f:.2}")),
    );
    Ok(())
}

/// Holds only where the title's follow camera looks (radians; none: as it looks now); it goes on
/// following the player. Ends a flight.
pub(crate) fn hold_angles(yaw: Option<f32>, pitch: Option<f32>) -> Result<(), String> {
    if !on() {
        return Err("no bench camera: start with LARP_BENCH_CAM=1 (build 1.0.2.1)".into());
    }
    let (h, p) = hold::observed().angles.ok_or("the follow camera's angles were not seen yet")?;
    if fly::flying() {
        end();
    }
    let (h, p) = (yaw.unwrap_or(h), pitch.unwrap_or(p));
    hold::set_persistent(h, p);
    hold::set_engaged(true);
    tracing::info!(
        "bench camera: the follow camera looks to yaw {:.2}, pitch {:.2} degrees",
        h.to_degrees(),
        p.to_degrees()
    );
    Ok(())
}

/// The camera is the title's again; a player the flight moved is let down.
pub(crate) fn end() {
    if mode() == "off" {
        return;
    }
    fly::set_flying(false);
    hold::clear();
    hold::set_engaged(false);
    if let Some(line) = follow::on_end() {
        tracing::info!("{line}");
    }
    tracing::info!("bench camera: off, the camera is the title's");
}

/// Takes the flight's keys out of what the title is given, and notes which are held; `blocked`: the
/// settings menu has the input.
pub(crate) fn take_keys<K>(keys: &mut Vec<K>, virtual_key: impl Fn(&K) -> u8, blocked: bool) {
    if !fly::by_keys() || blocked {
        KEYS.store(0, Relaxed);
        return;
    }
    let mut held = 0;
    keys.retain(|k| match FLY_KEYS.iter().find(|f| f.0 == virtual_key(k)) {
        Some((_, bit)) => {
            held |= bit;
            false
        }
        None => true,
    });
    KEYS.store(held, Relaxed);
}

/// Whether a turn of the mouse (radians) is the flight's and not the title's follow camera's.
pub(crate) fn takes_look(dyaw: f32, dpitch: f32) -> bool {
    let ours = fly::by_keys();
    if ours {
        fly::note_look(dyaw, dpitch);
    }
    ours
}

/// The flight keys held as a movement.
fn fly_input(held: u8) -> fly::Input {
    let axis = |plus: u8, minus: u8| f32::from(u8::from(held & plus != 0)) - f32::from(u8::from(held & minus != 0));
    fly::Input { forward: axis(1, 2), strafe: axis(4, 8), up: axis(16, 32), fast: held & 64 != 0 }
}

/// Moves the flight by what the keys and the mouse did in `dt` seconds. With neither the pose stays
/// exactly as it was set.
fn fly_tick(held: u8, dt: f64) {
    let (dyaw, dpitch) = fly::take_look();
    let input = fly_input(held);
    if !fly::by_keys() || !fly::is_move(input, dyaw, dpitch) {
        return;
    }
    if let Some(pose) = fly::pose() {
        fly::move_pose(fly::step(pose, input, dyaw, dpitch, dt, fly::left()));
    }
}

/// Milliseconds since the first call, for the keep-alive's cadence.
fn now_ms() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_millis() as u64
}

/// The bench camera's thread: the flight's keys, the player, the keep-alive and a second's lines.
fn run() {
    let (mut flown, mut slow, mut second) = (Instant::now(), Instant::now(), Instant::now());
    let mut counted: Option<(fly::Tally, bool)> = None;
    loop {
        std::thread::sleep(if fly::by_keys() { FLY_EVERY } else { EVERY });
        let now = Instant::now();
        let dt = now.duration_since(std::mem::replace(&mut flown, now)).as_secs_f64();
        fly_tick(KEYS.load(Relaxed), dt);
        if now.duration_since(slow) < EVERY {
            continue;
        }
        slow = now;
        for line in follow::tick(now) {
            tracing::info!("{line}");
        }
        keep_alive(now);
        if now.duration_since(second) < Duration::from_secs(1) {
            continue;
        }
        second = now;
        let (tally, flying) = (fly::tally(), fly::flying());
        if let Some((before, was)) = counted.replace((tally, flying))
            && fly::consistent()
            && (flying || was)
        {
            let known = fly::global_address() != 0;
            let (pin, closest) = (fly::pinned_fov(), fly::take_min_ped());
            let line = fly::report_line(tally.since(before), known, pin, flying, fly::consistent_mode(), closest);
            tracing::info!("{line}");
        }
        if !crate::vehicle::pose_logged()
            && crate::benchworld::state().is_some_and(|w| w.clock_stands)
            && let Some(line) = crate::benchworld::line()
        {
            tracing::info!("{line}");
        }
    }
}

/// One tick of [`nocine`], its press handed to the port's pad.
fn keep_alive(now: Instant) {
    let (line, press) = nocine::tick(now, |config| nocine::Inputs {
        now_ms: now_ms(),
        on: config.on && ported::is_on(),
        held: config.always || fly::flying() || hold::engaged(),
        player: player_read(),
        title_input: !crate::settings::menu_open() && !menu::is_open(),
        other_input: ported::left().is_some(),
        cinematic: crate::vehicle::playing().then(crate::vehicle::is_cinematic_camera_active),
    });
    if let Some(line) = line {
        tracing::info!("{line}");
    }
    if let Some(press) = press
        && let Err(why) = ported::play(press.steps())
    {
        tracing::warn!("bench camera nocine: not pressed: {why}");
    }
}

#[cfg(test)]
mod tests;
