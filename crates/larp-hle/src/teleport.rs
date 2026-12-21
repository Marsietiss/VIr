//! `LARP_TELEPORT=1` or `LARP_BENCH_CAM=1` (both off by default): the control port's `teleport`
//! (`crate::control`) puts the local player, on foot, at a place of the world, for measuring runs
//! (the floor of a frame, high up where next to nothing is drawn). Build 1.0.2.1 only.
//!
//! The title's own `CPed::Teleport` is called on the title's main thread, at the call its per-frame
//! tick makes (title+0xA811E4), as our older tree's `victory-loader/src/teleport.rs` (GPL-3.0) did
//! for the same build; the addresses and the bytes checked are from there. Every site is compared
//! before the one call is redirected; one difference, another build, or the switch off places
//! nothing. The title does not move a seated player: the port refuses then.
//!
//! A place may be held for some ticks (the player is put there again at each), while the ground below
//! comes in; without a height the title's coarse height map gives one, 3 m above its cell's highest point.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{Acquire, Release}};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use larp_loader::callhook::{self, Regs};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// The main tick, its first call and what that calls.
const TICK: usize = 0x00a8_11e0;
const TICK_CALL: usize = 0x00a8_11e4;
const TICK_TARGET: usize = 0x00a8_1940;
const TICK_BYTES: [u8; 31] = [
    0x48, 0x83, 0xec, 0x28, 0xe8, 0x57, 0x07, 0x00, 0x00, 0xe8, 0x82, 0x00, 0x00, 0x00, 0xe8, 0x0d, 0x00, 0x00, 0x00,
    0xe8, 0xf8, 0x01, 0x00, 0x00, 0xb0, 0x01, 0x48, 0x83, 0xc4, 0x28, 0xc3,
];
/// `FindLocalPlayer() -> CPed*`.
const FIND_LOCAL_PLAYER: usize = 0x04f8_c6a0;
const FIND_LOCAL_PLAYER_BYTES: [u8; 24] = [
    0x8b, 0x15, 0x72, 0x0e, 0x99, 0x01, 0x48, 0x81, 0xfa, 0xff, 0xff, 0x01, 0x00, 0x74, 0x4d, 0x48, 0x8b, 0x0d, 0x62,
    0xa2, 0xc2, 0x05, 0x89, 0xd0,
];
/// `CPed::Teleport(ped, &[x, y, z, 0], heading, 0, 1, 1, 1)`, the heading in radians.
const PED_TELEPORT: usize = 0x01ca_ad90;
const PED_TELEPORT_BYTES: [u8; 24] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0xb8, 0x09, 0x00, 0x00,
    0xc5, 0x78, 0x29, 0xb4, 0x24,
];
/// The player's handle (no player: the low 17 bits set) and the pool of peds.
const PLAYER_HANDLE: usize = 0x0691_d518;
const PED_POOL: usize = 0x0abb_6918;

/// An instruction that names the height map (`lea rcx`), and the map: width and height (`u32`), the
/// bounds (six `f32` at +0x10: the least x, y, z, then the most) and its bytes' address at +0x50.
const HEIGHT_MAP_LEA: usize = 0x00b6_987d;
const HEIGHT_MAP_LEA_BYTES: [u8; 7] = [0x48, 0x8d, 0x0d, 0x4c, 0xc0, 0xb6, 0x06];
const HEIGHT_MAP: usize = 0x076d_58d0;

/// How far from the middle a place may lie, and its least and greatest height (metres).
pub(crate) const FARTHEST: f64 = 130_000.0;
pub(crate) const HEIGHTS: (f64, f64) = (-500.0, 10_000.0);
/// The most ticks a place is held, and those for one farther off than [`FAR`] metres, where the
/// ground is not loaded yet.
pub(crate) const HOLD_MOST: u32 = 600;
pub(crate) const HOLD_FAR: u32 = 45;
pub(crate) const FAR: f32 = 300.0;

/// The image's base once the hook is placed, 0 before; and its size.
static BASE: AtomicUsize = AtomicUsize::new(0);
static SIZE: AtomicUsize = AtomicUsize::new(0);
/// The height map's address once its instruction was compared, 0 before.
static MAP: AtomicUsize = AtomicUsize::new(0);
/// There is an order: a tick looks only then.
static WAITING: AtomicBool = AtomicBool::new(false);
static ASKED: Mutex<Asked> = Mutex::new(Asked { order: None, orders: 0, busy: None, done: None });
static ANSWERED: Condvar = Condvar::new();

/// Where the player is to be put.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Order {
    number: u64,
    to: [f32; 2],
    /// None: from the height map.
    z: Option<f32>,
    /// Radians.
    heading: f32,
    /// Ticks to put it there again after the next one.
    hold: u32,
    answered: bool,
}

/// Where the player was put, or why not.
pub(crate) type Outcome = Result<[f32; 3], &'static str>;

struct Asked {
    /// One at a time: a new order takes the place of the one before.
    order: Option<Order>,
    orders: u64,
    /// The order a tick carries out just now.
    busy: Option<u64>,
    /// The last order carried out, by its number.
    done: Option<(u64, Outcome)>,
}

impl Asked {
    fn ask(&mut self, to: [f32; 2], z: Option<f32>, heading: f32, hold: u32) -> u64 {
        self.orders += 1;
        let number = self.orders;
        self.order = Some(Order { number, to, z, heading, hold: hold.min(HOLD_MOST), answered: false });
        number
    }

    /// What a tick carries out now.
    fn step(&mut self) -> Option<Order> {
        let order = self.order.as_mut()?;
        let now = *order;
        self.busy = Some(now.number);
        order.answered = true;
        if order.hold == 0 {
            self.order = None;
        } else {
            order.hold -= 1;
        }
        Some(now)
    }

    /// The outcome of `now`: a failed one is not held.
    fn carried_out(&mut self, now: Order, outcome: Outcome) {
        self.busy = None;
        if outcome.is_err() && self.order.is_some_and(|o| o.number == now.number) {
            self.order = None;
        }
        if !now.answered {
            self.done = Some((now.number, outcome));
        }
    }

    /// The outcome of order `number`, none while it waits.
    fn outcome(&self, number: u64) -> Option<Outcome> {
        match self.done {
            Some((n, outcome)) if n == number => Some(outcome),
            _ if self.busy == Some(number) || self.order.is_some_and(|o| o.number == number) => None,
            _ => Some(Err("dropped, or another teleport was asked for")),
        }
    }
}

#[repr(C, align(16))]
struct Place([f32; 4]);

fn asked() -> MutexGuard<'static, Asked> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Places the hook if `LARP_TELEPORT` is on and the image (BLAKE3 `blake3_hex`) is build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if !larp_core::switch::on("LARP_TELEPORT") && !crate::benchcam::asked() {
        return;
    }
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::warn!("LARP_TELEPORT: NOTHING CHANGED: for build 1.0.2.1 only");
        return;
    }
    // SAFETY: the caller's image.
    if let Err(why) = unsafe { checks(base, size) } {
        tracing::warn!("LARP_TELEPORT: NOTHING CHANGED: {why}");
        return;
    }
    // SAFETY: the caller's promise; the five bytes are compared again before they are written.
    match unsafe { callhook::redirect_call(base + TICK_CALL, base + TICK_TARGET, on_tick) } {
        Ok(()) => {
            // SAFETY: the caller's image, whose size `checks` compared.
            let lea = unsafe { std::slice::from_raw_parts((base + HEIGHT_MAP_LEA) as *const u8, HEIGHT_MAP_LEA_BYTES.len()) };
            if lea == HEIGHT_MAP_LEA_BYTES {
                MAP.store(base + HEIGHT_MAP, Release);
            } else {
                tracing::warn!("LARP_TELEPORT: other bytes at title+{HEIGHT_MAP_LEA:#x}: no height map, a place needs its `z`");
            }
            SIZE.store(size, Release);
            BASE.store(base, Release);
            tracing::info!("LARP_TELEPORT: CHANGED: the control port's `teleport` moves the player on foot");
        }
        Err(e) => tracing::warn!("LARP_TELEPORT: NOTHING CHANGED: {e}"),
    }
}

/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn checks(base: usize, size: usize) -> Result<(), String> {
    let sites: [(usize, &[u8]); 3] =
        [(TICK, &TICK_BYTES), (FIND_LOCAL_PLAYER, &FIND_LOCAL_PLAYER_BYTES), (PED_TELEPORT, &PED_TELEPORT_BYTES)];
    if size < PED_POOL + 8 {
        return Err("the image is smaller than expected".into());
    }
    for (at, want) in sites {
        // SAFETY: every site lies below `PED_POOL`, inside the image.
        if unsafe { std::slice::from_raw_parts((base + at) as *const u8, want.len()) } != want {
            return Err(format!("other bytes at title+{at:#x}"));
        }
    }
    Ok(())
}

/// Whether the player can be moved: the hook is placed.
pub(crate) fn placed() -> bool {
    BASE.load(Acquire) != 0
}

/// Asks for a place (`heading` in radians) at the title's next tick, held for `hold` ticks more: the
/// order's number. For a caller that looked itself whether the player may be moved.
pub(crate) fn submit(to: [f32; 2], z: Option<f32>, heading: f32, hold: u32) -> u64 {
    let mut a = asked();
    let number = a.ask(to, z, heading, hold);
    WAITING.store(true, Release);
    number
}

/// The number of the order that waits or is held.
pub(crate) fn pending() -> Option<u64> {
    asked().order.map(|o| o.number)
}

/// Drops the order that waits or is held.
pub(crate) fn cancel() {
    asked().order = None;
}

/// What became of an order ([`submit`]); none while it waits.
pub(crate) fn outcome(number: u64) -> Option<Outcome> {
    asked().outcome(number)
}

/// Moves the player to `x`, `y`, `z` (metres; no `z`: above the ground there), facing `heading`
/// (degrees), at the title's next tick, and holds it there for `hold` ticks more (none given:
/// [`HOLD_FAR`] for a far place). The title's own physics has the player from then on.
pub(crate) fn to([x, y]: [f32; 2], z: Option<f32>, heading: f32, hold: Option<u32>) -> Result<([f32; 3], u32), String> {
    if BASE.load(Acquire) == 0 {
        return Err("no teleport: start with LARP_TELEPORT=1 or LARP_BENCH_CAM=1 (build 1.0.2.1)".into());
    }
    let hold = match crate::vehicle::pose() {
        None => return Err("no player in the world, or the title is paused".into()),
        Some(p) if p.in_vehicle => return Err("the player sits in a vehicle: leave it first".into()),
        Some(p) => hold.unwrap_or(if (p.x - x).hypot(p.y - y) > FAR { HOLD_FAR } else { 0 }).min(HOLD_MOST),
    };
    let number = submit([x, y], z, heading.to_radians(), hold);
    let (mut a, _) = ANSWERED
        .wait_timeout_while(asked(), Duration::from_secs(4), |a| a.outcome(number).is_none())
        .unwrap_or_else(|e| e.into_inner());
    match a.outcome(number) {
        Some(done) => done.map(|at| (at, hold)).map_err(str::to_owned),
        None => {
            a.order = None;
            Err("the title's main tick did not come in 4 s".into())
        }
    }
}

/// At the title's main tick, on its main thread.
unsafe extern "C" fn on_tick(_: *mut Regs) {
    if !WAITING.load(Acquire) {
        return;
    }
    let now = {
        let mut a = asked();
        let now = a.step();
        WAITING.store(a.order.is_some(), Release);
        now
    };
    let Some(now) = now else { return };
    // SAFETY: the title's main thread, inside its tick; `install` checked the functions and the map.
    let outcome = unsafe { carry_out(BASE.load(Acquire), SIZE.load(Acquire), MAP.load(Acquire), now) };
    asked().carried_out(now, outcome);
    ANSWERED.notify_all();
}

/// # Safety
/// As [`teleport`]; `map` is the title's height map, or 0.
unsafe fn carry_out(base: usize, size: usize, map: usize, now: Order) -> Outcome {
    let [x, y] = now.to;
    let z = match now.z {
        Some(z) => z,
        // SAFETY: the caller's.
        None => unsafe { ground(map, x, y) }.ok_or("no height is known there: give `z`")? + 3.0,
    };
    // SAFETY: the caller's.
    unsafe { teleport(base, size, [x, y, z, now.heading]) }?;
    Ok([x, y, z])
}

/// The height map's height at `x`, `y`: none before the title filled it.
///
/// # Safety
/// `map` is the title's height map, or 0.
unsafe fn ground(map: usize, x: f32, y: f32) -> Option<f32> {
    if map == 0 {
        return None;
    }
    // SAFETY: the caller's; the fields lie in the image, the bytes are read as memory that may be gone.
    unsafe {
        let [w, h] = (map as *const [u32; 2]).read_volatile();
        let bounds = ((map + 0x10) as *const [f32; 6]).read_volatile();
        let bytes = ((map + 0x50) as *const usize).read_volatile();
        let (cell, least, span) = cell_of([w, h], bounds, x, y)?;
        let mut v = [0u8; 1];
        (bytes >= 0x1_0000 && crate::weather::copy(bytes + cell, &mut v)).then(|| least + f32::from(v[0]) / 255.0 * span)
    }
}

/// Which byte of a map of `w` by `h` holds `x`, `y`, the height its 0 stands for and the metres of its 255.
fn cell_of([w, h]: [u32; 2], bounds: [f32; 6], x: f32, y: f32) -> Option<(usize, f32, f32)> {
    let [x0, y0, z0, x1, y1, z1] = bounds;
    let good = (1..=4096).contains(&w) && (1..=4096).contains(&h) && bounds.iter().all(|b| b.is_finite());
    if !good || x1 <= x0 || y1 <= y0 || z1 <= z0 || !x.is_finite() || !y.is_finite() {
        return None;
    }
    let at = |v: f32, least: f32, most: f32, n: u32| (((v - least) / (most - least) * n as f32).floor().max(0.0) as usize).min(n as usize - 1);
    Some((at(y, y0, y1, h) * w as usize + at(x, x0, x1, w), z0, z1 - z0))
}

/// # Safety
/// On the title's main thread, with the image [`checks`] passed at `base`.
unsafe fn teleport(base: usize, size: usize, [x, y, z, heading]: [f32; 4]) -> Result<(), &'static str> {
    // SAFETY: both lie in the image.
    let (handle, pool) =
        unsafe { (((base + PLAYER_HANDLE) as *const u32).read_volatile(), ((base + PED_POOL) as *const usize).read_volatile()) };
    if handle & 0x1_ffff == 0x1_ffff || pool < 0x1_0000 {
        return Err("no local player yet");
    }
    // SAFETY: the function's first bytes were compared; it takes nothing.
    let ped = unsafe {
        let find: unsafe extern "C" fn() -> *mut u8 = std::mem::transmute(base + FIND_LOCAL_PLAYER);
        find()
    };
    if (ped as usize) < 0x1_0000 {
        return Err("the title names no local player");
    }
    // SAFETY: a live ped begins with its table of functions.
    let table = unsafe { ped.cast::<usize>().read() };
    if !(base..base + size).contains(&table) {
        return Err("what the title names as the player is no ped");
    }
    let place = Place([x, y, z, 0.0]);
    // SAFETY: the function's first bytes were compared; the place is aligned and outlives the call.
    unsafe {
        let go: unsafe extern "C" fn(*mut u8, *const [f32; 4], f32, u8, u8, u8, u8) =
            std::mem::transmute(base + PED_TELEPORT);
        go(ped, &raw const place.0, heading, 0, 1, 1, 1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tick's first call is the one that is redirected.
    #[test]
    fn the_hooked_call_is_the_ticks_first() {
        assert!(callhook::is_call_to(&TICK_BYTES[TICK_CALL - TICK..], TICK_CALL, TICK_TARGET));
        assert!(!callhook::is_call_to(&TICK_BYTES, TICK, TICK_TARGET));
    }

    #[test]
    fn without_the_hook_nothing_is_asked() {
        assert!(to([0.0, 0.0], Some(10_000.0), 0.0, None).unwrap_err().contains("LARP_TELEPORT=1"));
        assert!(!WAITING.load(Acquire) && !placed() && pending().is_none());
    }

    /// An order is carried out once and then at each tick it is held; only the first one answers.
    #[test]
    fn an_order_is_held_and_answered_once() {
        let mut a = Asked { order: None, orders: 0, busy: None, done: None };
        assert!(a.step().is_none(), "nothing asked");
        let n = a.ask([1.0, 2.0], None, 0.5, 2);
        assert_eq!(a.outcome(n), None);
        for tick in 0..3 {
            let now = a.step().expect("held");
            assert_eq!(a.outcome(n), (tick > 0).then_some(Ok([1.0, 2.0, 0.0])), "being carried out");
            assert_eq!((now.number, now.to, now.answered), (n, [1.0, 2.0], tick > 0));
            a.carried_out(now, Ok([1.0, 2.0, tick as f32]));
        }
        assert!(a.step().is_none() && a.order.is_none(), "let go after two more");
        assert_eq!(a.outcome(n), Some(Ok([1.0, 2.0, 0.0])), "the first tick's");
        // One that fails is not held.
        let n = a.ask([1.0, 2.0], None, 0.5, HOLD_MOST + 1);
        let now = a.step().expect("asked");
        assert_eq!(now.hold, HOLD_MOST);
        a.carried_out(now, Err("no"));
        assert!(a.order.is_none() && a.outcome(n) == Some(Err("no")));
    }

    /// A newer order takes the place of one that waits: the older one's caller is told, and the
    /// older one's end does not drop the newer.
    #[test]
    fn a_newer_order_replaces_the_older() {
        let mut a = Asked { order: None, orders: 0, busy: None, done: None };
        let old = a.ask([0.0, 0.0], Some(1.0), 0.0, 5);
        let now = a.step().expect("the old one");
        let new = a.ask([9.0, 9.0], Some(1.0), 0.0, 0);
        a.carried_out(now, Err("no player"));
        assert_eq!(a.outcome(old), Some(Err("no player")));
        assert_eq!(a.step().map(|o| o.number), Some(new));
        let mut b = Asked { order: None, orders: 0, busy: None, done: None };
        let old = b.ask([0.0, 0.0], Some(1.0), 0.0, 5);
        b.ask([9.0, 9.0], Some(1.0), 0.0, 0);
        assert!(matches!(b.outcome(old), Some(Err(_))), "never waited for");
    }

    /// The map's cell and height, and the instruction that names the map.
    #[test]
    fn a_height_is_the_cells() {
        let bounds = [0.0, 0.0, -100.0, 100.0, 100.0, 155.0];
        assert_eq!(cell_of([2, 2], bounds, 10.0, 10.0), Some((0, -100.0, 255.0)));
        assert_eq!(cell_of([2, 2], bounds, 10.0, 75.0).map(|c| c.0), Some(2));
        assert_eq!(cell_of([2, 2], bounds, 1e9, -1e9).map(|c| c.0), Some(1), "kept on the map");
        assert_eq!(cell_of([0, 2], bounds, 0.0, 0.0), None);
        assert_eq!(cell_of([2, 2], [0.0; 6], 0.0, 0.0), None);
        assert_eq!(cell_of([2, 2], bounds, f32::NAN, 0.0), None);
        let b = HEIGHT_MAP_LEA_BYTES;
        assert_eq!(HEIGHT_MAP_LEA + 7 + i32::from_le_bytes([b[3], b[4], b[5], b[6]]) as usize, HEIGHT_MAP);
    }

    /// The map as the title keeps it, made here.
    #[test]
    #[cfg(windows)]
    fn a_height_is_read_from_the_map() {
        let cells = [0u8, 128, 255, 64];
        let mut map = [0u64; 0x58 / 8];
        map[0] = 2 | 2 << 32;
        for (i, v) in [0.0f32, 0.0, -100.0, 100.0, 100.0, 155.0].iter().enumerate() {
            map[2 + i / 2] |= u64::from(v.to_bits()) << (32 * (i % 2));
        }
        let at = map.as_ptr() as usize;
        // SAFETY: a map of ours.
        assert_eq!(unsafe { ground(at, 10.0, 75.0) }, None, "not filled yet");
        map[0x50 / 8] = cells.as_ptr() as u64;
        let at = map.as_ptr() as usize;
        // SAFETY: as above.
        assert_eq!(unsafe { (ground(at, 10.0, 75.0), ground(at, 10.0, 10.0), ground(0, 10.0, 10.0)) }, (Some(155.0), Some(-100.0), None));
    }

    #[test]
    fn a_small_image_is_refused() {
        let image = [0u8; 64];
        // SAFETY: only the size is looked at.
        assert!(unsafe { checks(image.as_ptr() as usize, image.len()) }.is_err());
    }
}
