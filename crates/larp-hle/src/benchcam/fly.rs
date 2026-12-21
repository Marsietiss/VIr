//! The free camera's state, shared by the hook on the title's thread (`super::on_camera_frame`) and
//! the control port, and the plain sums both use. Ported from our older tree
//! (`victory-core/src/freecam.rs`, GPL-3.0), where it flew for the same build.
//!
//! The title hands its viewport the frame's camera once a frame (title+0x874E80). Of that camera:
//! `+0x00` right, `+0x10` forward, `+0x20` up (`f32` x, y, z, 0) and `+0x30` the position: `f32`
//! x, y, z and two `i16`, the 32 m cells of x and y (world x = cell * 32 + x). World Z is up; yaw 0
//! looks along +Y and grows counter-clockwise seen from above:
//! `forward = (-sin yaw cos pitch, cos yaw cos pitch, sin pitch)`, up = right x forward. The
//! handedness is read off the title's own camera while no flight is on.
//!
//! The pose is a seqlock of atomics: the hook takes no lock, allocates nothing and logs nothing.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

/// The cell size of the packed position (metres).
pub const CELL: f64 = 32.0;
/// Pitch limit (radians, just under 90 degrees): the rows stay well defined.
pub const PITCH_LIMIT: f32 = 89.0 * std::f32::consts::PI / 180.0;
/// Base flight speed, m/s.
pub const SPEED: f64 = 12.0;
/// The Shift factor.
pub const FAST: f64 = 4.0;
/// The longest time step one movement tick integrates (a stalled timer does
/// not throw the camera kilometres away).
pub const MAX_DT: f64 = 0.1;

/// The packed position at frame `+0x30`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Packed {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub cell_x: i16,
    pub cell_y: i16,
}

impl Packed {
    /// The 16 bytes as they sit at frame `+0x30`.
    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&self.x.to_le_bytes());
        b[4..8].copy_from_slice(&self.y.to_le_bytes());
        b[8..12].copy_from_slice(&self.z.to_le_bytes());
        b[12..14].copy_from_slice(&self.cell_x.to_le_bytes());
        b[14..16].copy_from_slice(&self.cell_y.to_le_bytes());
        b
    }

    /// From the 16 bytes at frame `+0x30`.
    pub fn from_bytes(b: &[u8; 16]) -> Packed {
        let f = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        Packed {
            x: f(0),
            y: f(4),
            z: f(8),
            cell_x: i16::from_le_bytes([b[12], b[13]]),
            cell_y: i16::from_le_bytes([b[14], b[15]]),
        }
    }
}

/// One axis: `(cell, local)` with `cell = round(v / 32)`, so `|local| <= 16`.
fn pack_axis(v: f64) -> Option<(i16, f32)> {
    if !v.is_finite() {
        return None;
    }
    let c = (v / CELL).round();
    if c < f64::from(i16::MIN) || c > f64::from(i16::MAX) {
        return None;
    }
    Some((c as i16, (v - c * CELL) as f32))
}

/// World position to the packed form (`None`: not finite, or beyond the
/// i16 cell range, about +-1048 km).
pub fn pack(x: f64, y: f64, z: f64) -> Option<Packed> {
    let (cell_x, lx) = pack_axis(x)?;
    let (cell_y, ly) = pack_axis(y)?;
    if !z.is_finite() || z.abs() > 1.0e6 {
        return None;
    }
    Some(Packed { x: lx, y: ly, z: z as f32, cell_x, cell_y })
}

/// The packed form to world position (any cell/local pair that sums right).
pub fn unpack(p: Packed) -> (f64, f64, f64) {
    (
        f64::from(p.cell_x) * CELL + f64::from(p.x),
        f64::from(p.cell_y) * CELL + f64::from(p.y),
        f64::from(p.z),
    )
}

/// The three rows (right, forward, up; w = 0) for `yaw`/`pitch`, roll 0.
/// `left_handed`: the right row is negated (see the module text).
pub fn rows(yaw: f32, pitch: f32, left_handed: bool) -> [[f32; 4]; 3] {
    let p = pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
    let (sh, ch) = yaw.sin_cos();
    let (sp, cp) = p.sin_cos();
    let s = if left_handed { -1.0 } else { 1.0 };
    [[s * ch, s * sh, 0.0, 0.0], [-sh * cp, ch * cp, sp, 0.0], [sh * sp, -ch * sp, cp, 0.0]]
}

/// Yaw and pitch of a forward row (inverse of [`rows`]' forward).
pub fn angles(forward: [f32; 3]) -> Option<(f32, f32)> {
    let [fx, fy, fz] = forward;
    let len = (fx * fx + fy * fy + fz * fz).sqrt();
    if !len.is_finite() || len < 1.0e-3 {
        return None;
    }
    let pitch = (fz / len).clamp(-1.0, 1.0).asin();
    let yaw = if fx.abs() + fy.abs() < 1.0e-6 { 0.0 } else { (-fx).atan2(fy) };
    Some((yaw, pitch))
}

/// Whether rows are left-handed: `(right x forward) . up < 0`.
pub fn left_handed(right: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> bool {
    let [a, b, c] = right;
    let [d, e, f] = forward;
    let cross = [b * f - c * e, c * d - a * f, a * e - b * d];
    cross[0] * up[0] + cross[1] * up[1] + cross[2] * up[2] < 0.0
}

/// A pose: world position (metres), yaw and pitch (radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f32,
    pub pitch: f32,
}

/// The keys of one movement tick: each -1, 0 or 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Input {
    /// W (+1) / S (-1).
    pub forward: f32,
    /// D (+1) / A (-1).
    pub strafe: f32,
    /// Space (+1) / Ctrl (-1).
    pub up: f32,
    /// Shift.
    pub fast: bool,
}

/// One movement tick: the look deltas (`dyaw`, `dpitch`, radians, already
/// in the yaw/pitch convention) turn the pose, then the keys move it for
/// `dt` seconds (clamped to [`MAX_DT`]) along the new view: forward along
/// the forward row (pitch included), strafe along the right row as written
/// (`left_handed` as in [`rows`]), up along world Z.
pub fn step(pose: Pose, input: Input, dyaw: f32, dpitch: f32, dt: f64, left_handed: bool) -> Pose {
    let mut yaw = pose.yaw + if dyaw.is_finite() { dyaw } else { 0.0 };
    yaw = wrap(yaw);
    let pitch = (pose.pitch + if dpitch.is_finite() { dpitch } else { 0.0 }).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    let dt = if dt.is_finite() { dt.clamp(0.0, MAX_DT) } else { 0.0 };
    let speed = SPEED * if input.fast { FAST } else { 1.0 } * dt;
    let [r, f, _] = rows(yaw, pitch, left_handed);
    let (a, b, c) = (f64::from(input.forward), f64::from(input.strafe), f64::from(input.up));
    Pose {
        x: pose.x + speed * (a * f64::from(f[0]) + b * f64::from(r[0])),
        y: pose.y + speed * (a * f64::from(f[1]) + b * f64::from(r[1])),
        z: pose.z + speed * (a * f64::from(f[2]) + c),
        yaw,
        pitch,
    }
}

/// An angle to -pi..=pi.
pub fn wrap(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    if !a.is_finite() {
        return 0.0;
    }
    let mut v = a % TAU;
    if v > PI {
        v -= TAU;
    } else if v < -PI {
        v += TAU;
    }
    v
}

/// Writes a frame's rows and position (the 0x40 bytes) for `pose`.
/// `None`: the position cannot be packed (the frame is left alone).
pub fn frame_bytes(pose: Pose, left_handed: bool) -> Option<[u8; 0x40]> {
    let packed = pack(pose.x, pose.y, pose.z)?;
    let rows = rows(pose.yaw, pose.pitch, left_handed);
    let mut out = [0u8; 0x40];
    for (i, row) in rows.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            out[i * 16 + j * 4..i * 16 + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out[0x30..0x40].copy_from_slice(&packed.to_bytes());
    Some(out)
}

/// What the hook reads from the title's frame: pose and handedness.
pub fn read_frame(b: &[u8; 0x40]) -> Option<(Pose, bool)> {
    let f = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let right = [f(0x00), f(0x04), f(0x08)];
    let forward = [f(0x10), f(0x14), f(0x18)];
    let up = [f(0x20), f(0x24), f(0x28)];
    let mut pos = [0u8; 16];
    pos.copy_from_slice(&b[0x30..0x40]);
    let (x, y, z) = unpack(Packed::from_bytes(&pos));
    let (yaw, pitch) = angles(forward)?;
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return None;
    }
    Some((Pose { x, y, z, yaw, pitch }, left_handed(right, forward, up)))
}

// ---- shared state ----

/// A seqlock over a [`Pose`] (+ a flag). All fields are atomics, so a torn
/// read is detected and retried, never undefined.
struct PoseCell {
    seq: AtomicU64,
    x: AtomicU64,
    y: AtomicU64,
    z: AtomicU64,
    yaw: AtomicU32,
    pitch: AtomicU32,
    flag: AtomicBool,
}

impl PoseCell {
    const fn new() -> PoseCell {
        PoseCell {
            seq: AtomicU64::new(0),
            x: AtomicU64::new(0),
            y: AtomicU64::new(0),
            z: AtomicU64::new(0),
            yaw: AtomicU32::new(0),
            pitch: AtomicU32::new(0),
            flag: AtomicBool::new(false),
        }
    }

    /// Writes (any number of writers: the sequence's CAS from even to odd
    /// serialises them). The sequence is 0 until the first write.
    fn write(&self, p: Pose, flag: bool) {
        let mut s = self.seq.load(Ordering::Relaxed);
        loop {
            if s & 1 == 1 {
                std::hint::spin_loop();
                s = self.seq.load(Ordering::Relaxed);
                continue;
            }
            match self.seq.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => break,
                Err(now) => s = now,
            }
        }
        fence(Ordering::Release);
        self.x.store(p.x.to_bits(), Ordering::Relaxed);
        self.y.store(p.y.to_bits(), Ordering::Relaxed);
        self.z.store(p.z.to_bits(), Ordering::Relaxed);
        self.yaw.store(p.yaw.to_bits(), Ordering::Relaxed);
        self.pitch.store(p.pitch.to_bits(), Ordering::Relaxed);
        self.flag.store(flag, Ordering::Relaxed);
        self.seq.store(s + 2, Ordering::Release);
    }

    /// Reads; `None` before the first write or when a writer kept it busy for
    /// every try (the caller then leaves the frame alone this once).
    fn read(&self) -> Option<(Pose, bool, u64)> {
        for _ in 0..64 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 {
                return None;
            }
            if s1 & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let p = Pose {
                x: f64::from_bits(self.x.load(Ordering::Relaxed)),
                y: f64::from_bits(self.y.load(Ordering::Relaxed)),
                z: f64::from_bits(self.z.load(Ordering::Relaxed)),
                yaw: f32::from_bits(self.yaw.load(Ordering::Relaxed)),
                pitch: f32::from_bits(self.pitch.load(Ordering::Relaxed)),
            };
            let flag = self.flag.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                return Some((p, flag, s1 / 2));
            }
        }
        None
    }
}

/// Flights started ([`begin`]): a run that set a pose sees by it that another was started.
static SET_SEQ: AtomicU64 = AtomicU64::new(0);
/// Pose changes made by input (keys, mouse) since the last [`begin`]: 0 = the
/// pose is exactly the one that was set.
static MOVES: AtomicU64 = AtomicU64::new(0);
/// Flight was on at some time since the process started (sticky).
static SEEN_FLY: AtomicBool = AtomicBool::new(false);
/// The hook is installed (byte checks passed).
static HOOKED: AtomicBool = AtomicBool::new(false);
/// Flight on: the hook overwrites the frame.
static FLYING: AtomicBool = AtomicBool::new(false);
/// The keys and the mouse move the flight.
static BY_KEYS: AtomicBool = AtomicBool::new(false);
/// What the viewport was handed at its last push, the title's camera or ours, and the field of view.
static RENDERED: PoseCell = PoseCell::new();
static RENDERED_FOV: AtomicU32 = AtomicU32::new(0);
/// The flight pose (flag unused).
static POSE: PoseCell = PoseCell::new();
/// The title's own frame as the hook last saw it while flight was off
/// (flag = left-handed).
static SEEN: PoseCell = PoseCell::new();
/// Hook calls (the positive control: grows when the hook executes) and
/// frames it overwrote.
static CALLS: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
/// The handedness used for writing (from the last seen frame).
static LEFT: AtomicBool = AtomicBool::new(false);
/// Mouse look deltas for the flight (f32 bits), added by the look hook,
/// taken by the movement tick.
static LOOK_YAW: AtomicU32 = AtomicU32::new(0);
static LOOK_PITCH: AtomicU32 = AtomicU32::new(0);

/// The hook is placed.
pub fn set_hooked(on: bool) {
    HOOKED.store(on, Ordering::Release);
}

/// Whether the camera-frame hook is installed.
pub fn hooked() -> bool {
    HOOKED.load(Ordering::Acquire)
}

/// Flight on or off. On needs a pose ([`set_pose`] first).
pub fn set_flying(on: bool) {
    if on {
        SEEN_FLY.store(true, Ordering::Release);
    }
    FLYING.store(on, Ordering::Release);
    LOOK_YAW.store(0, Ordering::Relaxed);
    LOOK_PITCH.store(0, Ordering::Relaxed);
}

/// Whether flight is on.
pub fn flying() -> bool {
    FLYING.load(Ordering::Acquire)
}

/// Sets the flight pose (pitch clamped, yaw wrapped).
pub fn set_pose(p: Pose) {
    let p = Pose { yaw: wrap(p.yaw), pitch: p.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT), ..p };
    POSE.write(p, false);
}

/// Starts flight at `p`: the pose, the move count back to zero, one more start, then flight on.
/// `fov`: the field of view to hold, else the title's last seen. `by_keys`: the keys and the mouse
/// move it. Every start goes through here.
pub fn begin(p: Pose, fov: Option<f32>, by_keys: bool) {
    set_pose(p);
    MOVES.store(0, Ordering::Release);
    SET_SEQ.fetch_add(1, Ordering::AcqRel);
    ASKED_FOV.store(fov.filter(|f| fov_ok(*f)).map_or(0, f32::to_bits), Ordering::Release);
    BY_KEYS.store(by_keys, Ordering::Release);
    begin_consistent();
    set_flying(true);
}

/// Whether the keys and the mouse move this flight.
pub fn by_keys() -> bool {
    flying() && BY_KEYS.load(Ordering::Acquire)
}

/// Whether one movement tick changes the pose at all: a key held or a look
/// delta. A tick with neither must not touch the pose (the pose a run set is
/// held exactly, not re-integrated every tick).
pub fn is_move(input: Input, dyaw: f32, dpitch: f32) -> bool {
    input.forward != 0.0
        || input.strafe != 0.0
        || input.up != 0.0
        || (dyaw.is_finite() && dyaw != 0.0)
        || (dpitch.is_finite() && dpitch != 0.0)
}

/// The pose after an input move (keys / mouse): sets it and counts the move.
pub fn move_pose(p: Pose) {
    set_pose(p);
    MOVES.fetch_add(1, Ordering::AcqRel);
}

/// `(fly_seen_since_start, moves since the last start, starts)`.
pub fn observed_fly() -> (bool, u64, u64) {
    (SEEN_FLY.load(Ordering::Acquire), MOVES.load(Ordering::Acquire), SET_SEQ.load(Ordering::Acquire))
}

/// The flight pose, once set.
pub fn pose() -> Option<Pose> {
    POSE.read().map(|(p, _, _)| p)
}

/// The title's own pose as the hook last saw it, its handedness and how
/// many frames were seen (`None`: no frame seen: no observation, not a
/// camera at the origin).
pub fn seen() -> Option<(Pose, bool, u64)> {
    SEEN.read()
}

/// Notes what the viewport is handed (the hook, after its work).
pub fn note_rendered(frame: &[u8; WIDE]) {
    let head: &[u8; 0x40] = (&frame[..0x40]).try_into().expect("0x40 of 0x60");
    if let Some((p, lh)) = read_frame(head) {
        RENDERED_FOV.store(read_fov(frame).to_bits(), Ordering::Relaxed);
        RENDERED.write(p, lh);
    }
}

/// The camera the viewport was handed last, its field of view and how many there were
/// (none: the hook saw no frame, which is no still camera).
pub fn rendered() -> Option<(Pose, f32, u64)> {
    RENDERED.read().map(|(p, _, n)| (p, f32::from_bits(RENDERED_FOV.load(Ordering::Relaxed)), n))
}

/// The handedness flight writes with.
pub fn left() -> bool {
    LEFT.load(Ordering::Relaxed)
}

/// Hook calls and frames written since start.
pub fn counts() -> (u64, u64) {
    (CALLS.load(Ordering::Relaxed), WRITTEN.load(Ordering::Relaxed))
}

fn add_f32(cell: &AtomicU32, d: f32) {
    let _ = cell.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some((f32::from_bits(b) + d).to_bits()));
}

/// The look hook's mouse deltas while flying (yaw/pitch convention).
pub fn note_look(dyaw: f32, dpitch: f32) {
    if dyaw.is_finite() && dyaw != 0.0 {
        add_f32(&LOOK_YAW, dyaw);
    }
    if dpitch.is_finite() && dpitch != 0.0 {
        add_f32(&LOOK_PITCH, dpitch);
    }
}

/// Takes the look deltas gathered since the last take.
pub fn take_look() -> (f32, f32) {
    (f32::from_bits(LOOK_YAW.swap(0, Ordering::Relaxed)), f32::from_bits(LOOK_PITCH.swap(0, Ordering::Relaxed)))
}

/// The hook, once per frame, title thread: with flight off, publish the
/// title's frame and leave it alone; on, overwrite it with the flight pose.
/// No locks, no allocation, no logging.
pub fn on_frame(frame: &mut [u8; 0x40]) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    if !FLYING.load(Ordering::Acquire) {
        if let Some((p, lh)) = read_frame(frame) {
            SEEN.write(p, lh);
            LEFT.store(lh, Ordering::Relaxed);
        }
        return;
    }
    let Some((p, _, _)) = POSE.read() else { return };
    if let Some(bytes) = frame_bytes(p, LEFT.load(Ordering::Relaxed)) {
        *frame = bytes;
        WRITTEN.fetch_add(1, Ordering::Relaxed);
    }
}

// ---- the consistent frame ----
//
// The camera handed to the viewport is a stack copy of a global (title+0xA02CF40, 0xB0 bytes).
// About 25 of the title's functions read that global and never the viewport (culling, hair, foliage),
// so while flying the hook also
// (1) holds the field of view the flight was started with (`+0x50`, vertical, degrees): a cinematic
//     camera's zoom no longer shows, and
// (2) writes our rows, position and field of view into the global; the title writes it anew every
//     frame, so one we stop writing is the title's again a frame later.
// The black bars of the title's cinematic camera are not in the frame and not held.

/// The bytes of the frame the consistent hook reads and writes: rows and
/// position (0x40), then up to the far plane (`+0x58`).
pub const WIDE: usize = 0x60;
/// Vertical field of view, degrees (f32).
pub const FOV_AT: usize = 0x50;
/// The title's camera global, from the image's base (the tick's `lea rdx` at +0xA81B08 names it).
pub const GLOBAL_RVA: usize = 0x0a02_cf40;

/// A field of view the title could mean (degrees).
pub fn fov_ok(f: f32) -> bool {
    f.is_finite() && f > 1.0 && f < 170.0
}

/// The FOV at frame `+0x50`.
pub fn read_fov(b: &[u8; WIDE]) -> f32 {
    f32::from_le_bytes([b[FOV_AT], b[FOV_AT + 1], b[FOV_AT + 2], b[FOV_AT + 3]])
}

/// What one consistent hook call did while flying.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Did {
    /// The global still held what we wrote at the previous push (the title
    /// did not write it in between: every reader in between saw ours).
    pub kept: bool,
    /// The global held something else (the title wrote it since; readers
    /// between its write and this push saw the title's camera).
    pub rewrote: bool,
    /// The title's FOV differed from the pin and the pin was written.
    pub fov_replaced: bool,
    /// Rows, position and FOV were written into the global.
    pub wrote_global: bool,
}

/// The pure part of the consistent hook, flying: `ours` = rows + position
/// for the flight pose; `pin` = the FOV to hold (`None`: the title's stays);
/// `last` = what was written into the global at the previous push (`None`:
/// first push of this flight). Writes the frame; then the global, if known.
pub fn consistent_frame(
    frame: &mut [u8; WIDE],
    global: Option<&mut [u8; WIDE]>,
    ours: &[u8; 0x40],
    pin: Option<f32>,
    last: Option<&[u8; 0x40]>,
) -> Did {
    let mut did = Did::default();
    frame[..0x40].copy_from_slice(ours);
    if let Some(fov) = pin.filter(|f| fov_ok(*f)) {
        if read_fov(frame).to_bits() != fov.to_bits() {
            did.fov_replaced = true;
            frame[FOV_AT..FOV_AT + 4].copy_from_slice(&fov.to_le_bytes());
        }
    }
    if let Some(g) = global {
        if let Some(last) = last {
            if g[..0x40] == last[..] {
                did.kept = true;
            } else {
                did.rewrote = true;
            }
        }
        g[..0x40].copy_from_slice(&frame[..0x40]);
        g[FOV_AT..FOV_AT + 4].copy_from_slice(&frame[FOV_AT..FOV_AT + 4]);
        did.wrote_global = true;
    }
    did
}

/// The live mode (0 off, 1 on, 2 near-guard; the launch value, then the port). 0 = the old hook path, which never touches the global.
static MODE: AtomicU8 = AtomicU8::new(0);
/// The global's address once its reference was checked (0: not: the
/// global is never written). Known with the mode off too: that is what lets a
/// live switch turn the frame on later (reading it changes nothing).
static GLOBAL: AtomicUsize = AtomicUsize::new(0);
/// The title's FOV as last seen with flight off (f32 bits; 0 = none).
static SEEN_FOV: AtomicU32 = AtomicU32::new(0);
/// The FOV held while flying (f32 bits; 0 = none), taken at [`begin`].
static PIN_FOV: AtomicU32 = AtomicU32::new(0);
/// The field of view the flight was asked to hold (f32 bits; 0 = none).
static ASKED_FOV: AtomicU32 = AtomicU32::new(0);
/// What was written into the global at the last push (only the hook, on the
/// title thread, touches it; atomics so no `unsafe` is needed).
static LAST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static LAST_VALID: AtomicBool = AtomicBool::new(false);

/// Counters of the consistent hook (cumulative; the reporter takes deltas).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Hook calls with the switch on (any flight state): the positive control.
    pub calls: u64,
    /// Of those, flying.
    pub flying: u64,
    /// Global writes, and at the next push: still ours / rewritten by the title.
    pub global_writes: u64,
    pub kept: u64,
    pub rewrote: u64,
    /// Frames the title's FOV was replaced by the pin.
    pub fov_replaced: u64,
    /// Flying frames without a pin (no FOV seen before the flight).
    pub no_pin: u64,
    /// Flying frames with the player's position known / unknown, and of the
    /// known ones those with the freecam closer than [`WATCH_M`].
    pub ped_known: u64,
    pub ped_unknown: u64,
    pub ped_within: u64,
    /// Flying frames whose global write the near guard skipped.
    pub guarded: u64,
    /// Flying frames on which the title's own camera was seen in the hook (before ours
    /// replaced it) / was not (the first frame, or the title did not rewrite the global).
    pub title_seen: u64,
    pub title_missed: u64,
}

static T_CALLS: AtomicU64 = AtomicU64::new(0);
static T_FLYING: AtomicU64 = AtomicU64::new(0);
static T_WRITES: AtomicU64 = AtomicU64::new(0);
static T_KEPT: AtomicU64 = AtomicU64::new(0);
static T_REWROTE: AtomicU64 = AtomicU64::new(0);
static T_FOV: AtomicU64 = AtomicU64::new(0);
static T_NO_PIN: AtomicU64 = AtomicU64::new(0);
static T_PED_KNOWN: AtomicU64 = AtomicU64::new(0);
static T_PED_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static T_PED_WITHIN: AtomicU64 = AtomicU64::new(0);
static T_GUARDED: AtomicU64 = AtomicU64::new(0);
static T_TITLE_SEEN: AtomicU64 = AtomicU64::new(0);
static T_TITLE_MISSED: AtomicU64 = AtomicU64::new(0);

/// The consistent frame's mode (the port's `consistent`; on at the start).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsistentMode {
    /// The old hook path: viewport frame only, the global untouched.
    Off,
    /// The frame, the title's camera global and the FOV follow the freecam.
    On,
    /// `On`, but within [`near_m`] of the player the global is left to the
    /// title (the player is not drawn where the global's camera stands within ~3.5 m).
    Near,
}

impl ConsistentMode {
    pub fn name(self) -> &'static str {
        match self {
            ConsistentMode::Off => "off",
            ConsistentMode::On => "on",
            ConsistentMode::Near => "near",
        }
    }

    /// From the port's word.
    pub fn from_name(v: &str) -> Option<ConsistentMode> {
        match v.trim().to_ascii_lowercase().as_str() {
            "off" | "0" => Some(ConsistentMode::Off),
            "on" | "1" => Some(ConsistentMode::On),
            "near" | "2" => Some(ConsistentMode::Near),
            _ => None,
        }
    }

    fn code(self) -> u8 {
        self as u8
    }

    fn from_code(c: u8) -> ConsistentMode {
        match c {
            1 => ConsistentMode::On,
            2 => ConsistentMode::Near,
            _ => ConsistentMode::Off,
        }
    }
}

/// At the install: the launch mode and the global's address (0 = the
/// tick's reference did not check out: the FOV pin only, the global is never
/// written, in any mode).
pub fn install_consistent(mode: ConsistentMode, global: usize) {
    GLOBAL.store(global, Ordering::Release);
    MODE.store(mode.code(), Ordering::Release);
}

/// The mode now.
pub fn consistent_mode() -> ConsistentMode {
    ConsistentMode::from_code(MODE.load(Ordering::Acquire))
}

/// Whether the consistent frame is on (any mode but off).
pub fn consistent() -> bool {
    consistent_mode() != ConsistentMode::Off
}

/// Switches the mode while running (the control port's `consistent`). Refused
/// without the hook. Safe at any moment: the hook reads the mode once per call,
/// the title rewrites the global every frame, so a global we
/// stop writing is the title's again one frame later; the next flight frame
/// starts a new lifetime count.
pub fn set_consistent_mode(m: ConsistentMode) -> Result<ConsistentMode, String> {
    if !hooked() {
        return Err("no camera hook: start with LARP_BENCH_CAM=1 (build 1.0.2.1)".into());
    }
    if m != ConsistentMode::Off {
        pin();
    }
    LAST_VALID.store(false, Ordering::Release);
    NEAR_NOW.store(false, Ordering::Release);
    MODE.store(m.code(), Ordering::Release);
    Ok(m)
}

/// The global's address (0: not verified).
pub fn global_address() -> usize {
    GLOBAL.load(Ordering::Acquire)
}

/// The FOV held while flying (degrees), if any.
pub fn pinned_fov() -> Option<f32> {
    let b = PIN_FOV.load(Ordering::Acquire);
    (b != 0).then(|| f32::from_bits(b))
}

/// The title's FOV last seen with flight off (degrees), if any.
pub fn seen_fov() -> Option<f32> {
    let b = SEEN_FOV.load(Ordering::Acquire);
    (b != 0).then(|| f32::from_bits(b))
}

/// The field of view held: the one asked for, else the title's last seen.
fn pin() {
    let asked = ASKED_FOV.load(Ordering::Acquire);
    PIN_FOV.store(if asked != 0 { asked } else { SEEN_FOV.load(Ordering::Acquire) }, Ordering::Release);
}

/// Called by [`begin`]: a new flight has no
/// previous global write, and no title-camera observation of its own yet.
fn begin_consistent() {
    pin();
    LAST_VALID.store(false, Ordering::Release);
    NEAR_NOW.store(false, Ordering::Release);
    SKIPPED_PREV.store(false, Ordering::Release);
    TITLE_AT_BEGIN.store(TITLE.seq.load(Ordering::Acquire), Ordering::Release);
}

// ---- the near-player experiment and the title's camera under flight ----

/// The ped is "near" when the freecam is closer than this (metres, f32 bits);
/// leaving takes [`NEAR_HYST_M`] more.
static NEAR_M_BITS: AtomicU32 = AtomicU32::new(0x4090_0000); // 4.5
pub const NEAR_DEFAULT_M: f32 = 4.5;
pub const NEAR_HYST_M: f32 = 0.5;
/// The distance the diagnostic counts as "the player vanishes" (measured from
/// the 142523 recording: not drawn closer than about 3.5 m; drawn beyond 4 m).
pub const WATCH_M: f32 = 3.5;
/// The near state (hysteresis memory).
static NEAR_NOW: AtomicBool = AtomicBool::new(false);
/// The previous flying call left the global to the title (near guard).
static SKIPPED_PREV: AtomicBool = AtomicBool::new(false);
/// The closest the freecam came to the player since the last take (f32 bits;
/// 0 = none).
static MIN_PED_BITS: AtomicU32 = AtomicU32::new(0);
/// The title's own camera as the hook saw it while flying (flag = left-handed), and the writes of it
/// when this flight began.
static TITLE: PoseCell = PoseCell::new();
static TITLE_AT_BEGIN: AtomicU64 = AtomicU64::new(0);

/// The player's position as the title tick last saw it (`None`: not known).
fn ped_now() -> Option<(f32, f32, f32)> {
    #[cfg(test)]
    if let Some(forced) = *PED_FORCED.lock().unwrap_or_else(|e| e.into_inner()) {
        return forced;
    }
    crate::vehicle::pose().map(|p| (p.x, p.y, p.z))
}

/// Tests fix the player's position here (`Some(None)`: unknown); the real
/// position is shared with the teleport tests, which set it too.
#[cfg(test)]
static PED_FORCED: std::sync::Mutex<Option<Option<(f32, f32, f32)>>> = std::sync::Mutex::new(None);

/// Sets the near distance (metres; kept within 0.5..=50).
pub fn set_near_m(m: f32) {
    let m = if m.is_finite() { m.clamp(0.5, 50.0) } else { NEAR_DEFAULT_M };
    NEAR_M_BITS.store(m.to_bits(), Ordering::Relaxed);
}

/// The near distance now.
pub fn near_m() -> f32 {
    f32::from_bits(NEAR_M_BITS.load(Ordering::Relaxed))
}

/// 3D distance from the flight pose to the player, metres.
pub fn ped_distance(p: Pose, ped: (f32, f32, f32)) -> f32 {
    let (dx, dy, dz) = (p.x - f64::from(ped.0), p.y - f64::from(ped.1), p.z - f64::from(ped.2));
    (dx * dx + dy * dy + dz * dz).sqrt() as f32
}

/// The near state after a frame at distance `d` (`was`: before): enter below
/// `near`, leave above `near + NEAR_HYST_M`.
pub fn near_state(was: bool, d: f32, near: f32) -> bool {
    if was { d <= near + NEAR_HYST_M } else { d < near }
}

/// Notes the closest approach (min over the frames since the last take).
fn note_min_ped(d: f32) {
    let _ = MIN_PED_BITS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| {
        (b == 0 || d < f32::from_bits(b)).then(|| d.max(f32::MIN_POSITIVE).to_bits())
    });
}

/// The closest approach to the player since the last call (metres), if the
/// player's position was known on any flying frame; resets it.
pub fn take_min_ped() -> Option<f32> {
    let b = MIN_PED_BITS.swap(0, Ordering::Relaxed);
    (b != 0).then(|| f32::from_bits(b))
}

/// Whether the hook's frame was the TITLE's own camera (not ours from the last
/// push). `address_known`: the global is written at all; `last_ok`: the global
/// holds what we wrote at the previous push; `same_as_last`: the frame's rows and
/// position equal that write; `skipped_prev`: the previous flying call left the
/// global to the title. Unknown address: the title's, always. Else compared with
/// our last write; with no last write only a call right after a skipped write
/// counts. Anything else (the first flying frame) is NOT observed.
pub fn title_camera_observed(address_known: bool, last_ok: bool, same_as_last: bool, skipped_prev: bool) -> bool {
    if !address_known {
        return true;
    }
    if last_ok {
        return !same_as_last;
    }
    skipped_prev
}

/// The title's camera as the hook saw it on a flying frame of this flight, and
/// how many such frames this flight (`None`: none seen: no observation).
pub fn title_camera_while_flying() -> Option<(Pose, u64)> {
    let (p, _, seq) = TITLE.read()?;
    let at = TITLE_AT_BEGIN.load(Ordering::Acquire) / 2;
    (seq > at).then(|| (p, seq - at))
}

/// The counters so far.
pub fn tally() -> Tally {
    Tally {
        calls: T_CALLS.load(Ordering::Relaxed),
        flying: T_FLYING.load(Ordering::Relaxed),
        global_writes: T_WRITES.load(Ordering::Relaxed),
        kept: T_KEPT.load(Ordering::Relaxed),
        rewrote: T_REWROTE.load(Ordering::Relaxed),
        fov_replaced: T_FOV.load(Ordering::Relaxed),
        no_pin: T_NO_PIN.load(Ordering::Relaxed),
        ped_known: T_PED_KNOWN.load(Ordering::Relaxed),
        ped_unknown: T_PED_UNKNOWN.load(Ordering::Relaxed),
        ped_within: T_PED_WITHIN.load(Ordering::Relaxed),
        guarded: T_GUARDED.load(Ordering::Relaxed),
        title_seen: T_TITLE_SEEN.load(Ordering::Relaxed),
        title_missed: T_TITLE_MISSED.load(Ordering::Relaxed),
    }
}

impl Tally {
    /// `self - before`, field by field.
    pub fn since(self, before: Tally) -> Tally {
        Tally {
            calls: self.calls.wrapping_sub(before.calls),
            flying: self.flying.wrapping_sub(before.flying),
            global_writes: self.global_writes.wrapping_sub(before.global_writes),
            kept: self.kept.wrapping_sub(before.kept),
            rewrote: self.rewrote.wrapping_sub(before.rewrote),
            fov_replaced: self.fov_replaced.wrapping_sub(before.fov_replaced),
            no_pin: self.no_pin.wrapping_sub(before.no_pin),
            ped_known: self.ped_known.wrapping_sub(before.ped_known),
            ped_unknown: self.ped_unknown.wrapping_sub(before.ped_unknown),
            ped_within: self.ped_within.wrapping_sub(before.ped_within),
            guarded: self.guarded.wrapping_sub(before.guarded),
            title_seen: self.title_seen.wrapping_sub(before.title_seen),
            title_missed: self.title_missed.wrapping_sub(before.title_missed),
        }
    }

    /// Flying frames that fell in neither "title camera seen" nor "missed":
    /// must be 0.
    pub fn unaccounted(&self) -> i64 {
        self.flying as i64 - (self.title_seen + self.title_missed) as i64
    }
}

/// The per-second line (`d` = one second's counts). Every count is printed,
/// zeros included: `hook calls 0` = the hook did not run (no observation);
/// with hook calls > 0 a zero elsewhere means no such event. `closest`: the
/// freecam's closest approach to the player this second (`None`: the player's
/// position was never known: no observation, not "far").
pub fn report_line(
    d: Tally,
    global: bool,
    pin: Option<f32>,
    flying_now: bool,
    mode: ConsistentMode,
    closest: Option<f32>,
) -> String {
    let pin = pin.map_or_else(|| "none".to_owned(), |f| format!("{f:.1} deg"));
    let closest = closest.map_or_else(|| "no player position".to_owned(), |m| format!("{m:.1} m"));
    format!(
        "freecam consistent ({}): 1 s: hook calls {}, flying {}, global written {} ({}; at the next push still ours {}, rewritten by the title {}), fov pinned {} (title's replaced {} frames), flying without a pin {}, flight {}; player within {WATCH_M} m on {} frames (player position known {}, unknown {}; closest {closest}), global left to the title near the player {} frames; title's own camera seen on {} of {} flying frames (missed {}; unaccounted {})",
        mode.name(),
        d.calls,
        d.flying,
        d.global_writes,
        if global { "address known" } else { "address NOT known: FOV pin only" },
        d.kept,
        d.rewrote,
        pin,
        d.fov_replaced,
        d.no_pin,
        if flying_now { "on" } else { "off" },
        d.ped_within,
        d.ped_known,
        d.ped_unknown,
        d.guarded,
        d.title_seen,
        d.flying,
        d.title_missed,
        d.unaccounted(),
    )
}

/// The consistent hook, once per frame, title thread (no locks, allocation
/// or logging). `frame`: the frame's first 0x60 bytes; `global`: the global's
/// first 0x60 bytes when its address is known. Flight off: what [`on_frame`]
/// does, plus the title's FOV noted for the next pin. Returns whether the
/// global's rows, position and FOV were written (the caller stores them back).
pub fn on_frame_consistent(frame: &mut [u8; WIDE], global: Option<&mut [u8; WIDE]>) -> bool {
    T_CALLS.fetch_add(1, Ordering::Relaxed);
    if !FLYING.load(Ordering::Acquire) {
        let fov = read_fov(frame);
        if fov_ok(fov) {
            SEEN_FOV.store(fov.to_bits(), Ordering::Release);
        }
        let head: &mut [u8; 0x40] = (&mut frame[..0x40]).try_into().expect("0x40 of 0x60");
        on_frame(head);
        return false;
    }
    CALLS.fetch_add(1, Ordering::Relaxed);
    T_FLYING.fetch_add(1, Ordering::Relaxed);
    // The title's own camera, before ours replaces it (every flying call lands
    // in exactly one of seen / missed).
    let mut last = [0u8; 0x40];
    for (i, w) in LAST.iter().enumerate() {
        last[i * 8..i * 8 + 8].copy_from_slice(&w.load(Ordering::Relaxed).to_le_bytes());
    }
    let last_ok = LAST_VALID.load(Ordering::Acquire);
    let address_known = global.is_some();
    let observed = title_camera_observed(
        address_known,
        last_ok,
        frame[..0x40] == last[..],
        SKIPPED_PREV.load(Ordering::Relaxed),
    );
    let head: &[u8; 0x40] = (&frame[..0x40]).try_into().expect("0x40 of 0x60");
    match observed.then(|| read_frame(head)).flatten() {
        Some((p, lh)) => {
            TITLE.write(p, lh);
            T_TITLE_SEEN.fetch_add(1, Ordering::Relaxed);
        }
        None => {
            T_TITLE_MISSED.fetch_add(1, Ordering::Relaxed);
        }
    }
    let Some((p, _, _)) = POSE.read() else { return false };
    let Some(ours) = frame_bytes(p, LEFT.load(Ordering::Relaxed)) else { return false };
    let pin = pinned_fov();
    if pin.is_none() {
        T_NO_PIN.fetch_add(1, Ordering::Relaxed);
    }
    // The player's distance: the diagnostic always; the near guard in `near` mode.
    let ped = ped_now();
    let mut guarded = false;
    match ped {
        Some(ped) => {
            let d = ped_distance(p, ped);
            T_PED_KNOWN.fetch_add(1, Ordering::Relaxed);
            note_min_ped(d);
            if d < WATCH_M {
                T_PED_WITHIN.fetch_add(1, Ordering::Relaxed);
            }
            if consistent_mode() == ConsistentMode::Near {
                let now = near_state(NEAR_NOW.load(Ordering::Relaxed), d, near_m());
                NEAR_NOW.store(now, Ordering::Relaxed);
                guarded = now && address_known;
            }
        }
        None => {
            T_PED_UNKNOWN.fetch_add(1, Ordering::Relaxed);
            NEAR_NOW.store(false, Ordering::Relaxed);
        }
    }
    let global = if guarded { None } else { global };
    let did = consistent_frame(frame, global, &ours, pin, (last_ok && !guarded).then_some(&last));
    WRITTEN.fetch_add(1, Ordering::Relaxed);
    if did.fov_replaced {
        T_FOV.fetch_add(1, Ordering::Relaxed);
    }
    if did.kept {
        T_KEPT.fetch_add(1, Ordering::Relaxed);
    }
    if did.rewrote {
        T_REWROTE.fetch_add(1, Ordering::Relaxed);
    }
    SKIPPED_PREV.store(guarded, Ordering::Relaxed);
    if guarded {
        T_GUARDED.fetch_add(1, Ordering::Relaxed);
        LAST_VALID.store(false, Ordering::Release);
    }
    if did.wrote_global {
        T_WRITES.fetch_add(1, Ordering::Relaxed);
        for (i, w) in LAST.iter().enumerate() {
            let mut word = [0u8; 8];
            word.copy_from_slice(&ours[i * 8..i * 8 + 8]);
            w.store(u64::from_le_bytes(word), Ordering::Relaxed);
        }
        LAST_VALID.store(true, Ordering::Release);
    }
    did.wrote_global
}

/// The shared statics (flight, pose, counters): tests that use them take turns.
#[cfg(test)]
pub(crate) static GLOBALS: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn a_consistent_mode_is_named_as_it_is_read() {
        for m in [ConsistentMode::Off, ConsistentMode::On, ConsistentMode::Near] {
            assert_eq!(ConsistentMode::from_name(m.name()), Some(m));
        }
        assert_eq!(ConsistentMode::from_name("sideways"), None);
    }

    #[test]
    fn pack_round_trip_and_cell_edges() {
        for &(x, y, z) in &[
            (0.0, 0.0, 0.0),
            (-1234.5, 5678.25, 41.0),
            (16.0, -16.0, -3.0),
            (15.999, -15.999, 0.0),
            (48.0, -48.0, 10.0),
            (-31.99, 32.01, 1.0),
            (-4000.0, -4000.0, 200.0),
            (1_000_000.0, -1_000_000.0, 0.0),
        ] {
            let p = pack(x, y, z).expect("packs");
            assert!(p.x.abs() <= 16.0 && p.y.abs() <= 16.0, "{p:?}");
            let (ux, uy, uz) = unpack(Packed::from_bytes(&p.to_bytes()));
            assert!(close(ux, x, 1e-3) && close(uy, y, 1e-3) && close(uz, z, 1e-3), "{x} {y} {z} -> {ux} {uy} {uz}");
        }
        // cell = round(x / 32), negatives included.
        assert_eq!(pack(-40.0, 0.0, 0.0).unwrap().cell_x, -1);
        assert_eq!(pack(-50.0, 0.0, 0.0).unwrap().cell_x, -2);
        assert_eq!(pack(0.0, 47.9, 0.0).unwrap().cell_y, 1);
        // The byte layout: f32 x, y, z, then i16 cells.
        let b = Packed { x: 1.0, y: -2.0, z: 3.0, cell_x: -3, cell_y: 7 }.to_bytes();
        assert_eq!(&b[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&b[12..14], &(-3i16).to_le_bytes());
        assert_eq!(&b[14..16], &7i16.to_le_bytes());
        // A non-canonical pair (the title's hysteresis) decodes right.
        assert_eq!(unpack(Packed { x: 20.0, y: -20.0, z: 0.0, cell_x: 2, cell_y: -2 }), (84.0, -84.0, 0.0));
    }

    #[test]
    fn pack_refuses() {
        assert!(pack(f64::NAN, 0.0, 0.0).is_none());
        assert!(pack(0.0, f64::INFINITY, 0.0).is_none());
        assert!(pack(40_000.0 * 32.0, 0.0, 0.0).is_none());
        assert!(pack(0.0, 0.0, 2.0e6).is_none());
    }

    /// Must fail: a pack that truncates instead of rounding the cell, or that
    /// forgets the cell, is caught by the round trip.
    #[test]
    fn pack_must_fail_on_wrong_packers() {
        let wrong_trunc = |x: f64| -> (i16, f32) {
            let c = (x / CELL).trunc();
            (c as i16, (x - c * CELL) as f32)
        };
        let wrong_nocell = |x: f64| -> (i16, f32) { (0, x as f32) };
        let ok = |pack: &dyn Fn(f64) -> (i16, f32), x: f64| {
            let (c, l) = pack(x);
            l.abs() <= 16.0 && close(f64::from(c) * CELL + f64::from(l), x, 1e-3)
        };
        let right = |x: f64| pack_axis(x).unwrap();
        for x in [-50.0, -17.0, 17.0, 1234.5, -4000.0] {
            assert!(ok(&right, x));
        }
        assert!(![-50.0, 17.0, 1234.5].iter().all(|&x| ok(&wrong_trunc, x)), "truncating packer must fail");
        assert!(![-50.0, 17.0, 1234.5].iter().all(|&x| ok(&wrong_nocell, x)), "cell-less packer must fail");
    }

    #[test]
    fn rows_are_orthonormal_right_handed_and_invert() {
        for &(yaw, pitch) in &[(0.0f32, 0.0f32), (0.7, 0.3), (-2.5, -1.2), (3.1, 1.5)] {
            let [r, f, u] = rows(yaw, pitch, false);
            let dot = |a: [f32; 4], b: [f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            for (a, b) in [(r, f), (f, u), (u, r)] {
                assert!(dot(a, b).abs() < 1e-5);
            }
            for a in [r, f, u] {
                assert!((dot(a, a) - 1.0).abs() < 1e-5);
            }
            assert!(!left_handed([r[0], r[1], r[2]], [f[0], f[1], f[2]], [u[0], u[1], u[2]]));
            let (y2, p2) = angles([f[0], f[1], f[2]]).unwrap();
            assert!((wrap(y2 - yaw)).abs() < 1e-4 && (p2 - pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT)).abs() < 1e-4);
            let [rl, fl, ul] = rows(yaw, pitch, true);
            assert!(left_handed([rl[0], rl[1], rl[2]], [fl[0], fl[1], fl[2]], [ul[0], ul[1], ul[2]]));
            assert_eq!((fl, ul), (f, u));
        }
        // yaw 0 looks along +Y, yaw +90 degrees along -X (counter-clockwise).
        let [r, f, u] = rows(0.0, 0.0, false);
        assert_eq!((r, f, u), ([1.0, 0.0, 0.0, 0.0], [-0.0, 1.0, 0.0, 0.0], [0.0, -0.0, 1.0, 0.0]));
        let [_, f, _] = rows(std::f32::consts::FRAC_PI_2, 0.0, false);
        assert!((f[0] + 1.0).abs() < 1e-6 && f[1].abs() < 1e-6);
    }

    #[test]
    fn frame_round_trip() {
        let pose = Pose { x: -1500.25, y: 2600.5, z: 35.0, yaw: 1.0, pitch: -0.2 };
        for lh in [false, true] {
            let b = frame_bytes(pose, lh).unwrap();
            let (p, l) = read_frame(&b).unwrap();
            assert_eq!(l, lh);
            assert!(close(p.x, pose.x, 1e-3) && close(p.y, pose.y, 1e-3) && close(p.z, pose.z, 1e-3));
            assert!((p.yaw - pose.yaw).abs() < 1e-4 && (p.pitch - pose.pitch).abs() < 1e-4);
        }
        assert!(read_frame(&[0u8; 0x40]).is_none(), "a zero forward row is no pose");
    }

    #[test]
    fn step_moves_along_the_view() {
        let p0 = Pose { x: 0.0, y: 0.0, z: 0.0, yaw: 0.0, pitch: 0.0 };
        let w = Input { forward: 1.0, ..Input::default() };
        let p = step(p0, w, 0.0, 0.0, 0.05, false);
        assert!(close(p.y, SPEED * 0.05, 1e-6) && close(p.x, 0.0, 1e-6));
        let fast = step(p0, Input { fast: true, ..w }, 0.0, 0.0, 0.05, false);
        assert!(close(fast.y, SPEED * FAST * 0.05, 1e-6));
        let d = step(p0, Input { strafe: 1.0, ..Input::default() }, 0.0, 0.0, 0.05, false);
        assert!(d.x > 0.0 && close(d.y, 0.0, 1e-6), "D goes along +right");
        let up = step(p0, Input { up: -1.0, ..Input::default() }, 0.0, 0.0, 0.05, false);
        assert!(up.z < 0.0);
        let stall = step(p0, w, 0.0, 0.0, 5.0, false);
        assert!(close(stall.y, SPEED * MAX_DT, 1e-6), "dt clamped");
        let look = step(p0, Input::default(), 0.1, 10.0, 0.05, false);
        assert!((look.yaw - 0.1).abs() < 1e-6 && look.pitch == PITCH_LIMIT);
    }

    #[test]
    fn seqlock_and_hook() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        // Before any frame: nothing seen, flight writes nothing.
        set_flying(false);
        let title = frame_bytes(Pose { x: 100.0, y: -200.0, z: 30.0, yaw: 0.5, pitch: 0.1 }, false).unwrap();
        let mut f = title;
        on_frame(&mut f);
        assert_eq!(f, title, "flight off: the frame is bit-identical");
        let (seen, lh, _) = seen().expect("seen after a frame");
        assert!(!lh && close(seen.x, 100.0, 1e-3) && close(seen.y, -200.0, 1e-3));
        // Flight on at a pose: the frame is replaced.
        set_pose(Pose { x: 5000.0, ..seen });
        set_flying(true);
        on_frame(&mut f);
        let (p, _) = read_frame(&f).unwrap();
        assert!(close(p.x, 5000.0, 1e-3) && close(p.y, -200.0, 1e-3));
        set_flying(false);
        // Look deltas gather and are taken once.
        note_look(0.25, -0.5);
        note_look(0.25, 0.0);
        assert_eq!(take_look(), (0.5, -0.5));
        assert_eq!(take_look(), (0.0, 0.0));
    }

    /// The move count and the exact hold.
    #[test]
    fn moves_are_counted_and_the_pose_held_exactly() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let none = Input::default();
        assert!(!is_move(none, 0.0, 0.0));
        assert!(!is_move(none, f32::NAN, 0.0), "a non-finite delta is no move");
        assert!(!is_move(Input { fast: true, ..none }, 0.0, 0.0), "Shift alone is no move");
        for input in [Input { forward: 1.0, ..none }, Input { strafe: -1.0, ..none }, Input { up: 1.0, ..none }] {
            assert!(is_move(input, 0.0, 0.0));
        }
        assert!(is_move(none, 0.001, 0.0) && is_move(none, 0.0, -0.001));
        // begin: pose set, no moves, one more start, flight on; a move counts.
        let (_, _, s0) = observed_fly();
        let pose = Pose { x: 123.456, y: -789.012, z: 55.5, yaw: 1.25, pitch: -0.3 };
        begin(pose, None, true);
        let (seen, moves, s1) = observed_fly();
        assert!(seen && moves == 0 && s1 > s0 && flying());
        assert_eq!(self::pose(), Some(pose), "the pose set is the pose held, bit for bit");
        // Frames written from it for 1000 hook calls keep reading back the same pose.
        for _ in 0..1000 {
            let mut f = frame_bytes(Pose { x: 0.0, y: 0.0, z: 0.0, yaw: 0.0, pitch: 0.0 }, false).unwrap();
            on_frame(&mut f);
            let (p, _) = read_frame(&f).unwrap();
            assert!(close(p.x, pose.x, 1e-3) && close(p.y, pose.y, 1e-3) && close(p.z, pose.z, 1e-3));
        }
        assert_eq!(self::pose(), Some(pose));
        move_pose(Pose { x: 124.0, ..pose });
        assert_eq!(observed_fly().1, 1, "an input move is counted");
        begin(pose, None, true);
        assert_eq!(observed_fly().1, 0, "a new start resets the count");
        assert!(observed_fly().2 > s1);
        set_flying(false);
        assert!(observed_fly().0, "seen since start stays after flight ends");
    }

    /// A title frame (0x60 bytes): rows + position for `pose`, FOV, near, far,
    /// and the bytes between filled with a marker.
    fn wide(pose: Pose, fov: f32) -> [u8; WIDE] {
        let mut b = [0xabu8; WIDE];
        b[..0x40].copy_from_slice(&frame_bytes(pose, false).unwrap());
        b[FOV_AT..FOV_AT + 4].copy_from_slice(&fov.to_le_bytes());
        b[0x54..0x58].copy_from_slice(&0.15f32.to_le_bytes());
        b[0x58..0x5c].copy_from_slice(&8000.0f32.to_le_bytes());
        b
    }

    type Consistent = fn(&mut [u8; WIDE], Option<&mut [u8; WIDE]>, &[u8; 0x40], Option<f32>, Option<&[u8; 0x40]>) -> Did;

    /// The rules the consistent frame keeps (frame and global get our rows,
    /// position and the pinned FOV; nothing else of either changes; the
    /// global's lifetime is classified against the last write).
    fn check_consistent(f: Consistent) -> Result<(), String> {
        let title = Pose { x: -2590.0, y: -6056.0, z: 8.0, yaw: 0.3, pitch: -0.1 };
        let fly = Pose { x: -2560.0, y: -6000.0, z: 20.0, yaw: 1.2, pitch: 0.2 };
        let ours = frame_bytes(fly, false).unwrap();
        let (cinema, pin) = (30.0f32, 50.0f32);
        let mut frame = wide(title, cinema);
        let mut global = wide(title, cinema);
        let before = global;
        let did = f(&mut frame, Some(&mut global), &ours, Some(pin), None);
        if frame[..0x40] != ours || read_fov(&frame) != pin {
            return Err("frame: rows/position/FOV not ours".into());
        }
        if global[..0x40] != ours || read_fov(&global) != pin {
            return Err("global: rows/position/FOV not ours".into());
        }
        if global[0x40..FOV_AT] != before[0x40..FOV_AT] || global[0x54..] != before[0x54..] {
            return Err("global: bytes beyond rows/position/FOV changed".into());
        }
        if frame[0x54..] != before[0x54..] {
            return Err("frame: near/far changed".into());
        }
        if did != (Did { fov_replaced: true, wrote_global: true, ..Did::default() }) {
            return Err(format!("first push: {did:?}"));
        }
        // Next push, the title did not write the global: kept.
        let mut frame2 = wide(title, pin);
        let did = f(&mut frame2, Some(&mut global), &ours, Some(pin), Some(&ours));
        if !did.kept || did.rewrote || did.fov_replaced {
            return Err(format!("kept push: {did:?}"));
        }
        // The title wrote its own camera into the global: rewritten.
        let mut global3 = wide(title, cinema);
        let did = f(&mut frame2, Some(&mut global3), &ours, Some(pin), Some(&ours));
        if did.kept || !did.rewrote || global3[..0x40] != ours {
            return Err(format!("rewritten push: {did:?}"));
        }
        // No global known: only the frame; no pin: the title's FOV stays.
        let mut frame4 = wide(title, cinema);
        let did = f(&mut frame4, None, &ours, None, Some(&ours));
        if did != Did::default() || read_fov(&frame4) != cinema || frame4[..0x40] != ours {
            return Err(format!("no global / no pin: {did:?}"));
        }
        Ok(())
    }

    #[test]
    fn consistent_frame_keeps_its_rules() {
        check_consistent(consistent_frame).expect("the real one");
    }

    /// Must fail: a frame-only replacement (today's hook), one that ignores the
    /// pin, one that copies the whole frame over the global (near/far and
    /// flags too), and one that never classifies the global's lifetime.
    #[test]
    fn consistent_frame_must_fail_on_mutants() {
        fn frame_only(f: &mut [u8; WIDE], _: Option<&mut [u8; WIDE]>, o: &[u8; 0x40], p: Option<f32>, l: Option<&[u8; 0x40]>) -> Did {
            consistent_frame(f, None, o, p, l)
        }
        fn no_pin(f: &mut [u8; WIDE], g: Option<&mut [u8; WIDE]>, o: &[u8; 0x40], _: Option<f32>, l: Option<&[u8; 0x40]>) -> Did {
            consistent_frame(f, g, o, None, l)
        }
        fn whole(f: &mut [u8; WIDE], g: Option<&mut [u8; WIDE]>, o: &[u8; 0x40], p: Option<f32>, l: Option<&[u8; 0x40]>) -> Did {
            let mut f2 = *f;
            f2[0x54..].fill(0);
            let did = consistent_frame(f, None, o, p, l);
            match g {
                Some(g) => {
                    let kept = l.is_some_and(|l| g[..0x40] == l[..]);
                    *g = *f;
                    g[0x54..].copy_from_slice(&f2[0x54..]);
                    Did { wrote_global: true, kept, rewrote: l.is_some() && !kept, ..did }
                }
                None => did,
            }
        }
        fn blind(f: &mut [u8; WIDE], g: Option<&mut [u8; WIDE]>, o: &[u8; 0x40], p: Option<f32>, _: Option<&[u8; 0x40]>) -> Did {
            consistent_frame(f, g, o, p, None)
        }
        for (name, m) in [("frame only", frame_only as Consistent), ("no pin", no_pin), ("whole frame", whole), ("blind", blind)] {
            assert!(check_consistent(m).is_err(), "{name} must fail");
        }
    }

    /// A field of view asked for is held instead of the title's last one, through a live switch of
    /// the mode too, and is gone with the next flight. The viewport's frame is noted as handed on.
    #[test]
    fn an_asked_field_of_view_is_held_and_the_viewports_camera_is_noted() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        set_flying(false);
        install_consistent(ConsistentMode::On, 0);
        set_hooked(true);
        let title = Pose { x: 10.0, y: 20.0, z: 30.0, yaw: 0.3, pitch: -0.1 };
        let mut f = wide(title, 47.0);
        on_frame_consistent(&mut f, None);
        note_rendered(&f);
        let (p, fov, n) = rendered().expect("noted");
        assert!(close(p.x, 10.0, 1e-3) && fov == 47.0, "flight off: the title's own camera is what is rendered");
        begin(Pose { x: 900.0, ..title }, Some(25.0), false);
        assert!(!by_keys() && pinned_fov() == Some(25.0));
        assert_eq!(set_consistent_mode(ConsistentMode::Near), Ok(ConsistentMode::Near));
        assert_eq!(pinned_fov(), Some(25.0), "a live switch keeps the asked one");
        let mut f = wide(title, 47.0);
        on_frame_consistent(&mut f, None);
        note_rendered(&f);
        let (p, fov, m) = rendered().expect("noted");
        assert!(close(p.x, 900.0, 1e-3) && fov == 25.0 && m == n + 1);
        begin(title, Some(f32::NAN), true);
        assert!(by_keys() && pinned_fov() == Some(47.0), "no field of view: the title's last seen");
        set_flying(false);
        assert!(!by_keys());
        install_consistent(ConsistentMode::Off, 0);
        set_hooked(false);
    }

    #[test]
    fn fov_sanity() {
        assert!(fov_ok(50.0) && fov_ok(1.5) && fov_ok(169.0));
        for bad in [0.0, 1.0, 170.0, -40.0, f32::NAN, f32::INFINITY, 0.87] {
            assert!(!fov_ok(bad), "{bad}");
        }
    }

    /// The hook state machine: flight off = the frame and global untouched
    /// (all 0x60 bytes) and the title's FOV noted; begin pins it; flying
    /// writes and counts kept / rewritten; the line prints zeros as counts.
    #[test]
    fn consistent_hook_counts_and_off_is_untouched() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        set_flying(false);
        let title = Pose { x: -2590.0, y: -6056.0, z: 8.0, yaw: 0.3, pitch: -0.1 };
        let t0 = tally();
        let mut frame = wide(title, 47.0);
        let mut global = wide(title, 47.0);
        let (f0, g0) = (frame, global);
        assert!(!on_frame_consistent(&mut frame, Some(&mut global)));
        assert_eq!((frame, global), (f0, g0), "flight off: nothing changes");
        assert_eq!(seen_fov(), Some(47.0));
        // A cinematic FOV seen later is the one pinned at the start.
        let mut cine = wide(title, 30.0);
        on_frame_consistent(&mut cine, None);
        let mut back = wide(title, 47.0);
        on_frame_consistent(&mut back, None);
        begin(Pose { x: -2580.0, ..title }, None, true);
        assert_eq!(pinned_fov(), Some(47.0));
        // First push: global written, nothing to classify yet.
        let mut f1 = wide(title, 30.0);
        assert!(on_frame_consistent(&mut f1, Some(&mut global)));
        assert_eq!(read_fov(&f1), 47.0, "the cinematic zoom is replaced by the pin");
        // Second push, the global untouched since: kept; third, the title wrote it: rewritten.
        let mut f2 = wide(title, 47.0);
        on_frame_consistent(&mut f2, Some(&mut global));
        let mut fresh = wide(title, 47.0);
        on_frame_consistent(&mut f2, Some(&mut fresh));
        set_flying(false);
        let d = tally().since(t0);
        *PED_FORCED.lock().unwrap() = None;
        assert_eq!(
            d,
            Tally {
                calls: 6,
                flying: 3,
                global_writes: 3,
                kept: 1,
                rewrote: 1,
                fov_replaced: 1,
                no_pin: 0,
                ped_unknown: 3,
                title_seen: 1,
                title_missed: 2,
                ..Tally::default()
            },
            "{d:?}"
        );
        assert_eq!(d.unaccounted(), 0);
        let line = report_line(Tally::default(), true, None, false, ConsistentMode::On, None);
        assert!(line.contains("hook calls 0") && line.contains("fov pinned none") && line.contains("flight off"), "{line}");
        assert!(line.contains("no player position") && line.contains("(on)"), "{line}");
        let line = report_line(d, false, Some(47.0), true, ConsistentMode::Near, Some(2.4));
        assert!(line.contains("hook calls 6") && line.contains("still ours 1") && line.contains("NOT known") && line.contains("47.0 deg"), "{line}");
        assert!(line.contains("(near)") && line.contains("closest 2.4 m"), "{line}");
        assert!(line.contains("seen on 1 of 3 flying frames (missed 2; unaccounted 0)"), "{line}");
    }

    /// The live switch: refused without the hook; with it, the mode is what
    /// was set, `consistent()` follows, and a flight in between is unharmed.
    #[test]
    fn the_live_switch_needs_the_hook_and_flips_both_ways() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        install_consistent(ConsistentMode::On, 0x1234_0000);
        set_hooked(false);
        assert!(set_consistent_mode(ConsistentMode::Off).is_err(), "no hook: refused");
        assert_eq!(consistent_mode(), ConsistentMode::On, "a refused switch changes nothing");
        set_hooked(true);
        assert_eq!(set_consistent_mode(ConsistentMode::Off), Ok(ConsistentMode::Off));
        assert!(!consistent(), "off = the old path");
        assert_eq!(global_address(), 0x1234_0000, "the verified address stays known with the mode off");
        assert_eq!(set_consistent_mode(ConsistentMode::Near), Ok(ConsistentMode::Near));
        assert!(consistent() && consistent_mode() == ConsistentMode::Near);
        assert_eq!(set_consistent_mode(ConsistentMode::On), Ok(ConsistentMode::On));
        // Launched with 0: the address is kept, so the switch can turn it on.
        install_consistent(ConsistentMode::Off, 0x1234_0000);
        assert!(!consistent());
        assert_eq!(set_consistent_mode(ConsistentMode::On), Ok(ConsistentMode::On));
        install_consistent(ConsistentMode::Off, 0);
        set_hooked(false);
    }

    /// Runs the flying hook once for `mode` with the player at `ped` and the
    /// freecam `d` metres east of it; returns what the global holds after,
    /// the frame, and the call's tally.
    fn fly_once(mode: ConsistentMode, ped: Option<(f32, f32, f32)>, d: f64) -> ([u8; WIDE], [u8; WIDE], Tally, bool) {
        install_consistent(mode, 0x1000);
        *PED_FORCED.lock().unwrap() = Some(ped);
        let title = Pose { x: -2590.0, y: -6056.0, z: 8.0, yaw: 0.3, pitch: -0.1 };
        let at = ped.map_or((0.0, 0.0, 0.0), |p| p);
        let fly = Pose { x: f64::from(at.0) + d, y: f64::from(at.1), z: f64::from(at.2), yaw: 1.2, pitch: 0.0 };
        begin(fly, None, true);
        let mut frame = wide(title, 30.0);
        let mut global = wide(title, 30.0);
        let t0 = tally();
        let wrote = on_frame_consistent(&mut frame, Some(&mut global));
        let t = tally().since(t0);
        set_flying(false);
        *PED_FORCED.lock().unwrap() = None;
        (frame, global, t, wrote)
    }

    /// The near guard (mode 2): within the near distance of the player the
    /// global stays the title's (every byte), beyond it the global is ours; mode
    /// 1 writes it at any distance; an unknown player is "not near", counted.
    /// Must fail: a guard that ignores the mode, one that never guards.
    #[test]
    fn the_near_guard_leaves_the_global_to_the_title_only_near_the_player_and_only_in_near_mode() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        set_near_m(NEAR_DEFAULT_M);
        let title = Pose { x: -2590.0, y: -6056.0, z: 8.0, yaw: 0.3, pitch: -0.1 };
        let untouched = wide(title, 30.0);
        let ped = Some((100.0f32, 200.0, 5.0));
        // Near mode, 2 m away: guarded.
        let (frame, global, t, wrote) = fly_once(ConsistentMode::Near, ped, 2.0);
        assert!(!wrote && global == untouched, "near: the global stays the title's, every byte");
        assert_eq!((t.guarded, t.ped_known, t.ped_within, t.global_writes), (1, 1, 1, 0), "{t:?}");
        assert_ne!(frame[..0x40], untouched[..0x40], "the viewport frame is still ours");
        // Near mode, 10 m away: not guarded, the global is ours.
        let (_, global, t, wrote) = fly_once(ConsistentMode::Near, ped, 10.0);
        assert!(wrote && global[..0x40] != untouched[..0x40], "far: the global is ours");
        assert_eq!((t.guarded, t.ped_within, t.global_writes), (0, 0, 1), "{t:?}");
        // On mode, 2 m away: written (the guard is the near mode's only). ped_within still counts.
        let (_, global, t, wrote) = fly_once(ConsistentMode::On, ped, 2.0);
        assert!(wrote && global[..0x40] != untouched[..0x40]);
        assert_eq!((t.guarded, t.ped_within), (0, 1), "{t:?}");
        // Player unknown: written, counted unknown, never "near".
        let (_, _, t, wrote) = fly_once(ConsistentMode::Near, None, 2.0);
        assert!(wrote);
        assert_eq!((t.guarded, t.ped_unknown, t.ped_known), (0, 1, 0), "{t:?}");
        install_consistent(ConsistentMode::Off, 0);
    }

    #[test]
    fn near_state_has_a_hysteresis_and_the_distance_is_3d() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        let n = NEAR_DEFAULT_M;
        assert!(near_state(false, n - 0.1, n) && !near_state(false, n + 0.1, n));
        assert!(near_state(true, n + 0.4, n), "stays near inside the band");
        assert!(!near_state(true, n + 0.6, n), "leaves beyond it");
        let p = Pose { x: 3.0, y: 4.0, z: 12.0, yaw: 0.0, pitch: 0.0 };
        assert_eq!(ped_distance(p, (0.0, 0.0, 0.0)), 13.0);
        assert!(ped_distance(p, (0.0, 0.0, 12.0)) < ped_distance(p, (0.0, 0.0, 0.0)), "height counts");
        set_near_m(f32::NAN);
        assert_eq!(near_m(), NEAR_DEFAULT_M);
        set_near_m(1000.0);
        assert_eq!(near_m(), 50.0);
        set_near_m(NEAR_DEFAULT_M);
    }

    /// Whether the frame in the hook was the title's own camera: the truth
    /// table, and the same through the hook (every flying call lands in seen or
    /// missed). Must fail: always-observed, never-observed.
    fn check_observed(f: fn(bool, bool, bool, bool) -> bool) -> Result<(), String> {
        let rows = [
            // (address known, last ok, same as last, skipped prev) -> observed
            ((false, false, false, false), true),
            ((false, true, true, false), true),
            ((true, true, false, false), true),
            ((true, true, true, false), false),
            ((true, false, false, false), false),
            ((true, false, false, true), true),
        ];
        for ((a, l, s, k), want) in rows {
            if f(a, l, s, k) != want {
                return Err(format!("address {a}, last {l}, same {s}, skipped {k}: wanted {want}"));
            }
        }
        Ok(())
    }

    #[test]
    fn the_titles_own_camera_is_seen_only_when_the_title_wrote_it() {
        check_observed(title_camera_observed).expect("the real rule");
        assert!(check_observed(|_, _, _, _| true).is_err(), "always observed must fail");
        assert!(check_observed(|_, _, _, _| false).is_err(), "never observed must fail");
        assert!(check_observed(|a, l, s, k| title_camera_observed(a, l, !s, k)).is_err(), "comparison inverted must fail");
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        install_consistent(ConsistentMode::On, 0x1000);
        *PED_FORCED.lock().unwrap() = Some(None);
        let title = Pose { x: -2590.0, y: -6056.0, z: 8.0, yaw: 0.3, pitch: -0.1 };
        let fly = Pose { x: -2560.0, y: -6000.0, z: 20.0, yaw: 1.2, pitch: 0.2 };
        begin(fly, None, true);
        assert_eq!(title_camera_while_flying(), None, "nothing seen yet this flight: no observation");
        let t0 = tally();
        let mut global = wide(title, 40.0);
        // First flying frame: the global is the title's, but we cannot know nobody of ours is in it: missed.
        let mut f1 = wide(title, 40.0);
        on_frame_consistent(&mut f1, Some(&mut global));
        assert_eq!(title_camera_while_flying(), None);
        // The title rewrites its camera: seen, and it is the title's pose.
        let moved = Pose { x: -2589.0, ..title };
        let mut f2 = wide(moved, 40.0);
        on_frame_consistent(&mut f2, Some(&mut global));
        let (seen, n) = title_camera_while_flying().expect("seen");
        assert!(close(seen.x, -2589.0, 1e-3) && close(seen.y, -6056.0, 1e-3) && n == 1, "{seen:?} {n}");
        // The title did NOT rewrite (the frame is what we pushed): missed, the pose stays.
        let mut f3 = wide(moved, 40.0);
        f3[..0x40].copy_from_slice(&frame_bytes(fly, false).unwrap());
        on_frame_consistent(&mut f3, Some(&mut global));
        assert_eq!(title_camera_while_flying().map(|(_, n)| n), Some(1));
        let d = tally().since(t0);
        assert_eq!((d.flying, d.title_seen, d.title_missed, d.unaccounted()), (3, 1, 2, 0), "{d:?}");
        begin(fly, None, true); // a new flight starts with no observation
        assert_eq!(title_camera_while_flying(), None);
        set_flying(false);
        *PED_FORCED.lock().unwrap() = None;
        install_consistent(ConsistentMode::Off, 0);
    }

    #[test]
    fn seqlock_concurrent_reads_are_never_torn() {
        static CELL_T: PoseCell = PoseCell::new();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..2)
            .map(|w| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut i = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        let v = f64::from(i * 2 + w);
                        CELL_T.write(Pose { x: v, y: v, z: v, yaw: v as f32, pitch: 0.0 }, false);
                        i = i.wrapping_add(1) % 1_000_000;
                    }
                })
            })
            .collect();
        let mut reads = 0;
        while reads < 20_000 {
            if let Some((p, _, _)) = CELL_T.read() {
                assert!(p.x == p.y && p.y == p.z, "torn read {p:?}");
                reads += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        for w in writers {
            w.join().unwrap();
        }
    }
}
