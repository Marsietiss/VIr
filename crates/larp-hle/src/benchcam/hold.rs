//! The follow camera's view held by its angles (`camhold` with `"angles": true`, `set_camera`): the
//! camera goes on following the player, the way it looks stays. Ported from our older tree
//! (`victory-core/src/camera.rs`, GPL-3.0).
//!
//! The title's look code gives turns a frame, not angles. The heading and pitch there are, are seen
//! at the follow camera's auto-center (`crate::vehicle`); the turn still wanted is added in the look
//! code (`crate::mousehook`), once per new sight of them, at most [`MAX_STEP`] an axis. Which way an
//! axis turns is learnt from what the last turn did. An error that keeps growing drops a plain
//! `set_camera` ([`Step::Abandoned`]); a hold learns anew and stays. Radians; the heading wraps.

use std::f32::consts::PI;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Smaller than this (radians, about 0.06 deg) counts as reached.
pub const TOLERANCE: f32 = 1.0e-3;

/// The most one correction may turn the camera per observation and axis
/// (radians, 10 deg).
pub const MAX_STEP: f32 = 10.0 * PI / 180.0;

/// A correction smaller than this (radians) is not judged for divergence.
const JUDGE_MIN: f32 = 0.005;

/// Growth strikes allowed: the first is answered with a flip or a damping,
/// the second drops the `set_camera`.
const MAX_STRIKES: u8 = 2;

/// Observations without growth after which the strikes are forgotten.
const CALM_FORGIVES: u32 = 20;

/// Consecutive judged observations with no error reduction after which the
/// `set_camera` is dropped, whatever the block's gain. The sign learner and
/// the growth guard both need the block to move more than half the asked
/// delta, so a wrong-sign axis with a small block gain evades both and spins,
/// and a loop gain of 2 oscillates at constant amplitude without ever firing
/// the guard. This backstop catches both. A single noisy observation or slow
/// drift never reaches it.
const STUCK_LIMIT: u32 = 4;

/// Wraps an angle to -pi..=pi.
pub fn wrap(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let mut r = a % (2.0 * PI);
    if r > PI {
        r -= 2.0 * PI;
    } else if r < -PI {
        r += 2.0 * PI;
    }
    r
}

/// What `get_camera` says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observed {
    /// Absolute heading and pitch of the follow camera, if seen yet (an
    /// exact 0/0 before any other reading does not count).
    pub angles: Option<(f32, f32)>,
    /// Observations so far (grows once per camera update that saw them).
    pub seq: u64,
    /// Sum of every look delta (the title's own and ours) the hook saw: a
    /// relative heading and pitch since the first look call.
    pub accum: (f32, f32),
    /// Look calls seen (the hook is alive when it grows).
    pub looks: u64,
}

/// A pending `set_camera`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lock {
    pub heading: f32,
    pub pitch: f32,
    /// Engine milliseconds until which to keep correcting; 0 = none.
    pub until_ms: u32,
    /// Look calls to keep correcting when the engine clock is unknown.
    pub frames: u32,
}

/// What `correction` says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Nothing to add this look call.
    None,
    /// The `(heading, pitch)` radian delta to add to the look block.
    Fix(f32, f32),
    /// The error kept growing after a re-learn: the `set_camera` was dropped.
    Abandoned(Abandon),
}

/// The numbers behind an abandoned `set_camera`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Abandon {
    /// Error (radians, heading and pitch together) before the last correction.
    pub before: f32,
    /// Error after it.
    pub after: f32,
    pub sign_h: f32,
    pub sign_p: f32,
    pub gain: f32,
    pub target: (f32, f32),
}

#[derive(Clone, Copy)]
struct Last {
    /// The unsigned heading and pitch delta asked for (clamped, damped).
    eh: f32,
    ep: f32,
    /// The observed angles it was applied against.
    h: f32,
    p: f32,
    err: f32,
}

/// The `set_camera` control loop; the process-wide one is `STATE`.
struct Ctl {
    lock: Option<Lock>,
    /// Observation `seq` the last correction was applied against.
    applied_seq: u64,
    last: Option<Last>,
    /// +1 or -1 per axis: the look block's sign against the observed angle.
    sign_h: f32,
    sign_p: f32,
    /// 1 down to 0.25: scale for a block that turns more than it was told.
    gain: f32,
    strikes: u8,
    calm: u32,
    /// Consecutive judged observations with no error reduction (the
    /// gain-independent backstop; see `STUCK_LIMIT`).
    stuck: u32,
    reached: bool,
    /// `camhold` by angles: keep the lock alive past reaching it and past
    /// `until_ms` / `frames`, so the hold never expires on its own. Off by
    /// default; a plain `set_camera` resets it to false.
    persist: bool,
}

impl Ctl {
    const fn new() -> Self {
        Self {
            lock: None,
            applied_seq: 0,
            last: None,
            sign_h: 1.0,
            sign_p: 1.0,
            gain: 1.0,
            strikes: 0,
            calm: 0,
            stuck: 0,
            reached: false,
            persist: false,
        }
    }

    fn set(&mut self, lock: Lock) {
        self.lock = Some(lock);
        self.applied_seq = 0;
        self.last = None;
        self.strikes = 0;
        self.calm = 0;
        self.stuck = 0;
        self.reached = false;
        // A plain `set_camera` is one-shot or timed; only `camhold`
        // turns the persistent hold on, after this call.
        self.persist = false;
    }

    /// Drop the hold and reset the learned state; the hook logs one WARN.
    fn drop_hold(&mut self, before: f32, after: f32, target: (f32, f32)) -> Step {
        let out = Abandon { before, after, sign_h: self.sign_h, sign_p: self.sign_p, gain: self.gain, target };
        self.lock = None;
        self.sign_h = 1.0;
        self.sign_p = 1.0;
        self.gain = 1.0;
        Step::Abandoned(out)
    }

    /// A persistent hold (`camhold`) is never dropped by the
    /// divergence backstops: the title fighting the hold (the idle cinematic
    /// camera panning the view) is expected, and a silent release would void a
    /// benchmark window. Reset the learned state and keep the lock; the next
    /// observation re-learns and keeps correcting toward the target. Counted
    /// in [`hold_relearns`]. Only reached when `persist` is on, so a plain
    /// `set_camera` still drops exactly as before.
    fn relearn(&mut self) -> Step {
        self.sign_h = 1.0;
        self.sign_p = 1.0;
        self.gain = 1.0;
        self.strikes = 0;
        self.calm = 0;
        self.stuck = 0;
        RELEARNS.fetch_add(1, Ordering::Relaxed);
        Step::None
    }

    fn step(&mut self, seq: u64, h: f32, p: f32, now_ms: u32) -> Step {
        let Some(lock) = self.lock else { return Step::None };
        if seq == self.applied_seq {
            return Step::None; // the last correction is not seen yet: would overshoot
        }
        let eh = wrap(lock.heading - h);
        let ep = lock.pitch - p;
        let err = eh.hypot(ep);
        if let Some(l) = self.last.take() {
            let mh = wrap(h - l.h);
            let mp = p - l.p;
            // Learn each axis's sign from what the last correction did.
            let mut learned = false;
            if l.eh.abs() > 0.02 && mh.abs() > 0.5 * l.eh.abs() && mh * l.eh < 0.0 {
                self.sign_h = -self.sign_h;
                learned = true;
            }
            if l.ep.abs() > 0.02 && mp.abs() > 0.5 * l.ep.abs() && mp * l.ep < 0.0 {
                self.sign_p = -self.sign_p;
                learned = true;
            }
            let asked = l.eh.hypot(l.ep);
            if asked > JUDGE_MIN && err > l.err + 0.5 * asked {
                // The error grew by more than the correction can explain.
                self.strikes += 1;
                self.calm = 0;
                if self.strikes >= MAX_STRIKES {
                    if self.persist {
                        return self.relearn();
                    }
                    return self.drop_hold(l.err, err, (lock.heading, lock.pitch));
                }
                if !learned {
                    if mh * l.eh + mp * l.ep > 0.0 {
                        // It turned the right way, too far: damp.
                        self.gain = (self.gain * 0.5).max(0.25);
                    } else {
                        // Flip only the axis whose own movement was opposite to
                        // what it was asked: a one-axis fault must not drop the
                        // other axis's learned sign.
                        if mh * l.eh < 0.0 {
                            self.sign_h = -self.sign_h;
                        }
                        if mp * l.ep < 0.0 {
                            self.sign_p = -self.sign_p;
                        }
                    }
                }
            } else {
                self.calm += 1;
                if self.calm >= CALM_FORGIVES {
                    self.strikes = 0;
                }
            }
            // Gain-independent no-progress backstop. The learner and the growth guard above both require the
            // block to move more than half the asked delta, so a wrong-sign axis
            // with a small block gain (<= 0.5) evades both and the error grows
            // every observation; a loop gain of 2 gives err == l.err, a constant
            // -amplitude oscillation the guard never fires on. Neither is a hold.
            // Count consecutive judged observations with no reduction and drop
            // it. Resets only on a real reduction, so the oscillation trips it
            // too; slow drift (asked <= JUDGE_MIN) is never judged.
            if asked > JUDGE_MIN {
                if err >= l.err {
                    self.stuck += 1;
                } else {
                    self.stuck = 0;
                }
                if self.stuck >= STUCK_LIMIT {
                    if self.persist {
                        return self.relearn();
                    }
                    return self.drop_hold(l.err, err, (lock.heading, lock.pitch));
                }
            }
        }
        let timed = lock.until_ms != 0 && (lock.until_ms.wrapping_sub(now_ms) as i32) > 0;
        let framed = lock.frames > 0;
        // `camhold` keeps the lock alive forever (until disengaged);
        // off by default, so a plain `set_camera` is unchanged.
        let holding = timed || framed || self.persist;
        if framed && let Some(l) = self.lock.as_mut() {
            l.frames -= 1;
        }
        let reached = eh.abs() <= TOLERANCE && ep.abs() <= TOLERANCE;
        if reached {
            self.reached = true;
            self.strikes = 0;
            self.stuck = 0;
        }
        if (reached || self.reached) && !holding || (!reached && !self.reached && !holding && lock.until_ms != 0) {
            // One shot done, or the hold has run out.
            self.lock = None;
            return Step::None;
        }
        if reached {
            return Step::None;
        }
        self.applied_seq = seq;
        let ah = self.gain * eh.clamp(-MAX_STEP, MAX_STEP);
        let ap = self.gain * ep.clamp(-MAX_STEP, MAX_STEP);
        self.last = Some(Last { eh: ah, ep: ap, h, p, err });
        Step::Fix(self.sign_h * ah, self.sign_p * ap)
    }
}

static STATE: Mutex<Ctl> = Mutex::new(Ctl::new());
static HAVE: AtomicBool = AtomicBool::new(false);
static SEEN_NONZERO: AtomicBool = AtomicBool::new(false);
static OBS_H: AtomicU32 = AtomicU32::new(0);
static OBS_P: AtomicU32 = AtomicU32::new(0);
static OBS_SEQ: AtomicU64 = AtomicU64::new(0);
static ACC_H: AtomicU32 = AtomicU32::new(0);
static ACC_P: AtomicU32 = AtomicU32::new(0);
static LOOKS: AtomicU64 = AtomicU64::new(0);
static LOCKED: AtomicBool = AtomicBool::new(false);

/// A hold is on (set by the control port): the auto-center is kept out on foot too.
static ENGAGED: AtomicBool = AtomicBool::new(false);
/// How many times a persistent hold re-learned instead of dropping under the
/// divergence backstops (the title fought the hold and the hold survived).
/// Reset on engage; `get_camera` reports it as `relearns` so a run can see the
/// fight happened, not infer it from a zero.
static RELEARNS: AtomicU64 = AtomicU64::new(0);

/// The hook saw the follow camera's absolute angles.
pub fn observe(heading: f32, pitch: f32) {
    if !heading.is_finite() || !pitch.is_finite() {
        return;
    }
    // Exactly 0/0 before any other reading is the camera's floats not
    // filled in yet (the load screen), not a heading: not an observation.
    if heading == 0.0 && pitch == 0.0 && !SEEN_NONZERO.load(Ordering::Relaxed) {
        return;
    }
    if heading != 0.0 || pitch != 0.0 {
        SEEN_NONZERO.store(true, Ordering::Relaxed);
    }
    OBS_H.store(heading.to_bits(), Ordering::Relaxed);
    OBS_P.store(pitch.to_bits(), Ordering::Relaxed);
    HAVE.store(true, Ordering::Release);
    OBS_SEQ.fetch_add(1, Ordering::Release);
}

/// The hook saw one look block's final deltas (after the mouse's and ours).
pub fn note_look(dh: f32, dp: f32) {
    let h = f32::from_bits(ACC_H.load(Ordering::Relaxed)) + if dh.is_finite() { dh } else { 0.0 };
    let p = f32::from_bits(ACC_P.load(Ordering::Relaxed)) + if dp.is_finite() { dp } else { 0.0 };
    ACC_H.store(h.to_bits(), Ordering::Relaxed);
    ACC_P.store(p.to_bits(), Ordering::Relaxed);
    LOOKS.fetch_add(1, Ordering::Relaxed);
}

/// The current numbers.
pub fn observed() -> Observed {
    let have = HAVE.load(Ordering::Acquire);
    Observed {
        angles: have.then(|| (f32::from_bits(OBS_H.load(Ordering::Relaxed)), f32::from_bits(OBS_P.load(Ordering::Relaxed)))),
        seq: OBS_SEQ.load(Ordering::Acquire),
        accum: (f32::from_bits(ACC_H.load(Ordering::Relaxed)), f32::from_bits(ACC_P.load(Ordering::Relaxed))),
        looks: LOOKS.load(Ordering::Relaxed),
    }
}

/// True while a `set_camera` is still being applied.
pub fn is_locked() -> bool {
    LOCKED.load(Ordering::Relaxed)
}

/// Asks for the camera to turn to `heading`/`pitch`, correcting while
/// `hold_ms` lasts (0: until reached once). `now_ms` is the engine clock,
/// when known.
pub fn set(heading: f32, pitch: f32, hold_ms: u32, now_ms: Option<u32>) {
    let (until_ms, frames) = match now_ms {
        Some(n) if hold_ms > 0 => (n.wrapping_add(hold_ms), 0),
        Some(_) => (0, 0),
        None => (0, hold_ms / 16),
    };
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.set(Lock { heading: wrap(heading), pitch, until_ms, frames });
    LOCKED.store(true, Ordering::Relaxed);
}

/// Engages a persistent hold at `heading`/`pitch` (radians) in ONE mutex hold:
/// the lock and the persist flag are set together, so a look call between a
/// separate `set` and `set_persist` cannot see a reached one-shot and drop the
/// lock before persist is armed (the camhold-at-the-current-view engage race,
/// where the target equals the observed angle and `reached` is true on the
/// first correction). Resets the relearn count for this hold. `camhold`
/// uses this; a plain `set_camera` keeps [`set`].
pub fn set_persistent(heading: f32, pitch: f32) {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.set(Lock { heading: wrap(heading), pitch, until_ms: 0, frames: 0 });
    st.persist = true;
    RELEARNS.store(0, Ordering::Relaxed);
    LOCKED.store(true, Ordering::Relaxed);
}

/// Drops any pending `set_camera` (and the persistent hold).
pub fn clear() {
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.lock = None;
    st.persist = false;
    LOCKED.store(false, Ordering::Relaxed);
}

/// Sets whether a hold is on (see [`engaged`]).
pub fn set_engaged(on: bool) {
    ENGAGED.store(on, Ordering::Release);
}

/// A hold of the follow camera is on: its auto-center stays out.
pub fn engaged() -> bool {
    ENGAGED.load(Ordering::Acquire)
}

/// Whether the persistent hold is on.
pub fn persist_on() -> bool {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).persist
}

/// How many times the persistent hold re-learned under fire since engage (the
/// title fought the hold and the hold survived instead of dropping). A growing
/// count is the positive signal that the hold is correcting against a takeover;
/// zero with `persist` on and a still view means no fight, not no observation.
pub fn hold_relearns() -> u64 {
    RELEARNS.load(Ordering::Relaxed)
}

/// Called by the hook once per look call: what to add to the look block.
/// `now_ms` is the engine clock.
pub fn correction(now_ms: u32) -> Step {
    if !LOCKED.load(Ordering::Relaxed) {
        return Step::None;
    }
    let obs = observed();
    let Some((h, p)) = obs.angles else { return Step::None };
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let out = st.step(obs.seq, h, p, now_ms);
    if st.lock.is_none() {
        LOCKED.store(false, Ordering::Relaxed);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in for the title: the look block turns the camera by
    /// `sign * gain * delta` per axis, `lag` observations late, and the
    /// follow camera may drift on its own.
    struct Plant {
        h: f32,
        p: f32,
        sign_h: f32,
        sign_p: f32,
        gain: f32,
        drift_h: f32,
        pending: Vec<(f32, f32)>,
        lag: usize,
    }

    impl Plant {
        fn new(sign_h: f32, sign_p: f32, gain: f32) -> Self {
            Self { h: 0.3, p: 0.0, sign_h, sign_p, gain, drift_h: 0.0, pending: Vec::new(), lag: 0 }
        }

        fn apply(&mut self, d: (f32, f32)) {
            self.pending.push(d);
            if self.pending.len() > self.lag {
                let (dh, dp) = self.pending.remove(0);
                self.h = wrap(self.h + self.sign_h * self.gain * dh);
                self.p += self.sign_p * self.gain * dp;
            }
        }
    }

    struct Run {
        abandoned: Option<Abandon>,
        final_err: f32,
        max_pitch_err: f32,
        max_step: f32,
    }

    /// Drives `Ctl` against `plant` for `frames` observations; `flip_every`
    /// turns the plant's signs round every that many frames (0: never).
    fn run(plant: &mut Plant, target: (f32, f32), frames: u32, flip_every: u32) -> Run {
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: target.0, pitch: target.1, until_ms: 0, frames });
        let mut out = Run { abandoned: None, final_err: 0.0, max_pitch_err: 0.0, max_step: 0.0 };
        let start_pitch_err = (target.1 - plant.p).abs();
        for i in 1..=frames {
            if flip_every != 0 && i % flip_every == 0 {
                plant.sign_h = -plant.sign_h;
                plant.sign_p = -plant.sign_p;
            }
            plant.h = wrap(plant.h + plant.drift_h);
            match ctl.step(u64::from(i), plant.h, plant.p, 0) {
                Step::Fix(dh, dp) => {
                    out.max_step = out.max_step.max(dh.abs()).max(dp.abs());
                    plant.apply((dh, dp));
                }
                Step::Abandoned(a) => {
                    out.abandoned = Some(a);
                    break;
                }
                Step::None => {}
            }
            out.max_pitch_err = out.max_pitch_err.max((target.1 - plant.p).abs());
        }
        out.final_err = wrap(target.0 - plant.h).hypot(target.1 - plant.p);
        assert!(out.max_pitch_err <= start_pitch_err + 1.0, "pitch error ran away: {}", out.max_pitch_err);
        out
    }

    #[test]
    fn wraps() {
        assert!((wrap(0.5) - 0.5).abs() < 1e-6);
        assert!((wrap(-4.0) - (2.0 * PI - 4.0)).abs() < 1e-5);
        assert!((wrap(2.0 * PI + 0.25) - 0.25).abs() < 1e-5);
        assert_eq!(wrap(f32::NAN), 0.0);
    }

    #[test]
    fn a_step_never_exceeds_the_clamp() {
        // Must fail without the clamp: the old loop asked for the whole 2.5 rad.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 2.5, pitch: 1.5, until_ms: 0, frames: 10 });
        let Step::Fix(dh, dp) = ctl.step(1, 0.0, 0.0, 0) else { panic!("no correction") };
        assert!((dh - MAX_STEP).abs() < 1e-6 && (dp - MAX_STEP).abs() < 1e-6, "{dh} {dp}");
        // And a small error is given whole.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 0.05, pitch: 0.0, until_ms: 0, frames: 10 });
        let Step::Fix(dh, _) = ctl.step(1, 0.0, 0.0, 0) else { panic!("no correction") };
        assert!((dh - 0.05).abs() < 1e-6);
    }

    #[test]
    fn a_matching_block_converges() {
        let mut plant = Plant::new(1.0, 1.0, 1.0);
        let r = run(&mut plant, (2.0, 0.4), 200, 0);
        assert!(r.abandoned.is_none() && r.final_err <= TOLERANCE, "{:?} {}", r.abandoned, r.final_err);
        assert!(r.max_step <= MAX_STEP + 1e-6);
    }

    #[test]
    fn an_opposite_block_converges_or_is_dropped_never_grows() {
        // Must fail without the guard: the first guess (+1) is wrong here.
        let mut plant = Plant::new(-1.0, -1.0, 1.0);
        let r = run(&mut plant, (2.0, 0.4), 750, 0);
        assert!(r.abandoned.is_some() || r.final_err <= TOLERANCE, "grew: {}", r.final_err);
        assert!(r.final_err <= TOLERANCE, "an opposite block is learnable: {}", r.final_err);
    }

    #[test]
    fn each_axis_learns_its_own_sign() {
        // Must fail with one sign shared by both axes: heading right, pitch inverted.
        let mut plant = Plant::new(1.0, -1.0, 1.0);
        let r = run(&mut plant, (1.0, 0.6), 750, 0);
        assert!(r.abandoned.is_none() && r.final_err <= TOLERANCE, "{:?} {}", r.abandoned, r.final_err);
    }

    #[test]
    fn a_block_that_turns_too_far_converges_or_is_dropped() {
        // Must fail without the damping and the guard: a gain of 3 doubles the error each step.
        let mut plant = Plant::new(1.0, 1.0, 3.0);
        let r = run(&mut plant, (0.5, 0.0), 750, 0);
        assert!(r.abandoned.is_some() || r.final_err <= TOLERANCE, "grew: {}", r.final_err);
    }

    #[test]
    fn a_block_that_flips_sign_every_few_frames_is_dropped() {
        // Must fail without the guard: the learned sign is wrong half the time.
        let mut plant = Plant::new(1.0, 1.0, 1.0);
        let r = run(&mut plant, (3.0, 1.0), 750, 3);
        let a = r.abandoned.expect("a loop that cannot be learned is dropped");
        assert!(a.after > a.before, "{a:?}");
        assert!(r.final_err < 4.0);
    }

    #[test]
    fn a_late_block_converges_or_is_dropped() {
        let mut plant = Plant::new(1.0, 1.0, 1.0);
        plant.lag = 2;
        let r = run(&mut plant, (1.5, 0.3), 750, 0);
        assert!(r.abandoned.is_some() || r.final_err <= 0.05, "{}", r.final_err);
    }

    #[test]
    fn a_wrong_sign_small_gain_block_is_dropped_not_spun() {
        // Must fail without the gain-independent no-progress backstop: a wrong
        // sign whose block moves only 0.3 of the asked delta is invisible to both
        // the sign learner and the growth guard (each needs > 0.5), so the error
        // grows every observation and the camera spins forever. The backstop drops it after a few no-progress observations.
        let mut plant = Plant::new(-1.0, -1.0, 0.3);
        let r = run(&mut plant, (2.0, 0.4), 750, 0);
        assert!(r.abandoned.is_some(), "a small-gain wrong sign must be dropped, not spun: {}", r.final_err);
        assert!(r.final_err < 4.0, "dropped early, the error stays bounded: {}", r.final_err);
    }

    #[test]
    fn a_constant_amplitude_oscillation_is_dropped() {
        // Must fail without the backstop: a correct sign with loop gain 2 gives
        // e -> -e, a constant-amplitude oscillation (err == previous err). The
        // growth guard never fires (no growth) and `reached` is never true, so the
        // "hold" moves the camera for its whole duration.
        // The backstop resets only on a real reduction, so the oscillation trips it.
        let mut plant = Plant::new(1.0, 1.0, 2.0);
        let r = run(&mut plant, (0.5, 0.0), 750, 0);
        assert!(r.abandoned.is_some(), "a constant-amplitude oscillation is not a hold: {}", r.final_err);
    }

    #[test]
    fn a_strike_flips_only_the_axis_that_moved_opposite() {
        // Must fail when the strike flips both signs: here only heading moved
        // opposite to its asked delta (and by less than half, so the learner stays
        // silent), while pitch overshot in the asked direction. The combined error
        // grew enough for a strike, but only heading's sign may flip.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 1.0, pitch: 0.05, until_ms: 0, frames: 100 });
        let Step::Fix(..) = ctl.step(1, 0.0, 0.0, 0) else { panic!("first correction") };
        let Step::Fix(..) = ctl.step(2, -0.085, 0.25, 0) else { panic!("a strike is answered, not dropped") };
        assert_eq!(ctl.sign_h, -1.0, "the faulty heading axis flips");
        assert_eq!(ctl.sign_p, 1.0, "pitch turned the right way: its sign must not flip");
    }

    #[test]
    fn slow_drift_does_not_abandon_a_good_hold() {
        let mut plant = Plant::new(1.0, 1.0, 1.0);
        plant.drift_h = 0.004;
        let r = run(&mut plant, (0.0, 0.0), 750, 0);
        assert!(r.abandoned.is_none(), "{:?}", r.abandoned);
        assert!(r.final_err < 0.02, "{}", r.final_err);
    }

    #[test]
    fn an_abandon_resets_the_learned_state() {
        let mut ctl = Ctl::new();
        ctl.sign_h = -1.0;
        ctl.set(Lock { heading: 1.0, pitch: 0.0, until_ms: 0, frames: 100 });
        let Step::Fix(..) = ctl.step(1, 0.0, 0.0, 0) else { panic!() };
        // Grows twice whatever the sign.
        let Step::Fix(..) = ctl.step(2, -0.5, 0.0, 0) else { panic!("first growth is answered") };
        let Step::Abandoned(a) = ctl.step(3, -1.2, 0.0, 0) else { panic!("second growth drops it") };
        assert!(a.after > a.before);
        assert!(ctl.lock.is_none());
        assert_eq!((ctl.sign_h, ctl.sign_p, ctl.gain), (1.0, 1.0, 1.0));
    }

    #[test]
    fn corrects_once_per_observation_and_learns_sign() {
        let mut ctl = Ctl::new();
        assert_eq!(ctl.step(1, 0.0, 0.0, 0), Step::None);
        ctl.set(Lock { heading: 1.0, pitch: 0.1, until_ms: 0, frames: 0 });
        let Step::Fix(dh, dp) = ctl.step(1, 0.0, 0.0, 1000) else { panic!("first correction") };
        assert!((dh - MAX_STEP).abs() < 1e-5 && (dp - 0.1).abs() < 1e-5);
        // No new observation yet: no second correction (it would overshoot).
        assert_eq!(ctl.step(1, 0.0, 0.0, 1016), Step::None);
        // The camera moved the other way: the block's sign is inverted.
        let Step::Fix(dh, _) = ctl.step(2, -MAX_STEP, -0.1, 1032) else { panic!("after the sign flip") };
        assert!(dh < 0.0, "sign flipped, got {dh}");
        // Now it moves as asked (inverted block): reached ends the one-shot.
        assert_eq!(ctl.step(3, 1.0, 0.1, 1048), Step::None);
        assert!(ctl.lock.is_none());
    }

    #[test]
    fn a_hold_keeps_the_lock_past_reaching_it() {
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 0.0, pitch: 0.0, until_ms: 2500, frames: 0 });
        assert_eq!(ctl.step(1, 0.0, 0.0, 2016), Step::None);
        assert!(ctl.lock.is_some());
        assert!(matches!(ctl.step(2, 0.3, 0.0, 2032), Step::Fix(..)));
        assert_eq!(ctl.step(3, 0.0, 0.0, 2600), Step::None);
        assert!(ctl.lock.is_none());
    }

    /// The process-wide state: the tests that use it take turns, the flight's too.
    use super::super::fly::GLOBALS;

    #[test]
    fn the_global_loop_publishes_only_real_observations() {
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        // Must fail without the 0/0 guard: the load screen's zeroed floats looked valid.
        observe(0.0, 0.0);
        let o = observed();
        assert_eq!((o.angles, o.seq), (None, 0));
        observe(0.0, 0.0);
        assert_eq!(observed().angles, None);
        observe(0.5, 0.0);
        let o = observed();
        assert_eq!((o.angles, o.seq), (Some((0.5, 0.0)), 1));
        // A genuine 0/0 after a real reading is accepted.
        observe(0.0, 0.0);
        assert_eq!((observed().angles, observed().seq), (Some((0.0, 0.0)), 2));

        assert_eq!(correction(0), Step::None);
        set(1.0, 0.2, 0, Some(1000));
        assert!(is_locked());
        let Step::Fix(dh, dp) = correction(1000) else { panic!("first correction") };
        assert!((dh - MAX_STEP).abs() < 1e-5 && (dp - 0.2f32.min(MAX_STEP)).abs() < 1e-5);
        assert_eq!(correction(1016), Step::None);
        clear();
        assert!(!is_locked());
    }

    #[test]
    fn persist_keeps_the_lock_past_reaching_it_and_past_its_timer() {
        // Must fail without the persistent hold: a timed lock that has reached
        // its target and run past `until_ms` drops itself (the one-shot path).
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 0.0, pitch: 0.0, until_ms: 1000, frames: 0 });
        ctl.persist = true;
        // At the target, well past until_ms: the hold stays.
        assert_eq!(ctl.step(1, 0.0, 0.0, 5000), Step::None);
        assert!(ctl.lock.is_some(), "a persistent hold never expires on its own");
        // Drift away from the target is still corrected, and the hold stays.
        assert!(matches!(ctl.step(2, 0.3, 0.0, 5032), Step::Fix(..)));
        assert!(ctl.lock.is_some());
    }

    #[test]
    fn a_plain_set_resets_the_persistent_hold() {
        // camhold engages with set() then persist; a later plain
        // set_camera must not inherit the persistent hold.
        let mut ctl = Ctl::new();
        ctl.persist = true;
        ctl.set(Lock { heading: 0.0, pitch: 0.0, until_ms: 0, frames: 0 });
        assert!(!ctl.persist, "set() is one-shot/timed unless camhold re-arms it");
    }

    #[test]
    fn persist_survives_the_idle_cinematic_drift() {
        // MUST FAIL without the persist relearn: a constant pan above JUDGE_MIN
        // gives a constant tracking error (err == the last err on every judged
        // observation), so the gain-independent STUCK_LIMIT backstop drops the
        // hold after 4 and the idle cinematic owns the view (a bench run was
        // void by it: camera jumps of 76/167 deg). A persistent hold re-learns instead
        // and keeps correcting toward the target for the whole window.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 0.0, pitch: 0.0, until_ms: 0, frames: 0 });
        ctl.persist = true;
        let mut h = 0.3f32;
        let drift = 0.02f32; // ~1.1 deg per observation, above JUDGE_MIN (0.005)
        let r0 = hold_relearns();
        for i in 1..=750u64 {
            h = wrap(h + drift);
            match ctl.step(i, h, 0.0, 0) {
                Step::Fix(dh, _) => h = wrap(h + dh),
                Step::Abandoned(_) => panic!("a persistent hold is never dropped at obs {i}"),
                Step::None => {}
            }
            assert!(ctl.lock.is_some(), "the hold survives the fight at obs {i}");
        }
        assert!(wrap(0.0 - h).abs() < 0.05, "the view stays near the target: {h}");
        assert!(hold_relearns() > r0, "the fight is counted, not silent");
    }

    #[test]
    fn without_persist_the_hold_expires() {
        // Positive control for the persist mechanism (the task's must-fail):
        // drop the flag and the very same hold dies two ways.
        // (1) At the target past its timer: the one-shot/timed path expires.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 0.0, pitch: 0.0, until_ms: 1000, frames: 0 });
        assert_eq!(ctl.step(1, 0.0, 0.0, 5000), Step::None);
        assert!(ctl.lock.is_none(), "without persist the timed hold expires");
        // (2) Under the same constant cinematic drift: the backstop drops it.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 0.0, pitch: 0.0, until_ms: 0, frames: 0 });
        let mut h = 0.3f32;
        let mut dropped = false;
        for i in 1..=60u64 {
            h = wrap(h + 0.02);
            match ctl.step(i, h, 0.0, 0) {
                Step::Fix(dh, _) => h = wrap(h + dh),
                Step::Abandoned(_) => { dropped = true; break; }
                Step::None => {}
            }
        }
        assert!(dropped, "without persist the cinematic drift drops the hold");
        assert!(ctl.lock.is_none());
    }

    #[test]
    fn persist_relearns_instead_of_dropping_on_growth() {
        // MUST FAIL without the persist gate on the growth backstop: a block
        // whose sign flips every few frames grows the error twice and a plain
        // set_camera is dropped (Step::Abandoned). A persistent hold re-learns
        // and keeps the lock instead.
        let mut ctl = Ctl::new();
        ctl.set(Lock { heading: 1.0, pitch: 0.0, until_ms: 0, frames: 0 });
        ctl.persist = true;
        let mut plant = Plant::new(1.0, 1.0, 1.0);
        for i in 1..=300u64 {
            if i % 3 == 0 {
                plant.sign_h = -plant.sign_h;
            }
            match ctl.step(i, plant.h, plant.p, 0) {
                Step::Fix(dh, dp) => plant.apply((dh, dp)),
                Step::Abandoned(_) => panic!("a persistent hold is never dropped on growth"),
                Step::None => {}
            }
            assert!(ctl.lock.is_some(), "the hold survives the growth fight at obs {i}");
        }
    }

    #[test]
    fn persistent_engage_arms_lock_and_persist_together() {
        // The engage race: camhold {on:true} with no angles holds the CURRENT
        // view, so the first correction is already `reached`. With a separate
        // set() then set_persist(true), a look call between them sees a reached
        // one-shot (persist still false) and drops the lock: the hold is dead on
        // arrival. set_persistent arms the lock and persist under ONE mutex hold,
        // so both are true together with no window. (No observe() here: the
        // process-wide observation globals stay pristine for the global-loop
        // test; the reached-keeps-lock invariant is covered by the persist test
        // above at the Ctl level.)
        let _g = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        set_persistent(0.5, 0.1);
        assert!(is_locked(), "the lock is armed");
        assert!(persist_on(), "persist is armed in the same step (no race window)");
        assert_eq!(hold_relearns(), 0, "a fresh engage resets the fight counter");
        clear();
        assert!(!is_locked() && !persist_on());
    }

    #[test]
    fn a_one_shot_at_the_target_is_done_but_a_persistent_hold_stays() {
        // The contrast behind the engage race, at the Ctl level: a plain set
        // (persist false) whose target equals the current view is `reached` on
        // the first correction and drops; the same lock with persist armed stays.
        let mut plain = Ctl::new();
        plain.set(Lock { heading: 0.5, pitch: 0.1, until_ms: 0, frames: 0 });
        assert_eq!(plain.step(1, 0.5, 0.1, 0), Step::None);
        assert!(plain.lock.is_none(), "a one-shot at the target is done");
        let mut held = Ctl::new();
        held.set(Lock { heading: 0.5, pitch: 0.1, until_ms: 0, frames: 0 });
        held.persist = true;
        assert_eq!(held.step(1, 0.5, 0.1, 0), Step::None);
        assert!(held.lock.is_some(), "a persistent hold at the current view is alive");
    }
}
