//! Explicit single-launch Lighting-only rotation, driven by native title present calls.
//! No caller can change shader, queue or launcher settings through this option.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

const BLOCK: u64 = 18_000_000;
const DISCARD: u64 = 2_000_000;
const MAX_EDGE_LAG: u64 = 500_000;
const MAX_PRESENT_GAP: u64 = 250_000;
const WARM: u64 = 5_000_000;
const WARM_FRAMES: u32 = 120;
const MAX_SAMPLES: usize = 10_000;
const ROTATIONS: u8 = 4;
pub(crate) const CHOICES: [&str; 4] = ["off", "on", "rotate-ab", "rotate-ba"];

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Mode {
    #[default]
    Off,
    On,
    Ab,
    Ba,
}
impl Mode {
    fn parse(value: &str) -> Option<Self> {
        CHOICES.iter().position(|v| v.eq_ignore_ascii_case(value)).map(|n| [Self::Off, Self::On, Self::Ab, Self::Ba][n])
    }
    fn name(self) -> &'static str { CHOICES[self as usize] }
    fn rotates(self) -> bool { matches!(self, Self::Ab | Self::Ba) }
    fn move_in(self, block: u8) -> bool {
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Ab => block % 2 == 1,
            Self::Ba => block % 2 == 0,
        }
    }
}

#[derive(Default)]
struct Bench {
    pending: Option<Mode>,
    mode: Mode,
    block: Option<Block>,
    last: Option<(u64, u64)>,
    warm_from: Option<u64>,
    warm_frames: u32,
    in_flight: u32,
    admitted: u32,
    sequence: u64,
    outcome: &'static str,
    restore_fault: bool,
    draining: bool,
}

struct Block {
    sequence: u64,
    index: u8,
    at: u64,
    first_frame: u64,
    moved: bool,
    samples: Vec<u32>,
    truncated: bool,
    phases: u32,
    moves: u32,
}

impl Block {
    fn measured(&self, us: u64) -> bool {
        us >= self.at.saturating_add(DISCARD) && us <= self.at.saturating_add(BLOCK)
    }
}

#[derive(Default)]
struct Update {
    closed: Option<Block>,
    began: Option<(u8, u64, bool)>,
    abort: Option<&'static str>,
}

impl Bench {
    fn warm(&self, us: u64) -> bool {
        self.warm_frames >= WARM_FRAMES
            && self.warm_from.is_some_and(|t| us.saturating_sub(t) >= WARM)
            && self.last.is_some_and(|(t, _)| us >= t && us - t <= MAX_PRESENT_GAP)
    }
    fn open(&mut self, index: u8, us: u64, frame: u64) -> (u8, u64, bool) {
        self.sequence += 1;
        let moved = self.mode.move_in(index);
        self.block = Some(Block { sequence: self.sequence, index, at: us, first_frame: frame, moved,
            samples: Vec::with_capacity(1500), truncated: false, phases: 0, moves: 0 });
        (index, frame, moved)
    }
    /// A failed restoration cannot be represented as primary or off.
    fn restoration_failed(&mut self) {
        self.restore_fault = true;
        self.block = None;
        self.pending = None;
        self.outcome = "fault: previous affinity may not have been restored; restart required";
    }
    fn stop_now(&mut self) {
        self.mode = Mode::Off;
        self.pending = None;
        self.block = None;
        self.draining = self.admitted != 0;
        self.outcome = if self.draining { "off admission closed; draining original affinity scopes" }
            else { "off: no phase migration is admitted" };
    }
    fn eligibility_lost(&mut self) {
        self.warm_from = None;
        self.warm_frames = 0;
        self.stop_now();
        self.outcome = "aborted: lost warm title-present eligibility; rearm explicitly after warmup";
    }
    fn phase_left(&mut self, admitted: bool) {
        self.in_flight = self.in_flight.saturating_sub(1);
        if admitted {
            self.admitted = self.admitted.saturating_sub(1);
        }
        if self.draining && self.admitted == 0 && !self.restore_fault {
            self.draining = false;
            if self.outcome.starts_with("off admission") {
                self.outcome = "off: all admitted affinity scopes restored";
            }
        }
    }
    fn present(&mut self, us: u64, frame: u64, qualified: bool) -> Update {
        if self.restore_fault {
            return Update::default();
        }
        let before = self.last.replace((us, frame));
        let continuous = before.is_some_and(|(last, n)| us > last && us - last <= MAX_PRESENT_GAP && frame == n.saturating_add(1));
        if qualified && continuous {
            let _ = self.warm_from.get_or_insert(us);
            self.warm_frames = self.warm_frames.saturating_add(1);
        } else {
            self.warm_from = None;
            self.warm_frames = 0;
        }
        let mut out = Update::default();
        if self.mode != Mode::Off && (!qualified || !continuous) {
            self.eligibility_lost();
            out.abort = Some(self.outcome);
            return out;
        }
        if self.in_flight == 0
            && let Some(next) = self.pending
            && (next == Mode::Off || self.warm(us))
        {
            if self.block.take().is_some() {
                out.abort = Some("cancelled by a new explicit control request");
            }
            self.pending = None;
            self.mode = next;
            self.outcome = "live";
            if next.rotates() {
                out.began = Some(self.open(0, us, frame));
            }
            return out;
        }
        let mut advance = false;
        if let Some(b) = self.block.as_mut() {
            if let Some((last, _)) = before
                && b.measured(last) && b.measured(us)
            {
                if b.samples.len() == MAX_SAMPLES {
                    b.truncated = true;
                } else {
                    b.samples.push((us-last).min(u64::from(u32::MAX)) as u32);
                }
            }
            let elapsed = us.saturating_sub(b.at);
            if elapsed >= BLOCK && elapsed <= BLOCK + MAX_EDGE_LAG && self.in_flight == 0 {
                advance = true;
            } else if elapsed > BLOCK + MAX_EDGE_LAG {
                self.stop_now();
                self.outcome = "aborted: no quiescent title-present edge within 500 ms";
                out.abort = Some(self.outcome);
            }
        }
        if advance {
            let previous = self.block.take().expect("only advance an open block");
            let next = previous.index + 1;
            out.closed = Some(previous);
            if next < ROTATIONS {
                out.began = Some(self.open(next, us, frame));
            } else {
                self.mode = Mode::Off;
                self.outcome = "complete: migration admission off, all affinity scopes drained";
            }
        }
        out
    }
    fn disarm_if_present_stale(&mut self, now: u64) -> bool {
        if self.restore_fault || self.mode == Mode::Off
            || self.last.is_some_and(|(last, _)| now.saturating_sub(last) <= MAX_PRESENT_GAP)
        {
            return false;
        }
        self.eligibility_lost();
        true
    }
    fn effective(&self) -> bool {
        !self.restore_fault && (self.mode == Mode::On || self.block.as_ref().is_some_and(|block| block.moved))
    }
}

fn state() -> MutexGuard<'static, Bench> {
    static STATE: OnceLock<Mutex<Bench>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Bench::default())).lock().unwrap_or_else(|e| e.into_inner())
}

static ARMED: AtomicBool = AtomicBool::new(false);
static MOVE: AtomicBool = AtomicBool::new(false);

fn us(now: Instant) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    now.saturating_duration_since(*START.get_or_init(|| now)).as_micros().min(u128::from(u64::MAX)) as u64
}

pub(super) fn arm() {
    if larp_gpu::control::on_lighting_title_present(present) {
        ARMED.store(true, Ordering::Release);
        tracing::info!("lighting CCD bench armed on the verified local control port; native FG locked off, primary until explicitly requested");
    } else {
        tracing::warn!("lighting CCD bench not armed: unavailable local listener/observer or frame generation is not off");
    }
}
pub(super) fn armed() -> bool { ARMED.load(Ordering::Acquire) }

pub(super) fn request(value: &str) -> Result<String, String> {
    if !armed() { return Err("Lighting CCD benchmark was not armed at launch".into()); }
    let next = Mode::parse(value).ok_or("lighting_phase_ccd: off, on, rotate-ab, rotate-ba")?;
    let mut lock = state();
    if lock.restore_fault {
        return Err("Lighting CCD is faulted; previous affinity is not confirmed restored. Further moves disabled; restart this test process".into());
    }
    let was = lock.mode.name().to_owned();
    if next == Mode::Off {
        let cancelled = lock.block.is_some();
        lock.stop_now();
        // Suppress new migrations immediately even when no title present follows.
        // Tickets that already entered own their original-mask restoration.
        MOVE.store(false, Ordering::Release);
        if cancelled {
            tracing::warn!("lighting CCD block not usable: cancelled by explicit Off");
        }
    } else {
        lock.pending = Some(next);
    }
    Ok(was)
}

pub(super) fn snapshot() -> Option<(String, String)> {
    if !armed() { return None; }
    let b = state();
    let now = us(Instant::now());
    if b.restore_fault {
        return Some(("fault".into(), b.outcome.into()));
    }
    let pending = b.pending.map_or("none",Mode::name);
    Some((
        if b.draining { "draining".into() } else { b.mode.name().into() },
        format!("{}; pending {pending}; warm {}; effective secondary {}; in flight {}; block {}",
            b.outcome, b.warm(now), b.effective(), b.in_flight, b.block.as_ref().map_or(0, |v| v.index+1)),
    ))
}

/// Called from the restore guard, before the enclosing phase ticket is released.
pub(super) fn restore_failed() {
    if !armed() { return; }
    let mut bench = state();
    bench.restoration_failed();
    MOVE.store(false, Ordering::Release);
}

fn present(now: Instant, frame: u64, ready: bool) {
    let micros = us(now);
    let mut b = state();
    let result = b.present(micros, frame, ready);
    MOVE.store(b.effective(), Ordering::Release);
    drop(b);
    if let Some(why) = result.abort {
        tracing::warn!(frame, reason = why, "lighting CCD block not usable");
    }
    if let Some((block, first_frame, moved)) = result.began {
        tracing::info!(block = block + 1, first_frame, moved, discard_seconds = 2, sample_end_seconds = 18,
            "lighting CCD block began at title present");
    }
    if let Some(mut block) = result.closed {
        block.samples.sort_unstable();
        let n = block.samples.len();
        let expected = if block.moved { block.phases } else { 0 };
        let observed = block.phases as usize;
        let sufficient = n >= 100 && observed.abs_diff(n) <= (n/10).max(5);
        let valid = sufficient && !block.truncated && block.moves == expected;
        let sum: u64 = block.samples.iter().map(|&v| u64::from(v)).sum();
        let quantile = |pct: usize| block.samples.get(n.saturating_mul(pct).div_ceil(100).saturating_sub(1)).map(|&v| v as f64 / 1000.0);
        let mean_ms = (n != 0).then(|| sum as f64 / (1000.0*n as f64));
        tracing::info!(block = block.index + 1, first_frame = block.first_frame, next_frame = frame,
            actual_edge_lag_ms = micros.saturating_sub(block.at + BLOCK) / 1000,
            moved = block.moved, frames = n, phase_calls = block.phases, phase_moves = block.moves, truncated = block.truncated,
            valid, mean_ms = ?mean_ms, p95_ms = ?quantile(95), p99_ms = ?quantile(99),
            "lighting CCD block receipt (title-present intervals, not display FPS)");
    }
}

/// A whole callback retains this value. No port change can alter its affinity while it runs.
pub(super) struct Ticket { sequence: Option<u64>, measured: bool, admitted: bool }
impl Ticket {
    pub(super) fn begin() -> (Self, bool) {
        let mut b = state();
        let now = us(Instant::now());
        if b.disarm_if_present_stale(now) {
            MOVE.store(false, Ordering::Release);
            tracing::warn!("lighting CCD block not usable: title-present gap before guest callback");
        }
        let admitted = MOVE.load(Ordering::Acquire);
        b.in_flight += 1;
        b.admitted += u32::from(admitted);
        let block = b.block.as_ref();
        (Self { sequence: block.map(|v| v.sequence), measured: block.is_some_and(|v| v.measured(now)), admitted },
            admitted)
    }
    pub(super) fn finished(&self, moved_and_restored: bool) {
        if !self.measured { return; }
        let now = us(Instant::now());
        let mut b = state();
        if let Some(v) = b.block.as_mut()
            && Some(v.sequence) == self.sequence && v.measured(now)
        {
            v.phases += 1;
            v.moves += u32::from(moved_and_restored);
        }
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut b = state();
        b.phase_left(self.admitted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ready(b: &mut Bench, mode: Mode) -> (u64, u64) {
        b.pending = Some(mode);
        for f in 1..=201 { let _ = b.present(f*30_000, f, true); }
        let b0 = b.block.as_ref().expect("armed only after warm present sequence");
        assert!(b0.at >= WARM);
        (b0.at, b0.first_frame)
    }

    /// Move synthetic presents in 30ms steps without planting a long gap.
    fn until_before(b: &mut Bench, stop: u64) -> u64 {
        loop {
            let (last, seq) = b.last.unwrap();
            if last + 30_000 >= stop { return seq; }
            let _ = b.present(last + 30_000, seq + 1, true);
        }
    }

    #[test]
    fn ab_ba_reverse_and_no_start_until_qualified() {
        for (m,first) in [(Mode::Ab,false),(Mode::Ba,true)] {
            let mut b = Bench::default();
            b.pending = Some(m);
            for f in 1..=220 { assert!(b.present(f*33_333, f, false).began.is_none()); }
            assert!(b.block.is_none());
            let mut b = Bench::default();
            let (at, f) = ready(&mut b,m);
            assert_eq!(b.effective(),first);
            let previous=until_before(&mut b,at+BLOCK);
            let next = b.present(at+BLOCK,previous+1,true);
            assert!(next.closed.is_some());
            assert_ne!(b.effective(),first);
            assert!(b.block.as_ref().unwrap().first_frame>f);
        }
    }

    #[test]
    fn discard_present_intervals_and_wait_for_original_callback_restore() {
        let mut b = Bench::default();
        let (at, _)=ready(&mut b,Mode::Ab);
        let f=until_before(&mut b,at+DISCARD-10);
        b.present(at+DISCARD-10, f+1, true);
        b.present(at+DISCARD+10, f+2, true);
        b.present(at+DISCARD+20, f+3, true);
        assert_eq!(b.block.as_ref().unwrap().samples, [10]);
        let f=until_before(&mut b,at+BLOCK);
        b.in_flight=1;
        assert!(b.present(at+BLOCK, f+1, true).closed.is_none());
        assert!(!b.effective());
        b.in_flight=0;
        assert!(b.present(at+BLOCK+1, f+2, true).closed.is_some());
        assert!(b.effective());
    }

    #[test]
    fn continuity_and_overlong_in_flight_are_fail_closed() {
        let mut b = Bench::default();
        let (at,_)=ready(&mut b,Mode::Ba);
        let (_,f)=b.last.unwrap();
        assert!(b.present(at+DISCARD,f+2,true).abort.is_some());
        assert!(!b.effective());
        let mut b = Bench::default();
        let (at,_)=ready(&mut b,Mode::Ba);
        let f=until_before(&mut b,at+BLOCK);
        b.in_flight=1;
        assert!(b.present(at+BLOCK,f+1,true).closed.is_none());
        b.admitted=1; // the BA arm is secondary while the planted callback is still in flight.
        let target=at+BLOCK+MAX_EDGE_LAG+1;
        let f=until_before(&mut b,target);
        assert!(b.present(target,f+1,true).abort.is_some());
        assert!(!b.effective());
        assert!(b.draining, "the timeout has not restored the admitted scope yet");
        b.phase_left(true);
        assert!(!b.draining);
        assert!(b.outcome.contains("no quiescent"), "preserve failure reason after drain");
    }
    #[test]
    fn manual_on_rearms_only_after_loss_and_fresh_warmup() {
        let mut b = Bench::default();
        b.pending = Some(Mode::On);
        for f in 1..=201 { let _ = b.present(f*30_000, f, true); }
        assert!(b.effective());
        assert!(b.present(202*30_000, 202, false).abort.is_some());
        assert!(!b.effective());
        assert!(b.pending.is_none());
        for f in 203..=403 { let _ = b.present(f*30_000, f, true); }
        assert!(!b.effective(), "warmup alone did not rearm the manual request");
        b.pending=Some(Mode::On);
        let _ = b.present(404*30_000,404,true);
        assert!(b.effective(), "fresh request after warmup does arm");
    }

    #[test]
    fn restore_failure_cannot_publish_off_complete_or_resume() {
        let mut b = Bench::default();
        let (at,_)=ready(&mut b,Mode::Ba);
        let (_,f)=b.last.unwrap();
        b.in_flight=1;
        b.pending=Some(Mode::Off);
        b.restoration_failed();
        b.in_flight=0;
        assert!(b.present(at+BLOCK, f+1, true).closed.is_none());
        assert!(b.restore_fault);
        assert!(!b.effective());
        assert_eq!(b.mode.name(), "rotate-ba", "a failed restore is not a transition to off");
        assert!(b.pending.is_none());
        assert!(b.outcome.contains("may not have been restored"));
        b.pending=Some(Mode::On); // planted impossible port delivery: present must still fail closed.
        let _=b.present(at+BLOCK+1, f+2, true);
        assert!(!b.effective());
    }

    #[test]
    fn manual_off_admission_closes_without_another_present() {
        let mut b=Bench::default();
        b.mode=Mode::On;
        b.in_flight=2; // one treated callback, one primary callback.
        b.admitted=1;
        b.stop_now();
        assert!(!b.effective());
        assert!(b.draining);
        b.phase_left(true);
        assert_eq!(b.in_flight,1, "primary callback does not prolong migration drain");
        assert!(!b.draining);
        assert!(b.outcome.contains("restored"));
    }
    #[test]
    fn lost_native_present_gap_disarms_even_with_adjacent_tokens() {
        let mut b = Bench::default();
        let _ = ready(&mut b,Mode::Ba);
        let (last, f)=b.last.unwrap();
        assert!(b.present(last+MAX_PRESENT_GAP+1,f+1,true).abort.is_some());
        assert!(!b.effective());
        assert!(!b.warm(last+MAX_PRESENT_GAP+1));
    }

    #[test]
    fn paused_snapshot_not_warm_and_callback_cannot_erase_fault() {
        let mut b = Bench::default();
        let _ = ready(&mut b,Mode::Ba);
        let (last, _) = b.last.unwrap();
        assert!(b.warm(last));
        assert!(!b.warm(last + MAX_PRESENT_GAP + 1), "no clock-based warm claim while paused");
        b.restoration_failed();
        let fault = b.outcome;
        assert!(!b.disarm_if_present_stale(last + MAX_PRESENT_GAP + 1));
        assert_eq!(b.outcome, fault);
        assert!(b.restore_fault);
    }

    #[test]
    fn sample_buffer_overflow_marks_the_block_unusable() {
        let mut b=Bench::default();
        let (at,_)=ready(&mut b,Mode::Ba);
        let f=until_before(&mut b,at+DISCARD+100);
        b.present(at+DISCARD+100,f+1,true);
        b.block.as_mut().unwrap().samples.resize(MAX_SAMPLES, 10);
        b.present(at+DISCARD+101,f+2,true);
        let block=b.block.as_ref().unwrap();
        assert_eq!(block.samples.len(),MAX_SAMPLES);
        assert!(block.truncated);
    }

}
