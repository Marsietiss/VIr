//! Pad and keyboard input from the control port (`crate::control`, `LARP_CONTROL=1`): timed steps
//! written as `LARP_INPUT_SCRIPT`'s (`super::script`) and keys held for a while, on top of what the
//! host's devices do. Pad slot 0 is connected from the first steps on; before them, and always
//! without the port, the host's input goes through untouched.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::script::{Scripted, Step, What, When, parse};
use super::{KeyState, PadState, Rumbler, Source};

static ON: AtomicBool = AtomicBool::new(false);

/// The port is on; called before the title asks for its input.
pub(crate) fn turn_on() {
    ON.store(true, Relaxed);
}

/// Whether the port is on: without it what is asked here never reaches the title.
pub(crate) fn is_on() -> bool {
    ON.load(Relaxed)
}

/// Whether `text` is steps [`play`] takes.
#[cfg(test)]
pub(crate) fn readable(text: &str) -> bool {
    parse(text).is_ok_and(|steps| !steps.is_empty() && length(&steps).is_ok())
}

/// What the port asked for and no poll has taken yet, and the keys it holds.
struct Asked {
    steps: Vec<(Instant, Vec<Step>)>,
    release: bool,
    keys: Vec<(u8, Instant)>,
    /// When the last step asked for is over.
    until: Option<Instant>,
}

static ASKED: Mutex<Asked> = Mutex::new(Asked { steps: Vec::new(), release: false, keys: Vec::new(), until: None });

fn asked() -> MutexGuard<'static, Asked> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// The most steps of a list, and how far ahead one may lie.
const MOST: usize = 2000;
const FARTHEST: Duration = Duration::from_secs(600);
/// The most keys held at a time.
const KEYS: usize = 16;

/// When each step is over, the latest of them.
fn length(steps: &[Step]) -> Result<Duration, String> {
    let mut end = Duration::ZERO;
    for s in steps {
        let When::Seconds(at) = s.when else { return Err("the steps' times are `<seconds>s`, from now".into()) };
        let held = if let What::Press(_, held) = s.what { held } else { Duration::ZERO };
        end = end.max(at.saturating_add(held));
    }
    if end > FARTHEST { Err(format!("a step lies more than {} s ahead", FARTHEST.as_secs())) } else { Ok(end) }
}

/// Plays steps from now on, beside those still to happen: how many, and how many seconds they take.
pub(crate) fn play(text: &str) -> Result<(usize, f64), String> {
    let steps = parse(text).map_err(|(line, why)| format!("step {line}: {why}"))?;
    if steps.is_empty() || steps.len() > MOST {
        return Err(format!("1 to {MOST} steps are wanted"));
    }
    let (n, length, now) = (steps.len(), length(&steps)?, Instant::now());
    let mut a = asked();
    a.steps.push((now, steps));
    a.until = a.until.max(Some(now + length));
    Ok((n, length.as_secs_f64()))
}

/// The virtual key of a name (`W`, `SPACE`, `F10`, `0x45`); no mouse button.
pub(crate) fn key(name: &str) -> Option<u8> {
    super::mouse::parse_vk(name).filter(|&vk| vk >= 0x08)
}

/// Holds keys down for `time` from now.
pub(crate) fn hold(keys: &[u8], time: Duration) -> Result<(), String> {
    if keys.is_empty() || keys.len() > KEYS {
        return Err(format!("1 to {KEYS} keys are wanted"));
    }
    let until = Instant::now() + time;
    let mut a = asked();
    for &vk in keys {
        a.keys.retain(|k| k.0 != vk);
        a.keys.push((vk, until));
    }
    a.until = a.until.max(Some(until));
    Ok(())
}

/// Drops every step still to happen and lets go of everything the port holds.
pub(crate) fn release() {
    let mut a = asked();
    a.steps.clear();
    a.keys.clear();
    (a.release, a.until) = (true, None);
}

/// Seconds until the last step or key asked for is over; none when it is.
pub(crate) fn left() -> Option<f64> {
    let until = asked().until?;
    let left = until.saturating_duration_since(Instant::now());
    (left != Duration::ZERO).then(|| left.as_secs_f64())
}

struct Ported {
    script: Scripted,
    /// Steps were asked for: slot 0 is ours too from then on.
    used: bool,
}

impl Ported {
    fn take(&mut self) {
        let mut a = asked();
        if std::mem::take(&mut a.release) {
            self.script.rest();
        }
        for (at, steps) in a.steps.drain(..) {
            self.script.add(steps, at);
            self.used = true;
        }
    }
}

impl Source for Ported {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            self.take();
        }
        if self.used { self.script.pad(slot) } else { self.script.host.pad(slot) }
    }

    fn keys(&mut self) -> Vec<KeyState> {
        let mut keys = self.script.host.keys();
        let now = Instant::now();
        let held: Vec<u8> = {
            let mut a = asked();
            a.keys.retain(|k| k.1 > now);
            a.keys.iter().map(|k| k.0).filter(|&vk| keys.iter().all(|k| k.virtual_key != vk)).collect()
        };
        if !held.is_empty() {
            keys.extend(super::host::key_states(held.into_iter()));
        }
        keys
    }

    fn rumbler(&self) -> Rumbler {
        self.script.host.rumbler()
    }
}

/// `host` with the port's input on top, or `host` itself while the port is off.
pub(super) fn wrap(host: Box<dyn Source>) -> Box<dyn Source> {
    if !ON.load(Relaxed) {
        return host;
    }
    Box::new(Ported { script: Scripted::new(host, Instant::now(), Vec::new()), used: false })
}

#[cfg(test)]
mod tests {
    use super::super::{A, B};
    use super::*;

    struct Quiet;
    impl Source for Quiet {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumbler(&self) -> Rumbler {
            Box::new(|_, _, _| {})
        }
    }

    /// One test: the port's input is one state for the program.
    #[test]
    fn steps_and_keys_are_played_and_let_go() {
        assert!(wrap(Box::new(Quiet)).pad(0).is_none(), "off: the host's own source");
        let mut p = Ported { script: Scripted::new(Box::new(Quiet), Instant::now(), Vec::new()), used: false };
        assert!(p.pad(0).is_none(), "nothing asked: the host's pad, here none");
        for bad in ["", "1s jump", "f10 press A", "w1s press A", "601s press A"] {
            assert!(play(bad).is_err(), "{bad:?}");
        }
        let (n, seconds) = play("0s down A\n0s stick l 0 1\n0.05s up A\n30s press B 100\n").expect("played");
        assert_eq!(n, 4);
        assert!((seconds - 30.1).abs() < 1e-6);
        let pad = p.pad(0).expect("connected now");
        assert_eq!((pad.buttons, pad.left_y), (A, 1.0));
        assert!(p.pad(1).is_none());
        // A second list runs beside the first.
        play("0s press B 10000").expect("played");
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(p.pad(0).expect("a pad").buttons, B);
        assert!(left().is_some_and(|s| s > 25.0));

        assert_eq!((key("w"), key("F10"), key("LMB"), key("nothing")), (Some(b'W'), Some(0x79), None, None));
        assert!(hold(&[], Duration::from_secs(1)).is_err());
        hold(&[b'W'], Duration::from_secs(30)).expect("held");
        hold(&[b'D'], Duration::from_millis(1)).expect("held");
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(p.keys().iter().map(|k| k.virtual_key).collect::<Vec<_>>(), [b'W']);

        release();
        let pad = p.pad(0).expect("still connected");
        assert_eq!((pad.buttons, pad.left_y), (0, 0.0));
        assert!(p.keys().is_empty() && left().is_none());
    }
}
