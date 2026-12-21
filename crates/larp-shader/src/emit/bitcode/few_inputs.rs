//! `LARP_PS_FEW_INPUTS` (CAR-STALL-1, per program, off by default): DIAGNOSTIC, THE PICTURE IS
//! WRONG ON PURPOSE. Never a default.
//!
//! The card holds the inputs of every triangle a pixel wave covers for as long as the wave runs.
//! Offline a long pixel program that reads 35 to 47 input floats takes 8 to 13 times longer when
//! its pixels lie in small triangles (the car) than in large ones; one that reads 1 or 2 takes
//! under 3 times. This switch tells whether that is what the car's draws wait for in the game: a
//! named program reads only its first `n` different input floats, and every further one is given
//! one of those instead. The code stays as long as it was, nothing is folded away, and only the
//! number of inputs changes.
//!
//! `LARP_PS_FEW_INPUTS=<hash prefix of 8 to 16 hex digits>[:<n, 1 to 64>][+...]`; no `n`: 4.
//! Only whole floats with a register are replaced: positions, barycentrics and integers are read
//! as before, and the signature keeps every element, so the mesh programs fit as they did.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(test)]
thread_local! {
    /// Tests on this thread: the floats to keep whatever the environment says (0 off).
    pub(crate) static TEST: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn parse(v: Option<&str>) -> Vec<(String, u8)> {
    let mut out = Vec::new();
    for item in v.unwrap_or("").split(['+', ',']).map(str::trim).filter(|s| !s.is_empty()) {
        let (name, n) = item.split_once(':').unwrap_or((item, "4"));
        let name = name.to_ascii_lowercase();
        if (8..=16).contains(&name.len())
            && name.bytes().all(|b| b.is_ascii_hexdigit())
            && let Ok(n) = n.trim().parse::<u8>()
            && (1..=64).contains(&n)
        {
            out.push((name, n));
        }
    }
    out
}

/// The input floats program `h` keeps; 0: it is not named, and nothing of this file runs.
pub(crate) fn kept(h: u64) -> u8 {
    static NAMES: std::sync::OnceLock<Vec<(String, u8)>> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(n) = TEST.get() {
        return n;
    }
    let names = NAMES.get_or_init(|| parse(std::env::var("LARP_PS_FEW_INPUTS").ok().as_deref()));
    if h == 0 || names.is_empty() {
        return 0;
    }
    let full = format!("{h:016x}");
    names.iter().find(|(n, _)| full.starts_with(n.as_str())).map_or(0, |x| x.1)
}

/// A named program's key takes its count and this file; every other digest is `d` as it was.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let n = kept(h);
    if n == 0 {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_PS_FEW_INPUTS v1");
    k.update(&[n]);
    k.update(crate::key_text(include_str!("few_inputs.rs")).as_bytes());
    *k.finalize().as_bytes()
}

/// The float read in place of `(id, col)`: itself while fewer than `n` different ones are read,
/// then those in turn. `seen` is the program's list so far, with what each was given.
pub(crate) fn instead(n: u8, seen: &mut Vec<[(usize, u8); 2]>, id: usize, col: u8) -> (usize, u8) {
    if let Some(s) = seen.iter().find(|s| s[0] == (id, col)) {
        return s[1];
    }
    let n = usize::from(n);
    let given = if seen.len() < n { (id, col) } else { seen[seen.len() % n][1] };
    if seen.len() == n {
        MADE[0].fetch_add(1, Relaxed);
    }
    if seen.len() >= n {
        MADE[1].fetch_add(1, Relaxed);
    }
    seen.push([(id, col), given]);
    given
}

static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (programs with fewer inputs, floats no longer read) since the start.
pub fn counts() -> [u64; 2] {
    [0, 1].map(|i| MADE[i].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn few_inputs_names_and_keys() {
        assert!(parse(None).is_empty() && parse(Some("0,x,3b8e20bf:0,3b8e20bf:65,3b8e")).is_empty());
        assert_eq!(parse(Some("3B8E20BF+2af15279:12")), [("3b8e20bf".into(), 4), ("2af15279".into(), 12)]);
        let d = [7u8; 32];
        let with = |n| { TEST.set(Some(n)); let k = keyed(1, d); TEST.set(None); k };
        assert_eq!(with(0), d, "a program not named keeps its key");
        assert!(with(4) != d && with(4) != with(8), "must fail: the changed program has another's key");
        assert!(!crate::SWITCHES.contains(&"LARP_PS_FEW_INPUTS"), "the list must not enter every program's key");
    }

    #[test]
    fn few_inputs_reads_the_first_ones_again() {
        let mut seen = Vec::new();
        let got: Vec<_> = [(0, 0), (0, 1), (2, 0), (2, 1), (2, 0), (5, 3)].map(|(i, c)| instead(2, &mut seen, i, c)).into();
        assert_eq!(got, [(0, 0), (0, 1), (0, 0), (0, 1), (0, 0), (0, 0)]);
    }
}
