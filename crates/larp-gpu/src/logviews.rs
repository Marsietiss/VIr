//! RT-SHIMMER-2 (`LARP_LOG_VIEWS=<program>[,<program>...]`): the textures a compute program's
//! tables show it, each as the title describes it and as the host view made of it.
//!
//! A program that keeps a word in a texture (a history count and value, a "nothing traced" mark)
//! reads the same bits on the console whatever the texture's format is; on this card it does not:
//! a gather from a float format returns zero for every pattern that is a denormal as a float and
//! another NaN for a NaN pattern, a store through a float-typed handle saturates in a 16-bit or
//! 8-bit integer format, and integer formats keep their bits both ways (measured by
//! `card_probe_of_replacement_forms` in `larp-shader`). Which case a site is in is decided by the
//! format of the view the program is really given, which no other line of the log says.
//!
//! With the switch, each named program (a prefix of its hash, 4 to 16 hex digits) gets, at each of
//! its first [`BINDS`] compute binds, one line for every texture among the table entries it reads
//! (those it names and those a bind selects for it): the root parameter and the entry's byte
//! offset in the table (the offset the program adds: `+800` is entry 25), whether it is a shader
//! or an unordered view, the title's texture (its object's address, which tells the textures of a
//! ring apart) and view as it describes them, and the host texture
//! and the view the host makes of it, with its format's name and how a program reads it. After
//! those binds a line is said only for an entry whose text changed, up to [`CHANGES`] a program.
//! A named program with no compute bind after [`MISSING_AFTER`] compute binds is said once.
//!
//! The lines are made by the rules the slot's maker has (`crate::descriptor::host`,
//! `texture_facts`), after the bind has stood its tables: nothing is made, kept or written for
//! them, the bind is the same with and without the switch. (The format rule's own counters,
//! `crate::formatviews`, count these looks too while the switch is on.) Unset, empty, `0` or
//! `off`: off, nothing is read or kept.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// The switch's name.
pub(crate) const SWITCH: &str = "LARP_LOG_VIEWS";

/// The compute binds of a program whose textures are all said.
const BINDS: u32 = 3;

/// The most lines said for a program's changed entries after those binds.
const CHANGES: u32 = 64;

/// The count of compute binds after which the named programs not yet bound are said.
const MISSING_AFTER: u64 = 20_000;

/// The programs named, and the names refused: a name is a prefix of a hash, 4 to 16 hex digits.
fn parse(value: Option<&str>) -> (Vec<String>, Vec<String>) {
    let v = value.unwrap_or("").trim();
    if matches!(v, "" | "0" | "off") {
        return (Vec::new(), Vec::new());
    }
    let (mut taken, mut refused) = (Vec::new(), Vec::new());
    for name in v.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let hex = name.to_ascii_lowercase();
        if (4..=16).contains(&hex.len()) && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            if !taken.contains(&hex) {
                taken.push(hex);
            }
        } else {
            refused.push(name.to_owned());
        }
    }
    (taken, refused)
}

fn programs() -> &'static [String] {
    let asked = ASKED.load(std::sync::atomic::Ordering::Acquire);
    if !asked.is_null() {
        // SAFETY: a list [`ask`] made and never gives back.
        return unsafe { &*asked };
    }
    static PROGRAMS: OnceLock<Vec<String>> = OnceLock::new();
    PROGRAMS.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        let (taken, refused) = parse(value.as_deref());
        if !refused.is_empty() {
            tracing::warn!(
                "{SWITCH}: not a program (a prefix of its hash, 4 to 16 hex digits), left out: {}",
                refused.join(", ")
            );
        }
        if taken.is_empty() {
            if value.as_deref().is_some_and(|v| !matches!(v.trim(), "" | "0" | "off")) {
                tracing::warn!("{SWITCH}: no program named: NOTHING is logged");
            }
        } else {
            tracing::info!(
                "{SWITCH}: on for {}: the textures each reads at its first {BINDS} compute binds, then the changed ones; \
                 the binds themselves are unchanged",
                taken.join(", ")
            );
        }
        taken
    })
}

/// Whether the switch names a program.
pub(crate) fn wanted() -> bool {
    !programs().is_empty()
}

/// The programs the control port names (`crate::control`), in place of the switch's; null: none. A
/// list stays for the rest of the run, since a recording thread may be reading it.
static ASKED: std::sync::atomic::AtomicPtr<Vec<String>> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// The control port's programs from here on, as [`SWITCH`] writes them; how many they are.
pub(crate) fn ask(value: &str) -> Result<usize, String> {
    let (taken, refused) = parse(Some(value));
    if !refused.is_empty() {
        return Err(format!("not a program (a prefix of its hash, 4 to 16 hex digits): {}", refused.join(", ")));
    }
    if taken.is_empty() {
        return Err("no program is named".into());
    }
    let n = taken.len();
    begin(Box::into_raw(Box::new(taken)));
    Ok(n)
}

/// The switch's programs again.
pub(crate) fn unask() {
    begin(std::ptr::null_mut());
}

/// Another list of programs: the counts start again.
fn begin(programs: *mut Vec<String>) {
    let mut state = state();
    *state = State::default();
    ASKED.store(programs, std::sync::atomic::Ordering::Release);
}

/// What was said for the programs [`ask`] named, and how often each was bound.
pub(crate) fn asked() -> (Vec<String>, Vec<(String, u32)>) {
    if ASKED.load(std::sync::atomic::Ordering::Acquire).is_null() {
        return Default::default();
    }
    let names = programs();
    let s = state();
    let count = |k: usize| s.counts.get(k).map_or(0, |c| c.0);
    (s.lines.clone(), names.iter().enumerate().map(|(k, n)| (n.clone(), count(k))).collect())
}

/// A watched program's bind: which of the named programs, and which of its binds (from 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Turn {
    program: usize,
    bind: u32,
}

/// What is kept between binds.
#[derive(Default)]
struct State {
    /// By pipeline and translation: the named program it is, if one.
    known: HashMap<(usize, usize), Option<usize>>,
    /// By named program: its binds so far, and the lines said for changed entries.
    counts: Vec<(u32, u32)>,
    /// By named program, root parameter and entry: the text last said.
    last: HashMap<(usize, u8, u32), String>,
    /// The compute binds seen, of any program.
    binds: u64,
    missing_said: bool,
    /// The lines said for the control port's programs ([`asked`]).
    lines: Vec<String>,
}

impl State {
    /// A compute bind of the program `known` names (`hash` asked once for each pipeline and
    /// translation): its turn if it is a named one, and the named programs to be said missing.
    fn bind(
        &mut self,
        names: &[String],
        key: (usize, usize),
        hash: impl FnOnce() -> Option<String>,
    ) -> (Option<Turn>, Option<Vec<String>>) {
        if self.counts.len() < names.len() {
            self.counts.resize(names.len(), (0, 0));
        }
        self.binds += 1;
        let program = *self
            .known
            .entry(key)
            .or_insert_with(|| hash().and_then(|h| names.iter().position(|n| h.starts_with(n.as_str()))));
        let turn = program.map(|program| {
            self.counts[program].0 = self.counts[program].0.saturating_add(1);
            Turn { program, bind: self.counts[program].0 }
        });
        let missing = (self.binds >= MISSING_AFTER && !self.missing_said).then(|| {
            self.missing_said = true;
            names.iter().zip(&self.counts).filter(|(_, c)| c.0 == 0).map(|(n, _)| n.clone()).collect()
        });
        (turn, missing)
    }

    /// Whether the entry's line is said: every one at the first binds, then a changed one while
    /// the program has changes left.
    fn says(&mut self, turn: Turn, slot: u8, entry: u32, facts: &str) -> bool {
        let key = (turn.program, slot, entry);
        let changed = self.last.get(&key).is_none_or(|last| last != facts);
        if turn.bind > BINDS {
            let count = &mut self.counts[turn.program].1;
            if !changed || *count >= CHANGES {
                return false;
            }
            *count += 1;
        }
        if changed {
            self.last.insert(key, facts.to_owned());
        }
        true
    }
}

fn state() -> std::sync::MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// A compute bind of the stage of `pipeline` translated as `translated`: its turn if the switch
/// names its program (`hash`, asked once).
pub(crate) fn bind(pipeline: usize, translated: usize, hash: impl FnOnce() -> Option<String>) -> Option<Turn> {
    let names = programs();
    let (turn, missing) = state().bind(names, (pipeline, translated), hash);
    if let Some(missing) = missing {
        if missing.is_empty() {
            tracing::info!("{SWITCH}: every named program has had a compute bind");
        } else {
            tracing::warn!(
                "{SWITCH}: NOTHING logged yet for {}: no compute bind of such a program in the first {MISSING_AFTER} \
                 compute binds (not dispatched in this scene, or not a compute program)",
                missing.join(", ")
            );
        }
    }
    if let Some(t) = turn
        && t.bind <= BINDS
    {
        tracing::info!("{SWITCH}: {} bind {} of its first {BINDS}:", names[t.program], t.bind);
    }
    turn
}

/// The line of one entry.
fn line(program: &str, bind: u32, slot: u8, entry: u32, facts: &str) -> String {
    format!("{SWITCH}: {program} bind {bind} table at root parameter {slot} +{} (entry {entry}): {facts}", entry * 32)
}

/// The texture at `entry` of the table at root parameter `slot`, as `facts` says it
/// (`crate::descriptor::host::texture_facts`).
pub(crate) fn entry(turn: Turn, slot: u8, entry: u32, facts: &str) {
    let mut state = state();
    // (Another list may have been named since the bind.)
    let Some(program) = programs().get(turn.program) else { return };
    if turn.program >= state.counts.len() || !state.says(turn, slot, entry, facts) {
        return;
    }
    let line = line(program, turn.bind, slot, entry, facts);
    if !ASKED.load(std::sync::atomic::Ordering::Relaxed).is_null() && state.lines.len() < 1000 {
        state.lines.push(line.clone());
    }
    drop(state);
    tracing::info!("{line}");
}

/// A host format's name (DXGI's, without the prefix), or `?` for one not listed.
pub(crate) fn format_name(format: u32) -> &'static str {
    match format {
        0 => "UNKNOWN",
        1 => "R32G32B32A32_TYPELESS",
        2 => "R32G32B32A32_FLOAT",
        3 => "R32G32B32A32_UINT",
        4 => "R32G32B32A32_SINT",
        9 => "R16G16B16A16_TYPELESS",
        10 => "R16G16B16A16_FLOAT",
        11 => "R16G16B16A16_UNORM",
        12 => "R16G16B16A16_UINT",
        13 => "R16G16B16A16_SNORM",
        14 => "R16G16B16A16_SINT",
        15 => "R32G32_TYPELESS",
        16 => "R32G32_FLOAT",
        17 => "R32G32_UINT",
        18 => "R32G32_SINT",
        19 => "R32G8X24_TYPELESS",
        20 => "D32_FLOAT_S8X24_UINT",
        21 => "R32_FLOAT_X8X24_TYPELESS",
        22 => "X32_TYPELESS_G8X24_UINT",
        23 => "R10G10B10A2_TYPELESS",
        24 => "R10G10B10A2_UNORM",
        25 => "R10G10B10A2_UINT",
        26 => "R11G11B10_FLOAT",
        27 => "R8G8B8A8_TYPELESS",
        28 => "R8G8B8A8_UNORM",
        29 => "R8G8B8A8_UNORM_SRGB",
        30 => "R8G8B8A8_UINT",
        31 => "R8G8B8A8_SNORM",
        32 => "R8G8B8A8_SINT",
        33 => "R16G16_TYPELESS",
        34 => "R16G16_FLOAT",
        35 => "R16G16_UNORM",
        36 => "R16G16_UINT",
        37 => "R16G16_SNORM",
        38 => "R16G16_SINT",
        39 => "R32_TYPELESS",
        40 => "D32_FLOAT",
        41 => "R32_FLOAT",
        42 => "R32_UINT",
        43 => "R32_SINT",
        44 => "R24G8_TYPELESS",
        45 => "D24_UNORM_S8_UINT",
        46 => "R24_UNORM_X8_TYPELESS",
        47 => "X24_TYPELESS_G8_UINT",
        48 => "R8G8_TYPELESS",
        49 => "R8G8_UNORM",
        50 => "R8G8_UINT",
        51 => "R8G8_SNORM",
        52 => "R8G8_SINT",
        53 => "R16_TYPELESS",
        54 => "R16_FLOAT",
        55 => "D16_UNORM",
        56 => "R16_UNORM",
        57 => "R16_UINT",
        58 => "R16_SNORM",
        59 => "R16_SINT",
        60 => "R8_TYPELESS",
        61 => "R8_UNORM",
        62 => "R8_UINT",
        63 => "R8_SNORM",
        64 => "R8_SINT",
        65 => "A8_UNORM",
        67 => "R9G9B9E5_SHAREDEXP",
        70 => "BC1_TYPELESS",
        71 => "BC1_UNORM",
        72 => "BC1_UNORM_SRGB",
        76 => "BC3_TYPELESS",
        77 => "BC3_UNORM",
        78 => "BC3_UNORM_SRGB",
        79 => "BC4_TYPELESS",
        80 => "BC4_UNORM",
        82 => "BC5_TYPELESS",
        83 => "BC5_UNORM",
        87 => "B8G8R8A8_UNORM",
        91 => "B8G8R8A8_UNORM_SRGB",
        94 => "BC6H_TYPELESS",
        95 => "BC6H_UF16",
        97 => "BC7_TYPELESS",
        98 => "BC7_UNORM",
        99 => "BC7_UNORM_SRGB",
        _ => "?",
    }
}

/// How a program reads a view of `format`: what decides whether a word's bits survive.
pub(crate) fn read_as(format: u32) -> &'static str {
    let name = format_name(format);
    if name == "?" || name == "UNKNOWN" {
        "unknown"
    } else if name.ends_with("_UINT") {
        "UINT (bits kept)"
    } else if name.ends_with("_SINT") {
        "SINT (bits kept)"
    } else if name.ends_with("_TYPELESS") {
        "TYPELESS (no view can be of it)"
    } else if name.contains("FLOAT") || name.contains("UF16") || name.contains("SHAREDEXP") {
        "FLOAT (a gather does not keep a word's bits)"
    } else {
        "normalized (values, not bits)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_turns_and_lines() {
        // Off: nothing named.
        for off in [None, Some(""), Some(" "), Some("0"), Some("off")] {
            assert_eq!(parse(off), (Vec::new(), Vec::new()), "{off:?}");
        }
        // Prefixes of hashes, lower case, once each; anything else is refused by its own text.
        let (taken, refused) = parse(Some("17829AC7, afeea48bbb9913ad,17829ac7,xyz1,abc,,0123456789abcdef0"));
        assert_eq!(taken, ["17829ac7", "afeea48bbb9913ad"]);
        assert_eq!(refused, ["xyz1", "abc", "0123456789abcdef0"]);

        let names = taken;
        let mut s = State::default();
        // Another program: no turn, and its hash is asked once for its pipeline and translation.
        let mut asked = 0;
        for _ in 0..3 {
            let (turn, missing) = s.bind(&names, (1, 1), || {
                asked += 1;
                Some("191ecaed66eea3b1".to_owned())
            });
            assert_eq!((turn, missing), (None, None));
        }
        assert_eq!(asked, 1);
        // A program without a hash is none of the named.
        assert_eq!(s.bind(&names, (9, 9), || None).0, None);
        // A named one: its binds count from 1.
        let hash = || Some("17829ac71aab4e8d".to_owned());
        let first = s.bind(&names, (2, 2), hash).0.unwrap();
        assert_eq!(first, Turn { program: 0, bind: 1 });
        // Every entry is said at the first binds, the same text too.
        assert!(s.says(first, 4, 25, "a"));
        assert!(s.says(first, 4, 8, "b"));
        let second = s.bind(&names, (2, 2), hash).0.unwrap();
        assert_eq!(second.bind, 2);
        assert!(s.says(second, 4, 25, "a"));
        let third = s.bind(&names, (2, 2), hash).0.unwrap();
        assert!(s.says(third, 4, 25, "a"));
        // After them only a changed entry, and one never seen.
        let fourth = s.bind(&names, (2, 2), hash).0.unwrap();
        assert_eq!(fourth.bind, BINDS + 1);
        assert!(!s.says(fourth, 4, 25, "a"));
        assert!(s.says(fourth, 4, 25, "c"));
        assert!(!s.says(fourth, 4, 25, "c"));
        assert!(s.says(fourth, 4, 26, "new"));
        assert!(!s.says(fourth, 4, 8, "b"));
        // The changes of a program are capped.
        let mut said = 0;
        for i in 0..CHANGES * 2 {
            said += u32::from(s.says(fourth, 4, 25, &format!("t{i}")));
        }
        assert_eq!(said, CHANGES - 2);
        // The named programs never bound are said once, when the count is reached.
        s.binds = MISSING_AFTER - 1;
        let (_, missing) = s.bind(&names, (1, 1), || None);
        assert_eq!(missing, Some(vec!["afeea48bbb9913ad".to_owned()]));
        assert_eq!(s.bind(&names, (1, 1), || None).1, None);

        // The line names the place as the program adds it: entry 25 is +800.
        assert_eq!(
            line("17829ac7", 2, 4, 25, "SRV"),
            "LARP_LOG_VIEWS: 17829ac7 bind 2 table at root parameter 4 +800 (entry 25): SRV"
        );
        // Formats by the host's numbers, and what a read of a word through them keeps.
        assert_eq!(format_name(57), "R16_UINT");
        assert_eq!(format_name(41), "R32_FLOAT");
        assert_eq!(format_name(47), "X24_TYPELESS_G8_UINT");
        assert_eq!(format_name(22), "X32_TYPELESS_G8X24_UINT");
        assert_eq!(format_name(1000), "?");
        assert!(read_as(57).starts_with("UINT"));
        assert!(read_as(22).starts_with("UINT"));
        assert!(read_as(41).starts_with("FLOAT"));
        assert!(read_as(54).starts_with("FLOAT"));
        assert!(read_as(26).starts_with("FLOAT"));
        assert!(read_as(43).starts_with("SINT"));
        assert!(read_as(39).starts_with("TYPELESS"));
        assert!(read_as(21).starts_with("TYPELESS"));
        assert!(read_as(56).starts_with("normalized"));
        assert!(read_as(40).starts_with("FLOAT"));
        assert_eq!(read_as(1000), "unknown");
    }
}
