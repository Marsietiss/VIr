//! FORK-SCOUT-3: what a ported switch (`super::ports`) changes over a whole pipeline book.
//! Counts of code (programs changed, instructions, raw loads), not of GPU time: no gain
//! follows from them.
//!
//! - `LARP_PORTS_BOOK`: a pipeline book, `created-shaders.bin` as `larp-gpu` writes it
//!   (`VICPSHD1`, then each console container behind its little-endian u32 length). Read only.
//! - `LARP_PORTS_SWITCH`: the switches counted, by name, comma-separated (`LARP_SMEM_VEC`,
//!   ...). Each container is translated with all of them off, then with each on alone, on
//!   the translating thread; every other switch is as the environment has it (set the
//!   launch's to count on the launch's base).
//! - `LARP_PORTS_JOBS`: translating threads (default 8). `LARP_PORTS_LIMIT`: at most this
//!   many containers (default all).
//! - `LARP_PORTS_DIGEST`: a file the off translations' digests are written to (one line a
//!   program: the container's BLAKE3, then its DXIL's, or `-` where it does not translate),
//!   to compare with the file another build wrote: the off path byte for byte over a book.
//! - `LARP_PORTS_ONLY`: hash prefixes (`,`, `+` or spaces between): only those programs.
//!   `LARP_PORTS_DUMP`: a folder each of them is written to as `<hash>.cdxil` (the device
//!   tests take programs as files).
//! - `LARP_PORTS_ROWS`: a file name; `<name>.<switch>.tsv` gets a line per program the switch
//!   changes: hash, stage, then off and on: instructions, group barriers, wave operations,
//!   atomic operations, instructions inside a loop, resource reads inside a loop, instructions
//!   two loops deep (TRANSLATOR-GAPS: what a translation costs beside its instructions).
//!
//! The host is set as an RTX 5080 launch sets it (32-lane waves, NVIDIA, native 16-bit
//! operations).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::bitcode::census::{self, Census};
use crate::dxbc::Container;

/// The containers of a book's bytes, in order; a torn last record ends it.
pub(super) fn book(bytes: &[u8]) -> Vec<&[u8]> {
    const TAG: &[u8; 8] = b"VICPSHD1";
    assert!(bytes.starts_with(TAG), "not a pipeline book (created-shaders.bin)");
    let mut out = Vec::new();
    let mut at = TAG.len();
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let Some(c) = bytes.get(at + 4..at + 4 + len) else { break };
        out.push(c);
        at += 4 + len;
    }
    out
}

/// `LARP_PORTS_ONLY`: only the programs whose hash (16 hex digits) starts with one of its
/// items (separated by `,`, `+` or spaces) are counted: the hot programs in seconds, where
/// the whole book takes many minutes.
pub(super) fn only_named(containers: &mut Vec<&[u8]>) {
    let Ok(only) = std::env::var("LARP_PORTS_ONLY") else { return };
    let only: Vec<String> = only.split([',', '+', ' ']).map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect();
    let dump = std::env::var("LARP_PORTS_DUMP").ok();
    containers.retain(|c| {
        Container::parse(c).is_ok_and(|parsed| {
            let hash = format!("{:016x}", super::by_hash::hash(&parsed));
            let named = only.iter().any(|o| hash.starts_with(o.as_str()));
            if let (true, Some(folder)) = (named, &dump) {
                std::fs::write(format!("{folder}/{hash}.cdxil"), c).expect("LARP_PORTS_DUMP");
            }
            named
        })
    });
}

/// `LARP_LICM_PRESSURE` and `LARP_DOM_PRESSURE`, which the book test can name too.
const PRESSURE: [&str; 2] = ["LARP_LICM_PRESSURE", "LARP_DOM_PRESSURE"];

#[derive(Default)]
struct Tally {
    programs: usize,
    untranslated: usize,
    /// Translated one way only.
    one_way: usize,
    changed: usize,
    /// Over the changed programs: off and on.
    off: Census,
    on: Census,
    /// Over every translated program, off: what the changed ones are a share of.
    all_off: Census,
    /// Changed programs: (instructions fewer with the switch on, off's count, hash, stage).
    rows: Vec<(i64, usize, u64, String)>,
    /// Changed programs, for `LARP_PORTS_ROWS`: hash, stage, then off and on: instructions,
    /// group barriers, wave operations, atomic operations.
    costs: Vec<String>,
    digests: Vec<(usize, String)>,
}

#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn ports_switch_over_the_book() {
    let path = std::env::var("LARP_PORTS_BOOK").expect("LARP_PORTS_BOOK names created-shaders.bin");
    let switches = std::env::var("LARP_PORTS_SWITCH").expect("LARP_PORTS_SWITCH names the switches");
    let switches: Vec<&str> = switches.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    assert!(!switches.is_empty(), "LARP_PORTS_SWITCH names no switch");
    for switch in &switches {
        assert!(
            PRESSURE.contains(switch) || super::ports::with_named(switch, false, || true).is_some(),
            "{switch} is not a switch of emit::ports nor a pressure switch"
        );
    }
    let bytes = std::fs::read(&path).expect("read the book");
    let mut containers = book(&bytes);
    let mut seen = std::collections::HashSet::new();
    containers.retain(|c| seen.insert(blake3::hash(c)));
    only_named(&mut containers);
    if let Some(limit) = std::env::var("LARP_PORTS_LIMIT").ok().and_then(|v| v.parse().ok()) {
        containers.truncate(limit);
    }
    let jobs: usize = std::env::var("LARP_PORTS_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let next = AtomicUsize::new(0);
    let fresh = || -> Vec<Tally> { switches.iter().map(|_| Tally::default()).collect() };
    let tally = Mutex::new(fresh());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                let mut mine = fresh();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&c) = containers.get(i) else { break };
                    // Every switch of the list off (whatever the environment says), then
                    // each on alone.
                    let arm = |on: Option<&str>| {
                        fn nest<R>(names: &[&str], on: Option<&str>, f: &mut dyn FnMut() -> R) -> R {
                            match names.split_first() {
                                Some((name, rest)) if PRESSURE.contains(name) => nest(rest, on, f),
                                Some((name, rest)) => super::ports::with_named(name, on == Some(*name), || nest(rest, on, f)).unwrap(),
                                None => f(),
                            }
                        }
                        // The two pressure switches are gates of the optimiser, not of
                        // `ports`: both as named here while either is in the list.
                        use super::bitcode::opt::{Gate, GateOverride};
                        let gate = |name: &str| if on == Some(name) { Gate::On } else { Gate::Off };
                        let _gates = switches.iter().any(|s| PRESSURE.contains(s)).then(|| GateOverride::set(gate(PRESSURE[0]), gate(PRESSURE[1])));
                        let _ = census::take();
                        let s = nest(&switches, on, &mut || super::translate(c).ok());
                        s.map(|s| (s, census::take().unwrap_or_default()))
                    };
                    let off = arm(None);
                    let hash = Container::parse(c).map_or(0, |c| super::by_hash::hash(&c));
                    for (n, switch) in switches.iter().enumerate() {
                        let mine = &mut mine[n];
                        mine.programs += 1;
                        if n == 0 {
                            mine.digests.push((i, format!("{} {}", blake3::hash(c).to_hex(), off.as_ref().map_or("-".to_owned(), |o| blake3::hash(&o.0.dxil).to_hex().to_string()))));
                        }
                        let on = arm(Some(*switch));
                        let (off, on) = match (&off, on) {
                            (Some(off), Some(on)) => (off, on),
                            (None, None) => {
                                mine.untranslated += 1;
                                continue;
                            }
                            _ => {
                                mine.one_way += 1;
                                continue;
                            }
                        };
                        mine.all_off += off.1;
                        if off.0 == on.0 {
                            continue;
                        }
                        mine.changed += 1;
                        mine.off += off.1;
                        mine.on += on.1;
                        mine.rows.push((off.1.insts as i64 - on.1.insts as i64, off.1.insts, hash, format!("{:?}", off.0.stage)));
                        let (a, b) = (off.1, on.1);
                        mine.costs.push(format!(
                            "{hash:016x}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                            off.0.stage, a.insts, b.insts, a.barriers, b.barriers, a.wave_ops, b.wave_ops, a.atomics, b.atomics,
                            a.loop_insts, b.loop_insts, a.loop_loads, b.loop_loads, a.deep_insts, b.deep_insts
                        ));
                    }
                }
                let mut all = tally.lock().unwrap();
                for (all, mine) in all.iter_mut().zip(mine) {
                    all.programs += mine.programs;
                    all.untranslated += mine.untranslated;
                    all.one_way += mine.one_way;
                    all.changed += mine.changed;
                    all.off += mine.off;
                    all.on += mine.on;
                    all.all_off += mine.all_off;
                    all.rows.extend(mine.rows);
                    all.costs.extend(mine.costs);
                    all.digests.extend(mine.digests);
                }
            });
        }
    });
    let mut tallies = tally.into_inner().unwrap();
    if let Ok(file) = std::env::var("LARP_PORTS_DIGEST") {
        let t = &mut tallies[0];
        t.digests.sort();
        let text: String = t.digests.iter().map(|(_, line)| format!("{line}\n")).collect();
        std::fs::write(&file, text).expect("LARP_PORTS_DIGEST");
    }
    let mut one_way = 0;
    for (switch, mut t) in switches.iter().zip(tallies) {
        eprintln!(
            "ports book: {switch} over {} programs ({} not translated, {} translated one way only): {} change. \
             In the changed programs, off -> on: instructions {} -> {}, raw loads {} -> {} (dwords asked for {} -> {}), \
             constant-buffer loads {} -> {}, other loads {} -> {}, selects {} -> {}, phis {} -> {}, blocks {} -> {}, branches {} -> {}, \
             group barriers {} -> {}, wave operations {} -> {}, atomic operations {} -> {}. \
             Every translated program off: {} instructions, {} raw loads ({} dwords), {} group barriers, {} wave operations, {} atomic operations.",
            t.programs, t.untranslated, t.one_way, t.changed,
            t.off.insts, t.on.insts, t.off.raw_loads, t.on.raw_loads, t.off.raw_dwords, t.on.raw_dwords,
            t.off.cb_loads, t.on.cb_loads, t.off.other_loads, t.on.other_loads, t.off.selects, t.on.selects,
            t.off.phis, t.on.phis, t.off.blocks, t.on.blocks, t.off.branches, t.on.branches,
            t.off.barriers, t.on.barriers, t.off.wave_ops, t.on.wave_ops, t.off.atomics, t.on.atomics,
            t.all_off.insts, t.all_off.raw_loads, t.all_off.raw_dwords, t.all_off.barriers, t.all_off.wave_ops, t.all_off.atomics,
        );
        let mut by_stage: std::collections::BTreeMap<&str, (usize, i64)> = Default::default();
        for (fewer, _, _, stage) in &t.rows {
            let e = by_stage.entry(stage.as_str()).or_default();
            e.0 += 1;
            e.1 += fewer;
        }
        eprintln!("ports book: {switch}: changed by stage (programs, instructions fewer): {by_stage:?}");
        t.rows.sort_by_key(|r| std::cmp::Reverse(r.0));
        for (fewer, was, hash, stage) in t.rows.iter().take(12) {
            eprintln!("ports book: {switch}: {hash:016x} {stage}: {was} instructions, {fewer} fewer");
        }
        if let Ok(file) = std::env::var("LARP_PORTS_ROWS") {
            t.costs.sort();
            std::fs::write(format!("{file}.{switch}.tsv"), t.costs.join("\n") + "\n").expect("LARP_PORTS_ROWS");
        }
        let grew = t.rows.iter().filter(|r| r.0 < 0).count();
        eprintln!("ports book: {switch}: {grew} of the changed programs have more instructions with the switch on");
        assert!(t.programs > 0, "an empty book: nothing exercised");
        one_way += t.one_way;
    }
    assert_eq!(one_way, 0, "programs that translate one way only");
}

/// The book's reader: records in order, a torn last one ignored; and the named switch's
/// override reaches the accessor and leaves it as it was (the must-fail: an unknown name).
#[test]
fn ports_book_reader_and_named_switches() {
    let mut b = b"VICPSHD1".to_vec();
    for c in [&b"abc"[..], b"", b"de"] {
        b.extend((c.len() as u32).to_le_bytes());
        b.extend(c);
    }
    b.extend(9u32.to_le_bytes());
    b.extend(b"xy");
    assert_eq!(book(&b), vec![&b"abc"[..], b"", b"de"]);
    for &name in super::ports::SWITCHES {
        let before = super::ports::named(name).expect("a switch of the list has an accessor");
        for on in [true, false] {
            assert_eq!(super::ports::with_named(name, on, || super::ports::named(name)), Some(Some(on)), "{name}");
        }
        assert_eq!(super::ports::named(name), Some(before), "{name}: the override outlived its call");
        // In the cache key and keyed as unset at an off word.
        assert!(crate::SWITCHES.contains(&name), "{name} is not in the cache key");
        assert_eq!(crate::key_value(name, Some("0".into())), None);
        assert_eq!(crate::key_value(name, Some("off".into())), None);
        assert_eq!(crate::key_value(name, Some("1".into())), Some("1".into()), "{name}: an on value must be keyed");
    }
    assert_eq!(super::ports::with_named("LARP_NO_SUCH_SWITCH", true, || ()), None);
    assert_eq!(super::ports::named("LARP_NO_SUCH_SWITCH"), None);
}

// ---- `LARP_XLATE_SCOPE` (TRANSLATOR-GAPS) ----

/// Every switch a scope governs set on for `f` on this thread: `emit::ports`' five, the
/// three of WAVE-TICKET, and the two pressure flags of `by_hash::own_flags`.
fn governed_on<R>(f: impl FnOnce() -> R) -> R {
    use super::by_hash::{DOM_PRESSURE, LICM_PRESSURE, TEST_OWN_FLAGS};
    fn nest<R>(names: &[&str], f: &mut dyn FnMut() -> R) -> R {
        match names.split_first() {
            Some((name, rest)) => super::ports::with_named(name, true, || nest(rest, f)).unwrap(),
            None => f(),
        }
    }
    let was = (super::lower::TEST_WAVE_TICKET.replace(Some((true, true, true))), TEST_OWN_FLAGS.replace(Some(LICM_PRESSURE | DOM_PRESSURE)));
    let mut f = Some(f);
    let r = nest(super::ports::SWITCHES, &mut || (f.take().expect("once"))());
    super::lower::TEST_WAVE_TICKET.set(was.0);
    TEST_OWN_FLAGS.set(was.1);
    r
}

/// Every governed switch off for `f` on this thread, whatever the environment says.
fn governed_off<R>(f: impl FnOnce() -> R) -> R {
    use super::by_hash::TEST_OWN_FLAGS;
    fn nest<R>(names: &[&str], f: &mut dyn FnMut() -> R) -> R {
        match names.split_first() {
            Some((name, rest)) => super::ports::with_named(name, false, || nest(rest, f)).unwrap(),
            None => f(),
        }
    }
    let was = (super::lower::TEST_WAVE_TICKET.replace(Some((false, false, false))), TEST_OWN_FLAGS.replace(Some(0)));
    let mut f = Some(f);
    let r = nest(super::ports::SWITCHES, &mut || (f.take().expect("once"))());
    super::lower::TEST_WAVE_TICKET.set(was.0);
    TEST_OWN_FLAGS.set(was.1);
    r
}

/// What a scope's words mean, and which programs it admits.
#[test]
fn scope_words_and_admission() {
    use super::ports::scope_of;
    use crate::HwStage::{Cs, Ms, Ps, Vs};
    // Unset, empty and the off words: no scope (the switches act on every program, as before).
    for off in [None, Some(""), Some("  "), Some("0"), Some("off"), Some("No"), Some("false")] {
        assert_eq!(scope_of(off), None, "{off:?}");
    }
    let s = scope_of(Some("compute, 19ACD330 ;2af15279e972b948+be6c")).expect("a scope");
    assert!(s.refused().is_empty());
    let h = 0x19ac_d330_dacc_8f32u64;
    assert!(s.admits(0x1234_5678_9abc_def0, Some(Cs)), "a named stage");
    assert!(!s.admits(0x1234_5678_9abc_def0, Some(Ps)), "must fail: a stage not named, no prefix");
    assert!(s.admits(h, Some(Ps)), "an eight-digit prefix, any case");
    assert!(s.admits(h, None), "a prefix admits a program whose stage is not known");
    assert!(!s.admits(0x19ac_d331_dacc_8f32, Some(Ps)), "must fail: the eighth digit differs");
    assert!(s.admits(0x2af1_5279_e972_b948, Some(Ms)), "all sixteen digits");
    assert!(!s.admits(0x2af1_5279_e972_b949, Some(Ms)), "must fail: the sixteenth digit differs");
    assert!(s.admits(0xbe6c_e5d8_49d5_1127, Some(Vs)), "four digits");
    assert!(!s.admits(0x0be6_ce5d_849d_5112, Some(Vs)), "must fail: a prefix is the first digits");
    // The stages by either name.
    for (word, stage) in [("cs", Cs), ("ps", Ps), ("pixel", Ps), ("ms", Ms), ("mesh", Ms), ("vs", Vs), ("vertex", Vs)] {
        let s = scope_of(Some(word)).expect("a scope");
        for other in [Cs, Ps, Ms, Vs] {
            assert_eq!(s.admits(1, Some(other)), other == stage, "{word} {other:?}");
        }
    }
    // A word that is neither puts nothing in scope: a typing error never widens it.
    for bad in ["compute,pixle", "compute,19a", "compute,19acd330dacc8f32f", "all", "compute,xyz1"] {
        let s = scope_of(Some(bad)).expect("a scope, of nothing");
        assert_eq!(s.refused().len(), 1, "{bad}");
        assert!(!s.admits(h, Some(Cs)), "{bad}: must admit nothing");
        assert!(s.describe().contains("NOT UNDERSTOOD"), "{bad}");
    }
}

/// Under a scope each governed switch is on only while a program in scope is emitted; without
/// one, wherever it is read (as before).
#[test]
fn scope_gates_every_governed_switch() {
    use super::by_hash::{DOM_PRESSURE, LICM_PRESSURE};
    use crate::HwStage::{Cs, Ps};
    let h = 0x19ac_d330_dacc_8f32u64;
    let read = || {
        (
            super::ports::smem_vec(),
            super::ports::first_lane_select(),
            super::ports::vodka_passes(),
            super::ports::fma_split(),
            super::ports::fast_fp(),
            super::lower::wave_ticket_switches(),
            super::by_hash::own(LICM_PRESSURE),
            super::by_hash::own(DOM_PRESSURE),
        )
    };
    let all = (true, true, super::ports::VODKA_ALL, true, true, (true, true, true), true, true);
    let none = (false, false, 0, false, false, (false, false, false), false, false);
    governed_on(|| {
        // No scope: on everywhere, inside a program or not.
        super::ports::with_scope(None, || {
            assert_eq!(read(), all);
            let _in = super::ports::enter_scope(h, Ps);
            assert_eq!(read(), all);
            assert!(super::ports::vodka_code_runs() && super::ports::fast_fp_code_runs(), "without a scope the files are the translator's");
        });
        super::ports::with_scope(Some("compute,19acd330"), || {
            assert_eq!(read(), none, "must fail: outside any program nothing is in scope");
            {
                let _in = super::ports::enter_scope(7, Cs);
                assert_eq!(read(), all, "a compute program");
                {
                    let _inner = super::ports::enter_scope(7, Ps);
                    assert_eq!(read(), none, "must fail: a pixel program not named");
                }
                assert_eq!(read(), all, "the outer program again");
            }
            assert_eq!(read(), none, "the program left");
            let _in = super::ports::enter_scope(h, Ps);
            assert_eq!(read(), all, "a pixel program named by its hash");
            // The translator's digest must not depend on which thread asks first.
            assert!(!super::ports::vodka_code_runs() && !super::ports::fast_fp_code_runs());
        });
        // A scope that was not understood: nothing, even for a compute program.
        super::ports::with_scope(Some("compute,nonsense"), || {
            let _in = super::ports::enter_scope(7, Cs);
            assert_eq!(read(), none);
        });
    });
    // Off stays off under any scope.
    governed_off(|| {
        super::ports::with_scope(Some("compute"), || {
            let _in = super::ports::enter_scope(7, Cs);
            assert_eq!(read(), none);
        });
    });
}

/// `LARP_MESH_LOOP_READS` (DRAW-TIME-1) enters the keys of the mesh programs it may act on
/// and of no other program.
#[test]
fn mesh_loop_reads_is_in_the_mesh_programs_keys_only() {
    use super::xcost::with_mesh_loop_reads;
    let d = [7u8; 32];
    let key = |on: bool, acts: bool| with_mesh_loop_reads(on, false, || super::by_hash::reads_keyed(acts, d));
    assert_eq!(key(false, true), d, "off: every key as before");
    assert_eq!(key(true, false), d, "a program it cannot act on keeps its key");
    assert_ne!(key(true, true), d, "must fail: the changed program has the unchanged one's key");
    assert!(!crate::SWITCHES.contains(&"LARP_MESH_LOOP_READS"), "the switch must not enter every program's key");
}

/// `LARP_VIEW_BASES` (DRAW-TIME-1) names programs by hash prefix or stage, or every program,
/// and enters the keys of those alone; a list that is not understood names none.
#[test]
fn view_bases_is_in_the_named_programs_keys_only() {
    use super::xcost::{view_bases_names, with_view_bases};
    use crate::HwStage::{Ms, Ps};
    let (d, car, other) = ([7u8; 32], 0x2af1_5279_e972_b948, 0x0a2e_a81c_a59d_6510);
    let names = |list: Option<&str>, h: u64, s| with_view_bases(list, || view_bases_names(h, Some(s)));
    for off in [None, Some(""), Some("0")] {
        assert!(!names(off, car, Ps), "{off:?}");
    }
    assert!(names(Some("2af15279"), car, Ps) && !names(Some("2af15279"), other, Ms));
    assert!(names(Some("2af15279+0a2ea81c"), other, Ms), "a plus joins two names");
    assert!(names(Some("pixel"), car, Ps) && !names(Some("pixel"), other, Ms));
    assert!(!names(Some("2af15279,nonsense"), car, Ps), "a list that is not understood");
    assert_eq!(super::by_hash::bases_keyed(false, d), d, "a program not named keeps its key");
    assert_ne!(super::by_hash::bases_keyed(true, d), d, "must fail: the changed program has the unchanged one's key");
    assert!(!crate::SWITCHES.contains(&"LARP_VIEW_BASES"), "the list must not enter every program's key");
}

/// `LARP_ROW_JOINS` (CARD-NATIVE-1) names programs as `LARP_VIEW_BASES` does, turns the pass
/// on for those alone, and enters their keys alone.
#[test]
fn row_joins_is_in_the_named_programs_keys_only() {
    use super::ports::enter_scope;
    use super::xcost::{LOADS_ROWS, LOW_HALF, row_joins_names, with_row_joins, xlate_loads};
    use crate::HwStage::{Ms, Ps};
    let (d, car, other) = ([7u8; 32], 0x2af1_5279_e972_b948, 0x0a2e_a81c_a59d_6510);
    let names = |list: Option<&str>, h: u64, s| with_row_joins(list, || row_joins_names(h, Some(s)));
    for off in [None, Some(""), Some("0"), Some("2af15279,nonsense")] {
        assert!(!names(off, car, Ps), "{off:?}");
    }
    assert!(names(Some("2af15279+0a2ea81c"), other, Ms) && !names(Some("2af15279"), other, Ms));
    assert!(names(Some("pixel"), car, Ps) && !names(Some("pixel"), other, Ms));
    with_row_joins(Some("2af15279"), || {
        let s = (super::by_hash::enter_hash(car), enter_scope(car, Ps));
        assert_ne!(xlate_loads() & LOADS_ROWS, 0, "must fail: a named program is translated without the pass");
        drop(s);
        let _s = (super::by_hash::enter_hash(other), enter_scope(other, Ms));
        assert_eq!(xlate_loads() & LOADS_ROWS, 0, "a program not named has the run's setting");
    });
    assert_eq!(LOADS_ROWS & LOW_HALF, 0, "a bit of its own");
    assert_eq!(super::by_hash::rows_keyed(false, d), d, "a program not named keeps its key");
    assert_ne!(super::by_hash::rows_keyed(true, d), d, "must fail: the changed program has the unchanged one's key");
    assert!(!crate::SWITCHES.contains(&"LARP_ROW_JOINS"), "the list must not enter every program's key");
}

/// `LARP_HALF_TIES` (CARD-NATIVE-1): as `LARP_ROW_JOINS`.
#[test]
fn half_ties_is_in_the_named_programs_keys_only() {
    use super::xcost::{LOADS_HALF_TIES, LOADS_ROWS, LOW_HALF, half_ties_names, with_half_ties, xlate_loads};
    use crate::HwStage::{Ms, Ps};
    let (d, car, other) = ([7u8; 32], 0x674e_860f_9713_b8ce, 0x0a2e_a81c_a59d_6510);
    let names = |list: Option<&str>, h: u64, s| with_half_ties(list, false, || half_ties_names(h, Some(s)));
    for off in [None, Some(""), Some("0"), Some("674e860f,nonsense")] {
        assert!(!names(off, car, Ms), "{off:?}");
    }
    assert!(names(Some("674e860f+0a2ea81c"), other, Ms) && !names(Some("674e860f"), other, Ms));
    assert!(names(Some("mesh"), car, Ms) && !names(Some("mesh"), other, Ps));
    with_half_ties(Some("674e860f"), false, || {
        let s = (super::by_hash::enter_hash(car), super::ports::enter_scope(car, Ms));
        assert_ne!(xlate_loads() & LOADS_HALF_TIES, 0, "must fail: a named program is translated without the form");
        drop(s);
        let _s = (super::by_hash::enter_hash(other), super::ports::enter_scope(other, Ms));
        assert_eq!(xlate_loads() & LOADS_HALF_TIES, 0, "a program not named has the run's setting");
    });
    assert_eq!(LOADS_HALF_TIES & (LOW_HALF | LOADS_ROWS), 0, "a bit of its own");
    assert_eq!(super::by_hash::ties_keyed(false, d), d, "a program not named keeps its key");
    assert_ne!(super::by_hash::ties_keyed(true, d), d, "must fail: the changed program has the unchanged one's key");
    assert!(!crate::SWITCHES.contains(&"LARP_HALF_TIES"), "the list must not enter every program's key");
    // `LARP_HALF_LEAN`: the same
    use super::xcost::{LOADS_HALF_LEAN, half_lean_names, with_half_lean};
    let lean = |list: Option<&str>, h: u64| with_half_lean(list, false, || half_lean_names(h, Some(Ms)));
    assert!(!lean(None, car) && !lean(Some("0"), car) && lean(Some("674e860f"), car) && !lean(Some("674e860f"), other));
    assert_eq!(LOADS_HALF_LEAN & (LOW_HALF | LOADS_ROWS | LOADS_HALF_TIES), 0, "a bit of its own");
    assert_eq!(super::by_hash::lean_keyed(false, d), d);
    assert!(super::by_hash::lean_keyed(true, d) != d && super::by_hash::lean_keyed(true, d) != super::by_hash::ties_keyed(true, d));
    assert!(!crate::SWITCHES.contains(&"LARP_HALF_LEAN"), "the list must not enter every program's key");
}

/// `LARP_VODKA_FOR` (DRAW-TIME-1) gives the programs it names the select-tree pass
/// of `LARP_VODKA_PASSES` and a key of their own; every other program has the run's setting.
#[test]
fn vodka_for_acts_on_the_named_programs_only() {
    use super::ports::{VODKA_SELECT_TREES, enter_scope, vodka_for, vodka_passes, with_vodka_for};
    use crate::HwStage::{Ms, Ps};
    let (d, car, other) = ([7u8; 32], 0x2af1_5279_e972_b948, 0x0a2e_a81c_a59d_6510);
    let names = |list: Option<&str>, h: u64, s| with_vodka_for(list, || vodka_for(h, Some(s)));
    for off in [None, Some(""), Some("0"), Some("2af15279,nonsense")] {
        assert!(!names(off, car, Ps), "{off:?}");
    }
    assert!(names(Some("2af15279+19acd330"), car, Ps) && !names(Some("2af15279"), other, Ms));
    with_vodka_for(Some("pixel"), || {
        let outside = vodka_passes();
        let _s = enter_scope(car, Ps);
        assert_eq!(vodka_passes(), outside | VODKA_SELECT_TREES, "must fail: a named program is translated without the pass, or with others");
        drop(_s);
        let _s = enter_scope(other, Ms);
        assert_eq!(vodka_passes(), outside, "a program not named has the run's setting");
    });
    assert_eq!(super::by_hash::vodka_keyed(false, d), d, "a program not named keeps its key");
    assert_ne!(super::by_hash::vodka_keyed(true, d), d, "must fail: the changed program has the unchanged one's key");
    assert!(!crate::SWITCHES.contains(&"LARP_VODKA_FOR"), "the list must not enter every program's key");
}

/// `LARP_MESH_LOOP_SKIP` (DRAW-TIME-1) enters the key of the programs it names and of no
/// other: a kept translation of the looped form is never served for a program kept whole,
/// and a run with the list translates again only what it names.
#[test]
fn mesh_loop_skip_is_in_the_named_programs_keys_only() {
    use super::xcost::with_mesh_loop_skip;
    let d = [7u8; 32];
    let car = 0x18bb_b989_c875_c8fb;
    let key = |list: Option<&str>, h: u64| with_mesh_loop_skip(list, || super::by_hash::skip_keyed(h, d));
    assert_eq!(key(None, car), d, "unset: every key as before");
    assert_ne!(key(Some("18bbb989"), car), d, "must fail: a program kept whole has the looped program's key");
    assert_eq!(key(Some("18bbb989"), 0x0a2e_a81c_a59d_6510), d, "a program not named keeps its key");
    assert_eq!(key(Some("18bbb989,mesh"), car), d, "a list that is not understood changes no key");
    assert!(!crate::SWITCHES.contains(&"LARP_MESH_LOOP_SKIP"), "the list must not enter every program's key");
}

/// Under a scope the governed switches leave the run's key and enter the keys of the
/// programs in scope; without one both are as before.
#[test]
fn scope_moves_the_switches_into_the_programs_keys() {
    use std::ffi::OsString;
    let d = [7u8; 32];
    for &name in super::ports::SCOPED_KEYED {
        assert!(crate::SWITCHES.contains(&name), "{name} is not a keyed switch");
        // (a switch on by default keys only when off)
        let one = Some(OsString::from(if crate::ON_UNSET.contains(&name) { "0" } else { "1" }));
        super::ports::with_scope(None, || assert_eq!(crate::scoped_key_value(name, one.clone()), one, "{name}: as before without a scope"));
        super::ports::with_scope(Some("compute"), || {
            assert_eq!(crate::scoped_key_value(name, one.clone()), None, "{name}: out of the run's key under a scope");
            // (the warm manifest's identity takes the variable as it is set)
            assert_eq!(crate::key_value(name, one.clone()), one, "{name}");
        });
    }
    // A switch the scope does not govern stays in the run's key.
    super::ports::with_scope(Some("compute"), || {
        assert_eq!(crate::scoped_key_value("LARP_LOOP_EXIT", Some(OsString::from("0"))), Some(OsString::from("0")));
    });
    assert!(!crate::SWITCHES.contains(&"LARP_XLATE_SCOPE"), "the scope must not enter every program's key");
    governed_off(|| {
        super::ports::with_scope(Some("compute"), || {
            assert_eq!(super::ports::scope_key(true, d), d, "every switch off: the scope changes no key");
        });
    });
    governed_on(|| {
        super::ports::with_scope(Some("compute"), || {
            assert_eq!(super::ports::scope_key(false, d), d, "a program outside the scope keeps its key");
            let all = super::ports::scope_key(true, d);
            assert_ne!(all, d, "must fail: a program in scope is keyed with the switches");
            // each switch's setting is in it
            let without_fast = super::ports::with_fast_fp(false, false, || super::ports::scope_key(true, d));
            assert_ne!(without_fast, all);
            assert_ne!(without_fast, d);
            let without_ticket = {
                let was = super::lower::TEST_WAVE_TICKET.replace(Some((true, false, true)));
                let k = super::ports::scope_key(true, d);
                super::lower::TEST_WAVE_TICKET.set(was);
                k
            };
            assert_ne!(without_ticket, all);
        });
    });
}

/// `LARP_XLATE_SCOPE` over a whole pipeline book (`LARP_PORTS_BOOK`, `LARP_PORTS_JOBS`,
/// `LARP_PORTS_LIMIT` as above; `LARP_PORTS_ROWS`: a file a line per program is written to:
/// hash, stage, then with the switches off and on: instructions, group barriers, wave
/// operations, atomic operations). Each container is translated with every
/// governed switch off (A), on for every program (B), and on under the scopes `compute`, its
/// own first eight digits, and a prefix it does not have. A program in scope must translate
/// as B, one outside as A; its key (`by_hash::rules_for`) must be A's outside the scope and
/// another inside it wherever the switches are on. The must-fail: B differs from A for some
/// program (the comparison sees the switches), so a scope that let nothing through would
/// fail the in-scope half.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn scope_over_the_book() {
    let path = std::env::var("LARP_PORTS_BOOK").expect("LARP_PORTS_BOOK names created-shaders.bin");
    let bytes = std::fs::read(&path).expect("read the book");
    let mut containers = book(&bytes);
    let mut seen = std::collections::HashSet::new();
    containers.retain(|c| seen.insert(blake3::hash(c)));
    only_named(&mut containers);
    if let Some(limit) = std::env::var("LARP_PORTS_LIMIT").ok().and_then(|v| v.parse().ok()) {
        containers.truncate(limit);
    }
    let jobs: usize = std::env::var("LARP_PORTS_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    #[derive(Default)]
    struct Sum {
        programs: usize,
        untranslated: usize,
        changed: usize,
        compute: usize,
        compute_changed: usize,
        wrong: Vec<String>,
        rows: Vec<String>,
    }
    let next = AtomicUsize::new(0);
    let sum = Mutex::new(Sum::default());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                let mut mine = Sum::default();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&c) = containers.get(i) else { break };
                    let Ok(parsed) = Container::parse(c) else { continue };
                    let hash = super::by_hash::hash(&parsed);
                    let stage = super::translated_program(&parsed).ok().map(|p| p.stage);
                    let is_compute = stage == Some(crate::HwStage::Cs);
                    let translate = || {
                        let _ = census::take();
                        let s = super::translate(c).ok();
                        (s, census::take().unwrap_or_default())
                    };
                    let own = format!("{:08x}", hash >> 32);
                    let other = format!("{:08x}", !(hash >> 32) & 0xffff_ffff);
                    let (a, was) = governed_off(|| super::ports::with_scope(None, translate));
                    let a_key = governed_off(|| super::ports::with_scope(None, || super::by_hash::rules_for(c)));
                    let (b, now) = governed_on(|| super::ports::with_scope(None, translate));
                    let under = |scope: &str| governed_on(|| super::ports::with_scope(Some(scope), || (translate().0, super::by_hash::rules_for(c))));
                    mine.programs += 1;
                    if a.is_none() && b.is_none() {
                        mine.untranslated += 1;
                        continue;
                    }
                    mine.changed += usize::from(a != b);
                    mine.compute += usize::from(is_compute);
                    mine.compute_changed += usize::from(is_compute && a != b);
                    // (hash, stage; then off and on: instructions, group barriers, wave
                    // operations, atomic operations)
                    mine.rows.push(format!(
                        "{hash:016x}\t{stage:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        was.insts, now.insts, was.barriers, now.barriers, was.wave_ops, now.wave_ops, was.atomics, now.atomics
                    ));
                    let mut check = |what: &str, ok: bool| {
                        if !ok {
                            mine.wrong.push(format!("{hash:016x} {stage:?}: {what}"));
                        }
                    };
                    let (compute, compute_key) = under("compute");
                    if is_compute {
                        check("in scope `compute`, not translated as with the switches on", compute == b);
                        check("in scope `compute`, keyed as with the switches unset", compute_key != a_key);
                    } else {
                        check("outside scope `compute`, not translated as with the switches off", compute == a);
                        check("outside scope `compute`, its key changed", compute_key == a_key);
                    }
                    let (named, named_key) = under(&own);
                    check("named by its hash, not translated as with the switches on", named == b);
                    check("named by its hash, keyed as with the switches unset", named_key != a_key);
                    let (unnamed, unnamed_key) = under(&other);
                    check("another program named, not translated as with the switches off", unnamed == a);
                    check("another program named, its key changed", unnamed_key == a_key);
                }
                let mut all = sum.lock().unwrap();
                all.programs += mine.programs;
                all.untranslated += mine.untranslated;
                all.changed += mine.changed;
                all.compute += mine.compute;
                all.compute_changed += mine.compute_changed;
                all.wrong.extend(mine.wrong);
                all.rows.extend(mine.rows);
            });
        }
    });
    let mut sum = sum.into_inner().unwrap();
    eprintln!(
        "scope book: {} programs ({} not translated), {} change with every governed switch on; {} compute programs, {} of them change; {} wrong",
        sum.programs, sum.untranslated, sum.changed, sum.compute, sum.compute_changed, sum.wrong.len()
    );
    for w in sum.wrong.iter().take(20) {
        eprintln!("scope book: WRONG {w}");
    }
    if let Ok(file) = std::env::var("LARP_PORTS_ROWS") {
        sum.rows.sort();
        std::fs::write(&file, sum.rows.join("\n") + "\n").expect("LARP_PORTS_ROWS");
    }
    assert!(sum.programs > 0, "an empty book: nothing exercised");
    assert!(sum.changed > 0, "must fail: no program changed with the switches on, so the scope's in-scope half compared nothing");
    assert!(sum.wrong.is_empty(), "{} programs translated or keyed wrongly under a scope", sum.wrong.len());
}

/// A compute program of `words`, for what its key takes of its code.
fn compute_of(words: &[u32]) -> crate::native::NativeProgram {
    crate::native::NativeProgram {
        stage: crate::HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `LARP_WAVE_WHOLE` and `LARP_WAVE_ORDER` (TRANSLATOR-2) enter the keys of the programs they
/// can change and of no other, so a run with them set keeps every other kept translation.
#[test]
fn the_whole_wave_switches_are_in_the_keys_of_their_programs_only() {
    use super::ports::{WAVE_AS_IS, WAVE_LISTED, WAVE_PAIRS, WAVE_WHOLE, wave_whole_list, wave_whole_listed, wave_whole_of, with_wave_order, with_wave_whole};
    let d = [7u8; 32];
    let key = |v: u8, order: bool, h: u64, p: &crate::native::NativeProgram, acts: bool| {
        with_wave_whole(v, || with_wave_order(order, || super::by_hash::wave_keyed(h, Some(p), acts, d)))
    };
    const END: u32 = 0xBF81_0000;
    let saveexec = |op: u32, src: u32| 0x17D << 23 | 4 << 16 | op << 8 | src; // s[4:5]
    let restore = 0x17D << 23 | 126 << 16 | 4 << 8 | 4; // s_mov_b64 exec, s[4:5]
    let least = |op: u32| op << 25 | 1 << 17 | 1 << 9 | 257; // v1, v1, v1
    let (min, max, add) = (least(15), least(16), least(3));
    let (or, nand) = (0x25, 0x29);
    let plain = compute_of(&[min, END]);
    let listed = wave_whole_list()[0].0;
    let other = !listed;
    assert!(wave_whole_listed(listed) && !wave_whole_listed(other) && !wave_whole_listed(0));
    // listed: the programs of the list, and no other
    assert_eq!(key(WAVE_AS_IS, false, listed, &plain, true), d, "off: every key as before");
    assert_ne!(key(WAVE_LISTED, false, listed, &plain, true), d, "must fail: a listed program has the old form's key");
    assert_eq!(key(WAVE_LISTED, false, other, &plain, true), d, "a program not listed keeps its key");
    assert_eq!(key(WAVE_LISTED, false, listed, &plain, false), d, "a program outside the scope keeps its key");
    // the values for tests change programs the list does not name, and are told apart
    let tests = [WAVE_PAIRS, WAVE_WHOLE].map(|v| key(v, false, other, &plain, true));
    assert!(tests[0] != d && tests[1] != d && tests[0] != tests[1]);
    // an edit of a file that makes the whole-wave forms is a new key for their programs, and for
    // no program only `LARP_WAVE_ORDER` changes
    let text = |whole: Option<&str>, pairs: u8, alike: u8| super::by_hash::wave_key(d, true, whole, &[pairs; 32], &[alike; 32]);
    for whole in ["listed", "pairs", "whole"] {
        let before = text(Some(whole), 1, 2);
        assert_ne!(text(Some(whole), 3, 2), before, "must fail: an edit of pairs.rs serves the old translation");
        assert_ne!(text(Some(whole), 1, 3), before, "must fail: an edit of alike.rs serves the old translation");
    }
    assert_eq!(text(None, 1, 2), text(None, 3, 4));
    // the order of floats: a least or greatest float inside a whole-wave section
    let order = |words: &[u32]| key(WAVE_AS_IS, true, other, &compute_of(words), true) != d;
    for op in [min, max] {
        assert!(order(&[saveexec(or, 193), op, restore, END]), "a least float over the wave");
        assert!(order(&[saveexec(nand, 128), op, restore, END]), "the other start of a section");
    }
    assert!(!order(&[min, END]), "a lane's own least value");
    assert!(!order(&[saveexec(or, 193), add, restore, END]), "another operation over the wave");
    assert!(!order(&[saveexec(or, 193), add, restore, min, END]), "after the section");
    assert!(!order(&[saveexec(or, 106), min, restore, END]), "an ordinary branch's mask");
    assert!(order(&[saveexec(or, 193), 0x17D << 23 | 126 << 16 | 4 << 8 | 193, min, restore, END]), "a constant lane set does not end a section");
    let reduces = compute_of(&[saveexec(or, 193), min, restore, END]);
    assert_eq!(key(WAVE_AS_IS, true, other, &reduces, false), d, "outside the scope");
    assert_eq!(key(WAVE_AS_IS, false, other, &reduces, true), d, "the switch off");
    for name in ["LARP_WAVE_WHOLE", "LARP_WAVE_ORDER"] {
        assert!(!crate::SWITCHES.contains(&name), "{name} must not enter every program's key");
    }
    // the words
    for (word, v) in [("listed", WAVE_LISTED), (" Listed ", WAVE_LISTED), ("pairs", WAVE_PAIRS), ("1", WAVE_WHOLE), ("0", WAVE_AS_IS), ("", WAVE_AS_IS), ("list", WAVE_AS_IS)] {
        assert_eq!(wave_whole_of(Some(word)), v, "{word:?}");
    }
    assert_eq!(wave_whole_of(None), WAVE_AS_IS);
}

/// `LARP_CONST_EXACT` (TRANSLATOR-2) enters the keys of the programs that hold a constant it
/// reads otherwise, and of no other.
#[test]
fn the_constant_switch_is_in_the_keys_of_its_programs_only() {
    use super::ports::with_const_exact;
    let d = [7u8; 32];
    let key = |on: bool, words: &[u32], acts: bool| {
        with_const_exact(on, || super::by_hash::constants_keyed(Some(&compute_of(words)), acts, d))
    };
    const END: u32 = 0xBF81_0000;
    let number = |encoding, name: &str| {
        u32::from(crate::gfx10::opcodes_of(encoding).into_iter().find(|o| o.1 == name).expect("an opcode").0)
    };
    use crate::gfx10::Encoding::{Sop2, Vop2, Vopc};
    let and64 = |src: u32| 2 << 30 | number(Sop2, "s_and_b64") << 23 | 4 << 16 | 2 << 8 | src;
    let and32 = |src: u32| 2 << 30 | number(Sop2, "s_and_b32") << 23 | 4 << 16 | 2 << 8 | src;
    let legacy = |src: u32| number(Vop2, "v_mul_legacy_f32") << 25 | 1 << 17 | 1 << 9 | src;
    let mul = |src: u32| number(Vop2, "v_mul_f32") << 25 | 1 << 17 | 1 << 9 | src;
    let less = |src: u32| 0x7C00_0000 | number(Vopc, "v_cmp_lt_u64") << 17 | 1 << 9 | src;
    let odd: [(&str, Vec<u32>); 6] = [
        ("1.0 in s_and_b64", vec![and64(242), END]),
        ("1/2pi in s_and_b64", vec![and64(248), END]),
        ("1.0 in v_cmp_lt_u64", vec![less(242), END]),
        ("1 in a legacy multiply", vec![legacy(129), END]),
        ("64 in a legacy multiply", vec![legacy(192), END]),
        ("a denormal literal in a legacy multiply", vec![legacy(255), 0x123, END]),
    ];
    for (what, words) in &odd {
        assert_ne!(key(true, words, true), d, "must fail: {what} has the old form's key");
        assert_eq!(key(false, words, true), d, "the switch off: {what}");
        assert_eq!(key(true, words, false), d, "outside the scope: {what}");
    }
    let plain: [(&str, Vec<u32>); 7] = [
        ("a whole number in s_and_b64", vec![and64(193), END]),
        ("a register in s_and_b64", vec![and64(6), END]),
        ("1.0 in s_and_b32", vec![and32(242), END]),
        ("0 in a legacy multiply", vec![legacy(128), END]),
        ("1.0 in a legacy multiply", vec![legacy(242), END]),
        ("a literal in a legacy multiply", vec![legacy(255), 0x3f80_0001, END]),
        ("1 in v_mul_f32", vec![mul(129), END]),
    ];
    for (what, words) in &plain {
        assert_eq!(key(true, words, true), d, "{what}");
    }
    assert!(!crate::SWITCHES.contains(&"LARP_CONST_EXACT"), "it must not enter every program's key");
}

/// `LARP_EXPORT_CHANNELS`: an export gives a channel the source declares and the 32-bit form leaves
/// out the register the packed form has for it, and nothing else changes: not an export that
/// gives all its channels, not a channel the source does not declare, not one whose forms name
/// other registers, and no key of another program.
#[test]
fn an_export_gives_the_channels_of_the_packed_form() {
    use super::ports::with_export_channels;
    use crate::native::{ExportPatch, StageIo};
    let packed = Some([15, 14, 9, 9]);
    const NOP: u32 = 0xBF80_0000;
    let export = |en: u32, regs: [u8; 4]| vec![NOP, NOP, 0x3E << 26 | 1 << 4 | en, u32::from_le_bytes(regs)];
    let patch = |code: Vec<u32>, packed, declared| ExportPatch { mrt: 1, offset: 1, code, packed, declared };
    let full = patch(export(7, [15, 14, 9, 0]), packed, 15);
    assert_eq!(full.completed(), Some((2, [0x3E << 26 | 1 << 4 | 15, u32::from_le_bytes([15, 14, 9, 9])], 8)));
    for (why, p) in [
        ("every channel is there", patch(export(15, [15, 14, 9, 9]), packed, 15)),
        ("the source declares three", patch(export(7, [15, 14, 9, 0]), packed, 7)),
        ("the container was not asked", patch(export(7, [15, 14, 9, 0]), packed, 0)),
        ("no packed form of the known shape", patch(export(7, [15, 14, 9, 0]), None, 15)),
        ("the forms differ in y", patch(export(7, [15, 13, 9, 0]), packed, 15)),
        ("a target without an export", patch(export(0, [0; 4]), packed, 15)),
        ("a packed export", patch(export(7 | 0x400, [15, 14, 9, 0]), packed, 15)),
    ] {
        assert_eq!(p.completed(), None, "{why}");
    }
    // in the code and the key of a program, with the switch on alone
    let program = |p: ExportPatch| {
        let mut out = compute_of(&[0xBF81_0000; 5]);
        out.stage = crate::HwStage::Ps;
        out.io = StageIo::Ps { inputs: Vec::new(), input_addr: 0, db_shader_control: 0, cb_shader_mask: 0xFF, patches: vec![p] };
        out
    };
    let three = program(patch(export(7, [15, 14, 9, 0]), packed, 7));
    let full = program(full);
    let code = |on: bool, p: &crate::native::NativeProgram| with_export_channels(on, || p.patched_code());
    assert_ne!(code(true, &full), code(false, &full), "must fail: the channel is not added");
    assert_eq!(code(true, &three), code(false, &three));
    assert_eq!(code(false, &full), code(false, &three));
    let d = [7u8; 32];
    let key = |on: bool, acts: bool, p: &crate::native::NativeProgram| with_export_channels(on, || super::by_hash::channels_keyed(Some(p), acts, d));
    assert_ne!(key(true, true, &full), d, "must fail: a changed program has the old form's key");
    assert_eq!(key(false, true, &full), d, "off");
    assert_eq!(key(true, false, &full), d, "outside the scope");
    assert_eq!(key(true, true, &three), d, "a program it leaves");
    assert!(!crate::SWITCHES.contains(&"LARP_EXPORT_CHANNELS"));
}

/// `LARP_GONE_ALL` is in the key of the programs it can change, and of no other.
#[test]
fn the_marks_for_all_key_the_programs_they_can_change() {
    use super::ports::with_gone_all;
    let mut p = compute_of(&[0xBF81_0000; 5]);
    let d = [7u8; 32];
    let named = super::by_hash::STRIPPED_GONE[0];
    for wave64 in [true, false] {
        p.wave64 = wave64;
        let key = |on: bool, h: u64, acts: bool, narrow: bool| with_gone_all(on, || super::by_hash::gone_keyed(h, Some(&p), acts, narrow, d));
        assert_eq!(key(true, 1, true, true) != d, wave64, "must fail: a changed program has the old form's key");
        assert_eq!(key(false, 1, true, true), d, "off");
        assert_eq!(key(true, 1, false, true), d, "outside the scope");
        assert_eq!(key(true, 1, true, false), d, "a host of 64-lane waves");
        assert_eq!(key(true, named, true, true), d, "a program the list names");
    }
    assert!(!crate::SWITCHES.contains(&"LARP_GONE_ALL"));
}

/// `LARP_WAVE_WHOLE=listed` acts on the listed programs alone, and the list reads whole.
#[test]
fn the_whole_wave_list_reads_whole_and_names_its_programs() {
    use super::ports::{WAVE_AS_IS, WAVE_LISTED, wave_order, wave_whole, wave_whole_list, wave_whole_list_of, with_wave_order, with_wave_whole};
    let list = wave_whole_list();
    let hashes = wave_whole_list_of(include_str!("wave_whole.txt")).expect("a line of wave_whole.txt holds no hash");
    assert_eq!(hashes, list);
    assert!(!list.is_empty());
    assert_eq!(list.iter().map(|l| l.0).collect::<std::collections::HashSet<_>>().len(), list.len(), "a program listed twice");
    assert_eq!(wave_whole_list_of("# why\n\n0123456789abcdef # x\n"), Ok(vec![(0x0123_4567_89ab_cdef, false)]));
    assert_eq!(wave_whole_list_of("0123456789abcdef exchange # x\n"), Ok(vec![(0x0123_4567_89ab_cdef, true)]));
    for wrong in ["exchange", "0123456789abcdefexchange", "0123456789abcde", "0123456789abcdeg", "0000000000000000", "be6ce5d849d51127 pairs"] {
        assert!(wave_whole_list_of(wrong).is_err(), "{wrong}");
    }
    with_wave_order(false, || {
        with_wave_whole(WAVE_LISTED, || {
            assert_eq!(wave_whole(), WAVE_AS_IS, "no program being emitted");
            for &(h, exchange) in list {
                let _in = super::by_hash::enter_hash(h);
                assert!(wave_whole() == WAVE_LISTED && wave_order(), "{h:016x}");
                assert_eq!(super::ports::wave_whole_exchanges(), exchange, "{h:016x}");
            }
            let _in = super::by_hash::enter_hash(!list[0].0);
            assert!(wave_whole() == WAVE_AS_IS && !wave_order(), "a program not listed");
            assert!(!super::ports::wave_whole_exchanges(), "must fail: a program not listed exchanges");
        });
    });
}
