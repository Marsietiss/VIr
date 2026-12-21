//! TRANSLATOR-2, piece 4: the first-lane reads of a console wave64 program run as two host
//! waves of 32, each half giving its own first lane's value. That is the console's value
//! exactly where every lane of the console wave holds the same; [`super::alike`] proves that,
//! or does not. Run by hand over a pipeline book, as [`super::exact_tests`] says.
//!
//! The proof takes earlier first-lane reads for what the console gives, so it speaks for a
//! program as a whole: with no read left unproven, all of them are exact.

use super::exact_tests::scan;
use crate::gfx10::{Fields, Operand};
use crate::ir::Reg;

#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn first_lanes_over_the_book() {
    scan("first", "form\treads\tunproven\tlds\tgroup\tat", |c| {
        super::lower::take_lane_uses();
        if super::translate(c).is_err() {
            return Vec::new();
        }
        let uses = super::lower::take_lane_uses();
        let sites: std::collections::BTreeSet<usize> =
            uses.iter().filter(|u| u.name == "v_readfirstlane_b32" && !u.dpp && !u.there).map(|u| u.offset).collect();
        let Some(form) = uses.iter().find(|u| !u.there).map(|u| u.form) else { return Vec::new() };
        if sites.is_empty() {
            return Vec::new();
        }
        let unproven = || -> Option<(Vec<usize>, u32, u32)> {
            let parsed = crate::Container::parse(c).ok()?;
            let native = super::translated_program(&parsed).ok()?;
            let p = crate::spill::build(&native).ok()?;
            let st = crate::structure::structure(&p).ok()?;
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
            let alike = super::alike::find(&p, &st, &res.waterfall.reads)?;
            let mut left = Vec::new();
            for (b, block) in p.blocks.iter().enumerate() {
                for inst in block.insts.iter().filter(|i| sites.contains(&i.machine.offset)) {
                    let Fields::Valu(v) = &inst.fields else { continue };
                    let Some(&Operand::Vector { reg, .. }) = v.src.first() else { continue };
                    if !inst.read(Reg::V(reg)).is_some_and(|x| alike.holds(x, b)) {
                        left.push(inst.machine.offset);
                    }
                }
            }
            let crate::native::StageIo::Cs(cs) = &native.io else { return None };
            Some((left, cs.lds_bytes(), cs.threads.iter().product()))
        };
        let Some((left, lds, group)) = unproven() else {
            return vec![format!("{form}\t{}\t?\t?\t?\tno analysis", sites.len())];
        };
        let at: Vec<String> = left.iter().map(|o| format!("{o:#x}")).collect();
        vec![format!("{form}\t{}\t{}\t{lds}\t{group}\t{}", sites.len(), left.len(), at.join(" "))]
    });
}

/// The scalars read by a lane that may not have been there when the wave wrote them
/// ([`super::alike::Alike::stale`]), in every program of the book, with no branch taken by the
/// whole wave: whether a title counts on the console's one scalar for the wave behind a loop
/// its lanes leave one by one. A row is a program to look at, not a fault shown: a lane that
/// reads only where it has also written is right.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn stale_scalars_over_the_book() {
    scan("stale", "wave64\treads\tlast_round\tat", |c| {
        let found = || -> Option<(bool, Vec<String>, Vec<String>)> {
            let parsed = crate::Container::parse(c).ok()?;
            let native = super::translated_program(&parsed).ok()?;
            let p = crate::spill::build(&native).ok()?;
            let st = crate::structure::structure(&p).ok()?;
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
            let stale = super::alike::find(&p, &st, &res.waterfall.reads)?.stale(&p, &st);
            let name = |at: usize| p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.machine.offset == at).map_or("?", |i| i.name());
            let at = |s: &super::alike::Stale| {
                let by: Vec<String> = s.around.iter().map(|&b| format!("{:#x}", p.blocks[b].offset)).collect();
                format!("{:#x}:{}<{}", s.reader, name(s.reader), by.join(","))
            };
            let last = stale.iter().filter(|s| s.last_round).map(|s| format!("{:#x}", s.reader)).collect();
            Some((native.wave64, last, stale.iter().map(at).collect()))
        };
        match found() {
            None => vec!["?\t?\t?\tno analysis".to_owned()],
            Some((.., at)) if at.is_empty() => Vec::new(),
            Some((wave64, last, at)) => vec![format!("{wave64}\t{}\t{}\t{}", at.len(), last.join(" "), at.join(" "))],
        }
    });
}

/// `LARP_WAVE_WHOLE` over the book: each console wave64 compute program it changes, by the form
/// it had and the one it is given, with its size in instructions off and on; and any program it
/// refuses. `LARP_LANE_EXACT` as the environment has it, for both.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn wave_whole_over_the_book() {
    use super::ports::{WAVE_AS_IS, WAVE_PAIRS, WAVE_WHOLE, with_wave_whole};
    // (a program whose halves decide alone and that keeps its form has a row too, with the reasons)
    scan("whole", "pairs\twhole\tinsts_off\tinsts_pairs\tinsts_whole\tform\tsaid", |c| {
        let parsed = crate::Container::parse(c).ok();
        let native = parsed.as_ref().and_then(|p| super::translated_program(p).ok());
        if !native.is_some_and(|n| n.wave64 && n.stage == crate::HwStage::Cs) {
            return Vec::new();
        }
        let made = |v: u8| {
            let r = with_wave_whole(v, || super::translate(c));
            let n = super::bitcode::census::take().map_or(-1, |n| n.insts as i64);
            (r.map(|t| (blake3::hash(&t.dxil), t.dxil.len())).map_err(|e| e.to_string()), n)
        };
        super::lower::take_lane_uses();
        let (off, n_off) = made(WAVE_AS_IS);
        let form = super::lower::take_lane_uses().first().map_or("no lane code", |u| u.form);
        let (pairs, n_pairs) = made(WAVE_PAIRS);
        super::FORMS_SAID.take();
        let (whole, n_whole) = made(WAVE_WHOLE);
        let said = super::FORMS_SAID.take().join("; ");
        let asked = said.contains("two lanes to a thread");
        if off.is_err() && pairs.is_err() && whole.is_err() || off == pairs && off == whole && !asked {
            return Vec::new();
        }
        let say = |r: &Result<(blake3::Hash, usize), String>| match r {
            Err(e) => format!("REFUSED {e}"),
            Ok(_) if *r == off => "as it is".into(),
            Ok(_) if *r == pairs => "pairs".into(),
            Ok(_) => "exchange".into(),
        };
        vec![format!("{}\t{}\t{n_off}\t{n_pairs}\t{n_whole}\t{form}\t{said}", say(&pairs), say(&whole))]
    });
}

/// The digest of every program's translation as the environment sets the switches: run on two
/// states of the source, the files show which programs a change to it changes.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn digests_over_the_book() {
    scan("digests", "dxil", |c| {
        vec![match super::translate(c) {
            Ok(t) => blake3::hash(&t.dxil).to_string(),
            Err(e) => format!("REFUSED {e}"),
        }]
    });
}

/// The book as the environment sets the switches, with the joins of `alike` judged as before
/// `rejoining` and as now: a row for each program whose translation differs.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn joins_over_the_book() {
    scan("joins", "before\tnow", |c| {
        let made = || match super::translate(c) {
            Ok(t) => format!("{} bytes {}", t.dxil.len(), &blake3::hash(&t.dxil).to_string()[..16]),
            Err(e) => format!("REFUSED {e}"),
        };
        super::alike::REJOINED.set(0);
        let now = made();
        if super::alike::REJOINED.get() == 0 {
            return Vec::new();
        }
        super::alike::STRICT_JOINS.set(true);
        let before = made();
        super::alike::STRICT_JOINS.set(false);
        if before == now { Vec::new() } else { vec![format!("{before}\t{now}")] }
    });
}

/// What Microsoft's validator says of a translation, on one line: nothing where it takes it.
fn validated(dxil: &[u8]) -> String {
    use super::validator::Validator;
    thread_local! {
        static VALIDATOR: std::cell::RefCell<Option<Validator>> = const { std::cell::RefCell::new(None) };
    }
    VALIDATOR.with_borrow_mut(|v| {
        let v = v.get_or_insert_with(|| Validator::load(Validator::default_path().as_deref()).expect("the validator (LARP_DXIL names dxil.dll)"));
        match v.validate(&mut dxil.to_vec()) {
            Ok(()) => String::new(),
            Err(e) => e.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(400).collect(),
        }
    })
}

/// The programs `LARP_PORTS_ONLY` names, with the rows of a signature's register by column as
/// it was and as they are now: what the validator says of each, whether the module the driver
/// compiles is the same, and whether the part holds the same rows in another order.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn signature_rows_over_the_book() {
    use super::container::ROWS_BY_COLUMN;
    use crate::dxbc::{Container, FourCC};
    scan("signs", "module\tin\tout\tprimitive\twas\tnow", |c| {
        let made = |was: bool| {
            ROWS_BY_COLUMN.set(was);
            let t = super::translate(c);
            ROWS_BY_COLUMN.set(false);
            t.map(|t| t.dxil)
        };
        let (Ok(was), Ok(now)) = (made(true), made(false)) else { return vec!["REFUSED".into()] };
        let (a, b) = (Container::parse(&was).expect("ours"), Container::parse(&now).expect("ours"));
        let part = |c: &Container, f: FourCC| c.part(f).map(|p| p.data.to_vec()).unwrap_or_default();
        let same = |f: FourCC| {
            let (x, y) = (part(&a, f), part(&b, f));
            if x == y {
                return "the same";
            }
            let rows = |d: &[u8]| {
                let mut r = super::signature(d).expect("our rows");
                r.sort_by_key(|e| (e.row, e.col, e.name.clone(), e.index));
                r
            };
            if rows(&x) == rows(&y) { "another order" } else { "OTHER ROWS" }
        };
        let module = if part(&a, FourCC::DXIL) == part(&b, FourCC::DXIL) { "the same" } else { "other" };
        vec![format!("{module}\t{}\t{}\t{}\t{}\t{}", same(FourCC::ISG1), same(FourCC::OSG1), same(FourCC::PSG1), validated(&was), validated(&now))]
    });
}

/// The interpolation of every pixel program's inputs: a row for each input that is read with
/// another mode than the title's compiler declared for it, and for each register two inputs of
/// which are read with different modes. The lowering takes the mode from the weights the
/// program's own instructions name; the declaration is a second witness of it.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn input_modes_over_the_book() {
    use crate::dxbc::{Container, FourCC};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let [programs, read, as_declared] = [const { AtomicUsize::new(0) }; 3];
    scan("modes", "input\tread\tours\tdeclared\tbeside", |c| {
        let theirs = Container::parse(c).expect("the title's");
        if super::translated_program(&theirs).map_or(true, |p| p.stage != crate::HwStage::Ps) {
            return Vec::new();
        }
        let Ok(t) = super::translate(c) else { return Vec::new() };
        programs.fetch_add(1, Relaxed);
        let ours = Container::parse(&t.dxil).expect("ours");
        let modes = |c: &Container| c.part(FourCC::PSV0).and_then(|p| super::psv_interps(p.data, true)).unwrap_or_default();
        let (now, declared) = (modes(&ours), modes(&theirs));
        let Some(part) = ours.part(FourCC::ISG1) else { return Vec::new() };
        let els = super::signature(part.data).expect("our rows");
        // (an input row's 26th byte: the components that are read)
        let used = |e: &super::container::SigElement| {
            let at = els.iter().position(|x| x == e).unwrap();
            part.data[8 + 32 * at + 25]
        };
        let mut rows = Vec::new();
        for e in &els {
            let Some(row) = e.row.filter(|_| e.kind == 0 && used(e) != 0) else { continue };
            read.fetch_add(1, Relaxed);
            let key = (true, row, e.col, 0);
            let (ours, theirs) = (now.get(&key), declared.get(&key));
            let beside: Vec<String> = els
                .iter()
                .filter(|x| x.row == Some(row) && x.col != e.col && used(x) != 0)
                .filter_map(|x| now.get(&(true, row, x.col, 0)).filter(|&m| Some(m) != ours).map(|m| format!("{}{} {m}", x.name, x.index)))
                .collect();
            if ours == theirs && beside.is_empty() {
                as_declared.fetch_add(1, Relaxed);
            } else {
                rows.push(format!("{}{} r{row}.{}\t{:x}\t{ours:?}\t{theirs:?}\t{}", e.name, e.index, e.col, used(e), beside.join(" ")));
            }
        }
        rows
    });
    eprintln!("modes: {} pixel programs, {} inputs read, {} with the declared mode and no other beside it", programs.into_inner(), read.into_inner(), as_declared.into_inner());
}

/// The book as the environment sets the switches: a row for each program of which the validator
/// takes exception to the translation, or the lowering hands on a module that is not whole (a
/// join that does not name a way into it, a value read where it is not; the clean-up behind it
/// may still take the fault away), or that has a branch back to two loops. Such a program is
/// also translated with the second loop uncounted, as it was.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn malformed_over_the_book() {
    use super::lower::{FAULTS, ONE_BACK_COUNTS, SECOND_BACKS};
    let checked = std::sync::atomic::AtomicUsize::new(0);
    scan("malformed", "twice_back\tnow\tlowering\tvalidator\twas\tlowering\tvalidator", |c| {
        let made = || {
            FAULTS.take();
            SECOND_BACKS.set(0);
            let (made, says) = match super::translate(c) {
                Ok(t) => {
                    checked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    (format!("{} bytes {}", t.dxil.len(), &blake3::hash(&t.dxil).to_string()[..16]), validated(&t.dxil))
                }
                Err(e) => (format!("REFUSED {e}"), String::new()),
            };
            let mut faults = FAULTS.take();
            faults.sort_unstable();
            faults.dedup();
            (made, faults.join("; "), says)
        };
        let now = made();
        let twice = SECOND_BACKS.get();
        if twice == 0 {
            if now.1.is_empty() && now.2.is_empty() {
                return Vec::new();
            }
            return vec![format!("0\t{}\t{}\t{}\tthe same\t\t", now.0, now.1, now.2)];
        }
        ONE_BACK_COUNTS.set(true);
        let was = made();
        ONE_BACK_COUNTS.set(false);
        vec![format!("{twice}\t{}\t{}\t{}\t{}\t{}\t{}", now.0, now.1, now.2, was.0, was.1, was.2)]
    });
    eprintln!("malformed: {} translations validated", checked.into_inner());
}

/// The units of the lowering (`by_hash::UNITS`) over the book: none runs for a program whose
/// key does not hold it, else an edit of the unit would leave that program's old translation
/// in the cache. A row for each program where one did. Second, through the key itself
/// (`rules_for`): each unit is edited in turn (another digest of its source), and the key of
/// every program that ran it must change; a program whose key changes and that did not run it
/// is translated again for nothing (counted, no fault). Planted: the edit of group memory taken
/// as no change must miss programs.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn units_over_the_book() {
    use super::by_hash::{UNIT_EDITED, UNITS_RUN, rules_for, unit_names, units_keyed};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let by_unit = std::sync::Mutex::new(std::collections::BTreeMap::<&str, usize>::new());
    let [ran, keyed, both, missed, unkeyed] = [const { AtomicUsize::new(0) }; 5];
    // per unit: keys that change with its edit, of them not run (translated again for nothing),
    // run with no change of key (the fault), the planted fault's misses
    let edits = std::sync::Mutex::new(std::collections::BTreeMap::<&str, [usize; 4]>::new());
    scan("units", "ran\tkeyed", |c| {
        UNITS_RUN.take();
        // (a refused program's attempts count too: what refuses may change with the unit)
        let _ = super::translate(c);
        let run = UNITS_RUN.take();
        let base = rules_for(c);
        let mut stale = Vec::new();
        for name in unit_names() {
            let changed = {
                UNIT_EDITED.set(Some(name));
                let k = rules_for(c);
                UNIT_EDITED.set(None);
                k != base
            };
            let did = run.contains(name);
            let planted = changed && name != "group memory";
            let mut e = edits.lock().unwrap();
            let e = e.entry(name).or_insert([0; 4]);
            e[0] += usize::from(changed);
            e[1] += usize::from(changed && !did);
            e[2] += usize::from(did && !changed);
            e[3] += usize::from(did && !planted);
            if did && !changed {
                stale.push(name);
            }
        }
        let code = crate::dxbc::Container::parse(c).ok().and_then(|c| super::translated_program(&c).ok());
        let stage = code.as_ref().map(|p| p.stage);
        let features = code.map_or(crate::gfx10::CodeFeatures::ALL, |p| crate::gfx10::scan_features(&p.patched_code()));
        let key = units_keyed(stage, features);
        ran.fetch_add(usize::from(!run.is_empty()), Relaxed);
        keyed.fetch_add(usize::from(!key.is_empty()), Relaxed);
        both.fetch_add(usize::from(!run.is_empty() && run == key), Relaxed);
        for name in &run {
            *by_unit.lock().unwrap().entry(*name).or_insert(0) += 1;
        }
        // (the planted fault: a test that misses the data share)
        let narrow = units_keyed(stage, crate::gfx10::CodeFeatures { data_share: false, ..features });
        missed.fetch_add(usize::from(!run.is_subset(&narrow)), Relaxed);
        if run.is_subset(&key) && stale.is_empty() {
            return Vec::new();
        }
        unkeyed.fetch_add(1, Relaxed);
        vec![format!("{run:?}\t{key:?} edit leaves the key: {stale:?}")]
    });
    let (ran, missed) = (ran.into_inner(), missed.into_inner());
    eprintln!("units: ran for {ran} programs, keyed for {}, the same units in {}; the planted fault misses {missed}; {:?}", keyed.into_inner(), both.into_inner(), by_unit.into_inner().unwrap());
    let edits = edits.into_inner().unwrap();
    eprintln!("unit edits [key changes, of them not run, run with the key unchanged, planted misses]: {edits:?}");
    assert!(ran > 0 && missed > 0, "no unit ran: the scan shows nothing");
    assert!(edits.get("group memory").is_some_and(|e| e[3] > 0), "the planted edit (group memory as no change) missed nothing: the edit test shows nothing");
    assert!(edits.values().all(|e| e[2] == 0), "an edited unit left the key of a program that ran it");
    assert_eq!(unkeyed.into_inner(), 0, "programs that ran a unit their key does not hold, or whose key an edit of it leaves");
}

/// `LARP_EXPORT_CHANNELS` over the book: a row for each program whose code it changes, with the
/// channels added and its size off and on. Fails where the code or the translation changes and
/// the key does not, or the key and not the translation, and where the translation off is not
/// what the container's program gives without the declared channels.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn export_channels_over_the_book() {
    use super::ports::with_export_channels;
    let wrong = std::sync::Mutex::new(Vec::new());
    scan("export-channels", "added\tbytes_off\tbytes_on\thashes", |c| {
        let Ok(parsed) = crate::Container::parse(c) else { return Vec::new() };
        let h = super::by_hash::hash(&parsed);
        let say = |what: &str| wrong.lock().unwrap().push(format!("{h:016x}: {what}"));
        let key = |on: bool| with_export_channels(on, || super::by_hash::rules_for(c));
        let Ok(p) = super::translated_program(&parsed) else { return Vec::new() };
        let code = |on: bool| with_export_channels(on, || p.patched_code());
        let (changes, keyed) = (code(true) != code(false), key(true) != key(false));
        if changes != keyed {
            say("the key does not follow the code");
        }
        if !changes && !keyed {
            return Vec::new();
        }
        let made = |on: bool| with_export_channels(on, || super::translate(c)).map(|t| t.dxil).map_err(|e| e.to_string());
        let (off, on) = (made(false), made(true));
        if off == on || off.is_err() || on.is_err() {
            say("the code changes and the translation does not, or there is none");
        }
        let added: Vec<String> = p.completed_exports().map(|(mrt, m)| format!("{mrt}:{m:x}")).collect();
        let size = |r: &Result<Vec<u8>, String>| r.as_ref().map_or(0, Vec::len);
        vec![format!("{}\t{}\t{}\t{h:016x}", added.join(","), size(&off), size(&on))]
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `LARP_EXPORT_HALF` over the book: a row for each pixel program that gives a float colour.
/// Fails where a target's half form does not pack the registers the 32-bit form gives (cutting
/// the 32-bit form would then not be the half form), where a rounding of every target changes no
/// translation, where one is refused, and where none named gives other bytes.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn export_half_over_the_book() {
    use super::ports::{ExportRounding, with_export_channels, with_export_rounding};
    let wrong = std::sync::Mutex::new(Vec::new());
    scan("export-half", "targets\tother_form\tbytes_off\tbytes_cut\tbytes_half\thashes", |c| {
        let Ok(parsed) = crate::Container::parse(c) else { return Vec::new() };
        let h = super::by_hash::hash(&parsed);
        let say = |what: &str| wrong.lock().unwrap().push(format!("{h:016x}: {what}"));
        let Ok(p) = super::translated_program(&parsed) else { return Vec::new() };
        let crate::native::StageIo::Ps { patches, .. } = &p.io else { return Vec::new() };
        let (mut targets, mut other) = (0u8, 0u8);
        for patch in patches {
            let Some(at) = patch.code.iter().position(|w| w >> 26 == 0x3e) else { continue };
            let (has, regs) = (patch.code[at] as u8 & 15, patch.code[at + 1].to_le_bytes());
            if has == 0 {
                continue;
            }
            targets |= 1 << patch.mrt;
            match patch.packed {
                Some(packed) if (0..4).all(|k| has >> k & 1 == 0 || regs[k] == packed[k]) => {}
                Some(_) => say("the half form packs other registers"),
                None => other |= 1 << patch.mrt,
            }
        }
        if targets == 0 {
            return Vec::new();
        }
        let made = |cut: u8, half: u8| {
            with_export_channels(true, || with_export_rounding(ExportRounding { cut, half }, || super::translate(c)))
                .map(|t| t.dxil)
                .map_err(|e| e.to_string())
        };
        let (off, cut, half) = (made(0, 0), made(0xff, 0), made(0, 0xff));
        if off.is_ok() && (cut.is_err() || half.is_err()) {
            say("a rounding is refused");
        }
        // (whole numbers alone are never rounded)
        let colours = parsed.part(crate::dxbc::FourCC::OSG1).and_then(|p| super::signature(p.data).ok()).unwrap_or_default();
        let floats = colours.iter().any(|e| e.kind == 16 && e.comp == 9);
        if off.is_ok() && (off == cut || off == half) == floats && other != targets {
            say("a rounding changes nothing");
        }
        if off != with_export_channels(true, || super::translate(c)).map(|t| t.dxil).map_err(|e| e.to_string()) {
            say("no rounding gives other bytes");
        }
        let size = |r: &Result<Vec<u8>, String>| r.as_ref().map_or(0, Vec::len);
        vec![format!("{targets:02x}\t{other:02x}\t{}\t{}\t{}\t{h:016x}", size(&off), size(&cut), size(&half))]
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `LARP_GONE_ALL` over the book: a row for each program whose translation it changes, with its size
/// and the waves it requires off, on, and on without the fall-back (`ports::gone_all_falls_back`: the
/// control; 64 there is a pipeline a host of 32-lane waves refuses), and one for each that requires
/// 64-lane waves without the switch. Fails where the translation changes and the key does not, where
/// a program translates on one side alone, and where the switch makes a program require 64 lanes.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn gone_all_over_the_book() {
    use super::ports::{with_gone_all, without_gone_fall_back};
    let wrong = std::sync::Mutex::new(Vec::new());
    // (`WaveSize`, as the container's PSV0 says it: 0 where the program names none)
    let waves = |r: &Result<Vec<u8>, String>| {
        let Ok(dxil) = r else { return 0 };
        let made = crate::Container::parse(dxil).expect("a container");
        let psv = made.part(crate::dxbc::FourCC::PSV0).expect("a PSV0");
        crate::dxbc::u32_at(psv.data, 4 + 16).expect("its waves")
    };
    scan("gone-all", "bytes_off\tbytes_on\twaves_off\twaves_on\twaves_marked\thashes", |c| {
        let Ok(parsed) = crate::Container::parse(c) else { return Vec::new() };
        let h = super::by_hash::hash(&parsed);
        let say = |what: &str| wrong.lock().unwrap().push(format!("{h:016x}: {what}"));
        let key = |on: bool| with_gone_all(on, || super::by_hash::rules_for(c));
        if key(true) == key(false) && super::translated_program(&parsed).is_ok_and(|p| p.stage != crate::HwStage::Cs) {
            return Vec::new();
        }
        let made = |on: bool| with_gone_all(on, || super::translate(c)).map(|t| t.dxil).map_err(|e| e.to_string());
        let (off, on) = (made(false), made(true));
        let marked = if key(true) == key(false) { on.clone() } else { without_gone_fall_back(|| made(true)) };
        let wide = (waves(&off), waves(&on), waves(&marked));
        if wide.1 == 64 && wide.0 != 64 {
            say("the switch makes it require 64-lane waves");
        }
        if off == on && marked == on && wide.0 != 64 {
            return Vec::new();
        }
        if off != on && key(true) == key(false) {
            say("the translation changes and the key does not");
        }
        if off.is_ok() != on.is_ok() {
            say("it translates on one side alone");
        }
        let size = |r: &Result<Vec<u8>, String>| r.as_ref().map_or(0, Vec::len);
        vec![format!("{}\t{}\t{}\t{}\t{}\t{h:016x}", size(&off), size(&on), wide.0, wide.1, wide.2)]
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `LARP_INDEX_WRAP` over the book: a row for each program the switch changes or keys, with its
/// size and its instructions (results, calls, stores: `dxc -dumpbin`) off and on, and what the
/// validator says of the form with it on. Fails where the translation changes and the key does
/// not (a kept translation of the other form would be served), where the key changes for a
/// program whose code has no indexed buffer access, where one side alone translates, and where
/// the validator refuses the form with it on.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn index_wrap_over_the_book() {
    use super::ports::with_index_wrap;
    use super::xcost_tests::instructions;
    let wrong = std::sync::Mutex::new(Vec::new());
    scan("index-wrap", "indexes\tbytes_off\tbytes_on\tinstructions_off\tinstructions_on\tvalidator_on\thashes", |c| {
        let Ok(parsed) = crate::Container::parse(c) else { return Vec::new() };
        let h = super::by_hash::hash(&parsed);
        let say = |what: &str| wrong.lock().unwrap().push(format!("{h:016x}: {what}"));
        let key = |on: bool| with_index_wrap(on, || super::by_hash::rules_for(c));
        let made = |on: bool| with_index_wrap(on, || super::translate(c)).map(|t| t.dxil).map_err(|e| e.to_string());
        let (off, on) = (made(false), made(true));
        let keyed = key(true) != key(false);
        if off == on && !keyed {
            return Vec::new();
        }
        let indexes = super::translated_program(&parsed).map_or(true, |p| super::by_hash::indexes_buffers(&p.patched_code()));
        if off != on && !keyed {
            say("the translation changes and the key does not");
        }
        if keyed && !indexes {
            say("the key changes for a program with no indexed buffer access");
        }
        if off.is_ok() != on.is_ok() {
            say("it translates on one side alone");
        }
        let says = on.as_ref().map_or(String::new(), |d| validated(d));
        // (a program it refuses off alike, a mesh over the output limit say, is none of the switch's)
        if !says.is_empty() && off.as_ref().map_or(String::new(), |d| validated(d)) != says {
            say(&format!("the validator refuses the form with it on, and not off: {says}"));
        }
        let size = |r: &Result<Vec<u8>, String>| r.as_ref().map_or(0, Vec::len);
        let count = |r: &Result<Vec<u8>, String>| r.as_ref().map_or(0, |d| if off == on { 0 } else { instructions(d) });
        vec![format!("{}\t{}\t{}\t{}\t{}\t{says}\t{h:016x}", u8::from(indexes), size(&off), size(&on), count(&off), count(&on))]
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `LARP_WAVE_WHOLE=listed` and `LARP_WAVE_ORDER` over the book: a row for each program one of
/// them changes or keys, with its size off and as listed. Fails where a reduction is lowered in
/// the other order and the program's key does not say so (a kept translation of the other form
/// would be served), where `listed` changes the key of a program it does not name, and where a
/// listed program is not taken as pairs. (That `listed` leaves the code of every other program:
/// `ports::wave_whole` gives it nothing, `the_whole_wave_list_reads_whole_and_names_its_programs`.)
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn wave_keys_over_the_book() {
    use super::ports::{TEST_WAVE_ORDER_MADE, WAVE_AS_IS, WAVE_LISTED, WAVE_PAIRS, wave_whole_listed, with_wave_order, with_wave_whole};
    let wrong = std::sync::Mutex::new(Vec::new());
    scan("wave-keys", "listed\treductions\torder_key\torder_code\tinsts_off\tinsts_listed\tbytes_off\tbytes_listed\tbarriers_off\tbarriers_listed", |c| {
        let key = |v: u8, order: bool| with_wave_whole(v, || with_wave_order(order, || super::by_hash::rules_for(c)));
        let made = |v: u8, order: bool| {
            let _ = super::bitcode::census::take();
            let t = with_wave_whole(v, || with_wave_order(order, || super::translate(c))).map(|t| t.dxil).map_err(|e| e.to_string());
            (t, super::bitcode::census::take().unwrap_or_default())
        };
        let h = crate::Container::parse(c).map_or(0, |c| super::by_hash::hash(&c));
        let named = wave_whole_listed(h);
        let say = |what: &str| wrong.lock().unwrap().push(format!("{h:016x}: {what}"));
        let off_key = key(WAVE_AS_IS, false);
        if (key(WAVE_LISTED, false) != off_key) != named {
            say("listed: the key does not follow the list");
        }
        let order_key = key(WAVE_AS_IS, true) != off_key;
        TEST_WAVE_ORDER_MADE.set(0);
        let order = made(WAVE_AS_IS, true);
        let reductions = TEST_WAVE_ORDER_MADE.get();
        if reductions > 0 && !order_key {
            say("a reduction in the other order, and the key does not say so");
        }
        if !(named || order_key || reductions > 0) {
            return Vec::new();
        }
        let off = made(WAVE_AS_IS, false);
        let order_code = order.0 != off.0;
        if order_code && !order_key {
            say("the order changes the code and not the key");
        }
        let listed = if named { made(WAVE_LISTED, false) } else { (off.0.clone(), off.1.clone()) };
        if named && listed.0 != made(WAVE_PAIRS, false).0 {
            say("listed is not what pairs makes");
        }
        if named && listed.0 == off.0 {
            say("listed, and keeps its form");
        }
        let size = |r: &Result<Vec<u8>, String>| r.as_ref().map_or(0, Vec::len);
        let (a, b) = (&off.1, &listed.1);
        vec![format!("{named}\t{reductions}\t{order_key}\t{order_code}\t{}\t{}\t{}\t{}\t{}\t{}", a.insts, b.insts, size(&off.0), size(&listed.0), a.barriers, b.barriers)]
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `LARP_CONST_EXACT` over the book: a row for each program it keys or changes, or whose legacy
/// multiplies have a denormal constant by way of a register (which it leaves). Fails where the
/// code changes and the key does not.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn constants_over_the_book() {
    use super::ports::{TEST_DENORMAL_FOLLOWED, with_const_exact};
    let wrong = std::sync::Mutex::new(Vec::new());
    scan("constants", "keyed\tchanged\tthrough_a_register", |c| {
        let key = |on: bool| with_const_exact(on, || super::by_hash::rules_for(c));
        let made = |on: bool| with_const_exact(on, || super::translate(c)).map(|t| t.dxil).map_err(|e| e.to_string());
        let keyed = key(true) != key(false);
        let off = made(false);
        TEST_DENORMAL_FOLLOWED.set(0);
        let changed = made(true) != off;
        let followed = TEST_DENORMAL_FOLLOWED.get();
        if changed && !keyed {
            let h = crate::Container::parse(c).map_or(0, |c| super::by_hash::hash(&c));
            wrong.lock().unwrap().push(format!("{h:016x}: the code changes and not the key"));
        }
        if !(keyed || changed || followed > 0) {
            return Vec::new();
        }
        vec![format!("{keyed}\t{changed}\t{followed}")]
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
