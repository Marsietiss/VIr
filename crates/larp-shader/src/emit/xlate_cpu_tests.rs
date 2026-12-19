//! TRANSLATOR-CPU: the translation's CPU time, and that a change of how much work a
//! translation does leaves every translation as it was. The books are the title's
//! programs, outside the tree, so the tests are ignored and named by the environment:
//!
//! - `LARP_XLATE_CPU_BOOK`: pipeline books (`created-shaders.bin` as `larp-gpu` writes it),
//!   separated by `;`; each container once, in book order. Read only.
//! - `LARP_XLATE_CPU_WRITE`: [`xlate_cpu_record`] writes each container's [`Record`] there.
//! - `LARP_XLATE_CPU_AGAINST`: [`xlate_cpu_record`] compares each container's [`Record`]
//!   with the one an earlier build wrote there; every one must be alike, and the planted
//!   differences ([`planted`]) must be caught.
//! - `LARP_XLATE_CPU_JOBS` (default 8), `LARP_XLATE_CPU_LIMIT` (default all).
//! - `LARP_XLATE_CPU_SELECT`: [`xlate_cpu_time`]'s programs, a line each: the container's
//!   digest (as the record has it) and a group name.
//! - `LARP_XLATE_CPU_REPEATS` (default 5): timed passes over them, after one untimed.
//!
//! The host is the one the title runs on here: NVIDIA, waves of 32, native halves.
//!
//! `cargo test -p larp-shader --lib xlate_cpu -- --ignored --nocapture --test-threads=1`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::bitcode::census::Census;
use super::{HostShader, ShaderError};

/// What the translation on this thread did while [`seeing`].
#[derive(Default)]
struct Seen {
    /// Every attempt's result ([`super::emit_program`]), in order.
    trace: blake3::Hasher,
    attempts: u32,
    /// Other forms of the program made (`emit_forms`' `form`).
    forms: u32,
    /// Wave-local eligibility tests (`emit_forms`' `idiom`).
    idioms: u32,
    /// Each attempt that gave a shader: its digest, its form and what its module holds.
    made: Vec<([u8; 32], &'static str, Census)>,
}

thread_local! {
    static SEEN: RefCell<Option<Seen>> = const { RefCell::new(None) };
}

/// One attempt of the translation on this thread ([`super::emit_program`]).
pub(super) fn note_attempt(r: &Result<(HostShader, Option<u32>), ShaderError>) {
    SEEN.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            s.attempts += 1;
            match r {
                Ok((shader, wave)) => {
                    s.trace.update(b"ok");
                    shader_into(&mut s.trace, shader);
                    s.trace.update(format!("{wave:?}").as_bytes());
                    s.made.push((shader_digest(shader), super::lower::LAST_FORM.get(), super::bitcode::census::take().unwrap_or_default()));
                }
                Err(e) => {
                    s.trace.update(b"err");
                    s.trace.update(format!("{e:?}").as_bytes());
                }
            }
        }
    });
}

thread_local! {
    static SAID: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// What one attempt gave, for [`attempts_said`]: its waves or its refusal, the console offsets of
/// the blocks that wanted every lane, and how many `s_cbranch_execz` it keeps and has as marks.
pub(super) fn say_attempt(p: &crate::ir::Program, r: &Result<(HostShader, Option<u32>), ShaderError>) {
    SAID.with_borrow_mut(|said| {
        let Some(said) = said else { return };
        let at = |b: &usize| p.blocks[*b].insts.first().map_or("empty".to_owned(), |i| format!("{:#x}", i.machine.offset));
        let needs: Vec<String> = super::lower::needs_now().iter().map(at).collect();
        let (mut kept, mut marks) = (0, 0);
        for b in &p.blocks {
            for (k, i) in b.insts.iter().enumerate() {
                if i.name() == "s_cbranch_execz" {
                    let closes = k + 1 == b.insts.len() && matches!(b.exit, crate::ir::Exit::Branch { .. });
                    *(if closes { &mut kept } else { &mut marks }) += 1;
                }
            }
        }
        let gave = match r {
            Ok((_, wave)) => format!("translates, waves {wave:?}"),
            Err(e) => format!("refused: {e}"),
        };
        said.push(format!("{gave}; blocks {}, execz kept {kept}, marks {marks}; wants every lane at [{}]", p.blocks.len(), needs.join(" ")));
    });
}

/// Every attempt of the translation of the containers `LARP_ATTEMPTS` names (`;` between them), as
/// an NVIDIA host of 32-lane waves translates them, with `LARP_GONE_ALL`'s marks off and on: why a
/// program is left at 64 lanes.
#[test]
#[ignore = "programs named by LARP_ATTEMPTS: run by hand"]
fn attempts_said() {
    let files = std::env::var("LARP_ATTEMPTS").expect("LARP_ATTEMPTS names the programs");
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    for file in files.split(';') {
        let c = std::fs::read(file).expect("the container");
        for marks in [false, true] {
            SAID.set(Some(Vec::new()));
            let made = super::ports::with_gone_all(marks, || super::ports::without_gone_fall_back(|| super::translate(&c)));
            println!("ATTEMPTS {file} marks {marks}: {}", made.map_or_else(|e| e.to_string(), |s| format!("{} bytes", s.dxil.len())));
            for (n, said) in SAID.take().unwrap_or_default().iter().enumerate() {
                println!("  {n}: {said}");
            }
        }
    }
}

/// Another form of the program made (`emit_forms`).
pub(super) fn note_form() {
    SEEN.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            s.forms += 1;
        }
    });
}

/// A wave-local eligibility test (`emit_forms`).
pub(super) fn note_idiom() {
    SEEN.with(|s| {
        if let Some(s) = s.borrow_mut().as_mut() {
            s.idioms += 1;
        }
    });
}

/// `f`, and what the translation on this thread did meanwhile.
fn seeing<T>(f: impl FnOnce() -> T) -> (T, Seen) {
    SEEN.with(|s| *s.borrow_mut() = Some(Seen::default()));
    let out = f();
    let seen = SEEN.with(|s| s.borrow_mut().take()).unwrap_or_default();
    (out, seen)
}

/// Every byte and every field of `s`.
fn shader_into(h: &mut blake3::Hasher, s: &HostShader) {
    h.update(&(s.dxil.len() as u64).to_le_bytes());
    h.update(&s.dxil);
    let meta = HostShader { dxil: Vec::new(), ..s.clone() };
    h.update(format!("{meta:?}").as_bytes());
}

fn shader_digest(s: &HostShader) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    shader_into(&mut h, s);
    *h.finalize().as_bytes()
}

fn result_digest(r: &Result<HostShader, ShaderError>) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    match r {
        Ok(s) => {
            h.update(b"ok");
            shader_into(&mut h, s);
        }
        Err(e) => {
            h.update(b"err");
            h.update(format!("{e:?}").as_bytes());
        }
    }
    *h.finalize().as_bytes()
}

/// What a container's translation gives, and what it did.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Record {
    /// The whole result: container bytes and every field, or the error.
    result: [u8; 32],
    /// Every attempt's result in order: the forms tried and which was taken.
    trace: [u8; 32],
    attempts: u32,
    /// What the translation leaves for its caller on the thread (the live-quad fallback and
    /// kills lowered).
    side: [u8; 32],
    /// The program's own part of the shader cache key (per-program admissions, whether a
    /// diagnostics build differs).
    key: [u8; 32],
    /// Work counts: may differ between builds (the point of a change), not compared.
    forms: u32,
    idioms: u32,
    ok: bool,
    /// What to read beside a difference, not compared (it follows from `result`): the stage and
    /// name, the form taken or why it is refused, and what the module holds.
    name: String,
    form: String,
    insts: usize,
    loop_insts: usize,
    barriers: usize,
    wave_ops: usize,
    atomics: usize,
    bytes: usize,
}

/// `s` as one word of a record's line.
fn word(s: &str) -> String {
    let w: String = s.chars().map(|c| if c.is_whitespace() { '_' } else { c }).collect();
    if w.is_empty() { "-".to_owned() } else { w }
}

fn record_of(c: &[u8]) -> Record {
    let (r, seen) = seeing(|| super::translate(c));
    let side = format!("{:?} {:?}", super::live_quads_fell_back(), super::live_quads_lowered());
    let key = format!("{:?} {}", super::per_program_admissions(c), super::differs_by_diagnostics(c));
    let (form, n, bytes) = match &r {
        Ok(s) => {
            let d = shader_digest(s);
            // (the one taken; a form made after the last attempt, if there is ever one, has no name)
            match seen.made.iter().rev().find(|m| m.0 == d) {
                Some(m) => (m.1.to_owned(), m.2, s.dxil.len()),
                None => ("?".to_owned(), Census::default(), s.dxil.len()),
            }
        }
        Err(e) => (format!("REFUSED:{e}"), Census::default(), 0),
    };
    let native = crate::Container::parse(c).ok().and_then(|c| super::translated_program(&c).ok());
    let name = native.map_or_else(|| "?".to_owned(), |p| format!("{:?}{}:{}", p.stage, if p.wave64 { "64" } else { "32" }, super::exact_tests::name_of(c)));
    Record {
        result: result_digest(&r),
        trace: *seen.trace.finalize().as_bytes(),
        attempts: seen.attempts,
        side: *blake3::hash(side.as_bytes()).as_bytes(),
        key: *blake3::hash(key.as_bytes()).as_bytes(),
        forms: seen.forms,
        idioms: seen.idioms,
        ok: r.is_ok(),
        name: word(&name),
        form: word(&form),
        insts: n.insts,
        loop_insts: n.loop_insts,
        barriers: n.barriers,
        wave_ops: n.wave_ops,
        atomics: n.atomics,
        bytes,
    }
}

/// What of `a` and `b` differs, of what must not.
fn differences(a: &Record, b: &Record) -> Vec<&'static str> {
    let mut out = Vec::new();
    if a.result != b.result {
        out.push("result");
    }
    if a.trace != b.trace {
        out.push("attempts' results");
    }
    if a.attempts != b.attempts {
        out.push("attempts");
    }
    if a.side != b.side {
        out.push("side results");
    }
    if a.key != b.key {
        out.push("cache key");
    }
    if a.ok != b.ok {
        out.push("ok");
    }
    out
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

fn line_of(id: &str, r: &Record) -> String {
    format!(
        "{id} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
        hex(&r.result),
        hex(&r.trace),
        r.attempts,
        hex(&r.side),
        hex(&r.key),
        r.forms,
        r.idioms,
        u8::from(r.ok),
        r.name,
        r.form,
        r.insts,
        r.loop_insts,
        r.barriers,
        r.wave_ops,
        r.atomics,
        r.bytes
    )
}

fn parse_line(l: &str) -> Option<(String, Record)> {
    let f: Vec<&str> = l.split_whitespace().collect();
    if f.len() != 17 {
        return None;
    }
    Some((
        f[0].to_string(),
        Record {
            result: unhex(f[1]),
            trace: unhex(f[2]),
            attempts: f[3].parse().ok()?,
            side: unhex(f[4]),
            key: unhex(f[5]),
            forms: f[6].parse().ok()?,
            idioms: f[7].parse().ok()?,
            ok: f[8] == "1",
            name: f[9].to_owned(),
            form: f[10].to_owned(),
            insts: f[11].parse().ok()?,
            loop_insts: f[12].parse().ok()?,
            barriers: f[13].parse().ok()?,
            wave_ops: f[14].parse().ok()?,
            atomics: f[15].parse().ok()?,
            bytes: f[16].parse().ok()?,
        },
    ))
}

/// The containers of a book's bytes, in order; a torn last record ends it.
fn book(bytes: &[u8]) -> Vec<&[u8]> {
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

/// The books' bytes ([`LARP_XLATE_CPU_BOOK`](self)).
fn books() -> Vec<Vec<u8>> {
    let paths = std::env::var("LARP_XLATE_CPU_BOOK").expect("LARP_XLATE_CPU_BOOK names pipeline books");
    paths.split(';').filter(|p| !p.is_empty()).map(|p| std::fs::read(p).expect("read a book")).collect()
}

/// Each container of `bytes` once, in order, with its digest.
fn containers(bytes: &[Vec<u8>]) -> Vec<(String, &[u8])> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for b in bytes {
        for c in book(b) {
            let id = blake3::hash(c).to_hex().to_string();
            if seen.insert(id.clone()) {
                out.push((id, c));
            }
        }
    }
    out
}

/// The host the title runs on here (RTX 5080).
fn title_host() {
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
}

/// The planted differences [`differences`] must catch: a byte of the container, a field of
/// the metadata, an attempt's result, and a real translation made otherwise
/// (`LARP_MESH_LOOP` on: `xcost::MeshOverride`). Gives how many of each were caught.
fn planted(all: &[(String, &[u8])], against: &HashMap<String, Record>) -> [usize; 4] {
    let mut caught = [0; 4];
    // the first program that translates, and the first that took several attempts
    let first_ok = all.iter().find(|(id, _)| against.get(id).is_some_and(|r| r.ok));
    if let Some((id, c)) = first_ok {
        let stored = &against[id];
        let s = super::translate(c).expect("recorded as translating");
        let mut byte = s.clone();
        let n = byte.dxil.len() - 1;
        byte.dxil[n] ^= 1;
        let mut field = s.clone();
        field.half_accesses ^= 1;
        let as_record = |s: HostShader| Record { result: result_digest(&Ok(s)), ..stored.clone() };
        assert!(differences(&as_record(s), stored).is_empty(), "the planted controls' program is not as recorded");
        caught[0] += usize::from(differences(&as_record(byte), stored).contains(&"result"));
        caught[1] += usize::from(differences(&as_record(field), stored).contains(&"result"));
    }
    let retried = all.iter().find(|(id, _)| against.get(id).is_some_and(|r| r.attempts > 1));
    if let Some((id, c)) = retried {
        let stored = &against[id];
        // the same attempts with one more noted: what an extra or reordered attempt gives
        let ((), seen) = seeing(|| {
            let one = super::translate(c).map(|s| (s, None));
            note_attempt(&one);
        });
        let r = Record { trace: *seen.trace.finalize().as_bytes(), attempts: seen.attempts, ..stored.clone() };
        caught[2] += usize::from(differences(&r, stored).contains(&"attempts' results"));
    }
    // A real other translation: each mesh program the switch is admitted for, until one differs.
    for (id, c) in all.iter().take(4000) {
        let Some(stored) = against.get(id) else { continue };
        if !super::per_program_admissions(c).is_some_and(|a| a[0]) {
            continue;
        }
        let r = {
            let _o = super::xcost::MeshOverride::set(super::xcost::MESH_LOOP);
            record_of(c)
        };
        if differences(&r, stored).contains(&"result") {
            caught[3] += 1;
            break;
        }
    }
    caught
}

#[test]
#[ignore = "pipeline books named by LARP_XLATE_CPU_BOOK: run by hand"]
fn xlate_cpu_record() {
    title_host();
    let bytes = books();
    let mut all = containers(&bytes);
    if let Some(limit) = std::env::var("LARP_XLATE_CPU_LIMIT").ok().and_then(|v| v.parse().ok()) {
        all.truncate(limit);
    }
    let jobs: usize = std::env::var("LARP_XLATE_CPU_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let next = AtomicUsize::new(0);
    let records: Mutex<Vec<Option<Record>>> = Mutex::new(vec![None; all.len()]);
    let began = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                title_host();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((_, c)) = all.get(i) else { break };
                    let r = record_of(c);
                    records.lock().unwrap()[i] = Some(r);
                }
            });
        }
    });
    let wall = began.elapsed();
    let records: Vec<Record> = records.into_inner().unwrap().into_iter().map(|r| r.expect("every container")).collect();
    let count = |f: &dyn Fn(&Record) -> bool| records.iter().filter(|r| f(r)).count();
    let sum = |f: &dyn Fn(&Record) -> u32| records.iter().map(|r| u64::from(f(r))).sum::<u64>();
    eprintln!(
        "xlate cpu record: {} containers ({} jobs, {:.1} s wall); translated {}; retried (attempts > 1) {}; \
         forms made {} in {} programs; wave-local tests {} in {} programs; attempts {}",
        records.len(),
        jobs,
        wall.as_secs_f64(),
        count(&|r| r.ok),
        count(&|r| r.attempts > 1),
        sum(&|r| r.forms),
        count(&|r| r.forms > 0),
        sum(&|r| r.idioms),
        count(&|r| r.idioms > 0),
        sum(&|r| r.attempts),
    );
    let mut by_form: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for r in &records {
        let stage = r.name.split(':').next().unwrap_or_default();
        *by_form.entry(format!("{stage} {}", r.form)).or_default() += 1;
    }
    for (form, n) in &by_form {
        eprintln!("  {n:6} {form}");
    }
    assert!(!records.is_empty(), "no container: nothing exercised");
    if let Ok(path) = std::env::var("LARP_XLATE_CPU_WRITE") {
        let text: String = all.iter().zip(&records).map(|((id, _), r)| line_of(id, r) + "\n").collect();
        std::fs::write(&path, text).expect("write the records");
        eprintln!("xlate cpu record: written to {path}");
    }
    if let Ok(path) = std::env::var("LARP_XLATE_CPU_AGAINST") {
        let text = std::fs::read_to_string(&path).expect("read the earlier records");
        let against: HashMap<String, Record> = text.lines().filter_map(parse_line).collect();
        let mut differ = Vec::new();
        let mut missing = 0;
        let (mut forms_before, mut idioms_before) = (0u64, 0u64);
        for ((id, _), r) in all.iter().zip(&records) {
            match against.get(id) {
                Some(b) => {
                    let d = differences(b, r);
                    if !d.is_empty() {
                        let what = format!(
                            "{} {d:?}: {} -> {}, instructions {} -> {} (in loops {} -> {}), barriers {} -> {}, wave operations {} -> {}, atomics {} -> {}, bytes {} -> {}",
                            r.name, b.form, r.form, b.insts, r.insts, b.loop_insts, r.loop_insts, b.barriers, r.barriers, b.wave_ops, r.wave_ops, b.atomics, r.atomics, b.bytes, r.bytes
                        );
                        differ.push((id.clone(), what));
                    }
                    forms_before += u64::from(b.forms);
                    idioms_before += u64::from(b.idioms);
                }
                None => missing += 1,
            }
        }
        let caught = planted(&all, &against);
        eprintln!(
            "xlate cpu compare: {} containers, {} alike, {} differ, {} not in {path}; work: forms {} -> {}, \
             wave-local tests {} -> {}; planted caught [container byte, metadata field, extra attempt, \
             LARP_MESH_LOOP translation] = {caught:?}",
            records.len(),
            records.len() - differ.len() - missing,
            differ.len(),
            missing,
            forms_before,
            sum(&|r| r.forms),
            idioms_before,
            sum(&|r| r.idioms),
        );
        for (id, d) in differ.iter().take(200) {
            eprintln!("  differs: {} {d}", &id[..16]);
        }
        assert_eq!(missing, 0, "containers without an earlier record: not compared");
        assert!(differ.is_empty(), "{} containers translate otherwise than recorded", differ.len());
        assert_eq!(caught, [1, 1, 1, 1], "a planted difference was not caught (or not made)");
    }
}

/// The CPU time this thread has run (user and kernel), in seconds.
fn thread_cpu() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetThreadTimes(t: isize, made: *mut FileTime, ended: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
    }
    let (mut a, mut b, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
    // SAFETY: the pseudo-handle of this thread and four places to write.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut a, &mut b, &mut k, &mut u) };
    assert_ne!(ok, 0, "GetThreadTimes");
    let ticks = |t: &FileTime| (u64::from(t.high) << 32 | u64::from(t.low)) as f64;
    (ticks(&k) + ticks(&u)) * 1e-7
}

#[test]
#[ignore = "pipeline books named by LARP_XLATE_CPU_BOOK and a selection: run by hand"]
fn xlate_cpu_time() {
    title_host();
    let bytes = books();
    let all = containers(&bytes);
    let by_id: HashMap<&str, &[u8]> = all.iter().map(|(id, c)| (id.as_str(), *c)).collect();
    let path = std::env::var("LARP_XLATE_CPU_SELECT").expect("LARP_XLATE_CPU_SELECT names the programs to time");
    let text = std::fs::read_to_string(&path).expect("read the selection");
    let mut groups: Vec<(String, Vec<&[u8]>)> = Vec::new();
    for l in text.lines() {
        let mut f = l.split_whitespace();
        let (Some(id), Some(group)) = (f.next(), f.next()) else { continue };
        let c = *by_id.get(id).expect("a selected container not in the books");
        match groups.iter_mut().find(|g| g.0 == group) {
            Some(g) => g.1.push(c),
            None => groups.push((group.to_string(), vec![c])),
        }
    }
    let repeats: usize = std::env::var("LARP_XLATE_CPU_REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    // one untimed pass: every lazily made table, the containers' pages
    for (_, cs) in &groups {
        for c in cs {
            let _ = super::translate(c);
        }
    }
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); groups.len()];
    let mut walls: Vec<Vec<f64>> = vec![Vec::new(); groups.len()];
    for _ in 0..repeats {
        for (g, (_, cs)) in groups.iter().enumerate() {
            let wall = Instant::now();
            let cpu = thread_cpu();
            for c in cs {
                let _ = std::hint::black_box(super::translate(std::hint::black_box(c)));
            }
            times[g].push(thread_cpu() - cpu);
            walls[g].push(wall.elapsed().as_secs_f64());
        }
    }
    for (g, (name, cs)) in groups.iter().enumerate() {
        let mut t = times[g].clone();
        t.sort_by(f64::total_cmp);
        let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" ");
        eprintln!(
            "xlate cpu time: {name}: {} programs, {repeats} passes, thread CPU s [{}] min {:.3} median {:.3} max {:.3}; wall s [{}]",
            cs.len(),
            fmt(&times[g]),
            t[0],
            t[t.len() / 2],
            t[t.len() - 1],
            fmt(&walls[g]),
        );
    }
}

/// The record's text form reads back as written, and [`differences`] sees each field that
/// must not change (the negative side: alike records have none).
#[test]
fn xlate_cpu_records_read_back_and_differ_by_field() {
    let r = Record {
        result: [1; 32],
        trace: [2; 32],
        attempts: 3,
        side: [4; 32],
        key: [5; 32],
        forms: 6,
        idioms: 7,
        ok: true,
        name: word("Cs64:a name"),
        form: word("pairs"),
        insts: 8,
        loop_insts: 9,
        barriers: 10,
        wave_ops: 11,
        atomics: 12,
        bytes: 13,
    };
    let (id, back) = parse_line(&line_of("abc", &r)).unwrap();
    assert_eq!((id.as_str(), &back), ("abc", &r));
    assert!(differences(&r, &back).is_empty());
    // work counts may change
    assert!(differences(&r, &Record { forms: 0, idioms: 0, ..r.clone() }).is_empty());
    for (other, what) in [
        (Record { result: [9; 32], ..r.clone() }, "result"),
        (Record { trace: [9; 32], ..r.clone() }, "attempts' results"),
        (Record { attempts: 4, ..r.clone() }, "attempts"),
        (Record { side: [9; 32], ..r.clone() }, "side results"),
        (Record { key: [9; 32], ..r.clone() }, "cache key"),
        (Record { ok: false, ..r.clone() }, "ok"),
    ] {
        assert_eq!(differences(&r, &other), vec![what]);
    }
}

/// What the signature work of one attempt costs ([`super::emit_program`]: the container's
/// `ISG1`, `OSG1`, `PSG1` and `PSV0` read again for every attempt), against the whole
/// translation, over the selection of [`xlate_cpu_time`].
#[test]
#[ignore = "pipeline books named by LARP_XLATE_CPU_BOOK and a selection: run by hand"]
fn xlate_cpu_signature_cost() {
    use crate::dxbc::{Container, FourCC};
    title_host();
    let bytes = books();
    let all = containers(&bytes);
    let by_id: HashMap<&str, &[u8]> = all.iter().map(|(id, c)| (id.as_str(), *c)).collect();
    let path = std::env::var("LARP_XLATE_CPU_SELECT").expect("LARP_XLATE_CPU_SELECT names the programs to time");
    let text = std::fs::read_to_string(&path).expect("read the selection");
    let chosen: Vec<&[u8]> = text.lines().filter_map(|l| by_id.get(l.split_whitespace().next()?).copied()).collect();
    const ROUNDS: u32 = 200;
    let (mut sig_s, mut extra_s, mut xlate_s, mut attempts, mut programs) = (0.0, 0.0, 0.0, 0u64, 0usize);
    for c in &chosen {
        let parsed = Container::parse(c).expect("a container");
        let Ok(native) = super::translated_program(&parsed) else { continue };
        let pixel = native.stage == crate::native::HwStage::Ps;
        let cpu = thread_cpu();
        for _ in 0..ROUNDS {
            let sig = |fourcc| parsed.part(fourcc).map(|p| super::signature(p.data));
            std::hint::black_box((
                sig(FourCC::ISG1),
                sig(FourCC::OSG1),
                sig(FourCC::PSG1),
                parsed.part(FourCC::PSV0).and_then(|p| super::psv_interps(p.data, pixel)),
            ));
        }
        let one = (thread_cpu() - cpu) / f64::from(ROUNDS);
        let cpu = thread_cpu();
        let (_, seen) = seeing(|| std::hint::black_box(super::translate(c)));
        xlate_s += thread_cpu() - cpu;
        attempts += u64::from(seen.attempts);
        programs += 1;
        sig_s += one;
        extra_s += one * f64::from(seen.attempts.saturating_sub(1));
    }
    eprintln!(
        "xlate cpu signature cost: {programs} programs, {attempts} attempts; signature work per attempt {:.2} us on average, \
         translation {:.3} s (one pass, traced); signature work of the attempts after each program's first {:.5} s = {:.4} % of it",
        sig_s / programs.max(1) as f64 * 1e6,
        xlate_s,
        extra_s,
        extra_s / xlate_s * 100.0,
    );
}
