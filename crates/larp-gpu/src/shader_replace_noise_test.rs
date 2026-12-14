//! RT-CYCLE: the text of the noise-shuffle builds (`LARP_RT_NOISE_SHUFFLE`), checked without a
//! compiler. `shaders/replace/noise_shuffle.hlsli` gives LARP_NOISE_AT(index, counter, shift): the
//! index itself without LARP_NOISE_SHUFFLE (every default build), the index moved in x and y by the
//! pass's offset with it. Every read of the title's blue-noise volume in the replacements (a load
//! at an index capped at 134217727 that holds the volume's y term `16256u & (y << 7u)`, its layer
//! term `114688u & (counter << shift)`, or a variable defined from a layer term) must go through
//! it, and only a file that includes the header may use it (`apps/larp/build.rs` builds the
//! noise-shuffle builds of exactly the files that include it).
//!
//! The off path's bytes (`#[ignore]`d, needs dxc): each file that includes the header, compiled as
//! `apps/larp/build.rs` compiles its default and #3765 builds, gives the bytes of the same file with
//! every LARP_NOISE_AT(index, counter, shift) put back to its index and the include taken out (the
//! text before RT-CYCLE); a planted header whose off branch is not the index, and the on build, give
//! other bytes.
//!
//! Must hold: no read unwrapped in the shipped sources, the counts of files and reads as pinned, the
//! header's off branch the index, and the on branch (its statements, mirrored here) a bijection of
//! each layer's 128 x 128 plane that keeps the layer, one offset through a pass and another for the
//! next. Must fail: a planted unwrapped read (direct and through a layer variable) is found, and a
//! planted shuffle that lets x carry into y is refused.

use std::path::{Path, PathBuf};

fn shaders() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("shaders")
}

/// Whether `name` occurs in `text` as a whole identifier.
fn has_word(text: &str, name: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.match_indices(name).any(|(at, _)| {
        !text[..at].chars().next_back().is_some_and(word) && !text[at + name.len()..].chars().next().is_some_and(word)
    })
}

/// The variables of `text` defined from a layer term (`uint _N = ...114688u...;`, not a load).
fn layer_variables(text: &str) -> Vec<&str> {
    text.lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix("uint _")?;
            let (name, rhs) = rest.split_once(" = ")?;
            (name.bytes().all(|b| b.is_ascii_digit()) && rhs.contains("114688u") && !rhs.contains("134217727u"))
                .then(|| &line[line.find("_").unwrap()..line.find(" = ").unwrap()])
        })
        .collect()
}

/// The reads of the volume in `text`: (wrapped, the first 80 bytes of each unwrapped index).
fn reads(text: &str) -> (usize, Vec<String>) {
    const LOAD: &str = ".Load(min(";
    let vars = layer_variables(text);
    let (mut wrapped, mut unwrapped) = (0, Vec::new());
    for (at, _) in text.match_indices(LOAD) {
        let arg_start = at + LOAD.len();
        let mut depth = 0i32;
        let mut end = None;
        for (i, c) in text[arg_start..].char_indices() {
            match c {
                '(' | '[' => depth += 1,
                ')' | ']' if depth == 0 => break,
                ')' | ']' => depth -= 1,
                ',' if depth == 0 => {
                    end = Some(arg_start + i);
                    break;
                }
                _ => {}
            }
        }
        let Some(end) = end else { continue };
        if !text[end..].starts_with(", 134217727u))") {
            continue;
        }
        let index = &text[arg_start..end];
        if !(index.contains("16256u") || index.contains("114688u") || vars.iter().any(|v| has_word(index, v))) {
            continue;
        }
        if index.starts_with("LARP_NOISE_AT(") {
            wrapped += 1;
        } else {
            unwrapped.push(index.chars().take(80).collect());
        }
    }
    (wrapped, unwrapped)
}

#[test]
fn every_read_of_the_noise_volume_is_wrapped_and_its_file_includes_the_shuffle() {
    let (mut files, mut sites) = (0, 0);
    let mut dither_files = Vec::new();
    for dir in ["replace", "replace-rq", "replace-vodka"] {
        let Ok(entries) = std::fs::read_dir(shaders().join(dir)) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "hlsl") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let (wrapped, unwrapped) = reads(&text);
            assert!(unwrapped.is_empty(), "{}: reads of the noise volume without LARP_NOISE_AT: {unwrapped:?}", path.display());
            let includes = text.lines().any(|l| l.trim_start().starts_with("#include") && l.contains("noise_shuffle.hlsli"));
            let dithers = text.matches("LARP_DITHER_LAYER(").count();
            assert_eq!(includes, wrapped + dithers > 0, "{}: includes the shuffle {includes}, wraps {wrapped} reads", path.display());
            dither_files.push((path.file_name().unwrap().to_string_lossy().into_owned(), dithers));
            assert_eq!(text.matches("LARP_NOISE_AT(").count(), wrapped, "{}: LARP_NOISE_AT outside a read", path.display());
            for shift in text.match_indices("LARP_NOISE_AT(").map(|(at, _)| &text[at..]) {
                let call = &shift[..shift.find(", 134217727u))").unwrap()];
                assert!(["11u)", "12u)", "13u)", "14u)"].iter().any(|s| call.ends_with(s)), "{}: shift of {call:.60}", path.display());
            }
            files += usize::from(wrapped > 0);
            sites += wrapped;
        }
    }
    // (RT-CYCLE, 2026-12-13: 26 programs in shaders/replace, 25 of them again in shaders/replace-rq)
    assert_eq!((files, sites), (51, 173), "files and reads of the noise volume (a new reader: wrap it, then pin)");
    dither_files.retain(|f| f.1 > 0);
    assert_eq!(dither_files, [("7c649c422f6208e4.pixel.hlsl".to_owned(), 1)], "the composite's dither layer, once");

    // Must fail: an unwrapped read is found, direct or through a layer variable, and its wrapped form is not.
    let direct = "uint _9 = b.Load(min((((127u & _1) | (114688u & (_2 << 12u))) | (16256u & (_3 << 7u))), 134217727u)).x;";
    assert_eq!(reads(direct).1.len(), 1);
    let through = "uint _5 = _4 ? 0u : ((_2 << 14u) & 114688u);\nuint _9 = b.Load(min(((_1 | _5) | _3), 134217727u)).x;";
    assert_eq!(reads(through).1.len(), 1);
    let wrapped = "uint _9 = b.Load(min(LARP_NOISE_AT((((127u & _1) | (114688u & (_2 << 12u))) | (16256u & (_3 << 7u))), _2, 12u), 134217727u)).x;";
    assert_eq!(reads(wrapped), (1, Vec::new()));
}

/// The on branch's statements, as the header writes them (checked below), in Rust.
fn shuffle(index: u32, counter: u32, shift: u32) -> u32 {
    let mut h = counter >> (17 - shift);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    let dx = h & 127;
    let dy = (h >> 7) & 127;
    (index & !16383) | (index.wrapping_add(dx) & 127) | (index.wrapping_add(dy << 7) & 16256)
}

/// What the shuffle must do, for every rate: within a pass (2^(17 - shift) counts) one move of each
/// layer's plane by the same x and y modulo 128 (a bijection that keeps the layer); from pass to
/// pass another move (nearly always).
fn holds(f: impl Fn(u32, u32, u32) -> u32) -> Result<(), String> {
    for shift in 11..=14u32 {
        let per_pass = 1u32 << (17 - shift);
        let mut changed = 0;
        let mut last = None;
        for pass in 0..64u32 {
            let counter = pass * per_pass;
            let moved = f(0, counter, shift);
            let (dx, dy) = (moved & 127, (moved >> 7) & 127);
            for within in 1..per_pass {
                if f(0, counter + within, shift) != moved {
                    return Err(format!("shift {shift}: the offset changes within pass {pass}"));
                }
            }
            for layer in [0u32, 5, 7] {
                let mut seen = vec![false; 16384];
                for i in 0..16384u32 {
                    let index = i | layer << 14;
                    let out = f(index, counter, shift);
                    if out >> 14 != layer {
                        return Err(format!("shift {shift} pass {pass}: index {index:#x} left layer {layer}"));
                    }
                    if out & 127 != ((i & 127) + dx) & 127 || (out >> 7) & 127 != ((i >> 7) + dy) & 127 {
                        return Err(format!("shift {shift} pass {pass}: index {index:#x} went to {out:#x}, not by ({dx}, {dy})"));
                    }
                    if std::mem::replace(&mut seen[(out & 16383) as usize], true) {
                        return Err(format!("shift {shift} pass {pass}: two indices meet at {out:#x}"));
                    }
                }
            }
            changed += usize::from(last.is_some_and(|l| l != moved));
            last = Some(moved);
        }
        if changed < 60 {
            return Err(format!("shift {shift}: the offset changed at only {changed} of 63 passes"));
        }
    }
    Ok(())
}

/// The gated offset of the header (`-alt`), in Rust: `gate` the bit that turns it on.
fn gated_offset(index: u32, counter: u32, shift: u32, n: u32, gate: u32) -> u32 {
    if counter & gate != 0 { (index & !114688) | ((counter.wrapping_add(n) << shift) & 114688) } else { index }
}

/// Whether a gated offset keeps the title's layer for 128 counts and moves it by n counts the next
/// 128, for every shift's period (the reading the coordinator folds each half of one capture for).
fn gate_holds(f: impl Fn(u32, u32, u32) -> u32) -> Result<(), String> {
    for shift in [11u32, 12, 13, 14] {
        for counter in 0..512u32 {
            let index = (0x3fff & counter.wrapping_mul(2654435761)) | ((counter << shift) & 114688);
            let got = (f(index, counter, shift) >> 14) & 7;
            let want = if counter & 128 == 0 { (counter << shift >> 14) & 7 } else { ((counter + 16) << shift >> 14) & 7 };
            if got != want || f(index, counter, shift) & 0x3fff != index & 0x3fff {
                return Err(format!("shift {shift} counter {counter}: layer {got}, want {want}"));
            }
        }
    }
    Ok(())
}

#[test]
fn the_gated_offset_moves_the_layer_only_in_every_second_128_counts() {
    gate_holds(|i, c, s| gated_offset(i, c, s, 16, 128)).unwrap();
    // Must fail: gated on another bit, ungated, or not moved.
    assert!(gate_holds(|i, c, s| gated_offset(i, c, s, 16, 64)).is_err(), "planted: the wrong gate bit");
    assert!(gate_holds(|i, c, s| gated_offset(i, c, s, 16, u32::MAX)).is_err(), "planted: no gate");
    assert!(gate_holds(|i, c, s| gated_offset(i, c, s, 0, 128)).is_err(), "planted: no offset");
}

#[test]
fn the_shuffle_is_the_index_off_and_a_per_pass_move_of_x_and_y_on() {
    let path = shaders().join("replace").join("noise_shuffle.hlsli");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n");
    // Off (every default build): the index, nothing else.
    assert!(text.contains("#else\n#define LARP_NOISE_AT(index, counter, shift) (index)\n#endif\n"), "the off branch");
    assert!(text.contains("#if defined(LARP_NOISE_SHUFFLE)\n"), "the on branch's define");
    // The diagnostics: freeze is layer 0, an offset the layer of counter + n; the dither's likewise.
    for line in [
        "#elif defined(LARP_NOISE_FREEZE)\n#define LARP_NOISE_AT(index, counter, shift) ((index) & ~114688u)\n",
        "#elif defined(LARP_NOISE_OFFSET)\n#define LARP_NOISE_AT(index, counter, shift) (((index) & ~114688u) | ((((counter) + LARP_NOISE_OFFSET) << (shift)) & 114688u))\n",
        "#elif defined(LARP_DITHER_FREEZE)\n#define LARP_DITHER_LAYER(layer, frame) 0u\n",
        // the gated (`-alt`) forms: changed only while bit 7 of the counter or frame word is set
        "#elif defined(LARP_NOISE_FREEZE) && defined(LARP_NOISE_GATE)\n#define LARP_NOISE_AT(index, counter, shift) ((((counter) & 128u) != 0u) ? ((index) & ~114688u) : (index))\n",
        "#elif defined(LARP_NOISE_OFFSET) && defined(LARP_NOISE_GATE)\n#define LARP_NOISE_AT(index, counter, shift) ((((counter) & 128u) != 0u) ? (((index) & ~114688u) | ((((counter) + LARP_NOISE_OFFSET) << (shift)) & 114688u)) : (index))\n",
        "#if defined(LARP_DITHER_FREEZE) && defined(LARP_DITHER_GATE)\n#define LARP_DITHER_LAYER(layer, frame) ((((frame) & 128u) != 0u) ? 0u : (layer))\n",
        "#elif defined(LARP_DITHER_OFFSET) && defined(LARP_DITHER_GATE)\n#define LARP_DITHER_LAYER(layer, frame) ((((frame) & 128u) != 0u) ? (((frame) + LARP_DITHER_OFFSET) & 31u) : (layer))\n",
        "#elif defined(LARP_DITHER_OFFSET)\n#define LARP_DITHER_LAYER(layer, frame) (((frame) + LARP_DITHER_OFFSET) & 31u)\n",
        "#else\n#define LARP_DITHER_LAYER(layer, frame) (layer)\n#endif\n",
    ] {
        assert!(text.contains(line), "the header lacks: {line}");
    }
    // On: the statements `shuffle` mirrors.
    for statement in [
        "x ^= x >> 16u;\n    x *= 0x7feb352du;\n    x ^= x >> 15u;\n    x *= 0x846ca68bu;\n    x ^= x >> 16u;\n    return x;",
        "uint h = larp_noise_hash(counter >> (17u - shift));",
        "uint dx = h & 127u;",
        "uint dy = (h >> 7u) & 127u;",
        "return (index & ~16383u) | ((index + dx) & 127u) | ((index + (dy << 7u)) & 16256u);",
        "#define LARP_NOISE_AT(index, counter, shift) larp_noise_shuffle((index), (counter), (shift))",
    ] {
        assert!(text.contains(statement), "the header's on branch lacks: {statement}");
    }
    holds(shuffle).unwrap();
    // The quarter-rate programs (shift 12): a new offset every 32 frames, the same within them.
    assert_eq!(shuffle(0, 31, 12), shuffle(0, 0, 12));
    assert_ne!(shuffle(0, 32, 12), shuffle(0, 31, 12));

    // Must fail: x carried into y (the x term masked to 14 bits) is refused.
    let carried = |index: u32, counter: u32, shift: u32| {
        let h = shuffle(0, counter, shift);
        (index & !16383) | (index.wrapping_add(h & 127) & 16383)
    };
    assert!(holds(carried).is_err());
    // Must fail: one move for every pass (the title's cycle kept) is refused.
    assert!(holds(|index: u32, _, _| index).is_err());
}

/// `text` with every LARP_NOISE_AT(index, counter, shift) and LARP_DITHER_LAYER(layer, frame) put back
/// to its first argument, the header's include line and the composite's stamp block taken out: the text
/// before RT-CYCLE.
fn unwrapped(text: &str) -> String {
    let text = text.replacen("#include \"noise_shuffle.hlsli\"\r\n", "", 1).replacen("#include \"noise_shuffle.hlsli\"\n", "", 1);
    let text = unwrap_calls(&unwrap_calls(&text, "LARP_NOISE_AT("), "LARP_DITHER_LAYER(");
    // (and the composite's stamp, which only LARP_DITHER_STAMP compiles)
    match (text.find("#ifdef LARP_DITHER_STAMP"), text.find("larp_stamp(")) {
        (Some(at), Some(_)) => {
            let end = at + text[at..].find("#endif").expect("the stamp's #endif");
            let end = end + text[end..].find('\n').expect("the #endif's line") + 1;
            format!("{}{}", &text[..at], &text[end..])
        }
        _ => text,
    }
}

/// `text` with every `CALL first, ...)` put back to its first argument.
fn unwrap_calls(text: &str, call: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(call) {
        out.push_str(&rest[..at]);
        let args = &rest[at + call.len()..];
        let (mut depth, mut comma, mut close) = (0i32, None, None);
        for (i, c) in args.char_indices() {
            match c {
                '(' | '[' => depth += 1,
                ']' => depth -= 1,
                ')' if depth == 0 => {
                    close = Some(i);
                    break;
                }
                ')' => depth -= 1,
                ',' if depth == 0 && comma.is_none() => comma = Some(i),
                _ => {}
            }
        }
        let (comma, close) = (comma.expect("the macro's first argument"), close.expect("the macro's close"));
        out.push_str(&args[..comma]);
        rest = &args[close + 1..];
    }
    out.push_str(rest);
    out
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
        .into_iter()
        .flatten()
        .flatten()
        .map(|v| v.path().join("x64").join("dxc.exe"))
        .filter(|e| e.is_file())
        .collect();
    found.sort();
    found.pop().unwrap_or_else(|| "dxc".into())
}

/// `source` (the text of `name`, of `shaders/replace-rq` when `rq`) compiled with `build.rs`'s flags
/// for its 1M-slot build and `defines`, from one path in `dir`, beside `header` as
/// `noise_shuffle.hlsli` (none: the file is removed).
fn compile(dir: &Path, name: &str, source: &str, header: Option<&str>, rq: bool, defines: &[&str]) -> Vec<u8> {
    std::fs::create_dir_all(dir).unwrap();
    let beside = dir.join("noise_shuffle.hlsli");
    match header {
        Some(text) => std::fs::write(&beside, text).unwrap(),
        None => {
            let _ = std::fs::remove_file(&beside);
        }
    }
    let from = dir.join(name);
    let to = dir.join("out.dxil");
    std::fs::write(&from, source).unwrap();
    let mut command = std::process::Command::new(dxc());
    let profile = if name.contains(".pixel.") { "ps_6_6" } else { "cs_6_6" };
    command.args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-O3", "-Qstrip_reflect", "-Qstrip_debug"]);
    if rq {
        command.arg("-enable-16bit-types").arg("-I").arg(shaders().join("replace-rq"));
    }
    command.arg("-I").arg(shaders().join("replace")).arg("-DLARP_VIEW_HEAP_SIZE=1000000u");
    for define in defines {
        command.arg(format!("-D{define}"));
    }
    let run = command.arg(&from).arg("-Fo").arg(&to).output().expect("dxc started");
    assert!(run.status.success(), "{name}: dxc failed:\n{}", String::from_utf8_lossy(&run.stderr));
    std::fs::read(&to).unwrap()
}

#[test]
#[ignore = "requires dxc (run through tools\\lock with --ignored)"]
fn the_default_builds_are_the_builds_of_the_sources_without_the_wrap() {
    let header = std::fs::read_to_string(shaders().join("replace").join("noise_shuffle.hlsli")).unwrap();
    let mut jobs: Vec<(String, String, bool, &'static [&'static str])> = Vec::new();
    for (dir, rq) in [("replace", false), ("replace-rq", true)] {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(shaders().join(dir)).unwrap().flatten().map(|e| e.path()).collect();
        paths.sort();
        for path in paths {
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            if path.extension().is_none_or(|e| e != "hlsl") || !text.contains("#include \"noise_shuffle.hlsli\"") {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let loads = text.lines().any(|l| l.trim_start().starts_with("#include") && l.contains("trace_shadow_rays.hlsli"));
            jobs.push((name.clone(), text.clone(), rq, &[]));
            if loads {
                jobs.push((name, text, rq, &["LARP_SHADOW_LOADS=1"]));
            }
        }
    }
    assert!(jobs.len() >= 51, "{} builds", jobs.len());
    let root = std::env::temp_dir().join(format!("larp-noise-off-{}", std::process::id()));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for worker in 0..6 {
            let (root, jobs, next, failed, header) = (&root, &jobs, &next, &failed, &header);
            scope.spawn(move || {
                let dir = root.join(worker.to_string());
                while let Some((name, text, rq, defines)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let wrapped = compile(&dir, name, text, Some(header.as_str()), *rq, defines);
                    let before = compile(&dir, name, &unwrapped(text), None, *rq, defines);
                    if wrapped != before {
                        failed.lock().unwrap().push(format!("{name} rq {rq} {defines:?}"));
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    assert!(failed.is_empty(), "default builds that differ from the unwrapped text: {failed:?}");

    // Must fail: a header whose off branch is not the index, and the on build, change the bytes.
    let (name, text) = jobs.iter().find(|j| j.0 == "0e64f14fae060d04.compute.hlsl" && !j.2 && j.3.is_empty()).map(|j| (&j.0, &j.1)).unwrap();
    let dir = root.join("control");
    let before = compile(&dir, name, &unwrapped(text), None, false, &[]);
    let planted = header.replace("shift) (index)", "shift) ((index) ^ 1u)");
    assert_ne!(planted, header);
    assert_ne!(compile(&dir, name, text, Some(planted.as_str()), false, &[]), before, "a planted off branch went unseen");
    assert_ne!(compile(&dir, name, text, Some(header.as_str()), false, &["LARP_NOISE_SHUFFLE=1"]), before, "the on build is the off build");
    let _ = std::fs::remove_dir_all(&root);
}
