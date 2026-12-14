//! TRANSLATOR-GAPS: where the translation of a program can differ from the console's program,
//! counted over a whole pipeline book. Run by hand; nothing here is asserted about the title.
//!
//! - `LARP_PORTS_BOOK`, `LARP_PORTS_ONLY`, `LARP_PORTS_JOBS`: as `ports_tests` has them.
//! - `LARP_EXACT_OUT`: a file name; each scan writes `<name>.<scan>.tsv`.
//!
//! `lanes`: the instructions that read or write other lanes ([`super::lower::LaneUse`]) in the
//! form each program is given, and the program's digest with `LARP_LANE_EXACT` off and on.
//! `images`: image reads and stores by what consumes or makes their values
//! ([`super::lower::ImageUse`]): bits read through a float view.
//! `arith`: the float instructions whose result the console shapes beyond a nearest rounding
//! (output modifier, clamp, another rounding mode) or rounds once to a half, and the MODE writes.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::ports_tests::{book, only_named};

/// The name in a container's debug data (`?` without one).
pub(super) fn name_of(container: &[u8]) -> String {
    const END: &[u8] = b"_Wrapped";
    let Some(at) = container.windows(END.len()).position(|w| w == END) else { return "?".into() };
    let start = container[..at]
        .iter()
        .rposition(|&b| !(b.is_ascii_alphanumeric() || b == b'_' || b == b':'))
        .map_or(0, |i| i + 1);
    String::from_utf8_lossy(&container[start..at]).into_owned()
}

/// `rows` of every distinct program of the book (hash, stage and name before each), written to
/// `<LARP_EXACT_OUT>.<scan>.tsv` under `header`; the host is set as an RTX 5080 launch sets it.
pub(super) fn scan(scan: &str, header: &str, rows: impl Fn(&[u8]) -> Vec<String> + Sync) {
    let path = std::env::var("LARP_PORTS_BOOK").expect("LARP_PORTS_BOOK names created-shaders.bin");
    let out = std::env::var("LARP_EXACT_OUT").expect("LARP_EXACT_OUT");
    let jobs: usize = std::env::var("LARP_PORTS_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1);
    let bytes = std::fs::read(&path).expect("read the book");
    let mut containers = book(&bytes);
    let mut seen = std::collections::HashSet::new();
    containers.retain(|c| seen.insert(blake3::hash(c)));
    only_named(&mut containers);
    // (`LARP_PORTS_PART=2/5`: the second of five parts of the book, one program in five)
    if let Some((k, n)) = std::env::var("LARP_PORTS_PART").ok().and_then(|v| v.split_once('/').map(|(k, n)| (k.to_owned(), n.to_owned()))) {
        let (k, n): (usize, usize) = (k.parse().expect("LARP_PORTS_PART"), n.parse().expect("LARP_PORTS_PART"));
        assert!(1 <= k && k <= n, "LARP_PORTS_PART");
        let mut i = 0;
        containers.retain(|_| {
            i += 1;
            (i - 1) % n == k - 1
        });
    }
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    // (and the heap's limits, as a launch: without them a scan is of other translations than
    // the game's)
    #[cfg(windows)]
    {
        super::set_view_heap_limit(super::equiv_tests::HEAP - 1);
        super::set_view_title_limit(super::equiv_tests::TITLE_LIMIT);
    }
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&c) = containers.get(i) else { break };
                    let Ok(parsed) = crate::Container::parse(c) else { continue };
                    let Ok(native) = super::translated_program(&parsed) else { continue };
                    let wave = if native.wave64 { 64 } else { 32 };
                    let head = format!("{:016x}\t{:?}{wave}\t{}", super::by_hash::hash(&parsed), native.stage, name_of(c));
                    let mine: Vec<(usize, String)> = rows(c).into_iter().map(|r| (i, format!("{head}\t{r}"))).collect();
                    lines.lock().unwrap().extend(mine);
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let text: String = std::iter::once(format!("hash\tstage\tname\t{header}\n")).chain(lines.iter().map(|l| format!("{}\n", l.1))).collect();
    std::fs::write(format!("{out}.{scan}.tsv"), text).expect("LARP_EXACT_OUT");
    eprintln!("{scan}: {} programs, {} rows", containers.len(), lines.len());
}

/// For a program whose halves run as waves of their own: `idiom` where that is exact (its
/// wave-wide values are the allocation idiom's), else what stands against it (approximate).
fn local_proof(c: &[u8]) -> String {
    let proof = || {
        let c = crate::Container::parse(c).ok()?;
        let native = super::translated_program(&c).ok()?;
        let p = crate::spill::build(&native).ok()?;
        let st = crate::structure::structure(&p).ok()?;
        Some(match super::lower::wave_local(&p, &st) {
            Ok(()) => "idiom".to_owned(),
            Err(why) => format!("approximate: {why:?}"),
        })
    };
    proof().unwrap_or_else(|| "?".into())
}

#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn lanes_over_the_book() {
    scan("lanes", "resting\ttaken\tchanged\tinsts_off\tinsts_on\tform\tmissing\tinactive\tsites\tstay\tlocal", |c| {
        let digest = |r: &Result<super::HostShader, crate::ShaderError>| r.as_ref().ok().map(|t| blake3::hash(&t.dxil));
        super::lower::take_lane_uses();
        let off = super::ports::with_lane_exact(false, false, || super::translate(c));
        let uses = super::lower::take_lane_uses();
        let n_off = super::bitcode::census::take().map_or(-1, |n| n.insts as i64);
        if uses.is_empty() {
            return Vec::new();
        }
        super::WHOLE_FORM.take();
        let on = super::ports::with_lane_exact(true, false, || super::translate(c));
        let after = super::lower::take_lane_uses();
        // (what was done, not what the notes of the last attempt say: a refused whole-wave form
        // leaves its own notes behind and the form without it is kept)
        let tried = super::WHOLE_FORM.take();
        let refused = tried.iter().filter_map(|t| t.as_ref().err().cloned()).collect::<Vec<_>>().join(" / ");
        let n_on = super::bitcode::census::take().map_or(-1, |n| n.insts as i64);
        // (a lane may be missing; a source lane outside EXEC is asked and the console does not
        // fetch it; a lane write under EXEC)
        let missing = |u: &super::lower::LaneUse| !u.there;
        let inactive = |u: &super::lower::LaneUse| {
            u.guarded && !u.fi && (u.dpp || !matches!(u.name, "v_readlane_b32" | "v_readfirstlane_b32" | "ds_bpermute_b32"))
        };
        let mut kinds = std::collections::BTreeMap::new();
        for u in uses.iter().filter(|u| missing(u) || inactive(u)) {
            let what = format!("{}{}{}{}", u.name, if u.dpp { "/dpp" } else { "" }, if missing(u) { " missing" } else { "" }, if inactive(u) { " inactive" } else { "" });
            kinds.entry(what).or_insert_with(Vec::new).push(u.offset);
        }
        let sites: Vec<String> = kinds
            .iter()
            .map(|(k, at)| format!("{k} x{} at {}", at.len(), at.iter().take(4).map(|o| format!("{o:#x}")).collect::<Vec<_>>().join(" ")))
            .collect();
        vec![format!(
            "{}\t{}\t{}\t{n_off}\t{n_on}\t{}\t{}\t{}\t{}\t{}\t{}",
            after.iter().filter(|u| missing(u)).count(),
            if let Err(e) = &on { format!("refused{}: {e}", if off.is_err() { " with the switch off too" } else { " BY THE SWITCH" }) } else if tried.contains(&Ok(())) { "whole".into() } else if !tried.is_empty() { format!("KEPT: {refused}") } else if uses.iter().any(missing) { "kept, no other form tried".into() } else { "-".into() },
            digest(&off) != digest(&on),
            uses[0].form,
            uses.iter().filter(|u| missing(u)).count(),
            uses.iter().filter(|u| inactive(u)).count(),
            sites.join("; "),
            after.iter().filter(|u| missing(u)).take(6).map(|u| format!("{} at {:#x}", u.name, u.offset)).collect::<Vec<_>>().join("; "),
            if uses[0].form.starts_with("local") { local_proof(c) } else { String::new() },
        )]
    });
}

#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn images_over_the_book() {
    scan("images", "kind\top\tslot\td16\tint_load\tints\tbits\tothers\tlowerings\tsampler", |c| {
        super::lower::take_image_uses();
        if super::translate(c).is_err() {
            return Vec::new();
        }
        let mut uses = super::lower::take_image_uses();
        // (a program is lowered in several forms: each site once, with how often)
        uses.sort();
        let mut rows = Vec::new();
        for same in uses.chunk_by(|a, b| a == b) {
            let u = &same[0];
            rows.push(format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                if u.store { "store" } else { "read" }, u.name, u.slot, u.d16, u.int_load, u.ints, u.bits, u.others, same.len(), u.sampler,
            ));
        }
        rows
    });
}

#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn arith_over_the_book() {
    use crate::gfx10::Fields;
    scan("arith", "what\tsites\tat", |c| {
        let Ok(parsed) = crate::Container::parse(c) else { return Vec::new() };
        let Ok(native) = super::translated_program(&parsed) else { return Vec::new() };
        let Ok(p) = crate::spill::build(&native) else { return Vec::new() };
        let modes = super::lower::round16(&p);
        let mut kinds = std::collections::BTreeMap::<String, Vec<u32>>::new();
        for (b, block) in p.blocks.iter().enumerate() {
            let mut mode = modes[b];
            for inst in &block.insts {
                mode = super::lower::round16_after(inst, mode);
                let name = inst.name();
                if matches!(name, "s_round_mode" | "s_denorm_mode") {
                    kinds.entry(format!("{name} {:?}", inst.fields)).or_default().push(inst.machine.offset as u32);
                } else if name.starts_with("s_setreg") && matches!(&inst.fields, Fields::Sop { imm: Some(h), .. } if h & 0x3F == 1) {
                    kinds.entry(format!("{name} {:?}", inst.fields)).or_default().push(inst.machine.offset as u32);
                }
                let Fields::Valu(v) = &inst.fields else { continue };
                let half = name.ends_with("_f16") || name == "v_cvt_f16_f32" || name.starts_with("v_fma_mix");
                let fused = half && (name.contains("fma") || name.contains("fmac"));
                // a byte or a word of a 32-bit float result: what it is of a NaN is the driver's
                let part = v.sdwa.map(|s| s.dst_sel).filter(|&d| d < 6 && name.ends_with("_f32") && !name.contains("cmp") && !name.contains("_cvt_"));
                if v.omod == 0 && !v.clamp && !(half && mode != Some(0)) && !fused && part.is_none() {
                    continue;
                }
                let what = format!(
                    "{name}{}{}{}{}{}",
                    part.map_or(String::new(), |d| format!(" part{d}")),
                    if v.omod != 0 { format!(" omod{}", v.omod) } else { String::new() },
                    if v.clamp { " clamp" } else { "" },
                    if half { format!(" mode{mode:?}") } else { String::new() },
                    if name.starts_with("v_fma_mix") { format!(" halves{:03b}", v.opsel_hi & 7) } else { String::new() },
                );
                kinds.entry(what).or_default().push(inst.machine.offset as u32);
            }
        }
        kinds
            .iter()
            .map(|(k, at)| format!("{k}\t{}\t{}", at.len(), at.iter().take(6).map(|o| format!("{o:#x}")).collect::<Vec<_>>().join(" ")))
            .collect()
    });
}

/// Every loop: what its latch does at the iteration limit (`straight`: the branch back to the
/// header leaves the loop, `folded`: `LARP_LOOP_EXIT` makes it leave, `return`: the lane ends
/// the program there), the loops around it, and what can keep it going.
#[test]
#[ignore = "a title's pipeline book named by LARP_PORTS_BOOK: run by hand"]
fn nests_over_the_book() {
    use crate::ir::Exit;
    scan("nests", "header\tlatch\tat_limit\tpasses\touter\tblocks\tinsts\tbvh\tloads\tfirstlane\tandn2exec\tcmpx", |c| {
        let Ok(parsed) = crate::Container::parse(c) else { return Vec::new() };
        let Ok(native) = super::translated_program(&parsed) else { return Vec::new() };
        let Ok(p) = crate::spill::build(&native) else { return Vec::new() };
        let n = p.blocks.len();
        // depth first from the entry: an edge to a block still open is a back edge
        let succ = |b: usize| p.blocks[b].exit.successors().into_iter().collect::<Vec<usize>>();
        let (mut state, mut back, mut post) = (vec![0u8; n], Vec::new(), vec![0usize; n]);
        let mut stack = vec![(0usize, succ(0), 0usize)];
        state[0] = 1;
        let mut count = 0;
        while let Some((b, next, i)) = stack.last_mut() {
            if let Some(&s) = next.get(*i) {
                *i += 1;
                match state[s] {
                    0 => {
                        state[s] = 1;
                        stack.push((s, succ(s), 0));
                    }
                    1 => back.push((*b, s)),
                    _ => {}
                }
            } else {
                state[*b] = 2;
                count += 1;
                post[*b] = count;
                stack.pop();
            }
        }
        back.sort();
        back.dedup();
        let body = |q: usize, h: usize| {
            let mut inside: std::collections::HashSet<usize> = [h, q].into_iter().collect();
            let mut work = if q == h { vec![] } else { vec![q] };
            while let Some(x) = work.pop() {
                for &o in p.blocks[x].preds.iter().filter(|&&o| state[o] != 0) {
                    if inside.insert(o) {
                        work.push(o);
                    }
                }
            }
            inside
        };
        let loops: Vec<_> = back.iter().map(|&(q, h)| (q, h, body(q, h))).collect();
        let counted = super::counted::Counted::new(&p);
        loops
            .iter()
            .map(|(q, h, inside)| {
                let at_limit = match p.blocks[*q].exit {
                    Exit::Branch { .. } => "straight",
                    _ => {
                        let before: Vec<usize> = p.blocks[*q].preds.iter().copied().filter(|&o| state[o] != 0).collect();
                        match before[..] {
                            [from] if q != h && succ(from).iter().any(|s| !inside.contains(s)) => "folded",
                            _ => "return",
                        }
                    }
                };
                let passes = counted.passes(*h, |x| back.contains(&(x, *h)));
                let outer: Vec<String> = loops
                    .iter()
                    .filter(|(_, o, around)| o != h && around.contains(h) && around.contains(q))
                    .map(|(_, o, _)| format!("{:#x}", p.blocks[*o].offset))
                    .collect();
                let names = || inside.iter().flat_map(|&b| p.blocks[b].insts.iter()).map(|i| i.name());
                let has = |f: &dyn Fn(&str) -> bool| names().filter(|n| f(n)).count();
                format!(
                    "{:#x}\t{:#x}\t{at_limit}\t{passes:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    p.blocks[*h].offset,
                    p.blocks[*q].offset,
                    outer.join(" "),
                    inside.len(),
                    names().count(),
                    has(&|n| n.starts_with("image_bvh")),
                    has(&|n| n.contains("_load") || n.starts_with("ds_read")),
                    has(&|n| n == "v_readfirstlane_b32"),
                    has(&|n| n.starts_with("s_andn2_wrexec")),
                    has(&|n| n.starts_with("v_cmpx_eq")),
                )
            })
            .collect()
    });
}
