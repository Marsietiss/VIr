//! SHADER-PGO, step 1, the offline half: a captured draw ([`crate::profile::Draw`]) run through the
//! reference, the path profile that run gives (the reference runs every lane, so the counts are
//! exact for the captured draws), and the report a capture folder is turned into.
//!
//! The tool: `LARP_SHADER_PROFILE_DIR=<folder> cargo test -p larp-shader --lib profile_report --
//! --nocapture` reads the folder's `<hash>.values.txt` and `<hash>.draw-<n>.txt` and writes
//! `PROFILE-<hash>.md` beside them (never into the repository: the folder is a capture's).
//! Unset, the test does nothing.
//!
//! What a replay has to make up, and says so in its notes: a texture's texels (the capture holds
//! identities; an image is one level of one value), samplers (linear, wrapping), a pixel program's
//! per-pixel inputs and attributes (the rasteriser's, which the processor never has), and a mesh
//! group's number. Branches and reads that hang on those are counted as the made-up inputs run
//! them; the draw-level ones are the draw's own.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::{Dispatch, Memory, Order, Param, Run, Start, run_from};
use crate::ir::Exit;
use crate::profile::{Area, AreaSpace, Draw, Followed, Prepared, ValueLine, ViewKind, values_header};

/// Where the replay puts a texture's made-up level, and how far apart.
const IMAGES: u64 = 0x7000_0000_0000;
const IMAGE_STEP: u64 = 0x10_0000;
/// A made-up image: 32 by 32 texels of four floats, each 0.5.
const IMAGE_SIDE: u32 = 32;
/// Every sampler: a linear filter that wraps (`title_programs.rs` `SAMPLER`).
const SAMPLER: [u32; 4] = [0, 0xFFF << 12, 1 << 20 | 1 << 22 | 1 << 26, 0];
/// Instructions after which a group is given up.
const LIMIT: u64 = 1 << 22;

/// A draw's memory as the console program finds it: the captured areas, and at each view's
/// place the console's descriptor for it.
fn areas_of(d: &Draw, notes: &mut BTreeSet<String>) -> Vec<Area> {
    let mut areas = d.areas.clone();
    let mut images = 0;
    for v in &d.views {
        let mut words = v.kind.words();
        match &v.kind {
            ViewKind::Texture { mips, .. } => {
                let at = IMAGES + images * IMAGE_STEP;
                images += 1;
                let side = IMAGE_SIDE - 1;
                // (one level of `IMAGE_SIDE` squared, whatever the texture is: the model refuses more)
                words[0] = (at >> 8) as u32;
                words[1] = (at >> 40) as u32 | 77 << 20 | (side & 3) << 30;
                words[2] = side >> 2 | side << 14;
                words[4] = 0;
                let texels = (IMAGE_SIDE * IMAGE_SIDE * 4) as usize;
                areas.push(Area { at, bytes: 0.5f32.to_le_bytes().repeat(texels), what: "made-up texels".to_owned() });
                notes.insert(format!("texels made up (a texture of {mips} level(s) and every other as one level of {IMAGE_SIDE} squared, each texel 0.5)"));
            }
            ViewKind::Sampler => {
                words[..4].copy_from_slice(&SAMPLER);
                notes.insert("samplers made up (linear, wrapping)".to_owned());
            }
            ViewKind::Unknown => {
                notes.insert(format!("a view at {:#x} the capture has no words for reads as a null view", v.at));
            }
            _ => {}
        }
        // (a sampler is four dwords in its heap, a view eight)
        let n = if v.kind == ViewKind::Sampler { 4 } else { 8 };
        areas.push(Area { at: v.at, bytes: words[..n].iter().flat_map(|w| w.to_le_bytes()).collect(), what: v.what.clone() });
    }
    areas
}

/// The reference's start of group `g` of the draw.
fn start_of(d: &Draw, g: u32, notes: &mut BTreeSet<String>) -> Result<(Dispatch, Start), String> {
    let shape = |name: &str| d.shape.iter().find(|s| s.0 == name).map(|s| s.1);
    let need = |name: &str| shape(name).ok_or_else(|| format!("the capture has no `shape {name}`"));
    let top = d.sgprs.iter().map(|s| usize::from(s.0) + 1).max().unwrap_or(0);
    let mut sgprs = vec![0u32; top.max(shape("sgprs").unwrap_or(0) as usize)];
    if sgprs.len() > 104 {
        return Err("more scalar registers than a wave starts with".to_owned());
    }
    for (reg, value, _) in &d.sgprs {
        sgprs[usize::from(*reg)] = *value;
    }
    let mut from = Start::default();
    let (threads, ids, lds) = match d.stage.as_str() {
        "compute" => {
            for (k, id) in [g, 0, 0].into_iter().enumerate() {
                if let Some(at) = shape(&format!("group.{k}")) {
                    let at = at as usize;
                    if sgprs.len() <= at {
                        sgprs.resize(at + 1, 0);
                    }
                    sgprs[at] = id;
                }
            }
            ([need("threads.x")? as u32, need("threads.y")? as u32, need("threads.z")? as u32], need("ids")? as u8, shape("lds").unwrap_or(0) as u32)
        }
        "mesh" => {
            let threads = need("threads.x")? as u32;
            from.wave_info = Some((3, 24));
            from.vgprs = vec![Vec::new(); 5];
            from.vgprs.push(vec![g * need("mesh.stride")? as u32; threads as usize]);
            ([threads, 1, 1], 0, shape("lds").unwrap_or(0) as u32)
        }
        "pixel" => {
            let addr = need("ps.input_addr")? as u32;
            if addr >> 3 & 1 == 1 {
                return Err("the pull model's weights".to_owned());
            }
            // An 8 by 8 block of a 64 by 64 target, as `title_programs.rs` draws one.
            let all = |f: &dyn Fn(u32, u32) -> u32| -> Vec<u32> { (0..64u32).map(|l| f(l % 8, l / 8)).collect() };
            let weight = |corner: usize, x: u32, y: u32| {
                let [i, j] = [x, y].map(|p| (p as f32 + 0.5) / 128.0);
                [1.0 - i - j, i, j][corner].to_bits()
            };
            for bit in (0..16).filter(|b| addr >> b & 1 == 1) {
                match bit {
                    0..=6 => from.vgprs.extend([all(&|x, y| weight(1, x, y)), all(&|x, y| weight(2, x, y))]),
                    8 => from.vgprs.push(all(&|x, _| (x as f32 + 0.5).to_bits())),
                    9 => from.vgprs.push(all(&|_, y| (y as f32 + 0.5).to_bits())),
                    10 => from.vgprs.push(all(&|_, _| 0.5f32.to_bits())),
                    11 => from.vgprs.push(all(&|_, _| 1.0f32.to_bits())),
                    12 => from.vgprs.push(all(&|_, _| u32::MAX)),
                    14 => from.vgprs.push(all(&|_, _| 1)),
                    15 => from.vgprs.push(all(&|x, y| x | y << 16)),
                    _ => from.vgprs.push(all(&|_, _| 0)),
                }
            }
            let half: Param = [[0.5f32.to_bits(); 4], [0; 4], [0; 4]];
            from.params = vec![half; 32];
            notes.insert("a pixel program's per-pixel inputs and attributes made up (every attribute 0.5)".to_owned());
            ([64, 1, 1], 0, 0)
        }
        other => return Err(format!("a {other} program is not replayed")),
    };
    let d = Dispatch { wave64: d.wave64, vgprs: d.vgprs, threads, sgprs, ids, lds_bytes: lds, float_mode: 0xC0, order: Order::Forward, limit: LIMIT };
    Ok((d, from))
}

/// What a replay gives.
struct Replayed {
    run: Run,
    /// What the replay made up.
    notes: BTreeSet<String>,
}

/// Runs group `g` of the captured draw through the reference. An address the capture does not
/// hold is the reference's error (memory in no area), never a zero.
fn replay(d: &Draw, g: u32) -> Result<Replayed, String> {
    let mut notes = BTreeSet::new();
    let areas = areas_of(d, &mut notes);
    let (dispatch, from) = start_of(d, g, &mut notes)?;
    let mut mem = Memory(areas.iter().map(|a| (a.at, a.bytes.clone())).collect());
    let run = run_from(&d.code, &dispatch, &from, &mut mem)?;
    Ok(Replayed { run, notes })
}

/// The groups of a draw the report replays: up to four over a mesh draw's groups (its size, where
/// the capture has it), else the first.
fn groups_of(d: &Draw) -> Vec<u32> {
    match (&d.weight, d.stage.as_str()) {
        (Some((name, n)), "mesh") if name == "groups" && *n > 1 => {
            let n = (*n).min(u64::from(u32::MAX)) as u32;
            let mut g = vec![0, n / 3, 2 * (n / 3), n - 1];
            g.dedup();
            g
        }
        _ => vec![0],
    }
}

/// The follower over the capture, as the game ran it over the draw.
fn follow(d: &Draw, areas: &[Area]) -> Result<(Prepared, Followed), String> {
    let p = Prepared::of_code(&d.code, d.wave64, d.vgprs)?;
    let start: Vec<(u8, u32)> = d.sgprs.iter().map(|s| (s.0, s.1)).collect();
    let f = p.follow(&start, &mut AreaSpace(areas));
    Ok((p, f))
}

/// The blocks no path reaches once the edge `from -> to` is gone, and of their instructions how
/// many read memory.
fn dead_without(p: &Prepared, from: usize, to: usize) -> (u32, u32) {
    let blocks = &p.program().blocks;
    let reach = |cut: Option<(usize, usize)>| {
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![0];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for s in blocks[b].exit.successors() {
                if cut != Some((b, s)) && !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    };
    let (all, cut) = (reach(None), reach(Some((from, to))));
    let (mut insts, mut reads) = (0, 0);
    for (b, block) in blocks.iter().enumerate() {
        if all[b] && !cut[b] {
            insts += block.insts.len() as u32;
            reads += block.insts.iter().filter(|i| reads_memory(i.name())).count() as u32;
        }
    }
    (insts, reads)
}

fn reads_memory(name: &str) -> bool {
    (name.contains("_load_") || name.starts_with("image_")) && !name.starts_with("ds_")
}

/// One candidate specialisation.
struct Candidate {
    what: String,
    guard: String,
    insts: u32,
    reads: u32,
}

/// The report of one program: its value profile (`values`, the game's file, if there is one) and
/// its captured draws.
fn report(hash: &str, values: Option<&str>, draws: &[Draw]) -> String {
    let mut s = String::new();
    let stage = draws.first().map_or("?", |d| d.stage.as_str());
    let _ = writeln!(s, "# PROFILE {hash} ({stage})\n");

    // 1. The value profile.
    let mut lines: Vec<ValueLine> = Vec::new();
    match values {
        Some(text) => {
            let mut all = text.lines().filter(|l| !l.trim().is_empty());
            match all.next().map(values_header) {
                Some(Ok((_, _, run, observed, rate))) => {
                    let _ = writeln!(s, "Draws in the run {run}, observed {observed} (1 in {rate}); captured whole {}.\n", draws.len());
                }
                _ => {
                    let _ = writeln!(s, "The values file has no header; captured whole {}.\n", draws.len());
                }
            }
            for l in all {
                match ValueLine::parse(l) {
                    Ok(v) => lines.push(v),
                    Err(why) => {
                        let _ = writeln!(s, "- a values line was not read ({why})");
                    }
                }
            }
        }
        None => {
            let _ = writeln!(s, "No values file: the shares below are of the {} captured draw(s) alone.\n", draws.len());
        }
    }
    let line_of = |name: &str| lines.iter().find(|l| l.name == name);
    let _ = writeln!(s, "## Draw-level values and their stability\n");
    if lines.is_empty() {
        let _ = writeln!(s, "None profiled.\n");
    } else {
        let constant = lines.iter().filter(|l| l.constant()).count();
        let by_state = lines.iter().filter(|l| !l.follows().is_empty()).count();
        let _ = writeln!(
            s,
            "{} keys: {constant} the same in 100 % of observed draws, {by_state} change only with a bound state, {} vary within one.\n",
            lines.len(),
            lines.len() - constant - by_state
        );
        let _ = writeln!(s, "| key | distinct | top value | share of draws | share of size | changes only with |");
        let _ = writeln!(s, "|---|---|---|---|---|---|");
        for l in lines.iter().take(400) {
            let (value, _, weight) = l.top.first().copied().unwrap_or((0, 0, 0));
            let size = if l.weight == 0 { "-".to_owned() } else { format!("{:.1} %", weight as f64 * 100.0 / l.weight as f64) };
            let distinct = if l.more > 0 { format!(">{}", l.distinct) } else { l.distinct.to_string() };
            let follows = if l.constant() { "(constant)".to_owned() } else { l.follows().join(", ") };
            let _ = writeln!(s, "| {} | {distinct} | {value:#x} | {:.1} % | {size} | {follows} |", l.name, l.share() as f64 / 10.0);
        }
        if lines.len() > 400 {
            let _ = writeln!(s, "\n({} more keys in the values file.)", lines.len() - 400);
        }
        s.push('\n');
    }

    // 2. The captured draws through the follower and the reference.
    let mut reads: BTreeMap<usize, (String, u8, bool, bool, BTreeSet<u64>, u64)> = BTreeMap::new();
    let mut level: BTreeMap<usize, [u64; 2]> = BTreeMap::new();
    let mut model: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    let mut ran: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    let mut reached: Vec<usize> = Vec::new();
    let mut made: BTreeSet<String> = BTreeSet::new();
    let mut stopped: Vec<String> = Vec::new();
    let mut refused: BTreeMap<String, u64> = BTreeMap::new();
    let mut unbounded: BTreeSet<usize> = BTreeSet::new();
    let mut images: BTreeSet<usize> = BTreeSet::new();
    let mut waves = 0u64;
    let mut prepared: Option<Prepared> = None;
    let mut guards: BTreeMap<usize, String> = BTreeMap::new();
    for d in draws {
        let mut notes = BTreeSet::new();
        let areas = areas_of(d, &mut notes);
        match follow(d, &areas) {
            Ok((p, f)) => {
                for r in &f.reads {
                    let e = reads.entry(r.offset).or_insert_with(|| (r.op.to_owned(), r.meta.depth, r.lane, r.meta.vec, BTreeSet::new(), 0));
                    e.4.insert(r.at);
                    e.5 += 1;
                }
                for b in &f.branches {
                    level.entry(b.offset).or_default()[usize::from(b.taken)] += 1;
                    // The state the outcome hangs on: its start registers, and the dwords read.
                    let regs: Vec<String> = d.sgprs.iter().filter(|r| b.meta.roots >> (r.0 % 64) & 1 == 1).map(|r| format!("s{}={:#x}", r.0, r.1)).collect();
                    let mem: Vec<String> = (f.reads.iter().enumerate())
                        .filter(|(i, r)| !r.lane && b.meta.reads >> (*i).min(63) & 1 == 1)
                        .map(|(_, r)| format!("[{:#x}+{}]", r.at, r.len))
                        .collect();
                    guards.entry(b.offset).or_insert_with(|| format!("registers {}; unchanged read-only bytes {}", regs.join(" "), if mem.is_empty() { "none".to_owned() } else { mem.join(" ") }));
                }
                unbounded.extend(f.unbounded.iter().copied());
                images.extend(f.images.iter().map(|i| i.0));
                for r in &f.refused {
                    *refused.entry(r.why.clone()).or_default() += 1;
                }
                prepared.get_or_insert(p);
            }
            Err(why) => stopped.push(format!("draw {}: not followed: {why}", d.serial)),
        }
        for r in &d.refused {
            *refused.entry(r.why.clone()).or_default() += 1;
        }
        for g in groups_of(d) {
            match replay(d, g) {
                Ok(r) => {
                    made.extend(r.notes);
                    for (at, n) in &r.run.branched {
                        let e = model.entry(*at).or_default();
                        *e = (e.0 + n.0, e.1 + n.1);
                    }
                    for (at, n) in &r.run.ran {
                        let e = ran.entry(*at).or_default();
                        *e = (e.0 + n.0, e.1 + n.1);
                    }
                    reached.push(r.run.reached.len());
                    waves += r.run.waves as u64;
                }
                Err(why) => stopped.push(format!("draw {} group {g}: the reference stopped: {why}", d.serial)),
            }
        }
    }

    let _ = writeln!(s, "## Reads whose address is draw-level (the chain to take off the card)\n");
    let exact: Vec<_> = reads.iter().filter(|r| !r.1.2).collect();
    let lane = reads.len() - exact.len();
    let deep = exact.iter().filter(|r| r.1.1 >= 2).count();
    let _ = writeln!(
        s,
        "{} read sites with a draw-level address ({deep} of them 2 or more reads deep), {lane} lane-level reads inside a draw-level view, {} texture instructions with a draw-level descriptor, {} reads no draw-level value bounds.\n",
        exact.len(),
        images.len(),
        unbounded.len()
    );
    if !reads.is_empty() {
        let _ = writeln!(s, "| code offset | instruction | depth | address | over the captured draws | over the observed draws |");
        let _ = writeln!(s, "|---|---|---|---|---|---|");
        for (offset, (op, depth, lane, vec, at, _)) in &reads {
            let kind = if *lane { "per lane, in a draw-level view" } else if *vec { "draw-level (through a vector register)" } else { "draw-level" };
            let captured = if at.len() == 1 { "one address".to_owned() } else { format!("{} addresses", at.len()) };
            let observed = match line_of(&format!("addr.{offset:x}")) {
                Some(l) if l.constant() => "one address".to_owned(),
                Some(l) => format!("{}{} addresses, {}", if l.more > 0 { ">" } else { "" }, l.distinct, if l.follows().is_empty() { "within one state".to_owned() } else { format!("by {}", l.follows().join(", ")) }),
                None => "-".to_owned(),
            };
            let _ = writeln!(s, "| {offset:#x} | {op} | {depth} | {kind} | {captured} | {observed} |");
        }
        s.push('\n');
    }
    if !refused.is_empty() {
        let _ = writeln!(s, "Refused (not captured, the value stays unknown):");
        for (why, n) in &refused {
            let _ = writeln!(s, "- {n} x {why}");
        }
        s.push('\n');
    }

    let _ = writeln!(s, "## Branches\n");
    let _ = writeln!(s, "| code offset | on | observed draws: taken / not | captured draws, reference: taken / not (a wave) | verdict |");
    let _ = writeln!(s, "|---|---|---|---|---|");
    let mut one_way: Vec<(usize, bool)> = Vec::new();
    let offsets: BTreeSet<usize> = level.keys().chain(model.keys()).copied().collect();
    for offset in &offsets {
        let observed = line_of(&format!("branch.{offset:x}")).map(|l| {
            let of = |v: u64| l.top.iter().find(|t| t.0 == v).map_or(0, |t| t.1);
            (of(1), of(0), l.more)
        });
        let captured = level.get(offset).map(|c| (c[1], c[0]));
        let on = if captured.is_some() || observed.is_some() { "a draw-level value" } else { "lanes" };
        // The profile's verdict: the observed draws where there are any, else the captured ones.
        let (taken, not) = observed.map(|o| (o.0, o.1)).or(captured).or(model.get(offset).copied()).unwrap_or((0, 0));
        let verdict = match (taken, not) {
            (0, 0) => "never run",
            (_, 0) => "always taken",
            (0, _) => "never taken",
            _ => "both ways",
        };
        if on != "lanes" && (taken == 0) != (not == 0) {
            one_way.push((*offset, taken != 0));
        }
        let text = |c: Option<(u64, u64)>| c.map_or("-".to_owned(), |(t, n)| format!("{t} / {n}"));
        let _ = writeln!(s, "| {offset:#x} | {on} | {} | {} | {verdict} |", text(observed.map(|o| (o.0, o.1))), text(model.get(offset).copied()));
    }
    s.push('\n');

    let _ = writeln!(s, "## Loops (captured draws, reference)\n");
    let mut loops = 0;
    if let Some(p) = &prepared {
        let blocks = &p.program().blocks;
        for block in blocks {
            let Some(last) = block.insts.last() else { continue };
            let back = match block.exit {
                Exit::Branch { taken, .. } if blocks[taken].offset <= block.offset => Some((taken, model.get(&last.machine.offset).map_or(0, |b| b.0))),
                Exit::Jump(to) if blocks[to].offset <= block.offset => Some((to, ran.get(&last.machine.offset).map_or(0, |r| r.0))),
                _ => None,
            };
            let Some((head, rounds)) = back else { continue };
            let entered = ran.get(&blocks[head].offset).map_or(0, |r| r.0);
            let first_lane = blocks.iter().filter(|b| b.offset >= blocks[head].offset && b.offset <= block.offset).any(|b| b.insts.iter().any(|i| i.name() == "v_readfirstlane_b32"));
            loops += 1;
            let entries = entered.saturating_sub(rounds);
            let trips = if entries == 0 { "-".to_owned() } else { format!("{:.2}", entered as f64 / entries as f64) };
            let _ = writeln!(
                s,
                "- loop {:#x}..{:#x}{}: entered {entries} time(s), {entered} round(s) in all, {trips} round(s) an entry",
                blocks[head].offset,
                last.machine.offset,
                if first_lane { " (first-lane loop: rounds a wave)" } else { "" }
            );
        }
    }
    if loops == 0 {
        let _ = writeln!(s, "None.");
    }
    s.push('\n');

    let _ = writeln!(s, "## Code reached (captured draws, reference)\n");
    let total = draws.first().and_then(|d| crate::gfx10::decode(&d.code).ok()).map_or(0, |i| i.len());
    if reached.is_empty() {
        let _ = writeln!(s, "No group of a captured draw ran to its end in the reference.");
    } else {
        let ever = ran.len();
        let _ = writeln!(
            s,
            "{} group(s) of the captured draws ran to the end, {waves} wave(s): {} to {} instructions reached a group, {ever} in any; the program has {total} (never reached {}).",
            reached.len(),
            reached.iter().min().unwrap_or(&0),
            reached.iter().max().unwrap_or(&0),
            total.saturating_sub(ever)
        );
    }
    for why in &stopped {
        let _ = writeln!(s, "- {why}");
    }
    if !made.is_empty() {
        let _ = writeln!(s, "\nMade up by the replay (counts that hang on these are the made-up inputs', not the draw's):");
        for n in &made {
            let _ = writeln!(s, "- {n}");
        }
    }
    s.push('\n');

    // 3. Candidates.
    let _ = writeln!(s, "## Candidate specialisations (most removed first)\n");
    let mut candidates: Vec<Candidate> = Vec::new();
    if !exact.is_empty() {
        candidates.push(Candidate {
            what: format!("draw row: the {} draw-level reads worked out on the processor once a draw", exact.len()),
            guard: "none on values (the row is made anew each draw); every range read must be read-only and final at the draw, else the general program".to_owned(),
            insts: exact.len() as u32,
            reads: exact.len() as u32,
        });
    }
    if let Some(p) = &prepared {
        let blocks = &p.program().blocks;
        for &(offset, taken) in &one_way {
            // (a block and its copies share an offset: the first that ends in this branch)
            let Some((b, to)) = blocks.iter().enumerate().find_map(|(b, block)| match (block.exit, block.insts.last()) {
                (Exit::Branch { taken: t, not_taken: n }, Some(last)) if last.machine.offset == offset => Some((b, if taken { n } else { t })),
                _ => None,
            }) else {
                continue;
            };
            let (insts, reads) = dead_without(p, b, to);
            candidates.push(Candidate {
                what: format!("branch {offset:#x} {} under the profile: its other side leaves the variant", if taken { "always taken" } else { "never taken" }),
                guard: guards.get(&offset).cloned().unwrap_or_else(|| "the branch's draw-level condition as profiled".to_owned()),
                insts,
                reads,
            });
        }
    }
    candidates.sort_by(|a, b| (b.insts, b.reads).cmp(&(a.insts, a.reads)));
    if candidates.is_empty() {
        let _ = writeln!(s, "None: no draw-level read and no draw-level branch that goes one way.");
    } else {
        let _ = writeln!(s, "| # | candidate | instructions removed | dependent reads removed | guard (the state that must hold; else the general program) |");
        let _ = writeln!(s, "|---|---|---|---|---|");
        for (i, c) in candidates.iter().enumerate() {
            let _ = writeln!(s, "| {} | {} | {} | {} | {} |", i + 1, c.what, c.insts, c.reads, c.guard);
        }
    }
    s
}

// ---------------------------------------------------------------------------------------------
// The synthetic draw: written by hand, no title data
// ---------------------------------------------------------------------------------------------

const TABLE: u64 = 0x0010_0000;
const BUFFER: u64 = 0x0020_0000;
const END: u32 = 0xBF81_0000;

fn smem(op: u32, data: u32, base: u32, offset: u32) -> [u32; 2] {
    // (an immediate offset; no register offset: `null`)
    [0xF400_0000 | op << 18 | 1 << 17 | data << 6 | base >> 1, offset | 125 << 25]
}

/// `id -> (table[1].view[2] == s2 ? 7 : 9) + view[id]`, written to the group's memory.
fn program() -> Vec<u32> {
    let mut w = Vec::new();
    w.extend(smem(2, 4, 0, 0x20)); // 0x00 s_load_dwordx4 s[4:7], s[0:1], 0x20
    w.extend(smem(8, 8, 4, 8)); // 0x08 s_buffer_load_dword s8, s[4:7], 8
    w.push(0xBF06_0000 | 2 << 8 | 8); // 0x10 s_cmp_eq_u32 s8, s2
    w.push(0xBF85_0000 | 2); // 0x14 s_cbranch_scc1 +2
    w.push(0x7E00_0000 | 1 << 17 | 1 << 9 | (128 + 9)); // 0x18 v_mov_b32 v1, 9
    w.push(0xBF82_0000 | 1); // 0x1c s_branch +1
    w.push(0x7E00_0000 | 1 << 17 | 1 << 9 | (128 + 7)); // 0x20 v_mov_b32 v1, 7
    w.push(0x1a << 25 | 3 << 17 | 130); // 0x24 v_lshlrev_b32 v3, 2, v0
    w.extend([0xE000_0000 | 0xc << 18 | 1 << 12, 3 | 2 << 8 | 1 << 16 | 128 << 24]); // 0x28 buffer_load_dword v2, v3, s[4:7], 0 offen
    w.push(0x25 << 25 | 1 << 17 | 2 << 9 | (256 + 1)); // 0x30 v_add_nc_u32 v1, v1, v2
    w.extend([0x36 << 26 | 0x0d << 18, 1 << 8 | 3]); // 0x34 ds_write_b32 v3, v1
    w.push(END); // 0x3c
    w
}

/// The synthetic capture: one view of 512 bytes (dword `i` holds `100 + i`) at the table's entry
/// 1, and the constant `s2` the program compares the view's third dword with.
fn fixture(s2: u32) -> Draw {
    Draw {
        hash: "5e70f1c7ed000001".to_owned(),
        stage: "compute".to_owned(),
        wave64: true,
        vgprs: 8,
        frame: 1,
        serial: 1,
        state: vec![("pipeline".to_owned(), 1)],
        shape: [("threads.x", 64), ("threads.y", 1), ("threads.z", 1), ("ids", 1), ("lds", 512)].map(|(n, v)| (n.to_owned(), v)).to_vec(),
        code: program().iter().flat_map(|w| w.to_le_bytes()).collect(),
        sgprs: vec![(0, TABLE as u32, "table of root 0".to_owned()), (1, 0, "its high half".to_owned()), (2, s2, "root constant".to_owned())],
        areas: vec![Area { at: BUFFER, bytes: (0..128u32).flat_map(|i| (100 + i).to_le_bytes()).collect(), what: "the view's bytes".to_owned() }],
        views: vec![crate::profile::View { at: TABLE + 0x20, kind: ViewKind::Buffer { address: BUFFER, len: 512, stride: 0, format: 0 }, what: "entry 1".to_owned() }],
        ..Draw::default()
    }
}

fn lds(r: &Run) -> Vec<u32> {
    r.lds.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

#[test]
fn the_synthetic_program_is_the_one_meant() {
    let code: Vec<u8> = program().iter().flat_map(|w| w.to_le_bytes()).collect();
    let names: Vec<&str> = crate::gfx10::decode(&code).unwrap().iter().map(|i| i.name().unwrap_or("?")).collect();
    assert_eq!(
        names,
        [
            "s_load_dwordx4",
            "s_buffer_load_dword",
            "s_cmp_eq_u32",
            "s_cbranch_scc1",
            "v_mov_b32",
            "s_branch",
            "v_mov_b32",
            "v_lshlrev_b32",
            "buffer_load_dword",
            "v_add_nc_u32",
            "ds_write_b32",
            "s_endpgm"
        ]
    );
}

/// A captured draw, written and read back as a file is, runs through the reference to its end
/// with the values the capture holds.
#[test]
fn a_captured_draw_replays_through_the_reference() {
    let d = Draw::parse(&fixture(102).text()).expect("the capture reads back");
    let r = replay(&d, 0).expect("replay");
    let got = lds(&r.run);
    for id in 0..64u32 {
        assert_eq!(got[id as usize], 7 + 100 + id, "lane {id}");
    }
    assert!(r.notes.is_empty(), "nothing is made up for this draw: {:?}", r.notes);
    // The path profile: the branch at 0x14 was taken by the one wave, the other side never ran.
    assert_eq!(r.run.branched.get(&0x14), Some(&(1, 0)));
    assert_eq!((r.run.waves, r.run.ran.get(&0x18), r.run.ran.get(&0x20)), (1, None, Some(&(1, 64))));
    // Must fail: another constant takes the other side, and the result says so.
    let other = replay(&fixture(5), 0).expect("replay");
    assert_eq!(lds(&other.run)[3], 9 + 103);
    assert_eq!(other.run.branched.get(&0x14), Some(&(0, 1)));
    // Must fail: a capture without the view's bytes is the reference's error, not zeros.
    let mut short = fixture(102);
    short.areas.clear();
    assert!(replay(&short, 0).is_err_and(|e| e.contains("in no area")));
    // Must fail: a stage the replay does not know how to start.
    let mut vertex = fixture(102);
    vertex.stage = "vertex".to_owned();
    assert!(replay(&vertex, 0).is_err_and(|e| e.contains("not replayed")));
}

/// The follower finds the chain (table -> descriptor -> value), the branch on it and the view the
/// lanes read in; its branch is the one the reference took.
#[test]
fn the_follower_agrees_with_the_reference() {
    let d = fixture(102);
    let mut notes = BTreeSet::new();
    let areas = areas_of(&d, &mut notes);
    let (_, f) = follow(&d, &areas).expect("follow");
    let exact: Vec<_> = f.reads.iter().filter(|r| !r.lane).map(|r| (r.offset, r.op, r.at, r.len, r.meta.depth)).collect();
    assert_eq!(exact, [(0x00, "s_load_dwordx4", TABLE + 0x20, 16, 1), (0x08, "s_buffer_load_dword", BUFFER + 8, 4, 2)]);
    let lane: Vec<_> = f.reads.iter().filter(|r| r.lane).map(|r| (r.offset, r.at, r.len, r.store)).collect();
    assert_eq!(lane, [(0x28, BUFFER, 512, false)]);
    assert_eq!(f.values.last(), Some(&(1, 0, 102)));
    assert_eq!(f.branches.len(), 1);
    let b = f.branches[0];
    assert_eq!((b.offset, b.taken, b.meta.depth, b.meta.vec), (0x14, true, 2, false));
    // It hangs on s0, s1 (the table) and s2 (the constant), and on both reads.
    assert_eq!((b.meta.roots, b.meta.reads), (0b111, 0b11));
    let r = replay(&d, 0).expect("replay").run;
    assert_eq!(r.branched.get(&b.offset).map(|n| n.0 > 0), Some(b.taken));
    // Must fail: without the constant the condition is not draw-level, and nothing is claimed.
    let p = Prepared::of_code(&d.code, d.wave64, d.vgprs).unwrap();
    let unknown = p.follow(&[(0, TABLE as u32), (1, 0)], &mut AreaSpace(&areas));
    assert!(unknown.branches.is_empty() && unknown.reads.len() == 3);
    // Must fail: memory the space refuses is logged and stays unknown; no read is made up.
    let nothing = p.follow(&[(0, TABLE as u32), (1, 0), (2, 102)], &mut AreaSpace(&[]));
    assert!(nothing.reads.is_empty() && nothing.branches.is_empty());
    assert_eq!(nothing.refused.len(), 1);
    assert_eq!((nothing.refused[0].at, nothing.refused[0].len), (TABLE + 0x20, 16));
}

/// A table address whose high half one side of a join clears (as the console's compiler leaves
/// it) is followed, and marked as not proven for every lane; a high half another side computes
/// is not.
#[test]
fn a_high_half_cleared_on_one_side_of_a_join_is_followed() {
    let words = |other: Option<u32>| -> Vec<u8> {
        let mut w = vec![0xBF06_0000 | 3 << 8 | 2]; // 0x00 s_cmp_eq_u32 s2, s3
        match other {
            None => w.extend([0xBF84_0000 | 1, 0xB001_0000]), // s_cbranch_scc0 +1; s_movk_i32 s1, 0
            Some(mov) => w.extend([0xBF84_0000 | 2, 0xB001_0000, 0xBF82_0000 | 1, mov]),
        }
        w.extend(smem(0, 4, 0, 8)); // s_load_dword s4, s[0:1], 8
        w.push(END);
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    let names = |code: &[u8]| -> Vec<&str> { crate::gfx10::decode(code).unwrap().iter().map(|i| i.name().unwrap_or("?")).collect() };
    let cleared = words(None);
    assert_eq!(names(&cleared), ["s_cmp_eq_u32", "s_cbranch_scc0", "s_movk_i32", "s_load_dword", "s_endpgm"]);
    let areas = [Area { at: TABLE, bytes: (0..8u32).flat_map(u32::to_le_bytes).collect(), what: String::new() }];
    // (s1 and s3 are given nothing: the branch is not draw-level, the high half is entry or 0)
    let start = [(0, TABLE as u32), (2, 5)];
    let f = Prepared::of_code(&cleared, true, 4).unwrap().follow(&start, &mut AreaSpace(&areas));
    assert!(f.branches.is_empty());
    assert_eq!(f.reads.iter().map(|r| (r.offset, r.at, r.meta.vec)).collect::<Vec<_>>(), [(0x0c, TABLE + 8, true)]);
    assert_eq!(f.values, [(0, 0, 2)]);
    // Must fail: the other side moves an unknown register into the high half.
    let moved = words(Some(0xBE80_0000 | 1 << 16 | 3 << 8 | 3)); // s_mov_b32 s1, s3
    assert_eq!(names(&moved), ["s_cmp_eq_u32", "s_cbranch_scc0", "s_movk_i32", "s_branch", "s_mov_b32", "s_load_dword", "s_endpgm"]);
    let f = Prepared::of_code(&moved, true, 4).unwrap().follow(&start, &mut AreaSpace(&areas));
    assert!(f.reads.is_empty() && f.refused.is_empty());
    // Must fail: a high half the draw did give (another value on the entry side) is two values.
    let f = Prepared::of_code(&cleared, true, 4).unwrap().follow(&[(0, TABLE as u32), (1, 7), (2, 5)], &mut AreaSpace(&areas));
    assert!(f.reads.is_empty());
}

/// The report of the synthetic capture names the chain, the one-way branch with its guard, and
/// what leaves the variant.
#[test]
fn the_report_names_the_chain_the_branch_and_the_candidates() {
    // A values file as the game writes it: 40 draws, the constant the same in all.
    let d = fixture(102);
    let mut notes = BTreeSet::new();
    let (_, f) = follow(&d, &areas_of(&d, &mut notes)).unwrap();
    let mut profile = crate::profile::Profile::default();
    for _ in 0..40 {
        let mut pairs = vec![(crate::profile::key(crate::profile::KEY_SGPR, 2, 0), 102)];
        f.pairs(&mut pairs);
        profile.draws += 1;
        profile.observe([1, 0, 0], Some(4), &pairs);
    }
    let values = profile.text(&d.hash, &d.stage, 1);
    let text = report(&d.hash, Some(&values), std::slice::from_ref(&d));
    assert!(text.contains("Draws in the run 40, observed 40 (1 in 1); captured whole 1."), "{text}");
    assert!(text.contains("| sgpr.2 | 1 | 0x66 | 100.0 % | 100.0 % | (constant) |"), "{text}");
    assert!(text.contains("2 read sites with a draw-level address (1 of them 2 or more reads deep), 1 lane-level reads inside a draw-level view"), "{text}");
    assert!(text.contains("| 0x14 | a draw-level value | 40 / 0 | 1 / 0 | always taken |"), "{text}");
    assert!(text.contains("the program has 12 (never reached 2)"), "{text}");
    // The branch's other side is `v_mov_b32 v1, 9` and its `s_branch`: two instructions, no read.
    assert!(text.contains("branch 0x14 always taken under the profile: its other side leaves the variant | 2 | 0 | registers s0=0x100000 s1=0x0 s2=0x66; unchanged read-only bytes [0x100020+16] [0x200008+4] |"), "{text}");
    assert!(text.contains("draw row: the 2 draw-level reads"), "{text}");
    // Must fail: under a profile where the branch went both ways it is no candidate.
    let mut both = profile.clone();
    let mut pairs = vec![(crate::profile::key(crate::profile::KEY_SGPR, 2, 0), 5)];
    follow(&fixture(5), &areas_of(&fixture(5), &mut notes)).unwrap().1.pairs(&mut pairs);
    both.observe([1, 0, 0], Some(4), &pairs);
    let text = report(&d.hash, Some(&both.text(&d.hash, &d.stage, 1)), std::slice::from_ref(&d));
    assert!(text.contains("| 0x14 | a draw-level value | 40 / 1 | 1 / 0 | both ways |"), "{text}");
    assert!(!text.contains("branch 0x14 always taken"), "{text}");
    // Must fail: a draw the reference cannot run is said, with why; the report still stands.
    let mut short = d.clone();
    short.areas.clear();
    let text = report(&d.hash, None, &[short]);
    assert!(text.contains("the reference stopped") && text.contains("in no area"), "{text}");
}

/// The tool (see the module notes). Without `LARP_SHADER_PROFILE_DIR` it does nothing.
#[test]
fn profile_report() {
    let Some(dir) = std::env::var_os("LARP_SHADER_PROFILE_DIR").map(std::path::PathBuf::from) else { return };
    let mut by_hash: BTreeMap<String, (Option<String>, Vec<Draw>)> = BTreeMap::new();
    let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).expect("LARP_SHADER_PROFILE_DIR: a folder").flatten().map(|e| e.path()).collect();
    names.sort();
    for path in names {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some((hash, kind)) = name.split_once('.') else { continue };
        if kind == "values.txt" {
            by_hash.entry(hash.to_owned()).or_default().0 = std::fs::read_to_string(&path).ok();
        } else if kind.starts_with("draw-") && kind.ends_with(".txt") {
            match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| Draw::parse(&t)) {
                Ok(d) => by_hash.entry(hash.to_owned()).or_default().1.push(d),
                Err(why) => println!("{name}: not read: {why}"),
            }
        }
    }
    for (hash, (values, draws)) in &by_hash {
        let text = report(hash, values.as_deref(), draws);
        let to = dir.join(format!("PROFILE-{hash}.md"));
        std::fs::write(&to, &text).expect("the report's file");
        println!("{hash}: {} captured draw(s){} -> {}", draws.len(), if values.is_some() { ", values" } else { "" }, to.display());
    }
    assert!(!by_hash.is_empty(), "no `<hash>.values.txt` or `<hash>.draw-<n>.txt` in {}", dir.display());
}
