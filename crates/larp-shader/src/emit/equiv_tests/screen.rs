//! COMPUTE-1: many compute programs, many translator switch sets, one process.
//!
//! `screen_on_the_device` takes `LARP_SCREEN_LIST` (a file: `<container> <views>` a line, the views as
//! [`super::entries`] reads them) and `LARP_SCREEN_SETS` (`<set>;<set>`). A set is names joined by `+`: `tw`
//! (`LARP_TABLE_WORDS_FOR` names the program), `vs` (`LARP_VIEW_SHIFTS_FOR`), `vodka` (`LARP_VODKA_FOR`), `rows` (`LARP_ROW_JOINS`), and what
//! `recompile_best.txt` takes; each on top of the launch's own switches. A set that leaves the DXIL as it is says so and
//! is not run. Every other one is compared with the launch's translation on `LARP_SCREEN_SEEDS` inputs (five kinds in
//! turn), every byte of every written view. `LARP_SCREEN_ROUNDS=<n>` times them too, in rotated order, with the launch's
//! translation twice (`control`). `LARP_SCREEN_DUMP=<folder>` writes every form.

use super::*;

/// The side of the 2-D textures here, in texels, and the groups a side of the dispatch.
pub(super) const SIDE: u32 = 256;
const GROUPS: u32 = 32;

thread_local! {
    /// The planted fault: a table entry in user data names another view of its kind, a view's shift is 4.
    static PLANT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static MIX: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

pub(super) fn on() -> bool {
    MIX.get().is_some()
}

/// The entry whose word the user data of a table's entry `at` holds: `at`, or under [`PLANT`] the next of its kind.
pub(super) fn entry_of(list: &[Entry], table: usize, at: u32) -> u32 {
    let Some(n) = list.iter().position(|e| e.table == table && e.byte == 32 * at).filter(|_| PLANT.get()) else { return at };
    let same = |e: &&Entry| e.table == table && e.kind == list[n].kind && e.byte != 32 * at;
    list[n..].iter().find(same).or_else(|| list.iter().find(same)).map_or(at, |e| e.byte / 32)
}

/// A raw view's byte shift: 0, or under [`PLANT`] 4.
pub(super) fn shift() -> u32 {
    if PLANT.get() { 4 } else { 0 }
}

fn hash(a: u32, b: u32) -> u32 {
    let mut x = a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B) ^ 0x1B87_3593;
    for m in [0x2C1B_3C6D, 0x297A_2D39] {
        x ^= x >> 15;
        x = x.wrapping_mul(m);
    }
    x ^ x >> 16
}

/// The contents of a constant view: what titles keep there, by a number of the place.
pub(super) fn constants(place: u32, n: usize) -> Vec<u32> {
    let kind = MIX.get().unwrap_or(0) % 5;
    let seed = VARY.get().seed;
    (0..n as u32)
        .map(|i| {
            let x = hash(place ^ seed << 24, i);
            let unit = f32::from_bits(0x3F80_0000 | x >> 9) - 1.0;
            match (kind, x & 15) {
                // sizes and their inverses, so that coordinates land on the targets
                (0, _) => [SIDE as f32, 1.0 / SIDE as f32][(i >> 1 & 1) as usize].to_bits(),
                (1, _) => unit.to_bits(),
                (2, 0..=3) => (SIDE as f32).to_bits(),
                (2, 4..=7) => (1.0 / SIDE as f32).to_bits(),
                (2, 8..=10) => x >> 29,
                (2, _) => unit.to_bits(),
                (3, _) => ((unit - 0.5) * 8.0).to_bits(),
                (4, 0..=5) => x >> 27,
                (4, 6..=8) => 0,
                _ => (unit * 4.0).to_bits(),
            }
        })
        .collect()
}

/// The contents of entry `e` (number `n`): [`word`], but constants as [`constants`] makes them under the screen.
pub(super) fn words(e: &Entry, n: usize, count: usize) -> Vec<u32> {
    if on() && e.kind == Kind::Raw {
        return constants(n as u32 + 77, count);
    }
    if !on() {
        return (0..count).map(|i| word(e, n, i)).collect();
    }
    thread_local! {
        static HELD: std::cell::RefCell<std::collections::HashMap<(usize, usize, u32, u32), Vec<u32>>> = Default::default();
    }
    let vary = VARY.get();
    let kind = e.kind as u32;
    HELD.with_borrow_mut(|h| {
        if h.len() > 120 {
            h.clear();
        }
        h.entry((n, count, vary.seed << 2 | u32::from(vary.edge) << 1 | u32::from(vary.wide), kind))
            .or_insert_with(|| (0..count).map(|i| word(&Entry { table: 0, byte: 1 << 20, ..*e }, n, i)).collect())
            .clone()
    })
}

struct Form {
    name: String,
    shader: HostShader,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    differ: u32,
    /// Inputs under which the planted fault shows.
    caught: u32,
    us: Vec<f64>,
}

impl Form {
    fn made(&self) -> Made<'_> {
        (&self.shader, &self.root, &self.pso)
    }
}

/// The program at `path` with the set `text` on top of the launch's switches.
fn made(path: &str, text: &str) -> HostShader {
    let mut rest = Vec::new();
    let (mut tw, mut vs, mut vodka, mut rows) = (false, false, false, false);
    for p in text.split('+').map(str::trim).filter(|p| !p.is_empty()) {
        match p {
            "tw" => tw = true,
            "vs" => vs = true,
            "vodka" => vodka = true,
            "rows" => rows = true,
            other => rest.push(other),
        }
    }
    let mut f: Box<dyn Fn() -> HostShader> = if rest.is_empty() {
        Box::new(|| translate_as_launched(path))
    } else {
        let set = super::super::xcost::parse_set(&rest.join("+"), false).expect("a set");
        let base = super::super::xcost::launch_set();
        let base = container_hash(path).and_then(super::super::xcost::best_set).map_or(base, |b| super::super::xcost::on_top(base, b));
        Box::new(move || translate_switched(path, super::super::xcost::on_top(base, set)))
    };
    if tw {
        let g = f;
        f = Box::new(move || super::super::lower::with_table_words_for(Some("1"), &g));
    }
    if vs {
        let g = f;
        f = Box::new(move || super::super::lower::with_view_shifts_for(Some("1"), &g));
    }
    if vodka {
        let g = f;
        f = Box::new(move || super::super::ports::with_vodka_for(Some("1"), &g));
    }
    if rows {
        let g = f;
        f = Box::new(move || super::super::xcost::with_row_joins(Some("1"), &g));
    }
    f()
}

fn vary(seed: u32) {
    MIX.set(Some(seed));
    VARY.set(Vary { seed: seed + 1, edge: seed % 5 == 4, wide: seed % 5 == 3, y: GROUPS, walk: false, leaves: None });
}

#[test]
#[ignore = "the title's programs, named by LARP_SCREEN_LIST: run by hand on the device"]
fn screen_on_the_device() {
    let _one = super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::super::set_host_max_wave(32);
    super::super::set_host_nvidia(true);
    super::super::set_host_native_fp16(true);
    let number = |n: &str, d: u32| env(n).map_or(d, |v| v.parse().expect("a number"));
    let (seeds, rounds) = (number("LARP_SCREEN_SEEDS", 5), number("LARP_SCREEN_ROUNDS", 0) as usize);
    let sets = env("LARP_SCREEN_SETS").expect("LARP_SCREEN_SETS");
    let host = Host::new().expect("device");
    let list = std::fs::read_to_string(env("LARP_SCREEN_LIST").expect("LARP_SCREEN_LIST")).expect("the list");
    for line in list.lines().filter(|l| !l.trim().is_empty()) {
        let (path, views) = line.split_once(' ').expect("<container> <views>");
        let h = container_hash(path).map_or(0, |h| h >> 32);
        let text = std::fs::read_to_string(views.trim()).expect("views");
        if let Some(k) = text.lines().filter_map(|l| l.splitn(3, ' ').nth(2)).find(|k| Kind::parse(k.split(' ').next().unwrap_or(k)).is_none()) {
            println!("{h:08x}\tSKIPPED\tno view of kind {k}");
            continue;
        }
        let views = entries(&text);
        let off = translate_as_launched(path);
        let mut forms: Vec<Form> = Vec::new();
        for text in ["base", "control"].into_iter().chain(sets.split(';')) {
            let shader = if matches!(text, "base" | "control") { off.clone() } else { made(path, text) };
            if text != "base" && text != "control" {
                if let Some(same) = forms.iter().find(|f| f.name != "control" && f.shader.dxil == shader.dxil) {
                    println!("{h:08x}\tSAME\t{text}\t{}", same.name);
                    continue;
                }
            }
            if let Some(d) = env("LARP_SCREEN_DUMP") {
                let _ = std::fs::write(std::path::Path::new(&d).join(format!("{h:08x}.{}.dxil", text.replace('=', "_"))), &shader.dxil);
            }
            match host.compute_pipeline(&shader) {
                Ok((root, pso)) => forms.push(Form { name: text.into(), shader, root, pso, differ: 0, caught: 0, us: Vec::new() }),
                Err(e) => println!("{h:08x}\tNOPSO\t{text}\t{e}"),
            }
        }
        if forms.first().is_none_or(|f| f.name != "base") {
            // (no pipeline of the translation: a mesh program's prepass, whose groups no dispatch runs by itself)
            continue;
        }
        let mut stop = None;
        let (mut racy, mut written, mut touched) = (0usize, 0usize, Vec::new());
        for seed in 0..seeds {
            vary(seed);
            let go = |f: &Form| run_made(&host, &[f.made()], None, &views, GROUPS, 1);
            let base: Result<Vec<Run>, String> = (0..3).map(|_| go(&forms[0])).collect();
            let base = match base {
                Ok(b) => b,
                Err(e) => {
                    stop = Some(e);
                    break;
                }
            };
            let skip = unstable(&base);
            racy += skip.iter().map(|v| v.iter().filter(|u| **u).count()).sum::<usize>();
            let mut t = 0;
            for (n, bytes) in &base[0].outputs {
                written += bytes.len() / 16;
                let was = words(&views[*n], *n, bytes.len() / 4);
                t += bytes.chunks_exact(16).zip(was.chunks_exact(4)).filter(|(b, w)| b.chunks_exact(4).zip(*w).any(|(b, w)| b != w.to_le_bytes())).count();
            }
            touched.push(t);
            for f in &mut forms[1..] {
                match run_made(&host, &[f.made()], None, &views, GROUPS, 1) {
                    Ok(r) => {
                        let d = differences(&base[0], &r, &views, &skip, 0);
                        if !d.beyond.is_empty() {
                            f.differ += 1;
                            println!("{h:08x}\tDIFFERS\t{}\tseed {seed}: {}", f.name, d.beyond[0]);
                        }
                        if f.shader.user_data.iter().any(|u| matches!(u.root, RootType::Other(super::super::USER_TABLE_WORD | super::super::USER_TABLE_SHIFT))) {
                            PLANT.set(true);
                            let p = run_made(&host, &[f.made()], None, &views, GROUPS, 1);
                            PLANT.set(false);
                            f.caught += u32::from(p.is_ok_and(|p| !differences(&base[0], &p, &views, &skip, 0).beyond.is_empty()));
                        }
                    }
                    Err(e) => println!("{h:08x}\tFAILED\t{}\t{e}", f.name),
                }
            }
        }
        if let Some(e) = stop {
            println!("{h:08x}\tSKIPPED\t{e}");
            continue;
        }
        println!("{h:08x}\tINPUTS\t{written} texels over {seeds} inputs, {racy} racing, changed by the program {touched:?}");
        for f in &forms[1..] {
            println!("{h:08x}\tEQUAL\t{}\t{} of {seeds} differ\tplanted seen in {}\t{} -> {} bytes", f.name, f.differ, f.caught, off.dxil.len(), f.shader.dxil.len());
        }
        // The three inputs under which the program changes most.
        let mut best: Vec<u32> = (0..seeds).collect();
        best.sort_by_key(|&s| std::cmp::Reverse(touched[s as usize]));
        best.truncate(3);
        for &seed in best.iter().filter(|_| rounds > 0) {
            vary(seed);
            let one = run_made(&host, &[forms[0].made()], None, &views, GROUPS, 4).expect("timing").us;
            let reps = (number("LARP_SCREEN_US", 1500) as f64 / one.max(1.0)).clamp(4.0, 400.0) as u32;
            let n = forms.len();
            let order: Vec<usize> = (0..=rounds).flat_map(|r| (0..n).map(move |k| if r % 2 == 0 { (k + r) % n } else { (n - 1 - k + r) % n })).collect();
            let turns: Vec<Made> = order.iter().map(|&k| forms[k].made()).collect();
            let us = run_made(&host, &turns, None, &views, GROUPS, reps).expect("timing").all;
            forms.iter_mut().for_each(|f| f.us.clear());
            // (the first round warms the card)
            for (&k, us) in order.iter().zip(us).skip(n) {
                forms[k].us.push(us);
            }
            for f in &mut forms {
                f.us.sort_by(f64::total_cmp);
            }
            let base = forms[0].us[rounds / 2];
            for f in &forms {
                let m = f.us[rounds / 2];
                println!("{h:08x}\tTIME\t{}\tseed {seed}\t{m:.2}\t{:.2}\t{:.2}\t{:+.2}", f.name, f.us[0], f.us[rounds - 1], (m / base - 1.0) * 100.0);
            }
        }
    }
    MIX.set(None);
    VARY.set(Vary::default());
}
