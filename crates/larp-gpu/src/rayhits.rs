//! `LARP_RAY_HITS` (off unless set): do the host's rays hit what the title's would? Once a report
//! window, as rates a second:
//!
//! - per program that casts rays, and per query of it: rays cast, hits, misses, the misses that met
//!   at least one candidate (an alpha test or the title's own test turned each away), and the rays
//!   ended at the title's cap on candidates;
//! - the instances of the top-level builds: those naming no host structure (the instance pass gives
//!   them mask 0, so every ray misses them: the card's count, and the call's with their places), the
//!   title's own empty ones (no bottom level, or mask 0), and those whose bottom level has no copy of
//!   its positions;
//! - the builds the host refused, by reason.
//!
//! The counting programs are another build of `shaders/replace-rq`, made by
//! `tools/ray-hits/build.py` into a replacements' folder of its own with the list of their queries
//! ([`LIST`]); a run takes them with `LARP_SHADER_REPLACE=<that folder>` and `LARP_RQ_5475=1`. The
//! default folder has none, its programs stay as they are, and then the instances alone are counted.
//! The adds go to dwords [`AT`] on of the ray tracing counts buffer, which this switch has the CPU
//! map. Nothing the title reads changes, and no ray, hit or picture.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub(crate) const SWITCH: &str = "LARP_RAY_HITS";
/// The queries a counting folder holds, a line each: `<ordinal> <program> <line> <view> <mask> <name>`.
pub(crate) const LIST: &str = "ray-hits.txt";

/// Queries there is room for, and the counters of each: rays, hits, rays ended at the cap, misses
/// that met a candidate.
pub(crate) const SITES: u32 = 1024;
const PER_SITE: u32 = 4;
pub(crate) const DWORDS: u32 = SITES * PER_SITE;
/// The byte of the counts buffer `tools/ray-hits/build.py` writes into the programs (`RH_AT`).
pub(crate) const AT: u64 = 38288;
const _: () = assert!(AT == crate::rt::RAY_HITS_AT_BYTES);

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on_value(SWITCH, std::env::var(SWITCH).ok().as_deref()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Site {
    ordinal: u32,
    program: String,
    /// Where in its source, the top level's view and the instance mask.
    place: String,
    name: String,
}

fn sites_of(text: &str) -> Vec<Site> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let ordinal = f.next()?.parse().ok().filter(|&o| o < SITES)?;
            let program = f.next()?.to_owned();
            let place = format!("line {} {} mask {}", f.next()?, f.next()?, f.next()?);
            Some(Site { ordinal, program, place, name: f.collect::<Vec<_>>().join(" ") })
        })
        .collect()
}

fn sites() -> &'static [Site] {
    static MADE: OnceLock<Vec<Site>> = OnceLock::new();
    MADE.get_or_init(|| {
        let file = crate::shader_replace::folder_path().map(|d| d.join(LIST));
        let made = file.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).map(|t| sites_of(&t)).unwrap_or_default();
        if made.is_empty() {
            tracing::info!(
                "{SWITCH}: NOTHING CHANGED in the programs: the replacements' folder holds no {LIST} (make one with \
                 tools/ray-hits/build.py); the instances alone are counted"
            );
        } else {
            let programs: std::collections::BTreeSet<&str> = made.iter().map(|s| s.program.as_str()).collect();
            tracing::info!(
                "{SWITCH}: CHANGED: {} queries of {} programs count their rays (needs LARP_RQ_5475=1); no ray, hit or \
                 picture is changed",
                made.len(),
                programs.len()
            );
        }
        made
    })
}

#[derive(Default)]
struct Tops {
    builds: u64,
    instances: u64,
    /// No bottom level; mask 0, as the title gave them.
    empty: u64,
    hidden: u64,
    /// Naming a bottom level the host has no structure for, by its address: how often, and where the
    /// last one stood.
    unnamed: BTreeMap<u64, (u64, [f32; 3])>,
    unnamed_all: u64,
    without_copy: u64,
}

static TOPS: Mutex<Option<Tops>> = Mutex::new(None);
const NO_COPY: u32 = u32::MAX;

/// The instances of one top-level build (`described` as the call read them) against the instance
/// pass's table of (title, host) pairs, sorted by the title's address, and the copies' offsets.
pub(crate) fn top(described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    let mut lock = TOPS.lock().unwrap_or_else(|e| e.into_inner());
    count(lock.get_or_insert_with(Tops::default), described, table, offsets);
}

fn count(t: &mut Tops, described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    t.builds += 1;
    t.instances += described.len() as u64;
    for d in described {
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        if bottom == 0 {
            t.empty += 1;
            continue;
        }
        if d[12] >> 24 == 0 {
            t.hidden += 1;
            continue;
        }
        let (mut lo, mut hi) = (0, offsets.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if table[2 * mid] < bottom { lo = mid + 1 } else { hi = mid }
        }
        if lo < offsets.len() && table[2 * lo] == bottom {
            t.without_copy += u64::from(offsets[lo] == NO_COPY);
            continue;
        }
        t.unnamed_all += 1;
        let at = [f32::from_bits(d[3]), f32::from_bits(d[7]), f32::from_bits(d[11])];
        if t.unnamed.len() < 4096 || t.unnamed.contains_key(&bottom) {
            let e = t.unnamed.entry(bottom).or_default();
            *e = (e.0 + 1, at);
        }
    }
}

/// A count a second, short.
fn rate(n: u64, seconds: f64) -> String {
    let r = n as f64 / seconds;
    if r >= 1e6 {
        format!("{:.2}M", r / 1e6)
    } else if r >= 1e3 {
        format!("{:.1}k", r / 1e3)
    } else {
        format!("{r:.1}")
    }
}

fn share(n: u64, of: u64) -> String {
    if of == 0 { "-".into() } else { format!("{:.2}%", n as f64 * 100.0 / of as f64) }
}

fn words(c: [u64; 4], seconds: f64) -> String {
    let [rays, hits, capped, turned] = c;
    let misses = rays.saturating_sub(hits);
    format!(
        "rays {}, hits {}, misses {} ({} of the rays met candidates and kept none), capped {} ({})",
        rate(rays, seconds),
        share(hits, rays),
        share(misses, rays),
        share(turned, rays),
        rate(capped, seconds),
        share(capped, rays)
    )
}

/// The lines of the programs that cast a ray in the window: the program's sum, then its queries.
fn program_lines(sites: &[Site], delta: impl Fn(u32) -> u32, seconds: f64) -> Vec<String> {
    let mut by: BTreeMap<&str, Vec<(&Site, [u64; 4])>> = BTreeMap::new();
    for s in sites {
        let c: [u64; 4] = std::array::from_fn(|i| u64::from(delta(s.ordinal * PER_SITE + i as u32)));
        if c != [0; 4] {
            by.entry(&s.program).or_default().push((s, c));
        }
    }
    let mut lines: Vec<(u64, String)> = by
        .into_iter()
        .map(|(program, of)| {
            let sum: [u64; 4] = std::array::from_fn(|i| of.iter().map(|(_, c)| c[i]).sum());
            let queries: Vec<String> = of.iter().map(|(s, c)| format!("[{}: {}]", s.place, words(*c, seconds))).collect();
            (sum[0], format!("  ray hits /s {} {}: {}; {}", program, of[0].0.name, words(sum, seconds), queries.join(" ")))
        })
        .collect();
    lines.sort_by(|a, b| b.0.cmp(&a.0));
    lines.into_iter().map(|(_, l)| l).collect()
}

fn tops_line(t: &Tops, card: Option<u32>, seconds: f64, refused: &str) -> String {
    let mut most: Vec<_> = t.unnamed.iter().collect();
    most.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let some: Vec<String> =
        most.iter().take(4).map(|(a, (n, p))| format!("{a:#x} x{n} at ({:.0}, {:.0}, {:.0})", p[0], p[1], p[2])).collect();
    format!(
        "ray instances /s ({SWITCH}): top-level builds {}, instances {}; WITHOUT A HOST STRUCTURE (no ray can hit them) {} \
         ({}; the card's count {}), {} bottom levels{}{}; the title's own empty {} and hidden (mask 0) {}; with a structure \
         but no copy of its positions {}; builds refused since the start: {refused}",
        rate(t.builds, seconds),
        rate(t.instances, seconds),
        rate(t.unnamed_all, seconds),
        share(t.unnamed_all, t.instances),
        card.map_or("not read".into(), |c| rate(u64::from(c), seconds)),
        t.unnamed.len(),
        if some.is_empty() { "" } else { ": " },
        some.join(", "),
        rate(t.empty, seconds),
        rate(t.hidden, seconds),
        rate(t.without_copy, seconds),
    )
}

/// The report window's lines (from `host.rs`, beside `rt::levels_report`).
pub(crate) fn report() {
    if !on() {
        return;
    }
    static LAST: Mutex<Option<(Instant, Vec<u32>, u32)>> = Mutex::new(None);
    static WINDOWS: AtomicU64 = AtomicU64::new(0);
    let sites = sites();
    let now = Instant::now();
    let Some(misses) = crate::rt::instance_misses() else {
        if WINDOWS.fetch_add(1, Relaxed) == 0 {
            tracing::info!("{SWITCH}: no host ray tracing yet, or its counts buffer is not mapped: nothing is counted");
        }
        return;
    };
    let dwords: Vec<u32> = (0..DWORDS).map(|i| crate::rt::counts_dword(AT + 4 * u64::from(i)).unwrap_or(0)).collect();
    let tops = TOPS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((then, was, was_misses)) = last.as_ref() {
        let seconds = now.duration_since(*then).as_secs_f64().max(0.001);
        tracing::info!("{}", tops_line(&tops, Some(misses.wrapping_sub(*was_misses)), seconds, &crate::rt::refused_line()));
        let lines = program_lines(sites, |i| dwords[i as usize].wrapping_sub(was[i as usize]), seconds);
        if lines.is_empty() && !sites.is_empty() {
            tracing::info!("  ray hits /s: no counting program cast a ray (LARP_RQ_5475=1 and this folder's programs are needed)");
        }
        for l in lines {
            tracing::info!("{l}");
        }
    }
    *last = Some((now, dwords, misses));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_read_and_the_lines_say_what_was_counted() {
        let sites = sites_of(
            "# made by build.py\n0 6d7fe7745ab9c6d8 1061 scene0 _742 RaytraceVBuffer x\n7 6d7fe7745ab9c6d8 2956 scene1 _742 \
             RaytraceVBuffer x\n9 17829ac71aab4e8d 478 scene0 0xA0u Shadow\n5000 aa 1 s m out of range\nbad line\n",
        );
        assert_eq!(sites.iter().map(|s| s.ordinal).collect::<Vec<_>>(), [0, 7, 9]);
        let mut d = vec![0u32; DWORDS as usize];
        d[0..4].copy_from_slice(&[1000, 750, 10, 50]);
        d[28..32].copy_from_slice(&[1000, 250, 0, 0]);
        let lines = program_lines(&sites, |i| d[i as usize], 2.0);
        assert_eq!(lines.len(), 1, "a program that cast nothing has no line");
        assert!(lines[0].contains("6d7fe7745ab9c6d8 RaytraceVBuffer x: rays 1.0k, hits 50.00%, misses 50.00% (2.50% "), "{}", lines[0]);
        assert!(lines[0].contains("capped 5.0 (0.50%)"), "{}", lines[0]);
        assert!(lines[0].contains("[line 1061 scene0 mask _742: rays 500.0, hits 75.00%"), "{}", lines[0]);
    }

    /// An instance without a host structure is counted with its place; the title's own empty and
    /// hidden ones are told apart from it.
    #[test]
    fn instances_without_a_structure_are_told_from_the_titles_own_empty_ones() {
        let instance = |bottom: u64, mask: u32, x: f32| {
            let mut d = [0u32; 16];
            d[3] = x.to_bits();
            d[12] = mask << 24;
            d[14] = bottom as u32;
            d[15] = (bottom >> 32) as u32;
            d
        };
        let table = [0x1_0000_1000u64, 1, 0x1_0000_2000, 2];
        let offsets = [64, NO_COPY];
        let mut t = Tops::default();
        count(
            &mut t,
            &[
                instance(0x1_0000_1000, 0xFF, 0.0),
                instance(0x1_0000_2000, 0xFF, 0.0),
                instance(0x1_0000_1800, 0xFF, 3.0),
                instance(0x2_0000_1000, 0x40, 4.0),
                instance(0, 0xFF, 0.0),
                instance(0x1_0000_3000, 0, 0.0),
            ],
            &table,
            &offsets,
        );
        assert_eq!((t.builds, t.instances, t.empty, t.hidden, t.without_copy, t.unnamed_all), (1, 6, 1, 1, 1, 2));
        assert_eq!(t.unnamed[&0x1_0000_1800], (1, [3.0, 0.0, 0.0]));
        assert!(tops_line(&t, Some(2), 1.0, "none").contains("(no ray can hit them) 2.0 (33.33%; the card's count 2.0), 2 bottom levels: "));
    }
}
