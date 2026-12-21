//! The probe forward, over the frame's end: what of a frame's lighting block could still run while
//! the next frame's first graphics lists (its head) run.
//!
//! Of the lists of a window: the lighting block of frame N is the graphics queue's longest stretch
//! (by the card's time) of lists without a draw that has a list with draws before and behind it in
//! the frame; the upscaler's list ends a stretch. The head of N+1 is its graphics lists up to its
//! own block. Each list of the block is met against each of the head ([`between`]), and so is
//! everything from the block to the end of N, for how far into the head's order the head may pass.
//!
//! A texture both name and one writes is told apart (`Tr`) where the first use any list of N+1
//! makes of it gives it new contents whole (a clear of all of it, or a barrier from nothing):
//! a second copy of it would part the two frames. A view a program picks from the heap is not known
//! by name, and every pick lies in the whole heap, textures and buffers alike (RENDER-REDESIGN.md
//! 6.1): a list that picks counts as reading everything the other list writes, second copies aside.
//! So the block's ms and the head's are given step by step ([`STEPS`]): as it is, then with second
//! copies, then as if picks of one value a draw were named, then those of a value a lane, then the
//! block's own. Naming a pick is taken to free it, so from the third step on it is a bound.

use super::super::{FastMap, meet_but};
use super::{DRAW_PICKS, First, Kept, LANE_PICKS, MEMORY, Ran, STORES, STORES_BY_ADDRESS};

/// Why a list of the next frame may not pass one of this: a texture; one a second copy would part; a
/// range of title memory; another order the layer keeps; memory the card owns that both name and one
/// may store to; memory one reads by address while the other stores; the next frame's picks, of a
/// value a draw and of a value a lane, against what this one writes; this one's picks against what
/// the next frame's writes.
const T: u16 = 1;
const TR: u16 = 2;
const R: u16 = 4;
const O: u16 = 8;
const H: u16 = 16;
const M: u16 = 32;
const PD: u16 = 64;
const PL: u16 = 128;
const Q: u16 = 256;
const NAMES: [(u16, &str); 9] =
    [(T, "T"), (TR, "Tr"), (R, "R"), (O, "O"), (H, "H"), (M, "M"), (PD, "Pd"), (PL, "Pl"), (Q, "Q")];

/// What is out of the way at each step, the ones before included.
const STEPS: [(u16, &str); 5] = [
    (0, "as it is"),
    (TR, "with second copies"),
    (TR | PD, "and the head's picks a draw named"),
    (TR | PD | PL, "and its picks a lane"),
    (TR | PD | PL | Q, "and the block's own"),
];

fn named(why: u16) -> String {
    NAMES.iter().filter(|n| why & n.0 != 0).map(|n| n.1).collect::<Vec<_>>().join("+")
}

/// The first step at which nothing of `why` is left.
fn step(why: u16) -> Option<usize> {
    STEPS.iter().position(|s| why & !s.0 == 0)
}

fn stores(list: &Kept) -> bool {
    list.picks & (STORES | STORES_BY_ADDRESS) != 0 || !list.touch.writes.is_empty()
}

/// What keeps `head`, of the next frame, from running before `tail` has.
fn between(tail: &Kept, head: &Kept, whole: &impl Fn(&usize) -> bool) -> u16 {
    let s = meet_but(&tail.touch, &head.touch, whole);
    // (A texture with a second copy is each frame's own for its picks too: the frames bind a heap each.)
    let writes = |l: &Kept| stores(l) || l.touch.textures.iter().any(|(k, u)| u.write && !whole(k));
    let by_address = |l: &Kept| l.picks & MEMORY != 0;
    [
        (s.textures, T),
        (shared(tail, head).any(|k| whole(&k)), TR),
        (s.ranges, R),
        (s.order && !s.textures && !s.ranges, O),
        // (The title's fences order these between its queues; nothing would across the shift.)
        (s.held && (tail.picks | head.picks) & (STORES | STORES_BY_ADDRESS) != 0, H),
        (by_address(head) && stores(tail) || by_address(tail) && stores(head), M),
        (head.views & DRAW_PICKS != 0 && writes(tail), PD),
        (head.views & LANE_PICKS != 0 && writes(tail), PL),
        (tail.views != 0 && writes(head), Q),
    ]
    .iter()
    .fold(0, |why, &(is, bit)| if is { why | bit } else { why })
}

/// The textures both name and one writes.
fn shared<'a>(a: &'a Kept, b: &'a Kept) -> impl Iterator<Item = usize> + 'a {
    a.touch.textures.iter().filter_map(|(k, u)| b.touch.textures.get(k).filter(|v| u.write || v.write).map(|_| *k))
}

/// What the head reads of what the frame before wrote from its block on, by name: a true carry, which
/// bounds how early the head can start whatever is done about picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Carry {
    /// Title memory, from and to.
    Range(usize, usize),
    /// A texture and its bytes.
    Texture(usize, u64),
}

/// The carries from `tail` to `head`: ranges one writes and the other reads, and textures written there
/// that the next frame does not first give new contents whole.
fn carries(tail: &Kept, head: &Kept, whole: &impl Fn(&usize) -> bool) -> Vec<Carry> {
    let mut found = Vec::new();
    for (copy, written) in &tail.touch.writes {
        for &(from, to) in head.touch.reads.get(copy).into_iter().flatten() {
            let both = written.iter().map(|w| (w.0.max(from), w.1.min(to))).filter(|b| b.0 < b.1);
            found.extend(both.map(|(from, to)| Carry::Range(from, to)));
        }
    }
    let written = shared(tail, head).filter(|k| tail.touch.textures[k].write && !whole(k));
    found.extend(written.map(|k| Carry::Texture(k, tail.bytes.get(&k).copied().unwrap_or(0))));
    found
}

/// Lists and the card's ms for them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Part {
    pub(super) lists: usize,
    pub(super) ms: f64,
}

impl Part {
    fn add(&mut self, ms: f64) {
        self.lists += 1;
        self.ms += ms;
    }
}

impl std::fmt::Display for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.2} ms in {} lists", self.ms, self.lists)
    }
}

#[derive(Debug, Default)]
pub(super) struct Forward {
    frame: u64,
    /// The block's first and last list.
    ends: [u64; 2],
    pub(super) block: Part,
    pub(super) head: Part,
    /// The block's lists by the step that frees them, and those none does.
    pub(super) free: [Part; STEPS.len()],
    pub(super) no: Part,
    /// By [`NAMES`]: the block's lists each cause is one of the reasons for.
    causes: [Part; NAMES.len()],
    /// The textures the lists free at some step want a second copy of, with their bytes.
    pub(super) set: Vec<(usize, u64)>,
    /// How much of the head, in its order, may pass all of N from the block on, at each step; and
    /// what ended each.
    pub(super) pass: [Part; STEPS.len()],
    stopped: [Option<(u64, u16)>; STEPS.len()],
    /// The textures that want a second copy for the last of them.
    pass_set: Vec<(usize, u64)>,
    /// Lists of the block and the head with no time from the card.
    untimed: usize,
    /// One line a list of the block, then one a carry (the first [`CARRIES`], by the head's order).
    pub(super) lines: Vec<String>,
}

const CARRIES: usize = 24;

fn ms(list: &Kept) -> f64 {
    match list.ran {
        Ran::Ms { ms, .. } => ms,
        _ => 0.0,
    }
}

/// The lighting block among a frame's graphics lists: from which to which.
fn block(frame: &[&Kept]) -> Option<std::ops::Range<usize>> {
    let draws = |l: &Kept| matches!(l.ran, Ran::Ms { draws: true, .. });
    let first = frame.iter().position(|l| draws(l))?;
    let last = frame.iter().rposition(|l| draws(l))?;
    let mut best: Option<(std::ops::Range<usize>, f64)> = None;
    let mut from = first + 1;
    for at in first + 1..=last {
        if draws(frame[at]) || matches!(frame[at].ran, Ran::Ms { upscaler: true, .. }) {
            let took: f64 = frame[from..at].iter().map(|l| ms(l)).sum();
            if took > best.as_ref().map_or(0.0, |b| b.1) {
                best = Some((from..at, took));
            }
            from = at + 1;
        }
    }
    best.map(|b| b.0)
}

/// Of the first frame of `lists` (a window's, in the order they were sent) that is there whole with
/// the next one's head: none if no frame is.
pub(super) fn forward(lists: &[Kept]) -> Option<Forward> {
    let graphics = |frame: u64| -> Vec<&Kept> {
        lists.iter().filter(|l| l.frame == frame && l.queue == crate::queues::GRAPHICS).collect()
    };
    // (the window opens somewhere in its first frame)
    let (first, last) = (lists.first()?.frame, lists.last()?.frame);
    for frame in first + 1..last {
        let (now, next) = (graphics(frame), graphics(frame + 1));
        let Some(ours) = block(&now) else { continue };
        let head = match block(&next) {
            Some(theirs) => &next[..theirs.start],
            // (no block seen: its lists are all there only if a frame follows)
            None if frame + 1 < last => &next[..],
            None => continue,
        };
        if head.is_empty() {
            continue;
        }
        let mut firsts: FastMap<usize, First> = FastMap::default();
        for list in lists.iter().filter(|l| l.frame == frame + 1) {
            for (&key, &first) in &list.first {
                firsts.entry(key).or_insert(first);
            }
        }
        return Some(judge(frame, &now, ours, head, &|k: &usize| firsts.get(k) == Some(&First::Whole)));
    }
    None
}

fn judge(frame: u64, now: &[&Kept], block: std::ops::Range<usize>, head: &[&Kept], whole: &impl Fn(&usize) -> bool) -> Forward {
    let (tail, block) = (&now[block.start..], &now[block]);
    let mut f = Forward { frame, ends: [block[0].number, block[block.len() - 1].number], ..Forward::default() };
    f.untimed = block.iter().chain(head).filter(|l| !matches!(l.ran, Ran::Ms { .. })).count();
    head.iter().for_each(|l| f.head.add(ms(l)));
    let size = |key: usize| now.iter().chain(head).find_map(|l| l.bytes.get(&key)).copied().unwrap_or(0);
    let mut set: std::collections::BTreeMap<usize, u64> = Default::default();
    for list in block {
        let met: Vec<(u64, u16)> =
            head.iter().map(|h| (h.number, between(list, h, whole))).filter(|m| m.1 != 0).collect();
        let why = met.iter().fold(0, |why, m| why | m.1);
        let (took, step) = (ms(list), step(why));
        f.block.add(took);
        step.map_or(&mut f.no, |step| &mut f.free[step]).add(took);
        for (cause, name) in f.causes.iter_mut().zip(NAMES) {
            if why & name.0 != 0 {
                cause.add(took);
            }
        }
        if step.is_some() {
            for h in head {
                set.extend(shared(list, h).filter(|k| whole(k)).map(|k| (k, size(k))));
            }
        }
        const SHOWN: usize = 12;
        let shown: Vec<String> = met.iter().take(SHOWN).map(|(n, why)| format!("{n}{}", named(*why))).collect();
        f.lines.push(format!(
            "n={} frame={frame} ms={took:.3} free={} why={} meets {} of the next head: [{}{}]",
            list.number,
            step.map_or("no", |step| STEPS[step].1),
            if why == 0 { "-".to_owned() } else { named(why) },
            met.len(),
            shown.join(","),
            if met.len() > SHOWN { ",.." } else { "" }
        ));
    }
    f.set = set.into_iter().collect();
    // Each carry once: the last list that wrote it and the first of the head that reads it.
    let mut carried: Vec<(Carry, u64, u64)> = Vec::new();
    for h in head {
        for t in tail.iter().rev() {
            for carry in carries(t, h, whole) {
                if !carried.iter().any(|c| c.0 == carry) {
                    carried.push((carry, t.number, h.number));
                }
            }
        }
    }
    for (carry, wrote, reads) in carried.iter().take(CARRIES) {
        let what = match carry {
            Carry::Range(from, to) => format!("{} bytes at {from:#x}", to - from),
            Carry::Texture(key, bytes) => format!("a texture of {:.1} MB ({key:#x})", *bytes as f64 / (1 << 20) as f64),
        };
        f.lines.push(format!("frame={frame} carries {what}: written by n={wrote}, read by n={reads} of the next head"));
    }
    if carried.len() > CARRIES {
        f.lines.push(format!("frame={frame} carries {} more", carried.len() - CARRIES));
    }
    for (way, (allowed, _)) in STEPS.into_iter().enumerate() {
        let mut set: std::collections::BTreeMap<usize, u64> = Default::default();
        for h in head {
            let why = tail.iter().fold(0, |why, t| why | between(t, h, whole));
            if why & !allowed != 0 {
                f.stopped[way] = Some((h.number, why & !allowed));
                break;
            }
            f.pass[way].add(ms(h));
            for t in tail {
                set.extend(shared(t, h).filter(|k| whole(k)).map(|k| (k, size(k))));
            }
        }
        f.pass_set = set.into_iter().collect();
    }
    f
}

fn mb(set: &[(usize, u64)]) -> String {
    format!("{} textures of {:.1} MB", set.len(), set.iter().map(|t| t.1).sum::<u64>() as f64 / (1 << 20) as f64)
}

impl std::fmt::Display for Forward {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let causes: Vec<String> =
            self.causes.iter().zip(NAMES).filter(|c| c.0.lists > 0).map(|(c, n)| format!("{} {:.2} ms", n.1, c.ms)).collect();
        // Each step with all the ones before it.
        let (mut sum, mut free) = (Part::default(), Vec::new());
        for (part, (_, name)) in self.free.iter().zip(STEPS) {
            sum = Part { lists: sum.lists + part.lists, ms: sum.ms + part.ms };
            free.push(format!("{name} {sum}"));
        }
        let passes: Vec<String> = (self.pass.iter().zip(&self.stopped).zip(STEPS))
            .map(|((part, stop), (_, name))| {
                let stop = stop.map_or("all of it".to_owned(), |(n, why)| format!("then n={n} by {}", named(why)));
                format!("{name} {part} ({stop})")
            })
            .collect();
        write!(
            f,
            "frame {} lighting block n={}..{} {} against the next head, {}. Of the block free: {}; never {}; second copies of {}; \
             in the way [{}]. Of the head, in its order, may pass all of the frame from the block on: {}; second copies of {}. {} \
             lists without a time",
            self.frame,
            self.ends[0],
            self.ends[1],
            self.block,
            self.head,
            free.join(", "),
            self.no,
            mb(&self.set),
            causes.join(", "),
            passes.join(", "),
            mb(&self.pass_set),
            self.untimed
        )
    }
}

#[cfg(test)]
mod tests;
