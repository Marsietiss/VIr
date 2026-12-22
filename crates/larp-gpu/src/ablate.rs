//! `LARP_ABLATE=<file>`: a measuring switch. Groups of the title's programs are left out of the
//! frame in turn, so one parked launch tells by how much the frame gets shorter without each of
//! them, which the times between two marks on the card do not (a mark waits for the work before
//! it, so a draw's time holds its neighbours'). The picture is wrong while a group is out.
//!
//! The file has one group a line: `<name>: <hash> <hash> ...` (the first 8 hex digits of a
//! program's hash or more; `#` starts a comment). A draw or dispatch whose pipeline has a listed
//! program is not recorded while its group is out, at the place `LARP_AMORTIZE` leaves one out.
//! Phases of `LARP_ABLATE_PHASES` seconds (12 when unset): all in, group 1 out, all in, group 2
//! out, ..., round and round; a phase begins with a frame. Each change is logged with what the
//! phase before left out (`builds/ablate.py` reads the lines). Off when unset: one load.
//!
//! A group whose name begins with `clip ` keeps its draws, with an empty clip rectangle: their
//! geometry is worked on, no pixel comes of it. The same group out and clipped tells the two
//! apart. Dispatches have no clip rectangle: in such a group they run whole.
//! One whose name begins with `one ` is clipped too, and its draws run their first mesh group or
//! triangle only (those that have one), its dispatches one thread group.
//! One whose name begins with `issue ` keeps every set of state, every draw and every dispatch, and
//! they run nothing: what is left is the cost of issuing them. The time with the group in `issue ` less the
//! time with it out is what issuing costs; with it in `clip ` less in `issue `, its geometry. The
//! clip rectangle stays the title's.
//!
//! An indirect draw's counts are in the card's memory, so in these two it executes a record of ours
//! in the title's place ([`instead`]) through the same command signature: for `issue ` zeros, as
//! many as the title's records at most; for `one ` one group or triangle, with the title's own
//! group count (a draw's instance count) as the count buffer, so that a draw the title's culling
//! left empty stays empty. With a count buffer of the title's, or several records, there is no
//! place for that: such a draw runs whole in a `one ` phase, and is counted. A direct draw of an
//! `issue ` group is an indirect one of zeros too: the driver sees a zero count in the call, and
//! might leave out the state with the draw.
//! Indirect dispatches likewise; one run in parts (`crate::indirect::bound_split`) runs whole in a
//! `one ` phase. What a dispatch writes is not written in these phases, as when it is out: a program
//! that writes lists, counts or arguments may only be cut together with all that read them, or the
//! card runs whatever is there.
//!
//! One whose name begins with `rest ` is out in its own phase and stays out from then on, in the
//! phases with "all in" between the groups too, to the next `rest ` group or the end of the round:
//! with the draws at rest, the groups behind it split the frame that has none. A `rest ` group of no
//! program of the title's (`rest none: 00000000`) puts all in again.
//! The log says how many draws of each kind there were and what they had, and how often the frame
//! set a graphics pipeline and root signature.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::HostList;

/// Most groups a file may name.
const MOST: usize = 64;
/// No group is out.
const NONE: u64 = u64::MAX;

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Groups {
    names: Vec<String>,
    /// The first 32 bits of a program's hash: the groups it is in, one bit each.
    of: HashMap<u32, u64>,
    /// The groups that are clipped, not left out.
    clips: u64,
    /// Those of them whose draws run one group or triangle.
    ones: u64,
    /// The groups whose draws and dispatches run nothing.
    issues: u64,
    /// The groups that stay out behind their phase.
    rests: u64,
}

/// What becomes of a draw or dispatch while its group's phase is on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Cut {
    /// Nothing: another's phase (or it is left out, [`leaves_out`]).
    #[default]
    Whole,
    /// `clip `: no pixel comes of it.
    Clip,
    /// `one `: clipped, its first group or triangle only.
    One,
    /// `issue `: it runs nothing.
    Issue,
}

impl Cut {
    /// Drawn with an empty clip rectangle.
    pub(crate) fn clips(self) -> bool {
        matches!(self, Cut::Clip | Cut::One)
    }

    /// What it is for a dispatch, which has no pixels to clip.
    pub(crate) fn of_dispatch(self) -> Cut {
        if self == Cut::Clip { Cut::Whole } else { self }
    }

    /// The thread groups a direct dispatch of `groups` runs.
    fn groups(self, groups: [u32; 3]) -> [u32; 3] {
        match self {
            Cut::Whole | Cut::Clip => groups,
            Cut::One => groups.map(|n| n.min(1)),
            Cut::Issue => [0; 3],
        }
    }

    /// What a direct draw of `n` groups, vertices or indices and `instances` instances runs.
    pub(crate) fn runs(self, kind: Kind, n: u32, instances: u32) -> (u32, u32) {
        match self {
            Cut::Whole | Cut::Clip => (n, instances),
            Cut::One => (n.min(if matches!(kind, Kind::Mesh) { 1 } else { 3 }), instances.min(1)),
            Cut::Issue => (0, instances),
        }
    }
}

impl Groups {
    /// The groups that are left out whole in their phase, as [`Groups::of`] and their names: the
    /// others are the same programs again, cut another way (`crate::drawcounts`).
    pub(crate) fn programs(self) -> (HashMap<u32, u64>, Vec<String>) {
        let kept: Vec<usize> = (0..self.names.len()).filter(|&g| self.cut(g as u64) == Cut::Whole).collect();
        let bits = |had: u64| kept.iter().enumerate().fold(0u64, |bits, (to, &from)| bits | (had >> from & 1) << to);
        let of = self.of.iter().map(|(&k, &had)| (k, bits(had))).filter(|&(_, bits)| bits != 0).collect();
        (of, kept.iter().map(|&g| self.names[g].clone()).collect())
    }

    /// What group `g`'s draws are in its phase ([`Cut::Whole`]: left out).
    fn cut(&self, g: u64) -> Cut {
        let is = |groups: u64| groups >> g & 1 == 1;
        if is(self.issues) {
            Cut::Issue
        } else if is(self.ones) {
            Cut::One
        } else if is(self.clips) {
            Cut::Clip
        } else {
            Cut::Whole
        }
    }

    /// Whether one of the programs `hashes` is in group `g`.
    fn has<'a>(&self, g: u64, hashes: impl Iterator<Item = &'a str>) -> bool {
        hashes.filter_map(key).any(|k| self.of.get(&k).is_some_and(|bits| bits >> g & 1 == 1))
    }
}

/// The first 8 hex digits of `hash`.
pub(crate) fn key(hash: &str) -> Option<u32> {
    hash.get(..8).and_then(|h| u32::from_str_radix(h, 16).ok())
}

/// The groups of the file's `text`, or why it is refused (nothing is left out then).
pub(crate) fn parse(text: &str) -> Result<Groups, String> {
    let mut g = Groups::default();
    for line in text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()) {
        let (name, list) = line.split_once(':').ok_or_else(|| format!("no \":\" in {line:?}"))?;
        if g.names.len() == MOST {
            return Err(format!("more than {MOST} groups"));
        }
        let bit = 1u64 << g.names.len();
        let mut any = false;
        for hash in list.split_whitespace() {
            let key = key(hash).ok_or_else(|| format!("{hash:?} of {name:?} is no program hash"))?;
            *g.of.entry(key).or_default() |= bit;
            any = true;
        }
        if !any {
            return Err(format!("{name:?} lists no program"));
        }
        if name.starts_with("clip ") || name.starts_with("one ") {
            g.clips |= bit;
        }
        if name.starts_with("one ") {
            g.ones |= bit;
        }
        if name.starts_with("issue ") {
            g.issues |= bit;
        }
        if name.starts_with("rest ") {
            g.rests |= bit;
        }
        g.names.push(name.trim().to_owned());
    }
    if g.names.is_empty() {
        return Err("no group".to_owned());
    }
    Ok(g)
}

/// The group that is out `at` seconds in, of `count`, with phases of `period` seconds.
fn out_at(at: f64, period: f64, count: usize) -> Option<usize> {
    let slot = (at / period) as usize;
    (slot % 2 == 1).then(|| slot / 2 % count)
}

/// The group that rests `at` seconds in: the last of `rests` whose own phase this round is over.
fn rest_at(at: f64, period: f64, count: usize, rests: u64) -> Option<usize> {
    let next = (at / period) as usize / 2 % count;
    (0..next).rev().find(|g| rests >> g & 1 == 1)
}

/// What is out now: the group whose phase it is and the one that rests, if any.
#[derive(Clone, Copy)]
struct Now<'g> {
    groups: &'g Groups,
    out: Option<u64>,
    rest: Option<u64>,
}

/// Why a draw or dispatch is not recorded.
#[derive(Debug, PartialEq)]
enum Left {
    /// Its group's phase.
    Out,
    /// Its group rests.
    Rests,
}

impl Now<'_> {
    fn left<'a>(&self, hashes: impl Iterator<Item = &'a str> + Clone) -> Option<Left> {
        let has = |g: Option<u64>| g.is_some_and(|g| self.groups.cut(g) == Cut::Whole && self.groups.has(g, hashes.clone()));
        if has(self.out) {
            Some(Left::Out)
        } else if has(self.rest) {
            Some(Left::Rests)
        } else {
            None
        }
    }

    fn cut<'a>(&self, hashes: impl Iterator<Item = &'a str>) -> Cut {
        self.out.map_or(Cut::Whole, |g| {
            let cut = self.groups.cut(g);
            if cut != Cut::Whole && self.groups.has(g, hashes) { cut } else { Cut::Whole }
        })
    }
}

struct Live {
    groups: Groups,
    start: Instant,
    period: f64,
}

static LIVE: OnceLock<Option<Live>> = OnceLock::new();
/// The title frame the phase was last looked at, the group out since and the one that rests.
static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static OUT: AtomicU64 = AtomicU64::new(NONE);
static REST: AtomicU64 = AtomicU64::new(NONE);
/// Draws and dispatches left out, and frames begun, since the last change.
static LEFT: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Draws and dispatches left out because their group rests, since the last change.
static RESTED: AtomicU64 = AtomicU64::new(0);
/// Since the last change, the dispatches of the group that is out or cut: left out; direct ones cut,
/// and the thread groups they had; indirect ones cut, and their records at most; those that ran as
/// the title made them in a phase that cuts them.
static DISPATCHES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Since the last change, the direct draws by [`Kind`] of the group that is cut ([`Cut`]): how many,
/// and the groups, vertices or indices they had (times their instances).
static DRAWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static WORK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Its indirect draws: mesh, plain, indexed; the records they had at most; those with a count
/// buffer; those an `issue ` or `one ` phase ran as the title made them.
static INDIRECT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Graphics pipelines, root signatures, root views and tables, and root constant writes set in
/// the whole frame, since the last change.
static SETS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The direct draws [`direct`] takes.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Mesh,
    Plain,
    Indexed,
}

/// A graphics pipeline (0), root signature (1), root view or table (2) or run of root constants
/// (3) was set.
#[inline]
pub(crate) fn set(what: usize) {
    if on() {
        SETS[what].fetch_add(1, Relaxed);
    }
}

fn live() -> Option<&'static Live> {
    LIVE.get_or_init(|| {
        let path = std::env::var("LARP_ABLATE").ok().filter(|p| !matches!(p.trim(), "" | "0"))?;
        let groups = match std::fs::read_to_string(path.trim()).map_err(|e| e.to_string()).and_then(|t| parse(&t)) {
            Ok(groups) => groups,
            Err(why) => {
                tracing::warn!(path, why, "LARP_ABLATE refused: nothing is left out");
                return None;
            }
        };
        let period = std::env::var("LARP_ABLATE_PHASES").ok().and_then(|v| v.trim().parse::<f64>().ok());
        let period = period.filter(|t| t.is_finite() && *t > 0.0).unwrap_or(12.0);
        tracing::warn!(period, programs = groups.of.len(), groups = ?groups.names, "LARP_ABLATE: parts of the frame are left out in turn (measuring, wrong picture)");
        Some(Live { groups, start: Instant::now(), period })
    })
    .as_ref()
}

/// Whether the switch is set.
#[inline]
pub(crate) fn on() -> bool {
    live().is_some()
}

/// Whether a draw or dispatch (`compute`) of a pipeline whose programs are `hashes` is left out now.
pub(crate) fn leaves_out<'a>(hashes: impl Iterator<Item = &'a str> + Clone, compute: bool) -> bool {
    let left = phase().and_then(|now| now.left(hashes));
    match left {
        Some(Left::Out) => {
            LEFT.fetch_add(1, Relaxed);
            DISPATCHES[0].fetch_add(u64::from(compute), Relaxed);
        }
        Some(Left::Rests) => {
            RESTED.fetch_add(1, Relaxed);
        }
        None => {}
    }
    left.is_some()
}

/// What becomes now of a draw or dispatch of a pipeline whose programs are `hashes`.
pub(crate) fn cut_now<'a>(hashes: impl Iterator<Item = &'a str>) -> Cut {
    phase().map_or(Cut::Whole, |now| now.cut(hashes))
}

/// [`cut_now`] of a draw that is bound: counted.
pub(crate) fn takes<'a>(hashes: impl Iterator<Item = &'a str>) -> Cut {
    let cut = cut_now(hashes);
    if cut != Cut::Whole {
        LEFT.fetch_add(1, Relaxed);
    }
    cut
}

/// What a direct draw of `n` groups, vertices or indices and `instances` instances runs; counted
/// if it is the group's. An `issue ` one is recorded by [`nothing`], if that can.
pub(crate) fn direct(cut: Cut, kind: Kind, n: u32, instances: u32) -> (u32, u32) {
    if cut != Cut::Whole {
        DRAWS[kind as usize].fetch_add(1, Relaxed);
        WORK[kind as usize].fetch_add(u64::from(n) * u64::from(instances), Relaxed);
    }
    cut.runs(kind, n, instances)
}

/// The thread groups a direct dispatch of `groups` runs; counted if it is the group's. An `issue `
/// one is recorded by [`nothing`], if that can.
pub(crate) fn dispatch(cut: Cut, groups: [u32; 3]) -> [u32; 3] {
    if cut.of_dispatch() != Cut::Whole {
        LEFT.fetch_add(1, Relaxed);
        DISPATCHES[1].fetch_add(1, Relaxed);
        DISPATCHES[2].fetch_add(groups.iter().map(|&n| u64::from(n)).product(), Relaxed);
    }
    cut.groups(groups)
}

/// Counts an indirect dispatch of the group, of `max` records at most, executed `as_made` by the title.
pub(crate) fn dispatch_indirect(cut: Cut, max: u32, as_made: bool) {
    if cut.of_dispatch() == Cut::Whole {
        return;
    }
    LEFT.fetch_add(u64::from(!as_made), Relaxed);
    DISPATCHES[3].fetch_add(1, Relaxed);
    DISPATCHES[4].fetch_add(u64::from(max), Relaxed);
    DISPATCHES[5].fetch_add(u64::from(as_made), Relaxed);
}

/// Counts an indirect draw of the group (PC numbering: 0 draw, 1 indexed, 10 mesh) of `max` records
/// at most, with a count buffer of the title's if `counted`, executed `as_made` by the title.
pub(crate) fn indirect(cut: Cut, kind: u32, max: u32, counted: bool, as_made: bool) {
    if cut == Cut::Whole {
        return;
    }
    INDIRECT[[1, 2, 0][kind.min(2) as usize]].fetch_add(1, Relaxed);
    INDIRECT[3].fetch_add(u64::from(max), Relaxed);
    INDIRECT[4].fetch_add(u64::from(counted), Relaxed);
    INDIRECT[5].fetch_add(u64::from(as_made && cut != Cut::Clip), Relaxed);
}

/// The zeros at the start of [`records`]; behind them the records of one group or triangle.
const ZEROS: u64 = 64 << 10;
/// The records: a mesh draw (or dispatch) of one group, a draw and an indexed draw of one triangle (the kind, the
/// byte, the words).
const ONES: [(u32, u64, &[u32]); 3] = [(10, ZEROS, &[1, 1, 1]), (0, ZEROS + 256, &[3, 1, 0, 0]), (1, ZEROS + 512, &[3, 1, 0, 0, 0])];
const BYTES: u64 = ZEROS + 1024;

/// Where an indirect draw's records are, or its count: a buffer and the byte in it.
pub(crate) type At<'a> = (&'a ID3D12Resource, u64);

/// The records an indirect draw runs in place of the title's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Instead {
    /// [`ZEROS`], and the title's count buffer if it has one.
    Zeros,
    /// The title's, and zeros as the count buffer: more records than there are zeros.
    ZeroCount,
    /// One of [`ONES`], at this byte, if the word this far into the title's record is not 0.
    One { at: u64, count: u64 },
}

fn instead_of(cut: Cut, (kind, stride, max): (u32, u32, u32), counted: bool) -> Option<Instead> {
    match cut {
        Cut::Whole | Cut::Clip => None,
        Cut::Issue if u64::from(stride) * u64::from(max) <= ZEROS => Some(Instead::Zeros),
        Cut::Issue => Some(Instead::ZeroCount),
        Cut::One if max == 1 && !counted => {
            let kind = if kind == 2 { 10 } else { kind };
            let &(_, at, _) = ONES.iter().find(|one| one.0 == kind)?;
            // (a mesh record begins with its groups; a draw's second word is its instances)
            Some(Instead::One { at, count: if kind == 10 { 0 } else { 4 } })
        }
        Cut::One => None,
    }
}

/// The records and count buffer that an indirect draw or dispatch of `layout` (its kind, the bytes between two
/// records, the records at most), whose records are at `args` and their count at `count`, executes
/// now in their place; `None`: those.
///
/// Our buffer is written once, by the CPU before the card sees it, and only read from then on: from
/// the common state, where each submission finds it, it is an indirect argument (and what the
/// prepass's routing reads) without a barrier.
pub(crate) fn instead<'a>(cut: Cut, layout: (u32, u32, u32), args: At<'a>, count: Option<At<'a>>) -> Option<(At<'a>, Option<At<'a>>)> {
    let instead = instead_of(cut, layout, count.is_some())?;
    let ours = records()?;
    Some(match instead {
        Instead::Zeros => ((ours, 0), count),
        Instead::ZeroCount => (args, Some((ours, 0))),
        Instead::One { at, count } => ((ours, at), Some((args.0, args.1 + count))),
    })
}

/// Records a draw (0 plain, 1 indexed, 10 mesh) or dispatch (2) that runs nothing on `list`, which
/// has all of its state: an indirect execution of zeros. `false`: it could not be.
pub(crate) fn nothing(list: &HostList, kind: u32) -> bool {
    let stride = match kind {
        0 => 16,
        1 => 20,
        _ => 12,
    };
    let (Some(zeros), Some(signature)) = (records(), crate::draw::host_signature(kind, stride)) else {
        return false;
    };
    // SAFETY: an open list with everything set; the signature and the buffer live for the run.
    list.noted(crate::emptylists::WORK);
    unsafe { list.list.ExecuteIndirect(&signature, 1, zeros, 0, None, 0) };
    true
}

/// [`ZEROS`] bytes of zeros and [`ONES`], made once; in the card's memory where the CPU maps some
/// of it, as the title's records are.
fn records() -> Option<&'static ID3D12Resource> {
    static MADE: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    MADE.get_or_init(|| {
        let host = crate::host::host()?;
        let pool = crate::hostmem::Pool::Diagnostics;
        let card = host.card_mapped_buffer_as(pool, BYTES, false);
        let on_card = card.is_some();
        let Some((buffer, data)) = card.or_else(|| host.shared_buffer(pool, BYTES)) else {
            tracing::warn!("LARP_ABLATE: no buffer for records of no work: indirect draws run whole in `issue ` and `one ` phases");
            return None;
        };
        // SAFETY: a buffer of this many bytes, mapped whole; the records lie in it.
        unsafe {
            data.write_bytes(0, BYTES as usize);
            for (_, at, words) in ONES {
                data.add(at as usize).cast::<u32>().copy_from_nonoverlapping(words.as_ptr(), words.len());
            }
        }
        crate::host::name(&buffer, || "records of no work (LARP_ABLATE)".into());
        tracing::info!(on_card, "LARP_ABLATE: records of no work made");
        Some(buffer)
    })
    .as_ref()
}

/// The phase's name while the switch is set: the group that is out, else the one at rest, or "all in"
/// (`crate::rr::finite` sorts its counts by it).
pub(crate) fn phase_name() -> Option<&'static str> {
    let Now { groups, out, rest } = phase()?;
    Some(out.or(rest).and_then(|g| groups.names.get(g as usize)).map_or("all in", |n| n.as_str()))
}

/// What is out now, if the switch is set; looked at anew as a frame begins, and the phase that ends
/// then is said.
fn phase() -> Option<Now<'static>> {
    let live = live()?;
    let frame = crate::frame::current();
    if FRAME.load(Relaxed) != frame && FRAME.swap(frame, Relaxed) != frame {
        let at = live.start.elapsed().as_secs_f64();
        let now = out_at(at, live.period, live.groups.names.len()).map_or(NONE, |g| g as u64);
        let rest = rest_at(at, live.period, live.groups.names.len(), live.groups.rests).map_or(NONE, |g| g as u64);
        let was = OUT.swap(now, Relaxed);
        let rested = REST.swap(rest, Relaxed);
        FRAMES.fetch_add(1, Relaxed);
        if was != now {
            let name = |g: u64| live.groups.names.get(g as usize).map_or("all in", |n| n.as_str());
            let (left, frames) = (LEFT.swap(0, Relaxed), FRAMES.swap(0, Relaxed));
            tracing::info!("ablate: phase [{}] at {at:.1} s; before it [{}] left out {left} in {frames} frames", name(now), name(was));
            let a_frame = |n: &AtomicU64| n.swap(0, Relaxed) as f64 / frames.max(1) as f64;
            let [mesh, plain, indexed] = [0, 1, 2].map(|k| (a_frame(&DRAWS[k]), a_frame(&WORK[k])));
            let indirect = INDIRECT.each_ref().map(a_frame);
            tracing::info!(
                "ablate: a frame of [{}]: {:.0} graphics pipelines, {:.0} root signatures, {:.0} root views and tables and {:.0} runs of root constants set; its clipped draws: {:.0} mesh of {:.0} groups, \
                 {:.0} plain of {:.0} vertices, {:.0} indexed of {:.0} indices; indirect: {:.0} mesh, {:.0} plain, {:.0} indexed, of {:.0} records at most, {:.0} with a count buffer, \
                 {:.0} run whole in a phase that cuts them",
                name(was), a_frame(&SETS[0]), a_frame(&SETS[1]), a_frame(&SETS[2]), a_frame(&SETS[3]), mesh.0, mesh.1, plain.0, plain.1, indexed.0, indexed.1,
                indirect[0], indirect[1], indirect[2], indirect[3], indirect[4], indirect[5]
            );
            let [out, direct, groups, indirect, records, whole] = DISPATCHES.each_ref().map(a_frame);
            let at_rest = live.groups.names.get(rested as usize).map_or("nothing", |n| n.as_str());
            tracing::info!(
                "ablate: dispatches a frame of [{}]: {out:.1} left out; cut: {direct:.1} of {groups:.0} thread groups, {indirect:.1} indirect of {records:.0} records at most, {whole:.1} of them run whole; \
                 at rest [{at_rest}]: {:.1} draws and dispatches left out",
                name(was), a_frame(&RESTED)
            );
            crate::statesets::line(name(was), frames.max(1) as f64);
        }
    }
    let some = |g: u64| (g != NONE).then_some(g);
    Some(Now { groups: &live.groups, out: some(OUT.load(Relaxed)), rest: some(REST.load(Relaxed)) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_names_groups_of_programs() {
        let g = parse("# parts\ncars: 3b8e20bfbc47af72 2af15279  # bodies\n\nplants: 64ea0f34 2af15279\n").unwrap();
        assert_eq!(g.names, ["cars", "plants"]);
        assert_eq!((g.of[&0x3b8e20bf], g.of[&0x64ea0f34], g.of[&0x2af15279], g.of.len()), (1, 2, 3, 3));
        assert_eq!(g.clips, 0);
        let g = parse("cars: 3b8e20bf\nclip cars: 3b8e20bf\nclipper: 64ea0f34").unwrap();
        assert_eq!((g.clips, g.ones, g.of[&0x3b8e20bf]), (2, 0, 3));
        let g = parse("one cars: 3b8e20bf\nones: 64ea0f34").unwrap();
        assert_eq!((g.clips, g.ones), (1, 1));
        let g = parse("cars: 3b8e20bf\nissue cars: 3b8e20bf\nissues: 64ea0f34\none cars: 3b8e20bf\nclip cars: 3b8e20bf").unwrap();
        assert_eq!([0, 1, 2, 3, 4].map(|i| g.cut(i)), [Cut::Whole, Cut::Issue, Cut::Whole, Cut::One, Cut::Clip]);
        assert!(g.has(1, ["3b8e20bfbc47af72"].into_iter()) && !g.has(2, ["3b8e20bfbc47af72"].into_iter()));
        assert!(!Cut::Issue.clips() && Cut::One.clips() && Cut::Clip.clips() && !Cut::Whole.clips());
        for bad in ["", "# nothing", "cars 3b8e20bf", "cars:", "cars: 3b8e", "cars: zzzzzzzz"] {
            assert!(parse(bad).is_err(), "{bad:?} was accepted");
        }
        let many = |n: usize| (0..n).map(|i| format!("g{i}: {i:08x}\n")).collect::<String>();
        assert!(parse(&many(MOST)).is_ok() && parse(&many(MOST + 1)).is_err());
    }

    #[test]
    fn every_group_is_out_between_two_phases_with_all_in() {
        let seen: Vec<_> = (0..8).map(|i| out_at(f64::from(i) * 10.0 + 5.0, 10.0, 3)).collect();
        assert_eq!(seen, [None, Some(0), None, Some(1), None, Some(2), None, Some(0)]);
    }

    #[test]
    fn off_leaves_nothing_out() {
        let program = || ["3b8e20bfbc47af72"].into_iter();
        assert!(!on() && !leaves_out(program(), true) && !leaves_out(program(), false) && takes(program()) == Cut::Whole && cut_now(program()) == Cut::Whole);
        assert_eq!(direct(Cut::Whole, Kind::Indexed, 7, 2), (7, 2));
        assert_eq!(instead_of(Cut::Whole, (10, 12, 1), false), None);
        assert_eq!(instead_of(Cut::Whole, (2, 12, 1), false), None);
        assert_eq!(dispatch(Cut::Whole, [7, 2, 3]), [7, 2, 3]);
    }

    #[test]
    fn a_dispatch_runs_what_its_phase_leaves() {
        assert_eq!(Cut::Clip.groups([9, 4, 2]), [9, 4, 2], "no pixels to clip");
        assert_eq!((Cut::One.groups([9, 4, 2]), Cut::One.groups([9, 0, 2])), ([1, 1, 1], [1, 0, 1]), "an empty one stays empty");
        assert_eq!(Cut::Issue.groups([9, 4, 2]), [0; 3]);
        assert_eq!([Cut::Whole, Cut::Clip, Cut::One, Cut::Issue].map(Cut::of_dispatch), [Cut::Whole, Cut::Whole, Cut::One, Cut::Issue]);
        // An indirect one: zeros, or one group if the title's first count is not 0.
        assert_eq!(instead_of(Cut::Issue, (2, 12, 1), false), Some(Instead::Zeros));
        assert_eq!(instead_of(Cut::One, (2, 12, 1), false), Some(Instead::One { at: ZEROS, count: 0 }));
        // One in parts: each part reads zeros; one group cannot be told from none.
        assert_eq!(instead_of(Cut::Issue, (2, 12, crate::indirect::SPLIT), false), Some(Instead::Zeros));
        assert_eq!(instead_of(Cut::One, (2, 12, crate::indirect::SPLIT), false), None);
    }

    #[test]
    fn a_group_at_rest_stays_out_behind_its_phase() {
        let g = parse("cars: 3b8e20bf\nrest draws: 3b8e20bf 64ea0f34\nissue light: 90f66a7c\nfog: 6d7fe774\nrest none: 00000000\nlast: 2af15279").unwrap();
        assert_eq!((g.rests, g.cut(1)), (0b1_0010, Cut::Whole));
        let at = |slot: usize| {
            let at = slot as f64 * 10.0 + 5.0;
            (out_at(at, 10.0, 6), rest_at(at, 10.0, 6, g.rests))
        };
        // all in, cars, all in, rest draws, (draws at rest from here) all in, light, all in, fog,
        // all in, rest none, (nothing at rest) all in, last; the next round begins with all in.
        let seen: Vec<_> = (0..14).map(at).collect();
        assert_eq!(seen[..4], [(None, None), (Some(0), None), (None, None), (Some(1), None)]);
        assert_eq!(seen[4..8], [(None, Some(1)), (Some(2), Some(1)), (None, Some(1)), (Some(3), Some(1))]);
        assert_eq!(seen[8..12], [(None, Some(1)), (Some(4), Some(1)), (None, Some(4)), (Some(5), Some(4))]);
        assert_eq!(seen[12..], [(None, None), (Some(0), None)]);

        let now = |slot: usize| Now { groups: &g, out: at(slot).0.map(|g| g as u64), rest: at(slot).1.map(|g| g as u64) };
        let is = |slot: usize, hash: &str| (now(slot).left([hash].into_iter()), now(slot).cut([hash].into_iter()));
        let (draw, light, fog) = ("64ea0f34bfbc47af", "90f66a7c00000000", "6d7fe77400000000");
        assert_eq!(is(0, draw), (None, Cut::Whole));
        assert_eq!(is(3, draw), (Some(Left::Out), Cut::Whole));
        assert_eq!(is(4, draw), (Some(Left::Rests), Cut::Whole), "between the groups too");
        assert_eq!(is(5, draw), (Some(Left::Rests), Cut::Whole));
        assert_eq!((is(4, light), is(5, light), is(7, light)), ((None, Cut::Whole), (None, Cut::Issue), (None, Cut::Whole)));
        assert_eq!((is(6, fog), is(7, fog)), ((None, Cut::Whole), (Some(Left::Out), Cut::Whole)));
        assert_eq!(is(10, draw), (None, Cut::Whole), "all in again");
    }

    #[test]
    fn a_direct_draw_runs_what_its_phase_leaves() {
        for (cut, mesh, plain) in [(Cut::Clip, (9, 1), (36, 2)), (Cut::One, (1, 1), (3, 1)), (Cut::Issue, (0, 1), (0, 2))] {
            assert_eq!((cut.runs(Kind::Mesh, 9, 1), cut.runs(Kind::Plain, 36, 2)), (mesh, plain), "{cut:?}");
        }
        assert_eq!(Cut::One.runs(Kind::Indexed, 0, 0), (0, 0));
    }

    /// An indirect draw runs zeros in an `issue ` phase, whatever its records and count; in a
    /// `one ` phase one group, only where the title's own count can still say that it has any.
    #[test]
    fn an_indirect_draw_reads_our_record_only_where_that_is_exact() {
        for counted in [false, true] {
            assert_eq!(instead_of(Cut::Clip, (10, 12, 1), counted), None, "clipped: as the title made it");
            assert_eq!(instead_of(Cut::Issue, (10, 12, 1), counted), Some(Instead::Zeros));
            assert_eq!(instead_of(Cut::Issue, (1, 20, 3_276), counted), Some(Instead::Zeros));
            assert_eq!(instead_of(Cut::Issue, (1, 20, 3_277), counted), Some(Instead::ZeroCount), "past the zeros");
            assert_eq!(instead_of(Cut::Issue, (1, u32::MAX, u32::MAX), counted), Some(Instead::ZeroCount));
            assert_eq!(instead_of(Cut::One, (10, 12, 2), counted), None, "several records");
        }
        assert_eq!(instead_of(Cut::One, (10, 12, 1), true), None, "a count of the title's");
        assert_eq!(instead_of(Cut::One, (10, 12, 1), false), Some(Instead::One { at: ZEROS, count: 0 }));
        assert_eq!(instead_of(Cut::One, (0, 16, 1), false), Some(Instead::One { at: ZEROS + 256, count: 4 }));
        assert_eq!(instead_of(Cut::One, (1, 20, 1), false), Some(Instead::One { at: ZEROS + 512, count: 4 }));
        // The records behind the zeros do not lie in each other, and all in the buffer.
        assert!(ONES.windows(2).all(|w| w[0].1 + 4 * w[0].2.len() as u64 <= w[1].1));
        assert!(ONES.iter().all(|one| one.1 >= ZEROS && one.1 + 4 * one.2.len() as u64 <= BYTES));
    }
}
