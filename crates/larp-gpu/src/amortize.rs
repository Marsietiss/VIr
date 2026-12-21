//! `LARP_AMORTIZE` (LARP-120-2, after the design of LARP-120-1 section 5): a
//! listed program of the title runs on every `N`th frame only, so the card
//! does a fraction of its work a frame (R3: temporal amortization). Off by
//! default: with the variable unset, empty or `0` nothing here runs and
//! nothing is counted (the call sites test [`on`] first, one load of an
//! initialised `OnceLock`).
//!
//! * `LARP_AMORTIZE`: presets separated by `,` or `;`: `fog`, `gi`, `world`
//!   (the part of `gi` that shades the light cache kept in the world, so
//!   nothing laid out by screen pixel gets old) at `N` = 2, and
//!   `cloudshadow` at `N` = 3 (the title draws one half of that map's
//!   checkerboard a frame, so an even rate would only ever draw the same
//!   half); or groups `N:<hash16>+<hash16>+...` (`|` also separates; `N`
//!   1..=4; 1 is the positive control: the group is observed and never
//!   skipped) separated by `;`. A group that does not parse is refused whole
//!   with one warning. A program two presets list goes by the first.
//! * `LARP_AMORTIZE_PHASES=<seconds>`: alternate off / on every so many
//!   seconds, the first phase off (counted from the first listed program
//!   the title binds), each change logged, so one launch gives A-B-A-B.
//!
//! Schedule (design 5.1): the program at list position `i` of a group with
//! rate `N`, on its `k`th occurrence in a frame `f`, runs iff
//! `(i + k + f) mod N == 0`, else its dispatch is not recorded at all (the
//! same place `LARP_SKIP_PIPELINES` returns from, before any binding).
//!
//! Refusals, never silent: a listed program runs (and is counted by reason)
//! when a query of the title is open on the list (LD-A21), on its first
//! sighting (warm-up: its outputs are recorded then), for the rest of the
//! run once something read one of its outputs back (a texture to buffer
//! copy, or a copy of a buffer it stored into to memory the CPU can see:
//! LD-A2 / LD-A3; a copy of an output to memory the GPU alone owns, or to
//! another texture, makes the copy an output of the program too), and for
//! the rest of the run when its outputs are not fully seen (it stores
//! through raw addresses, a view it names or picks is not there, or it can
//! store and no output was found: the program is refused, never skipped).
//! Every candidate ends in exactly one counter; `unaccounted` is the
//! difference and must be 0.
//!
//! Contract map (title-visible effect): a skipped dispatch leaves its
//! outputs holding the previous frame's bytes (LD-A1, broken on purpose and
//! only for GPU consumers); no list, fence, barrier or submission changes
//! (GX-A1..A5, A21..A25 kept). CPU reads of GPU-written memory through a
//! mapping are NOT OBSERVED (MEM-A26). A program that stores into a view it
//! reaches by an index the bind cannot evaluate (read from memory, computed,
//! fetched per lane; `pipeline::stores_by_picked_view`) is refused whatever
//! else it stores to: its outputs are never taken as seen. One that only reads
//! so is not. The log says once for each refused program why.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What the variable's absence means: off.
pub(crate) const DEFAULT_SPEC: &str = "";

/// Most outputs kept per program; one more and the program is refused
/// (its outputs are no longer fully seen).
const MAX_OUTPUTS: usize = 64;

pub(crate) const FOG: &[&str] = &[
    "9c15f00bc28065f6", // CS_GatherRaymarchedLocalLightsClassified0
    "dafaedf3b3cf3c09", // CS_GatherRaymarchedLocalLightsClassified1
    "ab8bd5a9904baf76", // CS_GatherRaymarchedLocalLightsClassified2
    "20ab5ea44cad8dca", // CS_GatherRaymarchedLocalLightsClassified3
    "7398df71d31fc190", // CS_GatherRaymarchedLocalLightsClassified4
    "4c97c2ac777ebc3c", // CS_GatherRaymarchedLocalLightsClassified5
    "0d6e8ac93ccea91b", // CS_GatherRaymarchedLocalLightsClassified6
    "962a7cfc5520cf4f", // CS_GatherRaymarchedLocalLightsClassified7
    "2dc1a06791036e46", // CS_GatherRaymarchedLocalLightsClassified8
    "8d0899ce5fcf72a7", // CS_GatherRaymarchedLocalLightsClassified9
    "4a88a9732b2f30c4", // CS_GatherRaymarchedLocalLightsClassified10
    "2d1a812e23c2b70f", // CS_GatherRaymarchedLocalLightsClassified11
    "782e8e19cfa21ce1", // CS_GatherRaymarchedLocalLightsClassified12
    "06796b9a23b4a7b1", // CS_GatherRaymarchedLocalLightsClassified13
    "a9983f75e1e974a1", // CS_GatherRaymarchedLocalLightsClassified14
    "4c9cd93d98b9347f", // CS_GatherRaymarchedLocalLightsClassified15
    "6697dff15287e544", // CS_GatherRaymarchedLocalLightsClassified16
    "d1934235b4c1a802", // CS_GatherRaymarchedLocalLightsClassified17
    "b461734931c923ed", // CS_GatherRaymarchedLocalLightsClassified18
    "5b919f378a79b1a1", // CS_GatherRaymarchedLocalLightsClassified19
    "7a071f906f98311b", // CS_GatherRaymarchedLocalLightsClassified20
    "542917a7b1af4dcd", // CS_GatherRaymarchedLocalLightsClassified21
    "5e197ce95da2d6ad", // CS_GatherRaymarchedLocalLightsClassified22
    "e510f34f4e2abadb", // CS_GatherRaymarchedLocalLightsClassified23
    "e71c92f2a86c8760", // CS_GatherRaymarchedLocalLightsClassified24
    "fb251bdc3c450bd3", // CS_GatherRaymarchedLocalLightsClassified25
    "b90ad53ea8b086b0", // CS_GatherRaymarchedLocalLightsClassified26
    "c5c4a7e31b5aa399", // CS_GatherRaymarchedLocalLightsClassified27
    "13f18b271bfdaca6", // CS_GatherRaymarchedLocalLightsClassified28
    "4fed4bf6248dbea2", // CS_GatherRaymarchedLocalLightsClassified29
    "1ac5f63486c4698b", // CS_GatherRaymarchedLocalLightsClassified30
    "95233550c259a69e", // CS_GatherRaymarchedLocalLightsClassified31
    "c7feccae4e01e454", // CS_Gather_Classified_0
    "bc6ca78d5425c179", // CS_Gather_Classified_1
    "8bbcbda6008eaa37", // CS_Gather_Classified_2
    "915ed81ea580a276", // CS_Gather_Classified_3
    "7c1419b5888b6d38", // CS_Gather_Classified_4
    "2862e80ae0bfbd1f", // CS_Gather_Classified_5
    "df3aef23e6df0b24", // CS_Gather_Classified_6
    "90f66a7ce8cd6085", // CS_Gather_Classified_7
    "0184869d6e47e5fa", // CS_Gather_Classified_8
    "bba90b2f0ff2eada", // CS_Gather_Classified_9
    "ce30cb330ef34306", // CS_Gather_Classified_10
    "919bafe017d59512", // CS_Gather_Classified_11
    "b4939788e50c1ed7", // CS_Gather_Classified_12
    "9c6637ef8c1f1d96", // CS_Gather_Classified_13
    "b3077d23eaff71b8", // CS_Gather_Classified_14
    "037ba4fa5aecbf89", // CS_Gather_Classified_15
    "84eafa50504bc9ef", // CS_Gather_Classified_16
    "8a7b68076089f7a8", // CS_Gather_Classified_17
    "776d835da5ffa646", // CS_Gather_Classified_18
    "87df99711607dd60", // CS_Gather_Classified_19
    "85f8e9aba7fde2a6", // CS_Gather_Classified_20
    "db18772fff8e2c62", // CS_Gather_Classified_21
    "481d8caa494c661c", // CS_Gather_Classified_22
    "a76402b7158613cf", // CS_Gather_Classified_23
    "dd1a1a8167ae636e", // CS_Gather_Classified_24
    "26cf79a814c4a7c8", // CS_Gather_Classified_25
    "e5008781a83e9e6d", // CS_Gather_Classified_26
    "5d31643ffcd84085", // CS_Gather_Classified_27
    "c33149466b5352ed", // CS_Gather_Classified_28
    "756fa3f4e4b4e935", // CS_Gather_Classified_29
    "ede59e0c382bd4d9", // CS_Gather_Classified_30
    "0a4eca09cad151c0", // CS_Gather_Classified_31
];

pub(crate) const GI: &[&str] = &[
    "280ca1bc1c661b09", // CS_FinalGather_0_0_0_0
    "4ffbe3ba14ce55f2", // CS_FinalGather_0_0_0_1
    "6f2179fb967ad15a", // CS_FinalGather_0_0_1_0
    "6a6ba6d64dfab671", // CS_FinalGather_0_0_1_1
    "50d8d611c254e5ed", // CS_FinalGather_0_1_0_0
    "d0e2a82c01b3fdf1", // CS_FinalGather_0_1_0_1
    "2dc364df5d3278b8", // CS_FinalGather_0_1_1_0
    "d19c3febe49c9d35", // CS_FinalGather_0_1_1_1
    "fbfcd5cf080a1ed0", // CS_FinalGather_1_0_0_0
    "dcfecfae48dceed5", // CS_FinalGather_1_0_0_1
    "6f6258015564a908", // CS_FinalGather_1_0_1_0
    "743d27046a4314fb", // CS_FinalGather_1_0_1_1
    "1990de5f0da40d2e", // CS_FinalGather_1_1_0_0
    "c940b98b5601d7a8", // CS_FinalGather_1_1_0_1
    "940c2635dc1312f4", // CS_FinalGather_1_1_1_0
    "20b29129b7ef19a1", // CS_FinalGather_1_1_1_1
    "2fe078146e7045ff", // CS_Primary_Shade
    "ba8d7e9186d13c60", // CS_Primary_ShadeVerify
    "a53a7977fe762268", // CS_IrradianceCache_Shade
    "be14e72d86362031", // CS_IrradianceCache_ShadeSecondary
    "5a51983c7d66607b", // CS_IrradianceCache_ShadeVerify
];

/// The part of [`GI`] whose results lie in the world, not on the screen.
pub(crate) const WORLD: &[&str] = &[
    "2fe078146e7045ff", // CS_Primary_Shade
    "ba8d7e9186d13c60", // CS_Primary_ShadeVerify
    "a53a7977fe762268", // CS_IrradianceCache_Shade
    "be14e72d86362031", // CS_IrradianceCache_ShadeSecondary
    "5a51983c7d66607b", // CS_IrradianceCache_ShadeVerify
];

/// The clouds' shadow on the ground: half a checkerboard a frame.
pub(crate) const CLOUD_SHADOW: &[&str] = &[
    "ef05293f6107fc99", // CS_DensityShadowMapCheckerboard
];

/// Odd, see the top of the file.
const CLOUD_SHADOW_RATE: u32 = 3;

/// The presets: name, rate, programs.
const PRESETS: &[(&str, u32, &[&str])] = &[("fog", 2, FOG), ("gi", 2, GI), ("world", 2, WORLD), ("cloudshadow", CLOUD_SHADOW_RATE, CLOUD_SHADOW)];

/// Memory or a texture a listed program stores into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Out {
    /// Title memory `[start, end)`.
    Range(u64, u64),
    /// A texture by the title's resource.
    Texture(usize),
}

impl Out {
    fn meets(&self, other: &Out) -> bool {
        match (self, other) {
            (Out::Range(a, b), Out::Range(c, d)) => a < d && c < b,
            (Out::Texture(a), Out::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// What a program may store into, as the call site found it.
pub(crate) struct Seen {
    pub outs: Vec<Out>,
    /// Whether `outs` is all of it (false: the program is refused).
    pub complete: bool,
}

/// A group: programs in list order and the rate they run at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub name: String,
    pub n: u32,
    pub hashes: Vec<String>,
}

fn is_hash(text: &str) -> bool {
    text.len() == 16 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses the variable. Returns the groups (none: off) and one warning per
/// part refused. An unset, empty or `0` value is off without a warning.
pub(crate) fn parse(spec: &str) -> (Vec<Group>, Vec<String>) {
    let spec = spec.trim();
    let (mut groups, mut warnings) = (Vec::new(), Vec::new());
    if spec.is_empty() || spec == "0" {
        return (groups, warnings);
    }
    for part in spec.split(';').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((rate, list)) = part.split_once(':') {
            let n = match rate.trim().parse::<u32>() {
                Ok(n @ 1..=4) => n,
                _ => {
                    warnings.push(format!("LARP_AMORTIZE: the rate in {part:?} is not 1..=4, the group is refused"));
                    continue;
                }
            };
            let hashes: Vec<String> = list.split(['|', '+']).map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
            if hashes.is_empty() || !hashes.iter().all(|h| is_hash(h)) {
                warnings.push(format!("LARP_AMORTIZE: {part:?} needs 16-digit shader hashes joined by + or |, the group is refused"));
                continue;
            }
            groups.push(Group { name: format!("{n}:{}", hashes[0]), n, hashes });
        } else {
            for preset in part.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let Some(&(name, n, hashes)) = PRESETS.iter().find(|p| p.0 == preset) else {
                    warnings.push(format!("LARP_AMORTIZE: {preset:?} is no preset (fog, gi, world, cloudshadow), refused"));
                    continue;
                };
                groups.push(Group { name: name.to_owned(), n, hashes: hashes.iter().map(|h| (*h).to_owned()).collect() });
            }
        }
    }
    (groups, warnings)
}

/// Whether the phase is on `elapsed` seconds in: the first period is off.
/// `None` period: always on.
pub(crate) fn phase_at(elapsed: f64, period: Option<f64>) -> bool {
    match period {
        Some(t) if t > 0.0 => (elapsed / t) as u64 % 2 == 1,
        _ => true,
    }
}

/// Why a listed program ran although its turn to be skipped may have come.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Refusal {
    /// A query of the title was open on the list.
    Query,
    /// Something read its outputs back.
    ReadBack,
    /// First sighting: its outputs are recorded.
    WarmUp,
    /// Its outputs are not fully seen (or more than are kept).
    Unseen,
}

/// What [`Core::decide`] says of one dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Verdict {
    NotListed,
    Run,
    Skip,
    Refused(Refusal),
}

/// Counters of one group since the last report.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    pub candidates: u64,
    pub run: u64,
    pub skipped: u64,
    pub read_back: u64,
    pub warm_up: u64,
    pub query: u64,
    pub unseen: u64,
}

impl Counts {
    /// Candidates no counter holds: must be 0.
    pub fn unaccounted(&self) -> i64 {
        self.candidates as i64 - (self.run + self.skipped + self.read_back + self.warm_up + self.query + self.unseen) as i64
    }
}

/// The schedule, the refusals and their counters; no clock, no environment.
pub(crate) struct Core {
    pub groups: Vec<Group>,
    by_hash: HashMap<String, (usize, usize)>,
    frame: u64,
    seen_in_frame: HashMap<(usize, usize), u32>,
    known: HashSet<String>,
    outputs: HashMap<String, Vec<Out>>,
    refused: HashSet<String>,
    /// Programs whose outputs are not fully seen.
    unseen: HashSet<String>,
    pub counts: Vec<Counts>,
    /// Test only: a planted path that returns without counting.
    #[cfg(test)]
    pub leak: bool,
}

impl Core {
    pub fn new(groups: Vec<Group>) -> Core {
        let mut by_hash = HashMap::new();
        for (g, group) in groups.iter().enumerate() {
            for (i, hash) in group.hashes.iter().enumerate() {
                by_hash.entry(hash.clone()).or_insert((g, i));
            }
        }
        let counts = vec![Counts::default(); groups.len()];
        Core {
            groups,
            by_hash,
            frame: 0,
            seen_in_frame: HashMap::new(),
            known: HashSet::new(),
            outputs: HashMap::new(),
            refused: HashSet::new(),
            unseen: HashSet::new(),
            counts,
            #[cfg(test)]
            leak: false,
        }
    }

    /// The listed program among a pipeline's shaders: its hash.
    fn listed<'a, 'b>(&'a self, hashes: impl IntoIterator<Item = &'b str>) -> Option<(&'b str, usize, usize)> {
        hashes.into_iter().find_map(|h| self.by_hash.get(h).map(|&(g, i)| (h, g, i)))
    }

    /// Records what was seen of the outputs of `hash` (deduplicated); more
    /// than are kept, or not complete, and the program is refused from now on.
    fn record(&mut self, hash: &str, seen: Seen) {
        let mine = self.outputs.entry(hash.to_owned()).or_default();
        let mut room = true;
        for out in seen.outs {
            if mine.contains(&out) {
                continue;
            }
            if mine.len() < MAX_OUTPUTS {
                mine.push(out);
            } else {
                room = false;
            }
        }
        if !room {
            tracing::info!("amortize: {hash} is never skipped: more than {MAX_OUTPUTS} outputs");
        }
        if !seen.complete || !room {
            self.unseen.insert(hash.to_owned());
        }
    }

    /// One dispatch (or draw) of a pipeline whose shaders are `hashes`, in
    /// title frame `frame`. `phase_on`: the phase of `LARP_AMORTIZE_PHASES`
    /// (true when there are none). `query_open`: a query of the title is
    /// open on the list. `outputs` names what the program stores into,
    /// called when the program is not skipped (the first sighting, and
    /// every run, to follow the views it is given).
    pub fn decide<'a>(
        &mut self,
        frame: u64,
        phase_on: bool,
        query_open: bool,
        hashes: impl IntoIterator<Item = &'a str>,
        outputs: &mut dyn FnMut() -> Seen,
    ) -> Verdict {
        let Some((hash, g, i)) = self.listed(hashes) else {
            return Verdict::NotListed;
        };
        self.counts[g].candidates += 1;
        #[cfg(test)]
        if self.leak {
            return Verdict::Run;
        }
        if frame != self.frame {
            self.seen_in_frame.clear();
            self.frame = frame;
        }
        let k = {
            let seen = self.seen_in_frame.entry((g, i)).or_insert(0);
            *seen += 1;
            *seen - 1
        };
        let first = !self.known.contains(hash);
        let n = u64::from(self.groups[g].n);
        let due = (i as u64 + u64::from(k) + frame) % n == 0;
        if query_open {
            self.counts[g].query += 1;
            return Verdict::Refused(Refusal::Query);
        }
        if self.refused.contains(hash) {
            self.counts[g].read_back += 1;
            return Verdict::Refused(Refusal::ReadBack);
        }
        if first {
            self.known.insert(hash.to_owned());
            let seen = outputs();
            self.record(hash, seen);
            self.counts[g].warm_up += 1;
            return Verdict::Refused(Refusal::WarmUp);
        }
        if self.unseen.contains(hash) {
            self.counts[g].unseen += 1;
            return Verdict::Refused(Refusal::Unseen);
        }
        if !phase_on || due {
            let seen = outputs();
            self.record(hash, seen);
            self.counts[g].run += 1;
            return Verdict::Run;
        }
        self.counts[g].skipped += 1;
        Verdict::Skip
    }

    /// Something reads `out` (a texture read back, or memory copied to
    /// where the CPU can see it): the listed programs known to store there
    /// run from now on. Returns the hashes refused by this call.
    pub fn read_back(&mut self, out: Out) -> Vec<String> {
        let mut newly = Vec::new();
        for (hash, outs) in &self.outputs {
            if outs.iter().any(|o| o.meets(&out)) && !self.refused.contains(hash) {
                newly.push(hash.clone());
            }
        }
        newly.sort();
        for hash in &newly {
            self.refused.insert(hash.clone());
        }
        newly
    }

    /// Something copies `from` into `to`, memory the GPU alone owns or
    /// another texture: the listed programs known to store into `from`
    /// store into `to` as well (the copy is one of their outputs).
    pub fn derive(&mut self, from: Out, to: Out) {
        let hit: Vec<String> = self.outputs.iter().filter(|(_, o)| o.iter().any(|o| o.meets(&from))).map(|(h, _)| h.clone()).collect();
        for hash in hit {
            self.record(&hash, Seen { outs: vec![to], complete: true });
        }
    }

    /// Outputs recorded for `hash` (log line).
    pub fn outputs_of(&self, hash: &str) -> usize {
        self.outputs.get(hash).map_or(0, Vec::len)
    }

    /// Takes the window's counters.
    pub fn take_counts(&mut self) -> Vec<Counts> {
        let taken = self.counts.clone();
        self.counts.iter_mut().for_each(|c| *c = Counts::default());
        taken
    }
}

/// The process's switch state.
struct Live {
    spec: String,
    core: Core,
    period: Option<f64>,
    /// Set at the first listed program the title binds.
    started: Option<Instant>,
    last_phase: Option<bool>,
    changes: u32,
}

static LIVE: OnceLock<Option<Mutex<Live>>> = OnceLock::new();

/// Mutexes taken since the start (test only: an off switch takes none).
#[cfg(test)]
pub(crate) static TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The state from the values of the two variables; `None`: off. Warnings
/// go to the log, one per refused part.
fn init_from(spec: Option<&str>, phases: Option<&str>) -> Option<Mutex<Live>> {
    let spec = spec.unwrap_or(DEFAULT_SPEC);
    let (groups, warnings) = parse(spec);
    for w in &warnings {
        tracing::warn!("{w}");
    }
    if groups.is_empty() {
        return None;
    }
    let period = phases.and_then(|p| p.trim().parse::<f64>().ok()).filter(|t| *t > 0.0);
    if phases.is_some_and(|p| !p.trim().is_empty()) && period.is_none() {
        tracing::warn!("LARP_AMORTIZE_PHASES: expects a number of seconds above 0, always on");
    }
    tracing::info!(
        spec,
        groups = ?groups.iter().map(|g| format!("{} (rate {}, {} programs)", g.name, g.n, g.hashes.len())).collect::<Vec<_>>(),
        phases = ?period,
        "LARP_AMORTIZE: on"
    );
    Some(Mutex::new(Live { spec: spec.trim().to_owned(), core: Core::new(groups), period, started: None, last_phase: None, changes: 0 }))
}

fn live() -> &'static Option<Mutex<Live>> {
    LIVE.get_or_init(|| {
        let spec = std::env::var("LARP_AMORTIZE").ok();
        let phases = std::env::var("LARP_AMORTIZE_PHASES").ok();
        init_from(spec.as_deref(), phases.as_deref())
    })
}

/// Whether `LARP_AMORTIZE` is set to something (one load once initialised).
#[inline(always)]
pub(crate) fn on() -> bool {
    live().is_some()
}

/// Whether a program of this hash is in a group of the switch.
pub(crate) fn lists(hash: &str) -> bool {
    live().as_ref().is_some_and(|live| live.lock().unwrap_or_else(|e| e.into_inner()).core.by_hash.contains_key(hash))
}

/// A dispatch or draw of a pipeline whose shaders are `hashes`: whether it
/// is not to be recorded at all this frame. False at once when off.
pub(crate) fn skip<'a>(
    hashes: impl IntoIterator<Item = &'a str>,
    query_open: bool,
    outputs: &mut dyn FnMut() -> Seen,
) -> bool {
    let Some(live) = live() else {
        return false;
    };
    #[cfg(test)]
    TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut live = live.lock().unwrap_or_else(|e| e.into_inner());
    let live = &mut *live;
    let hashes: Vec<&str> = hashes.into_iter().collect();
    if !hashes.iter().any(|h| live.core.by_hash.contains_key(*h)) {
        return false;
    }
    // The phase clock starts at the first listed program the title binds.
    let started = *live.started.get_or_insert_with(Instant::now);
    let elapsed = started.elapsed().as_secs_f64();
    let phase_on = phase_at(elapsed, live.period);
    if live.period.is_some() && live.last_phase != Some(phase_on) {
        live.last_phase = Some(phase_on);
        live.changes += 1;
        tracing::info!("amortize: phase {} at {elapsed:.1} s", if phase_on { "on" } else { "off" });
    }
    live.core.decide(crate::frame::current(), phase_on, query_open, hashes.iter().copied(), outputs) == Verdict::Skip
}

/// Something of the title reads `out` back: refuses the listed programs
/// known to store there, for the rest of the run (logged once per program).
pub(crate) fn read_back(out: Out) {
    let Some(live) = live() else {
        return;
    };
    let mut live = live.lock().unwrap_or_else(|e| e.into_inner());
    for hash in live.core.read_back(out) {
        tracing::warn!(hash, "LARP_AMORTIZE: a read back of the outputs of this program; it runs every frame from now on");
    }
}

/// A copy of `from` into `to`, memory the GPU alone owns or another texture
/// (not a read back): `to` becomes an output of the programs that store
/// into `from`.
pub(crate) fn derive(from: Out, to: Out) {
    let Some(live) = live() else {
        return;
    };
    live.lock().unwrap_or_else(|e| e.into_inner()).core.derive(from, to);
}

/// The card's time of the listed programs, summed while the card report
/// walks its kinds (all of them, before its cut to the heaviest forty).
pub(crate) struct CardMs {
    hashes: Vec<Vec<String>>,
    ms: Vec<f64>,
}

/// None when off.
pub(crate) fn card_ms() -> Option<CardMs> {
    let live = live().as_ref()?;
    let live = live.lock().unwrap_or_else(|e| e.into_inner());
    let hashes: Vec<Vec<String>> = live.core.groups.iter().map(|g| g.hashes.clone()).collect();
    Some(CardMs { ms: vec![0.0; hashes.len()], hashes })
}

impl CardMs {
    /// A kind of the card report: its name holds its programs' hashes.
    pub fn add(&mut self, name: &str, ms: f64) {
        for (g, hashes) in self.hashes.iter().enumerate() {
            if hashes.iter().any(|h| name.contains(h.as_str())) {
                self.ms[g] += ms;
                return;
            }
        }
    }
}

/// The report lines of the window, one per group (`card`: with the card's
/// time, absent when `LARP_CARD_TIMES` is off).
pub(crate) fn report(card: Option<&CardMs>) {
    let Some(live) = live() else {
        return;
    };
    let mut live = live.lock().unwrap_or_else(|e| e.into_inner());
    let live = &mut *live;
    let counts = live.core.take_counts();
    let phase = match (live.period, live.last_phase) {
        (None, _) => "always on".to_owned(),
        (Some(_), Some(true)) => "on".to_owned(),
        (Some(_), Some(false)) => "off".to_owned(),
        (Some(_), None) => "not started".to_owned(),
    };
    let changes = std::mem::take(&mut live.changes);
    for (g, c) in counts.iter().enumerate() {
        let group = &live.core.groups[g];
        let ms = match card {
            Some(card) => format!("{:.3}", card.ms[g]),
            None => "not measured (LARP_CARD_TIMES off)".to_owned(),
        };
        let outputs: usize = group.hashes.iter().map(|h| live.core.outputs_of(h)).sum();
        let stated = if c.candidates == 0 {
            "NOT OBSERVED (no listed program bound)".to_owned()
        } else {
            format!(
                "candidates {} = run {} + skipped {} + refused (read back {}, warm-up {}, query open {}, outputs not fully seen {}) + unaccounted {}",
                c.candidates, c.run, c.skipped, c.read_back, c.warm_up, c.query, c.unseen, c.unaccounted()
            )
        };
        tracing::info!(
            "amortize (LARP_AMORTIZE {}, group {} rate {}, phase {phase}{}): group card ms a frame {ms} (all its kinds, not only the forty); {stated}; outputs recorded {outputs}",
            live.spec,
            group.name,
            group.n,
            if changes > 0 { format!(", {changes} change(s) in this window") } else { String::new() },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(n: u32) -> String {
        format!("{n:016x}")
    }

    fn group(n: u32, count: u32) -> Group {
        Group { name: "t".into(), n, hashes: (0..count).map(h).collect() }
    }

    fn seen(outs: Vec<Out>) -> Seen {
        Seen { outs, complete: true }
    }

    fn no_outputs() -> Seen {
        seen(Vec::new())
    }

    /// t1: refusals of the parser; returns the first refusal missed.
    fn parser_check(parse: fn(&str) -> (Vec<Group>, Vec<String>)) -> Result<(), String> {
        for bad in ["2:0123456789abcde", "0:0123456789abcdef", "5:0123456789abcdef", "bogus", "2:", "2:xyzxyzxyzxyzxyzx", "2:0123456789abcdef|short"] {
            let (groups, warnings) = parse(bad);
            if !groups.is_empty() {
                return Err(format!("{bad:?} was accepted"));
            }
            if warnings.len() != 1 {
                return Err(format!("{bad:?} gave {} warnings, not one", warnings.len()));
            }
        }
        Ok(())
    }

    #[test]
    fn t1_the_parser_refuses_what_it_should_and_accepts_the_rest() {
        parser_check(parse).unwrap();
        // must fail: a parser that takes 15 digits, N=0 and N=5.
        fn lax(spec: &str) -> (Vec<Group>, Vec<String>) {
            if let Some((rate, list)) = spec.split_once(':')
                && rate.parse::<u32>().is_ok()
            {
                let hashes: Vec<String> = list.split('|').map(str::to_owned).filter(|h| !h.is_empty()).collect();
                if !hashes.is_empty() {
                    return (vec![Group { name: "lax".into(), n: rate.parse().unwrap(), hashes }], vec![]);
                }
            }
            parse(spec)
        }
        assert!(parser_check(lax).is_err(), "the planted lax parser was not caught");
        // accepted
        assert_eq!(parse("fog").0.len(), 1);
        assert_eq!(parse("fog").0[0].hashes.len(), 64);
        assert_eq!(parse("gi").0[0].hashes.len(), 21);
        assert_eq!(parse("fog,gi").0.len(), 2);
        let (g, w) = parse("1:0123456789abcdef|FEDCBA9876543210;3:0000000000000001");
        assert!(w.is_empty());
        assert_eq!((g[0].n, g[0].hashes.len(), g[1].n), (1, 2, 3));
        assert_eq!(g[0].hashes[1], "fedcba9876543210");
        assert!(parse("").0.is_empty() && parse("0").0.is_empty() && parse("  ").1.is_empty());
        // the presets hold distinct, well-formed hashes
        for list in [FOG, GI, WORLD, CLOUD_SHADOW] {
            assert!(list.iter().all(|h| is_hash(h)));
            assert_eq!(list.iter().collect::<HashSet<_>>().len(), list.len());
        }
        assert!(FOG.iter().all(|h| !GI.contains(h)));
        assert!(WORLD.iter().all(|h| GI.contains(h)));
        // `+` separates as `|` does; the new presets and their rates
        assert_eq!(parse("2:0123456789abcdef+FEDCBA9876543210").0[0].hashes, parse("2:0123456789abcdef|FEDCBA9876543210").0[0].hashes);
        let (g, w) = parse("fog;world;cloudshadow");
        assert!(w.is_empty());
        assert_eq!(g.iter().map(|g| (g.name.as_str(), g.n, g.hashes.len())).collect::<Vec<_>>(), [("fog", 2, 64), ("world", 2, 5), ("cloudshadow", 3, 1)]);
        // one warning each, the rest still taken
        let (g, w) = parse("fog,nonsense;2:short");
        assert_eq!((g.len(), w.len()), (1, 2));
    }

    /// A program that draws the half `frame % 2` of its map: how often each
    /// half was drawn in 600 frames at rate `n`.
    fn halves(n: u32) -> [u32; 2] {
        let mut core = Core::new(vec![group(n, 1)]);
        core.decide(0, true, false, [h(0).as_str()], &mut no_outputs);
        let mut drawn = [0; 2];
        for f in 1..=600u64 {
            if core.decide(f, true, false, [h(0).as_str()], &mut no_outputs) == Verdict::Run {
                drawn[(f % 2) as usize] += 1;
            }
        }
        drawn
    }

    #[test]
    fn a_checkerboard_needs_an_odd_rate() {
        assert_eq!(halves(CLOUD_SHADOW_RATE), [100, 100]);
        // the planted even rate draws one half only
        assert!(halves(2).contains(&0));
    }

    /// Frames of the synthetic title: group of 64, `present` positions a
    /// frame drawn by a fixed generator; returns per-position (appeared,
    /// ran) and per-frame (present, ran).
    fn run_schedule(frames: u64, mut pick: impl FnMut(u64) -> Vec<u32>, mut verdict: impl FnMut(&mut Core, u64, &str) -> Verdict) -> (Vec<(u64, u64)>, Vec<(usize, usize)>) {
        let mut core = Core::new(vec![group(2, 64)]);
        // warm every program once so the schedule alone is measured
        for p in 0..64 {
            core.decide(0, true, false, [h(p).as_str()], &mut no_outputs);
        }
        let mut per = vec![(0u64, 0u64); 64];
        let mut per_frame = Vec::new();
        for f in 1..=frames {
            let present = pick(f);
            let mut ran = 0;
            for &p in &present {
                per[p as usize].0 += 1;
                if verdict(&mut core, f, &h(p)) != Verdict::Skip {
                    per[p as usize].1 += 1;
                    ran += 1;
                }
            }
            per_frame.push((present.len(), ran));
        }
        (per, per_frame)
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// The workloads the title has: a class is bound in a frame with a
    /// weight of its own (about seven a frame), and the parities of the
    /// classes bound in one frame are mixed (3 or 4 of each).
    fn balanced(frame: u64, seed: &mut u64) -> Vec<u32> {
        let _ = frame;
        let mut present = Vec::new();
        for parity in 0..2u32 {
            let want = 3 + (lcg(seed) % 2) as usize;
            while present.iter().filter(|p| **p % 2 == parity).count() < want {
                let p = (lcg(seed) % 32) as u32 * 2 + parity;
                if !present.contains(&p) {
                    present.push(p);
                }
            }
        }
        present
    }

    fn schedule_check(per: &[(u64, u64)], per_frame: &[(usize, usize)]) -> Result<(), String> {
        let (appeared, ran): (u64, u64) = per.iter().fold((0, 0), |a, p| (a.0 + p.0, a.1 + p.1));
        let share = ran as f64 / appeared as f64;
        if !(0.48..=0.52).contains(&share) {
            return Err(format!("programs ran {:.1}% of the frames they appeared in", share * 100.0));
        }
        for (present, ran) in per_frame {
            let bound = present.div_ceil(2) + 1;
            if *ran > bound {
                return Err(format!("a frame ran {ran} of {present}, bound {bound}"));
            }
        }
        Ok(())
    }

    #[test]
    fn t2_the_schedule_runs_half_of_each_program_and_half_of_each_frame() {
        let mut seed = 7;
        let (per, per_frame) = run_schedule(1000, |f| balanced(f, &mut seed), |core, f, hash| core.decide(f, true, false, [hash], &mut no_outputs));
        schedule_check(&per, &per_frame).unwrap();
        // every program that appears runs about half of its frames; one that
        // appears in every frame runs exactly every other
        let (per, _) = run_schedule(1000, |_| vec![3, 4, 10], |core, f, hash| core.decide(f, true, false, [hash], &mut no_outputs));
        for p in [3, 4, 10] {
            assert_eq!(per[p], (1000, 500), "position {p}");
        }
        // must fail: a schedule that ignores i (all on the same frames)
        let mut seed = 7;
        let (per, per_frame) = run_schedule(
            1000,
            |f| balanced(f, &mut seed),
            |core, f, hash| {
                let v = core.decide(f, true, false, [hash], &mut no_outputs);
                // the planted schedule: run iff the frame is even, whatever the program
                match v {
                    Verdict::Skip | Verdict::Run if f % 2 == 0 => Verdict::Run,
                    Verdict::Skip | Verdict::Run => Verdict::Skip,
                    v => v,
                }
            },
        );
        assert!(schedule_check(&per, &per_frame).is_err(), "the planted schedule that ignores i was not caught");
    }

    #[test]
    fn t2_a_program_dispatched_twice_a_frame_alternates_its_two_and_n_is_the_period() {
        let mut core = Core::new(vec![group(2, 4)]);
        core.decide(0, true, false, [h(1).as_str()], &mut no_outputs); // warm-up
        let a = core.decide(2, true, false, [h(1).as_str()], &mut no_outputs);
        let b = core.decide(2, true, false, [h(1).as_str()], &mut no_outputs);
        assert_ne!(a, b, "the two dispatches of one frame must differ");
        // N = 1: never skipped, observed
        let mut core = Core::new(vec![group(1, 4)]);
        core.decide(0, true, false, [h(1).as_str()], &mut no_outputs);
        for f in 1..50 {
            assert_eq!(core.decide(f, true, false, [h(1).as_str()], &mut no_outputs), Verdict::Run);
        }
        assert_eq!(core.counts[0].skipped, 0);
        assert_eq!(core.counts[0].candidates, 50);
        // N = 3 runs every third
        let mut core = Core::new(vec![group(3, 4)]);
        core.decide(0, true, false, [h(2).as_str()], &mut no_outputs);
        let ran = (1..=300).filter(|f| core.decide(*f, true, false, [h(2).as_str()], &mut no_outputs) == Verdict::Run).count();
        assert_eq!(ran, 100);
    }

    /// The positive control of the design: with the switch on, a listed
    /// program is a candidate, about half are skipped, none unaccounted;
    /// with N = 1 the same traffic skips none.
    #[test]
    fn positive_control_candidates_are_seen_and_skipped_about_half() {
        for (n, expect_skipped) in [(2, true), (1, false)] {
            let mut core = Core::new(vec![group(n, 64)]);
            let mut seed = 11;
            for f in 1..=500 {
                for p in balanced(f, &mut seed) {
                    core.decide(f, true, false, [h(p).as_str()], &mut no_outputs);
                }
            }
            let c = core.counts[0];
            assert!(c.candidates > 0, "no candidates: the observer is blind");
            assert_eq!(c.unaccounted(), 0);
            if expect_skipped {
                let share = c.skipped as f64 / (c.candidates - c.warm_up) as f64;
                assert!((0.45..=0.55).contains(&share), "skipped share {share}");
            } else {
                assert_eq!(c.skipped, 0);
            }
        }
    }

    /// t3: off is inert. Returns the first thing it touched.
    fn off_check(init: fn(Option<&str>, Option<&str>) -> Option<Mutex<Live>>) -> Result<(), String> {
        for spec in [None, Some(""), Some("0"), Some("  ")] {
            if init(spec, None).is_some() {
                return Err(format!("{spec:?} turned the switch on"));
            }
        }
        Ok(())
    }

    #[test]
    fn t3_off_is_inert_and_a_default_that_is_on_is_caught() {
        off_check(init_from).unwrap();
        assert!(DEFAULT_SPEC.is_empty());
        // must fail: a planted default of fog
        fn planted(spec: Option<&str>, phases: Option<&str>) -> Option<Mutex<Live>> {
            init_from(Some(spec.unwrap_or("fog")), phases)
        }
        assert!(off_check(planted).is_err(), "the planted default fog was not caught");
        // the process's own state: unset in this test process, so nothing is taken
        assert!(std::env::var_os("LARP_AMORTIZE").is_none(), "the test process has LARP_AMORTIZE set");
        assert!(!on());
        let before = TOUCHED.load(std::sync::atomic::Ordering::Relaxed);
        let mut called = 0;
        for p in 0..1000 {
            let hash = h(p);
            assert!(!skip([hash.as_str()], false, &mut || {
                called += 1;
                Seen { outs: Vec::new(), complete: true }
            }));
        }
        read_back(Out::Texture(1));
        assert!(report_is_silent());
        assert_eq!(called, 0, "the outputs were asked for with the switch off");
        assert_eq!(TOUCHED.load(std::sync::atomic::Ordering::Relaxed), before, "a counter was touched with the switch off");
        assert!(card_ms().is_none());
    }

    fn report_is_silent() -> bool {
        report(None);
        true
    }

    /// t4: every path ends in one counter. Returns the unaccounted.
    fn accounting_check(leak: bool) -> i64 {
        let mut core = Core::new(vec![group(2, 8)]);
        core.leak = leak;
        let mut seed = 5;
        for f in 1..=200u64 {
            for p in balanced(f, &mut seed).into_iter().map(|p| p % 8) {
                // all reasons in turn: a query open, a read back, the phase off
                let (query, phase) = (f % 7 == 0, f % 5 != 0);
                core.decide(f, phase, query, [h(p).as_str()], &mut || seen(vec![Out::Texture(p as usize)]));
            }
            if f == 100 {
                core.read_back(Out::Texture(2));
            }
        }
        core.decide(300, true, false, ["ffffffffffffffff"], &mut no_outputs); // not listed: no candidate
        core.counts.iter().map(Counts::unaccounted).sum()
    }

    #[test]
    fn t4_every_candidate_ends_in_exactly_one_counter() {
        assert_eq!(accounting_check(false), 0);
        assert_ne!(accounting_check(true), 0, "the planted uncounted return was not caught");
        // every reason is reachable and counted
        let mut core = Core::new(vec![group(2, 8)]);
        core.decide(1, true, true, [h(1).as_str()], &mut no_outputs); // query open (also first sighting)
        let c = core.counts[0];
        assert_eq!((c.query, c.candidates), (1, 1));
    }

    /// t5: a read back of an output refuses its programs from then on.
    fn read_back_check(refusing: bool) -> Result<(), String> {
        let mut core = Core::new(vec![group(2, 8)]);
        let x = Out::Texture(0x1000);
        // frame 1 warms; frames run with output X known
        core.decide(1, true, false, [h(1).as_str()], &mut || seen(vec![x]));
        let mut skipped_before = 0;
        for f in 2..10 {
            if core.decide(f, true, false, [h(1).as_str()], &mut || seen(vec![x])) == Verdict::Skip {
                skipped_before += 1;
            }
        }
        if skipped_before == 0 {
            return Err("the program was never skipped before the read back".into());
        }
        // a list reads X back (the read back refused from the next frame)
        if refusing {
            let newly = core.read_back(x);
            if newly != [h(1)] {
                return Err(format!("the read back refused {newly:?}"));
            }
        }
        for f in 10..40 {
            if core.decide(f, true, false, [h(1).as_str()], &mut || seen(vec![x])) == Verdict::Skip {
                return Err(format!("skipped in frame {f} after a read back of its output"));
            }
        }
        if core.counts[0].read_back != 30 {
            return Err(format!("refused(read back) counts {}", core.counts[0].read_back));
        }
        // another program's output is not refused by it
        core.decide(1, true, false, [h(2).as_str()], &mut || seen(vec![Out::Texture(0x2000)]));
        if !core.read_back(Out::Texture(0x3000)).is_empty() {
            return Err("an unrelated read back refused something".into());
        }
        Ok(())
    }

    #[test]
    fn t5_a_read_back_of_a_group_output_refuses_the_program_from_the_next_frame() {
        read_back_check(true).unwrap();
        assert!(read_back_check(false).is_err(), "with the refusal disabled the test must fail");
        // ranges meet by overlap
        let mut core = Core::new(vec![group(2, 4)]);
        core.decide(1, true, false, [h(0).as_str()], &mut || seen(vec![Out::Range(100, 200)]));
        assert!(core.read_back(Out::Range(200, 300)).is_empty());
        assert_eq!(core.read_back(Out::Range(150, 160)), [h(0)]);
    }

    /// Outputs not fully seen: the program is refused, never skipped.
    /// Returns what the first violation was.
    fn unseen_check(trust_incomplete: bool) -> Result<(), String> {
        let mut core = Core::new(vec![group(2, 8)]);
        let incomplete = |trust: bool| Seen { outs: vec![Out::Texture(1)], complete: trust };
        core.decide(1, true, false, [h(1).as_str()], &mut || incomplete(trust_incomplete));
        for f in 2..60 {
            let v = core.decide(f, true, false, [h(1).as_str()], &mut || incomplete(trust_incomplete));
            if v == Verdict::Skip {
                return Err(format!("a program whose outputs are not fully seen was skipped in frame {f}"));
            }
        }
        let c = core.counts[0];
        if c.unseen != 58 || c.unaccounted() != 0 {
            return Err(format!("unseen {} unaccounted {}", c.unseen, c.unaccounted()));
        }
        // a complete program of the same group is still skipped
        core.decide(1, true, false, [h(2).as_str()], &mut || seen(vec![Out::Texture(2)]));
        let skipped = (2..60).filter(|f| core.decide(*f, true, false, [h(2).as_str()], &mut || seen(vec![Out::Texture(2)])) == Verdict::Skip).count();
        if skipped == 0 {
            return Err("a fully seen program was never skipped".into());
        }
        Ok(())
    }

    #[test]
    fn t5_a_program_whose_outputs_are_not_fully_seen_is_refused_not_skipped() {
        unseen_check(false).unwrap();
        // must fail: a core that trusts what it was told (incomplete taken as complete)
        assert!(unseen_check(true).is_err(), "the planted trust in an incomplete output list was not caught");
        // more outputs than are kept: no longer fully seen
        let mut core = Core::new(vec![group(2, 4)]);
        let many: Vec<Out> = (0..=MAX_OUTPUTS).map(|i| Out::Texture(i + 1)).collect();
        core.decide(1, true, false, [h(0).as_str()], &mut || seen(many.clone()));
        assert_eq!(core.decide(2, true, false, [h(0).as_str()], &mut no_outputs), Verdict::Refused(Refusal::Unseen));
        // exactly as many as are kept: still seen
        let mut core = Core::new(vec![group(2, 4)]);
        let kept: Vec<Out> = (0..MAX_OUTPUTS).map(|i| Out::Texture(i + 1)).collect();
        core.decide(1, true, false, [h(0).as_str()], &mut || seen(kept.clone()));
        assert_ne!(core.decide(2, true, false, [h(0).as_str()], &mut no_outputs), Verdict::Refused(Refusal::Unseen));
    }

    /// A copy of an output into memory the GPU alone owns (or another
    /// texture) makes the copy an output; the CPU reading the copy then
    /// refuses the program. Returns the first violation.
    fn derive_check(derive: bool) -> Result<(), String> {
        let mut core = Core::new(vec![group(2, 4)]);
        core.decide(1, true, false, [h(0).as_str()], &mut || seen(vec![Out::Texture(1)]));
        if derive {
            core.derive(Out::Texture(1), Out::Range(1000, 1100));
            core.derive(Out::Range(1000, 1100), Out::Texture(7)); // a chain of copies
        }
        // an unrelated copy derives nothing
        core.derive(Out::Texture(99), Out::Range(5000, 5100));
        if core.read_back(Out::Range(5050, 5051)) != Vec::<String>::new() {
            return Err("an unrelated copy was followed".into());
        }
        if core.read_back(Out::Texture(7)) != [h(0)] {
            return Err("the program was not refused when a copy of its output (two copies on) was read back".into());
        }
        Ok(())
    }

    #[test]
    fn t5_copies_of_an_output_are_outputs_and_their_read_backs_refuse_the_program() {
        derive_check(true).unwrap();
        assert!(derive_check(false).is_err(), "with the following of copies disabled the test must fail");
    }

    #[test]
    fn a_query_open_refuses_and_the_phase_off_runs_everything() {
        let mut core = Core::new(vec![group(2, 4)]);
        core.decide(0, true, false, [h(0).as_str()], &mut no_outputs);
        for f in 1..=20u64 {
            // phase off: every one runs
            assert_ne!(core.decide(f, false, false, [h(0).as_str()], &mut no_outputs), Verdict::Skip);
            // a query open: never skipped, counted
            assert_eq!(core.decide(f, true, true, [h(0).as_str()], &mut no_outputs), Verdict::Refused(Refusal::Query));
        }
        assert_eq!(core.counts[0].query, 20);
        assert_eq!(core.counts[0].unaccounted(), 0);
    }

    #[test]
    fn phases_start_off_and_alternate() {
        assert!(!phase_at(0.0, Some(30.0)));
        assert!(!phase_at(29.9, Some(30.0)));
        assert!(phase_at(30.0, Some(30.0)));
        assert!(!phase_at(60.0, Some(30.0)));
        assert!(phase_at(95.0, Some(30.0)));
        assert!(phase_at(1e9, None));
    }

    #[test]
    fn card_ms_sums_the_whole_group_by_the_hashes_in_the_kind_names() {
        let mut card = CardMs { hashes: vec![vec![h(1), h(2)], vec![h(3)]], ms: vec![0.0; 2] };
        card.add(&format!("prog [compute {}]", h(1)), 0.25);
        card.add(&format!("compute {}", h(2)), 0.5);
        card.add(&format!("compute {}", h(3)), 1.0);
        card.add(&format!("compute {}", h(9)), 9.0);
        assert_eq!(card.ms, vec![0.75, 1.0]);
    }
}
