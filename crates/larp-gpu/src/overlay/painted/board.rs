//! What the new performance panel shows ([`Board`]) and the rules it is laid out by: which of the
//! "why" lines show under which counts ([`reasons`]), how figures are written, and how the
//! frame-time graph is kept ([`Slices`]) and scaled ([`graph_scale`]). Painted by `forms`; the
//! figures are gathered by `gather` (on the painting thread) and the frame times by the recorder
//! (on the presenting thread).

use larp_core::i18n;

/// The frame-time graph's slices: a tenth of a second each, over the last 15 s.
pub(crate) const SLICE_MS: f64 = 100.0;
pub(crate) const SLICES: usize = 150;

/// A frame this long or longer is a hitch; the second, a bad one.
pub(crate) const HITCH_MS: [f32; 2] = [50.0, 100.0];

/// The graph's lines: a frame at 60 fps and at 30 fps.
pub(crate) const GRAPH_LINES_MS: [f32; 2] = [1000.0 / 60.0, 1000.0 / 30.0];

/// The longest frame of each slice of the last [`SLICES`] tenths of a second, kept as frames
/// come: a fixed ring, nothing allocated per frame.
#[derive(Clone)]
pub(crate) struct Slices {
    longest: [f32; SLICES],
    /// The number of the slice now (ms since the start / [`SLICE_MS`]).
    at: u64,
}

impl Default for Slices {
    fn default() -> Self {
        Slices { longest: [0.0; SLICES], at: 0 }
    }
}

impl Slices {
    /// Moves on to the slice of `now_ms` (since the start), emptying those passed over.
    fn advance(&mut self, now_ms: f64) {
        let at = (now_ms.max(0.0) / SLICE_MS) as u64;
        if at <= self.at {
            return;
        }
        for n in (self.at + 1..=at).take(SLICES) {
            self.longest[(n % SLICES as u64) as usize] = 0.0;
        }
        self.at = at;
    }

    /// A frame of `ms` that ended at `now_ms`.
    pub(crate) fn note(&mut self, now_ms: f64, ms: f32) {
        self.advance(now_ms);
        let slot = &mut self.longest[(self.at % SLICES as u64) as usize];
        *slot = slot.max(ms);
    }

    /// The slices as at `now_ms`, oldest first (0 where no frame ended).
    pub(crate) fn oldest_first(&mut self, now_ms: f64) -> [f32; SLICES] {
        self.advance(now_ms);
        std::array::from_fn(|i| self.longest[((self.at + 1 + i as u64) % SLICES as u64) as usize])
    }
}

/// The top of the graph, in ms, for slices whose longest frame is `longest`: 50 ms (both lines
/// show, a 30 fps frame two thirds up), else 100 or 200 ms; a frame longer still is cut at the
/// top. A step at a time, so that one hitch does not flatten the rest by an odd scale.
pub(crate) fn graph_top(longest: f32) -> f32 {
    if longest <= 50.0 {
        50.0
    } else if longest <= 100.0 {
        100.0
    } else {
        200.0
    }
}

/// How many slices of the graph may pass its top without raising it: a spike or two (up to 0.3 s
/// of the 15) is cut at the top and marked there, and the rest keeps a scale that shows it.
pub(crate) const GRAPH_SPIKES: usize = 3;

/// The graph's top for `slices` (the longest frame of each, 0 where none) and how many slices are
/// cut at it: the smallest step ([`graph_top`]) that holds all but the [`GRAPH_SPIKES`] longest.
pub(crate) fn graph_scale(slices: &[f32]) -> (f32, usize) {
    let mut longest: Vec<f32> = slices.iter().copied().filter(|ms| *ms > 0.0).collect();
    longest.sort_by(|a, b| b.total_cmp(a));
    let top = graph_top(longest.get(GRAPH_SPIKES).copied().unwrap_or(0.0));
    (top, longest.iter().take_while(|&&ms| ms > top).count())
}

/// The height of a frame of `ms` in a graph `height` high whose top is `top` ms.
pub(crate) fn bar_height(ms: f32, top: f32, height: f32) -> f32 {
    (ms.max(0.0) / top).min(1.0) * height
}

/// Why the game may be slow or hitching now, each said only while it holds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Why {
    /// Title threads waited this long for pipelines in the last [`WAIT_WINDOW_S`] (summed over
    /// threads).
    Waited { ms: f32 },
    /// The card's memory in use is at its budget.
    CardFull { used: u64, budget: u64 },
    /// The PC's free memory is low.
    RamLow { free: u64 },
    /// The system's commit is near its limit.
    CommitLow { left: u64 },
    /// Host pipelines being made now and waiting behind them; `cold` when so many wait that the
    /// pipeline cache cannot have had them (the first minutes after a new build).
    Building { making: u64, queued: u64, cold: bool },
    /// Shaders translated in the last [`TRANSLATE_WINDOW_S`].
    Translating { shaders: u64 },
    /// Draws and dispatches a frame skipped for want of their pipeline.
    Dropped { draws: f32 },
}

/// The seconds the pipeline waits and the translations are counted over.
pub(crate) const WAIT_WINDOW_S: u32 = 10;
pub(crate) const TRANSLATE_WINDOW_S: u32 = 2;

/// The counts the "why" lines are decided from (each `None`, or 0, when not known).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Facts {
    pub(crate) making: u64,
    pub(crate) queued: u64,
    /// Pipeline waits in the last [`WAIT_WINDOW_S`], ms.
    pub(crate) waited_ms: f32,
    /// Shaders translated in the last [`TRANSLATE_WINDOW_S`].
    pub(crate) translated: u64,
    /// Draws a frame dropped in the last second.
    pub(crate) dropped: f32,
    /// The card's own memory: in use and budget.
    pub(crate) card: Option<(u64, u64)>,
    /// The PC's available physical memory.
    pub(crate) ram_free: Option<u64>,
    /// What the system can still commit.
    pub(crate) commit_left: Option<u64>,
    /// The PC's physical memory and the system's commit limit (the card's bars' wholes).
    pub(crate) ram_total: Option<u64>,
    pub(crate) commit_limit: Option<u64>,
}

const GIB: u64 = 1 << 30;

/// The card counts as full from this share of its budget on (in hundredths).
pub(crate) const CARD_FULL_PERCENT: u64 = 97;
/// The PC's memory counts as low under this much available.
pub(crate) const RAM_LOW: u64 = 2 * GIB;
/// The commit counts as near its limit under this much left.
pub(crate) const COMMIT_LOW: u64 = 2 * GIB;
/// Pipeline waits are told from this much in the window on.
pub(crate) const WAITED_LEAST_MS: f32 = 100.0;
/// A queue this long is a cold cache's.
pub(crate) const COLD_QUEUE: u64 = 1000;
/// Dropped draws are told from this many a frame on.
pub(crate) const DROPPED_LEAST: f32 = 1.0;

/// The "why" lines `f` gives, the likeliest cause of a hitch first: waits, then memory, then
/// what is being made.
pub(crate) fn reasons(f: &Facts) -> Vec<Why> {
    let mut out = Vec::new();
    if f.waited_ms >= WAITED_LEAST_MS {
        out.push(Why::Waited { ms: f.waited_ms });
    }
    if let Some((used, budget)) = f.card
        && budget > 0
        && u128::from(used) * 100 >= u128::from(budget) * u128::from(CARD_FULL_PERCENT)
    {
        out.push(Why::CardFull { used, budget });
    }
    if let Some(free) = f.ram_free.filter(|&free| free < RAM_LOW) {
        out.push(Why::RamLow { free });
    }
    if let Some(left) = f.commit_left.filter(|&left| left < COMMIT_LOW) {
        out.push(Why::CommitLow { left });
    }
    if f.making + f.queued > 0 {
        out.push(Why::Building { making: f.making, queued: f.queued, cold: f.queued >= COLD_QUEUE });
    }
    if f.translated > 0 {
        out.push(Why::Translating { shaders: f.translated });
    }
    if f.dropped >= DROPPED_LEAST {
        out.push(Why::Dropped { draws: f.dropped });
    }
    out
}

impl Why {
    /// The cause in plain words, with its number, in the panel's language.
    pub(crate) fn text(&self) -> String {
        match *self {
            Why::Waited { ms } => i18n::format("perf.why.waited", &[&duration(ms), &WAIT_WINDOW_S]),
            Why::CardFull { used, budget } => i18n::format("perf.why.card_full", &[&gb(used), &gb(budget)]),
            Why::RamLow { free } => i18n::format("perf.why.ram_low", &[&gb(free)]),
            Why::CommitLow { left } => i18n::format("perf.why.commit_low", &[&gb(left)]),
            Why::Building { making, queued, .. } => {
                i18n::format("perf.why.building", &[&group(making + queued), &group(making)])
            }
            Why::Translating { shaders } => {
                i18n::format("perf.why.translating", &[&group(shaders), &TRANSLATE_WINDOW_S])
            }
            Why::Dropped { draws } => i18n::format("perf.why.dropped", &[&format!("{draws:.0}")]),
        }
    }

    /// What it means for the player, or what helps: the card's second line.
    pub(crate) fn help(&self) -> &'static str {
        i18n::text(match *self {
            Why::Waited { .. } => "perf.why.waited_help",
            Why::CardFull { .. } => "perf.why.card_full_help",
            Why::RamLow { .. } => "perf.why.ram_low_help",
            Why::CommitLow { .. } => "perf.why.commit_low_help",
            Why::Building { cold: true, .. } => "perf.why.building_cold_help",
            Why::Building { cold: false, .. } => "perf.why.building_help",
            Why::Translating { .. } => "perf.why.translating_help",
            Why::Dropped { .. } => "perf.why.dropped_help",
        })
    }

    /// Which cause it is, whatever its numbers: the card is dismissed for a set of these.
    pub(crate) fn kind(&self) -> u8 {
        match self {
            Why::Waited { .. } => 0,
            Why::CardFull { .. } => 1,
            Why::RamLow { .. } => 2,
            Why::CommitLow { .. } => 3,
            Why::Building { .. } => 4,
            Why::Translating { .. } => 5,
            Why::Dropped { .. } => 6,
        }
    }

    /// The share of the card's bar, where a whole is known: memory as used of its budget (RAM
    /// and commit as what is gone), pipelines as made of the queue's most (`peak`).
    pub(crate) fn share(&self, f: &Facts, peak: u64) -> Option<f32> {
        let of = |part: u64, whole: u64| (whole > 0).then(|| (part as f64 / whole as f64).clamp(0.0, 1.0) as f32);
        match *self {
            Why::CardFull { used, budget } => of(used, budget),
            Why::RamLow { free } => f.ram_total.and_then(|t| of(t.saturating_sub(free), t)),
            Why::CommitLow { left } => f.commit_limit.and_then(|l| of(l.saturating_sub(left), l)),
            Why::Building { making, queued, .. } => of(peak.saturating_sub(making + queued), peak.max(making + queued)),
            _ => None,
        }
    }

    /// Whether it is a fault of the moment (waits, memory) rather than work in hand.
    pub(crate) fn severe(&self) -> bool {
        matches!(self, Why::Waited { .. } | Why::CardFull { .. } | Why::RamLow { .. } | Why::CommitLow { .. })
    }
}

/// `n` with its thousands grouped: "43,347".
pub(crate) fn group(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Bytes as GB with one decimal ("12.6").
pub(crate) fn gb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB as f64)
}

/// A size as the pools' rows give it: GB with a decimal from 1 GB on, else MB.
pub(crate) fn size(bytes: u64) -> String {
    if bytes >= GIB { format!("{} GB", gb(bytes)) } else { format!("{} MB", bytes >> 20) }
}

/// A frame time: one decimal under 100 ms, whole ms under a second, then seconds ("16.7",
/// "184", "2.4 s"); without the unit under a second.
pub(crate) fn frame_ms(ms: f32) -> String {
    if !ms.is_finite() || ms <= 0.0 {
        "-".into()
    } else if ms < 99.95 {
        format!("{ms:.1}")
    } else if ms < 999.5 {
        format!("{ms:.0}")
    } else {
        format!("{:.1} s", ms / 1000.0)
    }
}

/// A while: "840 ms" or "2.4 s".
pub(crate) fn duration(ms: f32) -> String {
    if ms < 999.5 { format!("{ms:.0} ms") } else { format!("{:.1} s", ms / 1000.0) }
}

/// The rate of frames `ms` long, whole ("48").
pub(crate) fn rate(ms: f32) -> String {
    if ms > 0.0 && ms.is_finite() { format!("{:.0}", 1000.0 / ms) } else { "-".into() }
}

/// What the panel shows of the frames, from the presenting thread's record.
#[derive(Clone)]
pub(crate) struct Frames {
    /// The title's frame rate and frame time over the last half second.
    pub(crate) fps: f64,
    pub(crate) frame_ms: f64,
    /// The rate the screen shows (generated frames included) and frame generation's frames
    /// shown for each of the title's (0: off), with its name.
    pub(crate) screen_fps: f64,
    pub(crate) generated: (u32, &'static str),
    /// The last minute's 1 % low, 0.1 % low and longest frame (ms), once 100 frames count.
    pub(crate) lows: Option<[f32; 3]>,
    /// Frames of [`HITCH_MS`] and more since the panel opened.
    pub(crate) hitches: [u32; 2],
    /// The graph, oldest first.
    pub(crate) graph: [f32; SLICES],
}

impl Default for Frames {
    fn default() -> Self {
        Frames {
            fps: 0.0,
            frame_ms: 0.0,
            screen_fps: 0.0,
            generated: (0, ""),
            lows: None,
            hitches: [0; 2],
            graph: [0.0; SLICES],
        }
    }
}

/// Where the frame goes and how the picture is made.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Work {
    /// The card's busy share, percent; draws and dispatches a frame; the submission thread's ms
    /// a frame preparing and waiting for the card; title memory copied a frame (MB).
    pub(crate) busy: Option<f32>,
    pub(crate) draws: Option<f32>,
    pub(crate) submit_ms: Option<f32>,
    pub(crate) card_wait_ms: Option<f32>,
    pub(crate) copied_mb: Option<f32>,
    /// The upscaler's name, while one answers; and the last upscaling's render and output size.
    pub(crate) upscaler: Option<&'static str>,
    pub(crate) render: Option<(u32, u32)>,
    pub(crate) output: (u32, u32),
    /// Ray reconstruction ran since the last look.
    pub(crate) rr: bool,
    pub(crate) hdr: bool,
}

/// A pool's share of the card's memory, for the details.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pool {
    pub(crate) name: &'static str,
    pub(crate) bytes: u64,
}

/// The memory figures.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Memory {
    /// The card's own: in use, budget, and the layer's target under it.
    pub(crate) card: Option<(u64, u64)>,
    pub(crate) target: Option<u64>,
    /// The PC's memory shared with the card: in use and budget.
    pub(crate) shared: Option<(u64, u64)>,
    /// The PC's physical memory: available and total.
    pub(crate) ram: Option<(u64, u64)>,
    /// The process's committed memory, and the system's commit and its limit.
    pub(crate) commit: u64,
    pub(crate) system_commit: Option<(u64, u64)>,
    /// The card's memory by the layer's pools, largest first (details only).
    pub(crate) pools: Vec<Pool>,
}

/// What was running: the build, and the switches set.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Identity {
    /// "VIr 0.1.0-dev.1", and the commit when the start said it.
    pub(crate) build: String,
    pub(crate) commit: Option<String>,
    /// `LARP_` variables set at the start, the panel's own left out, as "NAME=value", sorted.
    pub(crate) switches: Vec<String>,
}

/// Everything a form of the panel is painted from.
#[derive(Clone, Default)]
pub(crate) struct Board {
    pub(crate) frames: Frames,
    /// The counts the card's causes are decided from; the panel shows their numbers.
    pub(crate) facts: Facts,
    pub(crate) work: Work,
    pub(crate) memory: Memory,
    /// Host pipelines made and loaded since the start, being made now and queued.
    pub(crate) pipelines: [u64; 3],
    pub(crate) identity: Identity,
}

/// The `LARP_` variables that only say how the panels look: not counted as switches.
pub(crate) fn panel_own(name: &str) -> bool {
    name.starts_with("LARP_PANEL_") || name == "LARP_PERF_OVERLAY" || name == "LARP_LANGUAGE"
}

/// The switches `vars` (the environment) set, as [`Identity::switches`] has them: `LARP_` ones
/// with a value that is not blank, the panel's own left out.
pub(crate) fn switches(vars: impl Iterator<Item = (String, String)>) -> Vec<String> {
    let mut out: Vec<String> = vars
        .filter(|(k, v)| k.starts_with("LARP_") && !panel_own(k) && !v.trim().is_empty())
        .map(|(k, v)| format!("{k}={}", v.trim()))
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_as_the_panel_writes_them() {
        assert_eq!(group(0), "0");
        assert_eq!(group(999), "999");
        assert_eq!(group(1000), "1,000");
        assert_eq!(group(43_347), "43,347");
        assert_eq!(group(1_234_567), "1,234,567");
        assert_eq!(gb(13_528_000_000), "12.6");
        assert_eq!(size(504 << 20), "504 MB");
        assert_eq!(size(3 * GIB / 2), "1.5 GB");
        assert_eq!(frame_ms(16.66), "16.7");
        assert_eq!(frame_ms(99.94), "99.9");
        assert_eq!(frame_ms(184.2), "184");
        assert_eq!(frame_ms(2400.0), "2.4 s");
        assert_eq!(frame_ms(0.0), "-");
        assert_eq!(frame_ms(f32::NAN), "-");
        assert_eq!(duration(840.0), "840 ms");
        assert_eq!(duration(2400.0), "2.4 s");
        assert_eq!(rate(20.0), "50");
        assert_eq!(rate(0.0), "-");
    }

    #[test]
    fn the_graph_steps_its_top_and_cuts_what_is_past_it() {
        assert_eq!(graph_top(0.0), 50.0);
        assert_eq!(graph_top(16.7), 50.0);
        assert_eq!(graph_top(50.0), 50.0);
        assert_eq!(graph_top(50.1), 100.0);
        assert_eq!(graph_top(100.0), 100.0);
        assert_eq!(graph_top(2400.0), 200.0);
        // Both lines are inside the smallest top.
        assert!(GRAPH_LINES_MS.iter().all(|&l| l < graph_top(0.0)));
        assert_eq!(bar_height(25.0, 50.0, 60.0), 30.0);
        assert_eq!(bar_height(2400.0, 200.0, 60.0), 60.0);
        assert_eq!(bar_height(-1.0, 50.0, 60.0), 0.0);
    }

    #[test]
    fn a_spike_or_two_does_not_flatten_the_graph() {
        let mut slices = [16.7f32; SLICES];
        assert_eq!(graph_scale(&slices), (50.0, 0), "smooth play at the smallest top");
        assert_eq!(graph_scale(&[]), (50.0, 0));
        assert_eq!(graph_scale(&[0.0; SLICES]), (50.0, 0));
        // Three spikes are cut at 50 ms and counted...
        slices[10] = 62.0;
        slices[90] = 118.0;
        slices[140] = 2400.0;
        assert_eq!(graph_scale(&slices), (50.0, 3));
        // ...a fourth slice past 50 ms raises the top to hold the 62 and 70 ms, and the 118 ms
        // and 2.4 s are cut.
        slices[20] = 70.0;
        assert_eq!(graph_scale(&slices), (100.0, 2));
        // Long frames throughout: the largest top, the longest cut.
        let slow = [150.0f32; SLICES];
        assert_eq!(graph_scale(&slow), (200.0, 0));
        let mut slower = slow;
        slower[0] = 900.0;
        assert_eq!(graph_scale(&slower), (200.0, 1));
    }

    #[test]
    fn slices_keep_each_tenths_longest_frame_oldest_first() {
        let mut s = Slices::default();
        s.note(5.0, 16.0);
        s.note(60.0, 40.0);
        s.note(95.0, 10.0);
        s.note(150.0, 17.0);
        let g = s.oldest_first(150.0);
        assert_eq!(g[SLICES - 1], 17.0, "the newest slice is last");
        assert_eq!(g[SLICES - 2], 40.0, "the slice before keeps its longest");
        assert!(g[..SLICES - 2].iter().all(|&v| v == 0.0));
        // A long pause empties what it passed over, and an old slice falls out.
        let g = s.oldest_first(150.0 + SLICE_MS * (SLICES as f64 - 1.0));
        assert_eq!(g[0], 17.0);
        assert!(g[1..].iter().all(|&v| v == 0.0));
        let g = s.oldest_first(150.0 + SLICE_MS * SLICES as f64);
        assert!(g.iter().all(|&v| v == 0.0), "{g:?}");
        // Negative control: a frame noted after the pause lands in the newest slice only.
        s.note(150.0 + SLICE_MS * SLICES as f64, 2400.0);
        let g = s.oldest_first(150.0 + SLICE_MS * SLICES as f64);
        assert_eq!(g.iter().filter(|&&v| v > 0.0).count(), 1);
        assert_eq!(g[SLICES - 1], 2400.0);
    }

    fn quiet() -> Facts {
        Facts { card: Some((8 * GIB, 12 * GIB)), ram_free: Some(12 * GIB), commit_left: Some(20 * GIB), ..Facts::default() }
    }

    #[test]
    fn no_line_while_nothing_is_wrong() {
        assert!(reasons(&quiet()).is_empty());
        assert!(reasons(&Facts::default()).is_empty(), "nothing known says nothing");
    }

    #[test]
    fn each_line_shows_only_past_its_threshold() {
        let with = |f: &dyn Fn(&mut Facts)| {
            let mut facts = quiet();
            f(&mut facts);
            reasons(&facts)
        };
        let none: Vec<Why> = Vec::new();
        assert_eq!(with(&|f| f.waited_ms = 99.0), none);
        assert_eq!(with(&|f| f.waited_ms = 2400.0), [Why::Waited { ms: 2400.0 }]);
        assert_eq!(with(&|f| f.card = Some((96 * GIB / 100 * 12, 12 * GIB))), none);
        let full = (13_528_000_000, 13_636_000_000);
        assert_eq!(with(&|f| f.card = Some(full)), [Why::CardFull { used: full.0, budget: full.1 }]);
        assert_eq!(with(&|f| f.card = Some((5, 0))), none, "no budget, no line");
        assert_eq!(with(&|f| f.ram_free = Some(RAM_LOW)), none);
        assert_eq!(with(&|f| f.ram_free = Some(GIB)), [Why::RamLow { free: GIB }]);
        assert_eq!(with(&|f| f.commit_left = Some(GIB)), [Why::CommitLow { left: GIB }]);
        assert_eq!(
            with(&|f| (f.making, f.queued) = (16, 43_347)),
            [Why::Building { making: 16, queued: 43_347, cold: true }]
        );
        assert_eq!(with(&|f| (f.making, f.queued) = (3, 0)), [Why::Building { making: 3, queued: 0, cold: false }]);
        assert_eq!(with(&|f| f.translated = 42), [Why::Translating { shaders: 42 }]);
        assert_eq!(with(&|f| f.dropped = 0.5), none);
        assert_eq!(with(&|f| f.dropped = 12.0), [Why::Dropped { draws: 12.0 }]);
    }

    #[test]
    fn the_likeliest_cause_comes_first() {
        let facts = Facts {
            making: 16,
            queued: 43_347,
            waited_ms: 2400.0,
            translated: 9,
            card: Some((13 * GIB, 13 * GIB)),
            ram_free: Some(GIB),
            ..Facts::default()
        };
        let lines = reasons(&facts);
        let kinds: Vec<_> = lines.iter().map(std::mem::discriminant).collect();
        let want = [
            Why::Waited { ms: 0.0 },
            Why::CardFull { used: 0, budget: 0 },
            Why::RamLow { free: 0 },
            Why::Building { making: 0, queued: 0, cold: false },
            Why::Translating { shaders: 0 },
        ];
        assert_eq!(kinds, want.iter().map(std::mem::discriminant).collect::<Vec<_>>());
        assert!(lines[..3].iter().all(Why::severe) && !lines[3].severe());
    }

    #[test]
    fn lines_read_in_english() {
        larp_core::i18n::set_language(Some("en"));
        assert_eq!(
            Why::Building { making: 16, queued: 43_347, cold: true }.text(),
            "Building pipelines: 43,363 left, 16 now"
        );
        assert_eq!(
            Why::Building { making: 16, queued: 43_347, cold: true }.help(),
            "Frame times settle when done (first minutes after a new build)"
        );
        assert_eq!(Why::Building { making: 2, queued: 5, cold: false }.help(), "Frame times settle when done");
        assert_eq!(Why::Waited { ms: 2400.0 }.text(), "Waited 2.4 s for pipelines in the last 10 s");
        assert_eq!(
            Why::CardFull { used: 13_528_000_000, budget: 13_636_000_000 }.text(),
            "Card memory full: 12.6 of 12.7 GB"
        );
        assert_eq!(Why::RamLow { free: 1_288_490_189 }.text(), "RAM low: 1.2 GB free");
        assert_eq!(Why::Translating { shaders: 42 }.text(), "Translating shaders: 42 in the last 2 s");
        assert_eq!(Why::CommitLow { left: GIB }.text(), "Commit limit near: 1.0 GB left");
        assert_eq!(Why::Dropped { draws: 12.0 }.text(), "12 draws a frame skipped (pipelines not ready)");
    }

    #[test]
    fn the_bar_shows_where_a_whole_is_known() {
        let f = Facts { ram_total: Some(32 * GIB), commit_limit: Some(40 * GIB), ..Facts::default() };
        assert_eq!(Why::CardFull { used: 12 * GIB, budget: 16 * GIB }.share(&f, 0), Some(0.75));
        assert_eq!(Why::RamLow { free: 8 * GIB }.share(&f, 0), Some(0.75));
        assert_eq!(Why::CommitLow { left: 10 * GIB }.share(&f, 0), Some(0.75));
        // 1,000 queued at most, 250 left: three quarters made.
        assert_eq!(Why::Building { making: 50, queued: 200, cold: false }.share(&f, 1000), Some(0.75));
        // A queue that grew past the most seen is at the start, not past it.
        assert_eq!(Why::Building { making: 0, queued: 2000, cold: true }.share(&f, 1000), Some(0.0));
        assert_eq!(Why::Translating { shaders: 4 }.share(&f, 0), None);
        assert_eq!(Why::RamLow { free: GIB }.share(&Facts::default(), 0), None, "no total, no bar");
    }

    #[test]
    fn switches_leave_out_the_panels_own_and_blank_ones() {
        let vars = [
            ("LARP_RECOMPILE", "best"),
            ("LARP_PANEL_SCALE", "120"),
            ("LARP_PERF_OVERLAY", "1"),
            ("LARP_HDR", " 1 "),
            ("LARP_CONTROLS", " "),
            ("PATH", "C:/"),
        ]
        .map(|(k, v)| (k.to_owned(), v.to_owned()));
        assert_eq!(switches(vars.into_iter()), ["LARP_HDR=1", "LARP_RECOMPILE=best"]);
    }
}
