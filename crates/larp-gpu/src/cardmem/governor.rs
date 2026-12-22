//! VRAM-GOV, `LARP_VRAM_GOV=1` (off unless set; live: the control port's `vram_gov on|off`): one tier
//! of the card's memory, and by it the releases the layer already has.
//!
//! The releases are switches of their own that run always or never. This says when, by where the use
//! stands against our own lines, never by a share of the budget: natively the game rests at 85 to 91 %
//! of it (r144: 12.7 GB with Ray Reconstruction off, 13.2 GB with it on, of 14.6).
//!
//! | tier        | the use                                            | what runs |
//! |-------------|----------------------------------------------------|-----------|
//! | calm        | under the line (the target less the reserve)       | nothing   |
//! | near        | from the line to the target                        | whole-heap compaction, twins at rest, arenas idle 30 s |
//! | over target | past the target                                    | also empty texture heaps at once, through buffers and arenas idle 10 s |
//! | over budget | past the budget (Windows moves the rest to the PC) | the same at shorter ages, four times the compaction's time |
//!
//! It goes up after [`UP_FRAMES`] frames past a line and down once the use is [`CLEAR`] under the line
//! the tier begins at, or has been under it for [`DOWN_FRAMES`] frames ([`Steps`]).
//!
//! No release is new. The heaps are emptied by `LARP_RAM_TEX_HEAP_COMPACT`'s steps
//! (`crate::mips::drain`), empty ones go as with `LARP_RAM_TEX_HEAP_IDLE` (`crate::texheap`), twins as
//! with `LARP_RAM_TWIN_LAZY=3` (`crate::resource`; only at level 2, where a view slot can wait for the
//! twin's next use, and at 3 they go by themselves), arenas as with `LARP_RAM_PREPASS_IDLE`, through
//! buffers as with `LARP_RAM_VRAM_THROUGH_IDLE_S`. All are exact: what goes is made again, or filled
//! again, at its next use. A switch of theirs that is set works as before beside this one. The numbers
//! of the memory directory's copies are left out: a shader that reaches a page whose number was taken
//! back reads zeros for a frame.
//!
//! The frame's tick only decides the tier. What gives back runs on a thread of its own, once a second
//! while the tier is not calm and asleep otherwise. (A look of 6.8 ms in int100 was not in a frame: it
//! holds one texture's or one view slot's lock at a time, and only a title that makes or drops a view heap
//! waits for its pass over them.) The compaction runs where it always does, at a submission, within its
//! time a frame, but for the new places of the textures, which a thread beside makes.
//!
//! Of what a source gave back, what is made again within [`AGAIN_MS`] is counted, and doubles the
//! source's ages for as long ([`Source`]), so that nothing goes and comes back at the line. (The
//! compaction has no age; it is counted alone.)

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{Figures, Gate, place_bound};

const NAME: &str = "LARP_VRAM_GOV";

/// Where the card's use stands (module comment).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum Tier {
    Calm = 0,
    Near,
    OverTarget,
    OverBudget,
}

const TIERS: [Tier; 4] = [Tier::Calm, Tier::Near, Tier::OverTarget, Tier::OverBudget];

impl Tier {
    fn name(self) -> &'static str {
        ["calm", "near", "over target", "over budget"][self as usize]
    }

    /// The tier of `f` alone, with nothing before it.
    fn of(f: &Figures) -> Tier {
        if f.used > f.budget {
            Tier::OverBudget
        } else if f.used > f.target() {
            Tier::OverTarget
        } else if f.used > line(f) {
            Tier::Near
        } else {
            Tier::Calm
        }
    }

    /// The use past which this tier begins.
    fn begins(self, f: &Figures) -> u64 {
        match self {
            Tier::Calm => 0,
            Tier::Near => line(f),
            Tier::OverTarget => f.target(),
            Tier::OverBudget => f.budget,
        }
    }

    /// What runs in it.
    const fn plan(self) -> Plan {
        const NONE: Plan = Plan { compact_us: 0, heaps_ms: None, twins_ms: None, arenas_ms: None, through_ms: None };
        match self {
            Tier::Calm => NONE,
            Tier::Near => Plan { compact_us: 200, twins_ms: Some(10_000), arenas_ms: Some(30_000), ..NONE },
            Tier::OverTarget => Plan {
                compact_us: 200,
                heaps_ms: Some(0),
                twins_ms: Some(10_000),
                arenas_ms: Some(10_000),
                through_ms: Some(10_000),
            },
            Tier::OverBudget => Plan {
                compact_us: 800,
                heaps_ms: Some(0),
                twins_ms: Some(5_000),
                arenas_ms: Some(2_000),
                through_ms: Some(2_000),
            },
        }
    }
}

/// The line up to which all is calm: the target less the reserve, past which the kept mip textures
/// begin to be dropped (`crate::mips` `Store::trim`) and `LARP_PLACE_GATE=target` places no copies.
fn line(f: &Figures) -> u64 {
    place_bound(f, Gate::Target)
}

/// What a tier lets run: the compaction's microseconds a frame, and how long a thing of each source is
/// idle before it goes (`None`: it stays).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    compact_us: u64,
    heaps_ms: Option<u64>,
    twins_ms: Option<u64>,
    arenas_ms: Option<u64>,
    through_ms: Option<u64>,
}

/// Frames in a row past a line before the tier goes up.
const UP_FRAMES: u32 = 2;
/// The tier goes down once the use is this much under the line the tier begins at (for as many frames
/// as it takes to go up)...
const CLEAR: u64 = 256 << 20;
/// ... or has been under it for this many frames.
const DOWN_FRAMES: u32 = 600;

/// The tier with what holds it steady.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Steps {
    tier: Tier,
    /// Frames in a row past the tier's end, and the lowest tier seen in them.
    up: (u32, Tier),
    /// Frames in a row under its beginning, and those of them under by [`CLEAR`].
    under: u32,
    clear: u32,
}

impl Steps {
    const NEW: Steps = Steps { tier: Tier::Calm, up: (0, Tier::OverBudget), under: 0, clear: 0 };

    /// One frame's figures; the tier it was if it changed.
    fn step(&mut self, f: &Figures) -> Option<Tier> {
        let (was, now) = (self.tier, Tier::of(f));
        if now > was {
            (self.under, self.clear) = (0, 0);
            self.up = (self.up.0 + 1, self.up.1.min(now));
            if self.up.0 < UP_FRAMES {
                return None;
            }
            *self = Steps { tier: self.up.1, ..Steps::NEW };
            return Some(was);
        }
        self.up = Steps::NEW.up;
        if now == was {
            (self.under, self.clear) = (0, 0);
            return None;
        }
        self.under += 1;
        self.clear = if f.used.saturating_add(CLEAR) <= was.begins(f) { self.clear + 1 } else { 0 };
        if self.under < DOWN_FRAMES && self.clear < UP_FRAMES {
            return None;
        }
        *self = Steps { tier: now, ..Steps::NEW };
        Some(was)
    }
}

/// What gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Origin {
    /// Texture heaps that hold nothing.
    Heaps = 0,
    /// Texture heaps the compaction emptied.
    Compaction,
    /// Depth textures' twins.
    Twins,
    /// Mesh prepass arenas.
    Arenas,
    /// The buffers alias copies go through.
    Through,
}

const SOURCES: [&str; 5] = ["empty heaps", "heaps emptied by compaction", "twins", "arenas", "through buffers"];

/// What was given back and is made again within this long was given back too soon.
const AGAIN_MS: u64 = 60_000;
/// The least age of a source that waits longer for it (at once, twice as long, is still at once).
const AGAIN_LEAST_MS: u64 = 5_000;

/// What a source gave back, and what of it was made again soon after.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Source {
    times: u64,
    bytes: u64,
    again: u64,
    /// Given back in the last [`AGAIN_MS`] and not made again yet, and when the last of it was.
    recent: u64,
    at: u64,
    /// Its ages are doubled until then.
    until: u64,
}

impl Source {
    const NEW: Source = Source { times: 0, bytes: 0, again: 0, recent: 0, at: 0, until: 0 };

    fn gave(&mut self, times: u64, bytes: u64, now: u64) {
        if now.saturating_sub(self.at) > AGAIN_MS {
            self.recent = 0;
        }
        self.times += times;
        self.bytes += bytes;
        self.recent += bytes;
        self.at = now;
    }

    /// `bytes` of its kind were made: how many of them are what it gave back lately.
    fn made(&mut self, bytes: u64, now: u64) -> u64 {
        if self.recent == 0 || now.saturating_sub(self.at) > AGAIN_MS {
            return 0;
        }
        let again = bytes.min(self.recent);
        self.recent -= again;
        self.again += again;
        self.until = now + AGAIN_MS;
        again
    }

    /// The age in force for one of `ms`.
    fn age(&self, ms: u64, now: u64) -> u64 {
        if now < self.until { (2 * ms).max(AGAIN_LEAST_MS) } else { ms }
    }
}

static SOURCE: Mutex<[Source; SOURCES.len()]> = Mutex::new([Source::NEW; SOURCES.len()]);
/// Something was given back since the start: until then nothing can be made again.
static GAVE: AtomicBool = AtomicBool::new(false);

fn sources() -> MutexGuard<'static, [Source; SOURCES.len()]> {
    SOURCE.lock().unwrap_or_else(|e| e.into_inner())
}

/// `bytes` of the kind `origin` gives back were made. (Heaps: those of the compaction too.)
pub(crate) fn made(origin: Origin, bytes: u64) {
    if !gave_any() {
        return;
    }
    let (now, mut all) = (crate::host::now_ms(), sources());
    let again = all[origin as usize].made(bytes, now);
    if origin == Origin::Heaps && again < bytes {
        all[Origin::Compaction as usize].made(bytes - again, now);
    }
}

/// Whether [`made`] has anything to look for.
pub(crate) fn gave_any() -> bool {
    GAVE.load(Relaxed)
}

static ON: crate::texdrain::Live = crate::texdrain::Live::new();

fn asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim(), "1" | "on"))
}

/// `LARP_VRAM_GOV` in force.
pub(crate) fn on() -> bool {
    ON.get(at_launch) != 0
}

fn at_launch() -> u64 {
    let on = asked(std::env::var(NAME).ok().as_deref());
    if on {
        tracing::info!(
            "{NAME}=1: the card's memory in tiers (calm, near, over target, over budget); near and up the layer's own \
             releases run, calm nothing does"
        );
    }
    on.into()
}

/// The tier in force: calm with the switch off.
static TIER: AtomicU8 = AtomicU8::new(0);

fn tier() -> Tier {
    TIERS[usize::from(TIER.load(Relaxed)) & 3]
}

/// The compaction's time a frame in microseconds (`crate::compact`), `own` its own switch's: the longer
/// of that and the tier's.
pub(crate) fn compact_us(own: u64) -> u64 {
    own.max(tier().plan().compact_us)
}

/// A step of the compaction took `ns`.
pub(crate) fn compacted(ns: u64) {
    if TIER.load(Relaxed) != 0 {
        LONGEST_NS[0].fetch_max(ns, Relaxed);
    }
}

/// Since the start, in ns: the longest step of the compaction, look of the thread's and frame's tick.
static LONGEST_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// How long the use was in each tier, and the most it was.
#[derive(Clone, Copy, Debug)]
struct Spell {
    ns: [u64; TIERS.len()],
    peak: u64,
}

impl Spell {
    const NEW: Spell = Spell { ns: [0; TIERS.len()], peak: 0 };

    fn text(&self) -> String {
        let s = self.ns.map(|ns| ns as f64 / 1e9);
        format!(
            "calm {:.1}, near {:.1}, over target {:.1}, over budget {:.1} s, the most in use {} MB",
            s[0],
            s[1],
            s[2],
            s[3],
            self.peak >> 20
        )
    }
}

struct State {
    steps: Steps,
    /// The last frame's time, and since when the tier holds.
    last: Option<Instant>,
    since: Option<Instant>,
    /// What the sources had given back when it began.
    began: [Source; SOURCES.len()],
    /// The budget last told of, and how often it was.
    budget: u64,
    moves: u64,
    /// Since the last line, and since the start.
    spells: [Spell; 2],
}

impl State {
    const NEW: State = State {
        steps: Steps::NEW,
        last: None,
        since: None,
        began: [Source::NEW; SOURCES.len()],
        budget: 0,
        moves: 0,
        spells: [Spell::NEW; 2],
    };

    /// A frame at `now`: the tier it was if it changed, and the budget it was if that moved far.
    fn frame(&mut self, f: &Figures, now: Instant) -> (Option<Tier>, Option<u64>) {
        let ns = self.last.map_or(0, |at| now.saturating_duration_since(at).as_nanos() as u64);
        self.last = Some(now);
        self.since.get_or_insert(now);
        // (By where the use is, not by the tier held: a drive is judged by the seconds past a line.)
        let at = Tier::of(f) as usize;
        for spell in &mut self.spells {
            spell.ns[at] += ns;
            spell.peak = spell.peak.max(f.used);
        }
        let was = self.budget;
        let far = was != 0 && was.abs_diff(f.budget) >= BUDGET_MOVED;
        if was == 0 || far {
            self.budget = f.budget;
        }
        self.moves += u64::from(far);
        (self.steps.step(f), far.then_some(was))
    }
}

/// The budget is told of when it moved by this much.
const BUDGET_MOVED: u64 = 64 << 20;

static STATE: Mutex<State> = Mutex::new(State::NEW);

fn figures_text(f: &Figures) -> String {
    format!("use {} of budget {} MB (line {}, target {})", f.used >> 20, f.budget >> 20, line(f) >> 20, f.target() >> 20)
}

/// What the sources gave back between `from` and `now`: each one's MB, then what was made again.
fn given_text(from: &[Source; SOURCES.len()], now: &[Source; SOURCES.len()]) -> String {
    let mut again = 0;
    let parts: Vec<String> = SOURCES
        .iter()
        .zip(from.iter().zip(now))
        .map(|(name, (was, is))| {
            again += is.again - was.again;
            format!("{name} {} MB ({})", (is.bytes - was.bytes) >> 20, is.times - was.times)
        })
        .collect();
    format!("{}; made again within 60 s {} MB", parts.join(", "), again >> 20)
}

/// Once a title frame (`crate::frame`): the tier by this frame's figures. Nothing with the switch off.
pub(crate) fn tick() {
    if !on() {
        return;
    }
    let from = Instant::now();
    // (Before the lock: the look has one of its own and asks the system.)
    let Some(f) = super::figures() else { return };
    let Ok(mut state) = STATE.try_lock() else { return };
    // (Set off live meanwhile, under this lock.)
    if !on() {
        return;
    }
    let held = state.since.map_or(Duration::ZERO, |since| from.saturating_duration_since(since));
    let (was, budget) = state.frame(&f, from);
    let now = state.steps.tier;
    let mut told = None;
    if let Some(was) = was {
        TIER.store(now as u8, Relaxed);
        state.since = Some(from);
        let given = *sources();
        told = Some((was, given_text(&std::mem::replace(&mut state.began, given), &given)));
    }
    drop(state);
    if let Some(budget) = budget {
        tracing::info!("card governor ({NAME}): budget moved {:+} MB; {}", (f.budget as i64 - budget as i64) >> 20, figures_text(&f));
    }
    if let Some((was, given)) = told {
        wake();
        tracing::info!(
            "card governor ({NAME}): tier {} -> {} after {:.1} s; {}; let go in the tier left: {given}",
            was.name(),
            now.name(),
            held.as_secs_f64(),
            figures_text(&f),
        );
    }
    LONGEST_NS[2].fetch_max(from.elapsed().as_nanos() as u64, Relaxed);
}

/// The control port's `vram_gov`: from the next frame; what it was. Off, the tier is calm at once and
/// what was given back is made again at its next use.
pub fn set_vram_gov_live(on: bool) -> bool {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let was = ON.set(on.into(), at_launch) != 0;
    if on || !was {
        return was;
    }
    TIER.store(0, Relaxed);
    let whole = state.spells[1];
    // (The time off is no tier's; the totals go on.)
    *state = State { spells: [Spell::NEW, whole], moves: state.moves, began: *sources(), ..State::NEW };
    drop(state);
    wake();
    tracing::info!("card governor ({NAME}): off; {}", totals(&whole));
    was
}

fn totals(whole: &Spell) -> String {
    format!("since the start: {}; let go: {}", whole.text(), given_text(&[Source::NEW; SOURCES.len()], &sources()))
}

/// With the card memory lines, every 5 s (`crate::vramcut::line`). Nothing with the switch off.
pub(crate) fn report() {
    if !on() {
        return;
    }
    let Some(f) = super::last_figures() else { return };
    let (tier, held, lately, whole, moves) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let lately = std::mem::replace(&mut state.spells[0], Spell::NEW);
        (state.steps.tier, state.since.map_or(0.0, |at| at.elapsed().as_secs_f64()), lately, state.spells[1], state.moves)
    };
    let [compaction, look, frame] = LONGEST_NS.each_ref().map(|ns| ns.load(Relaxed) as f64 / 1e6);
    tracing::info!(
        "  card governor ({NAME}): tier {} for {held:.1} s; {}; since the last line: {}; {}; the budget moved by 64 MB or more \
         {moves} times; the longest compaction step {compaction:.2} ms, look of its thread {look:.2} ms, frame's tick {frame:.2} ms{}{}",
        tier.name(),
        figures_text(&f),
        lately.text(),
        totals(&whole),
        if crate::compact::drain_own() { "; the compaction runs by its own switch and is not counted here" } else { "" },
        crate::resource::twins_governed().err().unwrap_or(""),
    );
}

static THREAD: OnceLock<Option<std::thread::Thread>> = OnceLock::new();

/// The tier changed: the thread looks now. It is started the first time.
fn wake() {
    let thread = THREAD.get_or_init(|| match std::thread::Builder::new().name("larp-vram-gov".into()).spawn(run) {
        Ok(thread) => Some(thread.thread().clone()),
        Err(e) => {
            tracing::warn!("{NAME}: no thread to give memory back, only the compaction runs: {e}");
            None
        }
    });
    if let Some(thread) = thread {
        thread.unpark();
    }
}

/// Between two looks, and the least between a twin's taking and its going (`crate::resource`'s own thread
/// has the same).
const LOOK: Duration = Duration::from_secs(1);
const TAKEN_MS: u64 = 2_000;

fn run() {
    let mut worker = Worker::default();
    loop {
        let from = Instant::now();
        let tier = tier();
        let more = worker.look(tier, crate::host::now_ms());
        LONGEST_NS[1].fetch_max(from.elapsed().as_nanos() as u64, Relaxed);
        if more {
            std::thread::park_timeout(LOOK);
        } else {
            std::thread::park();
        }
    }
}

/// What the thread keeps between its looks.
#[derive(Default)]
struct Worker {
    /// The compaction's count of heaps emptied at the last look; `None`: the tier was calm.
    emptied: Option<u64>,
    /// Twins taken out of their textures, and when: a thread that asked for one just before has made
    /// its view by the time they go.
    taken: Vec<(u64, crate::resource::TwinsTaken)>,
}

impl Worker {
    /// One look at `now` (ms) in `tier`; whether another is to follow by itself.
    fn look(&mut self, tier: Tier, now: u64) -> bool {
        self.taken.retain_mut(|(at, twins)| {
            let stays = now.saturating_sub(*at) < TAKEN_MS;
            if !stays {
                twins.let_go();
            }
            stays
        });
        let own = crate::compact::drain_own();
        let emptied = crate::mips::drained()[3];
        if let Some(was) = self.emptied
            && !own
        {
            let heaps = emptied.saturating_sub(was);
            gave(tier, Origin::Compaction, heaps, heaps * crate::texheap::block(), now);
        }
        if tier == Tier::Calm {
            if self.emptied.take().is_some() && !own {
                // (What the compaction found and has not moved.)
                crate::mips::drain_off();
            }
            return !self.taken.is_empty();
        }
        if self.emptied.replace(emptied).is_none() {
            crate::resource::note_twins_made();
        }
        let plan = tier.plan();
        let age = |origin: Origin, ms: Option<u64>| ms.map(|ms| sources()[origin as usize].age(ms, now));
        if let Some(ms) = age(Origin::Heaps, plan.heaps_ms) {
            let bytes = crate::texheap::give_back_empty(ms);
            gave(tier, Origin::Heaps, bytes / crate::texheap::block().max(1), bytes, now);
        }
        if let Some(ms) = age(Origin::Twins, plan.twins_ms)
            && crate::resource::twins_governed().is_ok()
            && let Some(twins) = crate::resource::take_twins(now, ms)
        {
            let (count, bytes) = twins.size();
            self.taken.push((now, twins));
            gave(tier, Origin::Twins, count, bytes, now);
        }
        if let Some(ms) = age(Origin::Arenas, plan.arenas_ms) {
            let (count, bytes) = crate::prepass_recovery::give_back_idle(Duration::from_millis(ms));
            gave(tier, Origin::Arenas, count, bytes, now);
        }
        if let Some(ms) = age(Origin::Through, plan.through_ms) {
            let (count, bytes) = crate::texture::let_go_through(ms, now);
            gave(tier, Origin::Through, count, bytes, now);
        }
        true
    }
}

/// `origin` gave back `bytes` in `times` pieces: counted and said.
fn gave(tier: Tier, origin: Origin, times: u64, bytes: u64, now: u64) {
    if times == 0 {
        return;
    }
    let so_far = {
        let mut all = sources();
        all[origin as usize].gave(times, bytes, now);
        all[origin as usize].bytes
    };
    GAVE.store(true, Relaxed);
    tracing::info!(
        "card governor ({NAME}): let go {} {} MB ({times}), {} MB since the start; tier {}{}",
        SOURCES[origin as usize],
        bytes >> 20,
        so_far >> 20,
        tier.name(),
        super::last_figures().map_or(String::new(), |f| format!(", {}", figures_text(&f))),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    /// A budget of 14,656 MB (r144's was 14,663): the target is 13,740 MB, the line 12,824.
    fn at(used: u64) -> Figures {
        Figures { budget: 14_656 * MB, system: 14_656 * MB, used: used * MB }
    }

    fn after(steps: &mut Steps, used: u64, frames: u32) -> Tier {
        for _ in 0..frames {
            steps.step(&at(used));
        }
        steps.tier
    }

    #[test]
    fn the_switch_is_off_unless_asked() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("x")] {
            assert!(!asked(off), "{off:?}");
        }
        assert!(asked(Some("1")) && asked(Some(" on ")));
    }

    /// Off, or calm, nothing is asked of any release. Must fail: a calm tier that gives the compaction time.
    #[test]
    fn calm_does_no_work_and_leaves_the_compactions_own_switch_alone() {
        let plan = Tier::Calm.plan();
        assert_eq!(plan.compact_us, 0);
        assert!([plan.heaps_ms, plan.twins_ms, plan.arenas_ms, plan.through_ms].iter().all(Option::is_none));
        // No test sets the tier: it is what a run with the switch off has.
        assert_eq!(tier(), Tier::Calm);
        assert_eq!([0, 200, 350].map(compact_us), [0, 200, 350]);
    }

    #[test]
    fn a_higher_tier_asks_for_no_less() {
        let least = |ms: Option<u64>| ms.unwrap_or(u64::MAX);
        for two in TIERS.windows(2) {
            let (low, high) = (two[0].plan(), two[1].plan());
            assert!(low.compact_us <= high.compact_us);
            for (l, h) in [
                (low.heaps_ms, high.heaps_ms),
                (low.twins_ms, high.twins_ms),
                (low.arenas_ms, high.arenas_ms),
                (low.through_ms, high.through_ms),
            ] {
                assert!(least(l) >= least(h), "{two:?}");
            }
        }
        assert_eq!(Tier::Near.plan().heaps_ms, None, "near leaves the pools their empty heap");
    }

    #[test]
    fn the_tiers_begin_at_our_own_lines() {
        assert_eq!((line(&at(0)) / MB, at(0).target() / MB), (12_824, 13_740));
        let tier = |used| Tier::of(&at(used));
        assert_eq!([12_000, 12_715, 12_824].map(tier), [Tier::Calm; 3]);
        assert_eq!([12_825, 13_229, 13_740].map(tier), [Tier::Near; 3]);
        assert_eq!([13_741, 14_100, 14_656].map(tier), [Tier::OverTarget; 3]);
        assert_eq!(tier(14_657), Tier::OverBudget);
        for t in &TIERS[1..] {
            let begins = t.begins(&at(0));
            assert!(Tier::of(&Figures { used: begins, ..at(0) }) < *t);
            assert_eq!(Tier::of(&Figures { used: begins + 1, ..at(0) }), *t);
        }
    }

    #[test]
    fn it_goes_up_after_two_frames_to_what_both_reached() {
        let mut s = Steps::NEW;
        assert_eq!(after(&mut s, 13_000, 1), Tier::Calm);
        assert_eq!(after(&mut s, 12_000, 1), Tier::Calm);
        assert_eq!(after(&mut s, 13_000, 1), Tier::Calm, "two frames in a row");
        assert_eq!(s.step(&at(15_000)), Some(Tier::Calm));
        assert_eq!(s.tier, Tier::Near);
        assert_eq!(after(&mut s, 15_000, 2), Tier::OverBudget);
    }

    /// Must fail: down as soon as the use is under the line, which flips at every frame there.
    #[test]
    fn it_goes_down_well_under_the_line_or_after_a_while_under_it() {
        let near = Steps { tier: Tier::Near, ..Steps::NEW };
        let mut s = near;
        assert_eq!(after(&mut s, 12_800, DOWN_FRAMES - 1), Tier::Near);
        assert_eq!(after(&mut s, 12_900, 1), Tier::Near, "past it again: counted anew");
        assert_eq!(after(&mut s, 12_800, DOWN_FRAMES - 1), Tier::Near);
        assert_eq!(after(&mut s, 12_800, 1), Tier::Calm);
        let mut s = near;
        assert_eq!(after(&mut s, 12_568, 1), Tier::Near);
        assert_eq!(after(&mut s, 12_568, 1), Tier::Calm);
        // From over the budget to where the use is, by the line of the tier left.
        let mut s = Steps { tier: Tier::OverBudget, ..Steps::NEW };
        assert_eq!(after(&mut s, 14_500, 100), Tier::OverBudget);
        assert_eq!(after(&mut s, 14_100, 2), Tier::OverTarget);
        assert_eq!(after(&mut s, 13_000, 2), Tier::Near);
    }

    /// The two drives of 21 Dec, a look every 5 s of about 200 frames: with Ray Reconstruction off the
    /// governor has nothing to do, with it on it is near from the world's loading to the end.
    #[test]
    fn the_drives_of_r144_are_calm_and_near() {
        let run = |uses: &[u64]| {
            let mut s = Steps::NEW;
            let mut changes = 0;
            for &used in uses {
                for _ in 0..200 {
                    changes += u32::from(s.step(&at(used)).is_some());
                }
            }
            (s.tier, changes)
        };
        assert_eq!(run(&[11_293, 11_838, 12_472, 12_220, 12_577, 12_190, 12_715, 12_671, 12_533]), (Tier::Calm, 0));
        assert_eq!(run(&[9_193, 12_085, 12_747, 12_946, 13_015, 12_886, 13_229, 13_033, 13_000, 13_225]), (Tier::Near, 1));
    }

    #[test]
    fn seconds_and_the_peak_are_by_the_use_and_a_far_budget_is_told() {
        let mut state = State::NEW;
        let start = Instant::now();
        let s = |n| start + Duration::from_secs(n);
        assert_eq!(state.frame(&at(12_000), s(0)), (None, None));
        assert_eq!(state.frame(&at(13_000), s(1)), (None, None));
        assert_eq!(state.frame(&at(13_900), s(3)), (Some(Tier::Calm), None));
        assert_eq!(state.steps.tier, Tier::Near);
        state.frame(&at(14_700), s(4));
        assert_eq!(state.spells[1].ns.map(|ns| ns / 1_000_000_000), [0, 1, 2, 1]);
        assert_eq!(state.spells[0].peak, 14_700 * MB);
        let budget = |mb: u64| Figures { budget: mb * MB, ..at(12_000) };
        assert_eq!(state.frame(&budget(14_620), s(5)).1, None);
        assert_eq!(state.frame(&budget(14_592), s(6)).1, Some(14_656 * MB));
        assert_eq!(state.moves, 1);
    }

    /// Must fail: something made long after counted, or more than was given back.
    #[test]
    fn what_is_made_again_soon_doubles_the_age_for_a_minute() {
        let mut s = Source::NEW;
        assert_eq!(s.made(64, 1_000), 0, "nothing was given back");
        s.gave(1, 100, 10_000);
        assert_eq!(s.age(10_000, 11_000), 10_000);
        assert_eq!(s.made(64, 20_000), 64);
        assert_eq!(s.made(64, 21_000), 36);
        assert_eq!((s.again, s.made(64, 22_000)), (100, 0));
        assert_eq!([10_000, 0].map(|ms| s.age(ms, 80_000)), [20_000, AGAIN_LEAST_MS]);
        assert_eq!(s.age(10_000, 81_000), 10_000);
        s.gave(1, 100, 100_000);
        assert_eq!(s.made(64, 100_001 + AGAIN_MS), 0);
        // What was given back before that minute does not count with what is given back now.
        s.gave(1, 10, 200_000);
        assert_eq!(s.made(64, 200_001), 10);
    }

    #[test]
    fn the_text_says_each_source_and_what_came_back() {
        let was = [Source::NEW; SOURCES.len()];
        let mut now = was;
        now[Origin::Twins as usize].gave(295, 265 * MB, 5);
        now[Origin::Heaps as usize].gave(1, 64 * MB, 5);
        now[Origin::Heaps as usize].made(64 * MB, 6);
        assert_eq!(
            given_text(&was, &now),
            "empty heaps 64 MB (1), heaps emptied by compaction 0 MB (0), twins 265 MB (295), arenas 0 MB (0), through buffers \
             0 MB (0); made again within 60 s 64 MB"
        );
    }
}
