//! MEM-PRO2 round 8: the card's memory (VRAM) the layer holds that nothing reads in play, and
//! its release. Every switch is off by default and runtime-only (the `LARP_RAM_` prefix, and
//! named in `crate::pipeline::manifest`'s `RUNTIME_ONLY`); each says once that it is on and
//! has a proof line every 5 s (the host's frame-rate report, [`line`]): MB released, MB brought
//! back, and the waits it caused.
//!
//! - `LARP_RAM_VRAM_HOLDERS=1`: a line ranking what of the layer's pools nothing read lately:
//!   the texture objects no submission named in 10 s (by the lists' tracked uses: what shaders
//!   read through a view picked from a heap is not tracked, so this is an upper bound), the
//!   layer's own parts of that pool (depth twins, the buffers alias and stencil copies go
//!   through), the title memory copies two copies hold at once and the windows only a view slot
//!   keeps, the kept mip textures by age and their hits, the streamed geometry's buffers against
//!   the live pieces in them, upload and staging.
//! - `LARP_RAM_VRAM_KEPT_AGE_S=<s>` (1..3600): kept mip textures (`crate::mips`, a cache of
//!   textures no handle shows) go after `s` seconds kept. No draw reads one (no user), so no draw
//!   waits; a name asked again is read again by the title's streaming (brought back).
//! - `LARP_RAM_VRAM_THROUGH_IDLE_S=<s>` (1..3600): the buffers alias copies go through
//!   (`crate::texture` `THROUGH`, one per placed view, kept for the run) go after `s` seconds
//!   unused. A list that used one holds it until reset; the next copy makes one again on the
//!   recording thread (brought back; CPU time, no card wait).
//! - `LARP_RAM_TILES_ON_COPY=1`: streamed geometry's new tile mappings go to the copy queue
//!   ahead of the copies that fill them, not to the graphics queue (`crate::sparse` `send`,
//!   `Host::tiles_map_on_copy`). With `LARP_RAM_GEOMETRY_TILED=1` (tile-mapped geometry on this
//!   card) it removes the copy queue's wait behind the graphics queue's backlog for each new
//!   chunk. Its waits: the copy queue behind an unmapping of the same chunk the card had not run.
//!
//! `LARP_VRAM_OVER=1` ([`over`]; off): while the card is past its budget the title's far streamed textures
//! are thinned, the one release here that changes a picture.
//!
//! `LARP_TEX_CENSUS=1` ([`census`]): what became of each texture object since it was made (never named,
//! named by barriers alone, never written, idle for how long), every 30 s.
//!
//! Every build: the peak of the card's memory in use since play began (the first 5 s window
//! of 500 draws a frame or more), sampled once a frame (`crate::cardmem`), ends the host's
//! card memory line, and a line behind it says what of the layer's own only waits
//! (`crate::prepass_recovery::text`), was never asked for (`crate::resource::twins_text`), never
//! written (`crate::host::card_constants_text`) or is free between textures
//! (`crate::texheap::text`), one what each part of the card's memory is and by how much it moved
//! ([`parts_line`]: when the use or a part moved by 128 MB, and once a minute), and one more what the place gate kept off
//! the card (`crate::cardmem::refusals`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) mod census;
pub(crate) mod over;

/// `1` or `on`: on.
fn on_of(v: Option<&str>) -> bool {
    v.is_some_and(|s| matches!(s.trim(), "1" | "on"))
}

/// Seconds, 1 to 3600; anything else: off.
fn secs_of(v: Option<&str>) -> Option<u64> {
    v?.trim().parse::<u64>().ok().filter(|s| (1..=3600).contains(s))
}

/// `LARP_RAM_VRAM_HOLDERS`, read once.
pub(crate) fn holders() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_of(std::env::var("LARP_RAM_VRAM_HOLDERS").ok().as_deref());
        if on {
            tracing::info!(
                "MEM-PRO2 LARP_RAM_VRAM_HOLDERS on: what of the layer's card memory nothing read lately, every 5 s"
            );
        }
        on
    })
}

/// `LARP_RAM_VRAM_KEPT_AGE_S`, read once.
pub(crate) fn kept_age_s() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        let s = secs_of(std::env::var("LARP_RAM_VRAM_KEPT_AGE_S").ok().as_deref());
        if let Some(s) = s {
            tracing::info!(
                seconds = s,
                "MEM-PRO2 LARP_RAM_VRAM_KEPT_AGE_S on: kept mip textures (no user, no draw reads them) go after this long kept"
            );
        }
        s
    })
}

/// `LARP_RAM_VRAM_THROUGH_IDLE_S`, read once.
pub(crate) fn through_idle_s() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        let s = secs_of(std::env::var("LARP_RAM_VRAM_THROUGH_IDLE_S").ok().as_deref());
        if let Some(s) = s {
            tracing::info!(
                seconds = s,
                "MEM-PRO2 LARP_RAM_VRAM_THROUGH_IDLE_S on: alias copies' through buffers unused this long go (made again at the next copy)"
            );
        }
        s
    })
}

/// `LARP_RAM_TILES_ON_COPY`, read once.
pub(crate) fn tiles_on_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_of(std::env::var("LARP_RAM_TILES_ON_COPY").ok().as_deref());
        if on {
            tracing::info!(
                "MEM-PRO2 LARP_RAM_TILES_ON_COPY on: streamed geometry's new tile mappings on the copy queue, ahead of its \
                 copies (not on the graphics queue the copy queue waited behind)"
            );
        }
        on
    })
}

/// A release's counts: since the last proof line and since the start, of what was released
/// (count, bytes), brought back (count, bytes), and the waits it caused.
pub(crate) struct Proof {
    released: [AtomicU64; 2],
    back: [AtomicU64; 2],
    waits: AtomicU64,
    total: [AtomicU64; 5],
}

impl Proof {
    const fn new() -> Proof {
        Proof {
            released: [const { AtomicU64::new(0) }; 2],
            back: [const { AtomicU64::new(0) }; 2],
            waits: AtomicU64::new(0),
            total: [const { AtomicU64::new(0) }; 5],
        }
    }

    pub(crate) fn released(&self, bytes: u64) {
        self.released[0].fetch_add(1, Relaxed);
        self.released[1].fetch_add(bytes, Relaxed);
        self.total[0].fetch_add(1, Relaxed);
        self.total[1].fetch_add(bytes, Relaxed);
    }

    pub(crate) fn back(&self, bytes: u64) {
        self.back[0].fetch_add(1, Relaxed);
        self.back[1].fetch_add(bytes, Relaxed);
        self.total[2].fetch_add(1, Relaxed);
        self.total[3].fetch_add(bytes, Relaxed);
    }

    pub(crate) fn waited(&self) {
        self.waits.fetch_add(1, Relaxed);
        self.total[4].fetch_add(1, Relaxed);
    }

    /// The counts since the last call, then since the start: released (n, MB), back (n, MB),
    /// waits.
    fn take(&self) -> ([u64; 5], [u64; 5]) {
        let mb = |b: u64| b >> 20;
        let now = [
            self.released[0].swap(0, Relaxed),
            mb(self.released[1].swap(0, Relaxed)),
            self.back[0].swap(0, Relaxed),
            mb(self.back[1].swap(0, Relaxed)),
            self.waits.swap(0, Relaxed),
        ];
        let t = self.total.each_ref().map(|a| a.load(Relaxed));
        (now, [t[0], mb(t[1]), t[2], mb(t[3]), t[4]])
    }
}

/// `LARP_RAM_VRAM_KEPT_AGE_S`'s counts (`crate::mips`).
pub(crate) static KEPT: Proof = Proof::new();
/// `LARP_RAM_VRAM_THROUGH_IDLE_S`'s counts (`crate::texture`).
pub(crate) static THROUGH: Proof = Proof::new();
/// `LARP_RAM_TILES_ON_COPY`'s counts (`crate::sparse`): released is chunks mapped on the copy
/// queue in place of the graphics queue (their bytes), waits the copy queue's waits for an
/// unmapping.
pub(crate) static TILES: Proof = Proof::new();

/// Kept mip textures found again since the last holders' line (count, bytes).
static KEPT_HITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A kept mip texture of `bytes` was found again (`crate::mips` `Store::find`).
pub(crate) fn kept_hit(bytes: u64) {
    KEPT_HITS[0].fetch_add(1, Relaxed);
    KEPT_HITS[1].fetch_add(bytes, Relaxed);
}

/// How long a texture object counts as named lately, and how long a key is remembered.
const NAMED_MS: u64 = 10_000;
const NAMED_FORGET_MS: u64 = 120_000;

/// `LARP_RAM_VRAM_HOLDERS`: texture objects by host copy, the last time a submission named one
/// (`crate::host::now_ms`) and its bytes in the texture objects' pool (0: of another pool, or a
/// part of the layer's own).
static NAMED: Mutex<Option<HashMap<usize, (u64, u64)>>> = Mutex::new(None);

/// A submission names host copy `key` of `texture` (`Host` `Touch::of`, with the holders on).
pub(crate) fn texture_named(key: usize, texture: &ID3D12Resource) {
    let now = crate::host::now_ms();
    let mut g = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let map = g.get_or_insert_with(HashMap::new);
    map.entry(key)
        .and_modify(|e| e.0 = now)
        .or_insert_with(|| {
            let bytes = match crate::hostmem::tagged(texture) {
                Some((crate::hostmem::Pool::Textures, 0, bytes)) => bytes,
                _ => 0,
            };
            (now, bytes)
        });
}

/// The texture objects' bytes named in the last [`NAMED_MS`] (keys not named for
/// [`NAMED_FORGET_MS`] are forgotten: a host copy's address can name another later).
fn named_lately() -> (u64, u64) {
    let now = crate::host::now_ms();
    let mut g = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = g.as_mut() else { return (0, 0) };
    map.retain(|_, e| e.0 + NAMED_FORGET_MS > now);
    map.values().filter(|e| e.0 + NAMED_MS > now && e.1 > 0).fold((0, 0), |(n, b), e| (n + 1, b + e.1))
}

/// Whether play has begun (the first window of 500 draws a frame), and the peak of the card's
/// own memory in use since.
static PLAY: AtomicBool = AtomicBool::new(false);
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The card's own memory in use, `used` bytes (`crate::cardmem` once a frame, and the 5 s line).
pub(crate) fn note_used(used: u64) {
    if PLAY.load(Relaxed) {
        PEAK.fetch_max(used, Relaxed);
    }
}

/// The 5 s report's draws a frame: play begins at the first window of 500 or more.
pub(crate) fn note_draws(draws: f64) {
    if draws >= 500.0 {
        PLAY.store(true, Relaxed);
    }
}

/// The card memory line's ending: the peak since play began (none before).
pub(crate) fn peak_text(used: u64) -> String {
    note_used(used);
    if !PLAY.load(Relaxed) {
        return String::new();
    }
    format!("; in use now {} MB, peak in play {} MB", used >> 20, PEAK.load(Relaxed) >> 20)
}

/// The card's memory in use by the system's count, and what it is made of: the account's pools
/// there, the free space in the layer's heaps, and what no pool has (which closes the sum; under 0
/// where the system's count is the older of the two).
#[derive(Clone, Default, PartialEq, Debug)]
struct Parts {
    used: i64,
    parts: Vec<(&'static str, i64)>,
    pipelines: u64,
}

/// What [`Parts`] has no pool for. Each of the features and view heaps is in the log where it is
/// made (`Host::log_video_memory`); the driver's and the pipelines' part is nowhere else.
const NO_POOL: &str = "in no pool (the runtime's and the driver's, DLSS's features, the swap chain, pipelines, descriptor heaps)";

impl Parts {
    fn new(used: u64, pools: Vec<(&'static str, u64)>, free: [(&'static str, u64); 2], pipelines: u64) -> Parts {
        let mut parts: Vec<_> = pools.into_iter().chain(free).map(|(name, b)| (name, b as i64)).collect();
        let no_pool = used as i64 - parts.iter().map(|p| p.1).sum::<i64>();
        parts.push((NO_POOL, no_pool));
        Parts { used: used as i64, parts, pipelines }
    }

    fn now(used: u64) -> Parts {
        use crate::hostmem::{Place, now};
        let a = now();
        let pools = a.largest(Place::Card).into_iter().map(|(p, b)| (p.name(), b)).collect();
        let streamed = a.streamed_free;
        let free = [
            ("free in the streamed textures' heaps", streamed),
            ("free in the layer's other heaps", a.free[Place::Card as usize].saturating_sub(streamed)),
        ];
        let [made, loaded, ..] = crate::pipeline::host_counts();
        Parts::new(used, pools, free, made + loaded)
    }

    fn of(&self, name: &str) -> i64 {
        self.parts.iter().find(|p| p.0 == name).map_or(0, |p| p.1)
    }

    /// The parts here or in `was`, with what each moved by since, the most moved first.
    fn moved(&self, was: &Parts) -> Vec<(&'static str, i64, i64)> {
        let gone = was.parts.iter().filter(|p| !self.parts.iter().any(|q| q.0 == p.0)).map(|p| (p.0, 0));
        let mut all: Vec<_> =
            self.parts.iter().copied().chain(gone).map(|(name, bytes)| (name, bytes, bytes - was.of(name))).collect();
        all.sort_by_key(|&(_, bytes, by)| std::cmp::Reverse((by.abs(), bytes)));
        all
    }

    /// Whether the line is due: the use, or a part of it, moved by [`MOVED`] since `was`.
    fn far_from(&self, was: &Parts) -> bool {
        (self.used - was.used).abs() >= MOVED || self.moved(was).first().is_some_and(|p| p.2.abs() >= MOVED)
    }

    /// The line's text, `secs` after `was`: every part of 16 MB or more, or that moved by one.
    fn text(&self, was: &Parts, secs: u64) -> String {
        use std::fmt::Write;
        const MB: i64 = 1 << 20;
        let mut s = format!("in use {} ({:+} in {secs} s)", self.used / MB, (self.used - was.used) / MB);
        let mut small = 0;
        for (name, bytes, by) in self.moved(was) {
            if bytes.abs() < 16 * MB && by.abs() < MB {
                small += bytes;
                continue;
            }
            let _ = write!(s, "; {name} {} ({:+})", bytes / MB, by / MB);
            if name == NO_POOL {
                let _ = write!(s, ", host pipelines {} ({:+})", self.pipelines, self.pipelines as i64 - was.pipelines as i64);
            }
        }
        let _ = write!(s, "; the rest {}", small / MB);
        s
    }
}

/// By how much the use or a part of it has to move for the line to come before its minute.
const MOVED: i64 = 128 << 20;

/// VRAM2: what the card's memory in use is made of and by how much each part moved since the line
/// before, in every build. The account by pool (`crate::hostmem`) comes every 30 s and only with
/// `LARP_HOSTMEM_INFO`, so a rise of 763 MB within 5 s at the end of a run had no line that named
/// it. `used`: the system's count.
fn parts_line(used: u64) {
    static LAST: Mutex<Option<(std::time::Instant, Parts)>> = Mutex::new(None);
    let now = Parts::now(used);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (secs, was) = match &*last {
        None => (0, Parts::default()),
        Some((at, was)) => (at.elapsed().as_secs(), was.clone()),
    };
    if last.is_some() && secs < 60 && !now.far_from(&was) {
        return;
    }
    // (The buffers of streamed geometry are in the account whole, whatever lies in them.)
    let [pieces, own, resting, buffers] = crate::pieces::held();
    tracing::info!(
        "  card memory by part, MB: {}; live geometry pieces {} in {buffers} large buffers, {} in buffers of their own, {} \
         resting",
        now.text(&was, secs),
        pieces >> 20,
        own >> 20,
        resting >> 20
    );
    *last = Some((std::time::Instant::now(), now));
}

/// A part that moves is named with its size and what it moved by, the moves add up to the use's,
/// and what no pool has closes the sum. Must fail: a pool that is gone left out (its bytes would
/// show as the others').
#[cfg(test)]
#[test]
fn the_parts_line_says_what_moved_and_adds_up() {
    const MB: u64 = 1 << 20;
    let free = |streamed, other| [("free streamed", streamed * MB), ("free other", other * MB)];
    let was = Parts::new(12_000 * MB, vec![("textures", 5_000 * MB), ("geometry", 1_000 * MB), ("sharpening", 40 * MB)], free(300, 0), 10);
    let now = Parts::new(12_763 * MB, vec![("textures", 5_200 * MB), ("geometry", 1_256 * MB), ("read-backs", 3 * MB)], free(600, 0), 14);
    assert_eq!(was.of(NO_POOL), (12_000 - 6_340) * MB as i64);
    let moved = now.moved(&was);
    assert_eq!(moved.iter().map(|p| p.2).sum::<i64>(), now.used - was.used);
    assert_eq!(moved[0], ("free streamed", 600 * MB as i64, 300 * MB as i64));
    assert!(moved.contains(&("sharpening", 0, -40 * MB as i64)));
    let text = now.text(&was, 5);
    assert!(text.starts_with("in use 12763 (+763 in 5 s); free streamed 600 (+300); geometry 1256 (+256); textures 5200 (+200)"), "{text}");
    assert!(text.contains("sharpening 0 (-40)") && text.contains(", host pipelines 14 (+4)"), "{text}");
    // Due by the use, by a part that moved against another, and not by little.
    assert!(now.far_from(&was));
    let shifted = Parts::new(12_000 * MB, vec![("textures", 4_800 * MB), ("geometry", 1_200 * MB), ("sharpening", 40 * MB)], free(300, 0), 10);
    assert!(shifted.far_from(&was));
    let little = Parts::new(12_100 * MB, vec![("textures", 5_100 * MB), ("geometry", 1_000 * MB), ("sharpening", 40 * MB)], free(300, 0), 10);
    assert!(!little.far_from(&was) && !was.far_from(&was));
}

/// The proof lines of the switches that are on and the holders' line, every 5 s (the host's
/// frame-rate report).
pub(crate) fn line() {
    let own = [
        crate::prepass_recovery::text(),
        crate::resource::twins_text(),
        crate::host::card_constants_text(),
        crate::texheap::text(),
        crate::reuse::small::text(),
    ];
    let own: Vec<String> = own.into_iter().filter(|t| !t.is_empty()).collect();
    if !own.is_empty() {
        tracing::info!("  card memory, of the layer's own: {}", own.join("; "));
    }
    if let Some(figures) = crate::cardmem::last_figures() {
        parts_line(figures.used);
    }
    tracing::info!("  card memory, {}", crate::cardmem::refusals::text());
    crate::cardmem::governor::report();
    crate::pager::fit::report();
    crate::poolheap::line();
    over::report();
    if through_idle_s().is_some() {
        // Also when no alias copy runs (the sweep is otherwise at a copy).
        crate::texture::sweep_through();
    }
    for (on, name, what, proof) in [
        (
            kept_age_s().is_some(),
            "LARP_RAM_VRAM_KEPT_AGE_S",
            "kept mip textures dropped by age; back = names the title asked for again (read again by its streaming); \
             waits are 0 by construction (no user: no draw reads a kept texture)",
            &KEPT,
        ),
        (
            through_idle_s().is_some(),
            "LARP_RAM_VRAM_THROUGH_IDLE_S",
            "alias copies' through buffers let go idle; back = made again for the same view (on the recording thread, \
             no card wait); waits are 0 by construction",
            &THROUGH,
        ),
        (
            tiles_on_copy(),
            "LARP_RAM_TILES_ON_COPY",
            "released = geometry chunks mapped on the copy queue instead of the graphics queue (MB); waits = copy queue \
             waits for an unmapping of the same chunk on the graphics queue",
            &TILES,
        ),
    ] {
        if !on {
            continue;
        }
        let (n, t) = proof.take();
        tracing::info!(
            released_5s = n[0],
            released_mb_5s = n[1],
            back_5s = n[2],
            back_mb_5s = n[3],
            waits_5s = n[4],
            released = t[0],
            released_mb = t[1],
            back = t[2],
            back_mb = t[3],
            waits = t[4],
            net_mb = t[1].saturating_sub(t[3]),
            "MEM-PRO2 {name} proof ({what})"
        );
    }
    if holders() {
        holders_line();
    }
    census::line();
}

/// `LARP_RAM_VRAM_HOLDERS`' line.
fn holders_line() {
    use crate::hostmem::{Place, Pool, Sub, sub_bytes};
    let mb = |b: u64| b >> 20;
    let account = crate::hostmem::now();
    let card = |p: Pool| account.pools[p as usize][Place::Card as usize];
    let pc = |p: Pool| account.pools[p as usize][Place::Pc as usize];
    let textures = card(Pool::Textures);
    let (twins, stencil, alias) = (sub_bytes(Sub::DepthTwin), sub_bytes(Sub::StencilThrough), sub_bytes(Sub::AliasThrough));
    let (named_n, named) = named_lately();
    let title_objects = textures.saturating_sub(twins + stencil + alias);
    let [copies_n, copies_bytes, overlap, slot_kept_n, slot_kept] = crate::shadow::copies_overlap(NAMED_MS);
    let (kept, kept_old) = crate::mips::kept_aged(30_000);
    let hits = [KEPT_HITS[0].swap(0, Relaxed), KEPT_HITS[1].swap(0, Relaxed)];
    let [pieces_large, pieces_own, resting, large_buffers] = crate::pieces::held();
    let geometry = card(Pool::Geometry);
    let geometry_tiled = crate::sparse::held_of(crate::sparse::Class::Geometry);
    tracing::info!(
        "MEM-PRO2 vram holders, MB (LARP_RAM_VRAM_HOLDERS): texture objects {} = the title's {} (named by a submission \
         in 10 s {} in {} objects, so not named {}: an upper bound, heap-indexed reads are not tracked) + depth twins {} \
         + stencil through buffers {} + alias through buffers {}; title memory copies {} ({} copies {} MB counted by \
         copy): the same title range in two copies {}, windows only a view slot keeps (idle 10 s) {} in {}; kept mip \
         textures {}, of them kept 30 s or more {}, found again in 5 s {} ({} MB); geometry pieces {} (large buffers \
         {}, mapped chunks of tile-mapped ones {}): live pieces in large buffers {}, in own buffers {}, resting {}, so \
         not held by a piece {}; upload, staging on the card {}, in the PC's memory {}",
        mb(textures),
        mb(title_objects),
        mb(named),
        named_n,
        mb(title_objects.saturating_sub(named)),
        mb(twins),
        mb(stencil),
        mb(alias),
        mb(card(Pool::Copies)),
        copies_n,
        mb(copies_bytes),
        mb(overlap),
        mb(slot_kept),
        slot_kept_n,
        mb(kept),
        mb(kept_old),
        hits[0],
        mb(hits[1]),
        mb(geometry),
        large_buffers,
        mb(geometry_tiled),
        mb(pieces_large),
        mb(pieces_own),
        mb(resting),
        mb(geometry.saturating_sub(pieces_large + pieces_own + resting)),
        mb(card(Pool::Upload)),
        mb(pc(Pool::Upload)),
    );
}

#[cfg(test)]
mod tests {
    use super::{on_of, secs_of};

    /// New switches start off: unset, 0, empty or a word are off.
    #[test]
    fn switches_are_off_unless_set() {
        assert!(!on_of(None));
        assert!(!on_of(Some("0")));
        assert!(!on_of(Some("")));
        assert!(on_of(Some(" 1 ")));
        assert!(on_of(Some("on")));
        assert_eq!(secs_of(None), None);
        assert_eq!(secs_of(Some("0")), None);
        assert_eq!(secs_of(Some("x")), None);
        assert_eq!(secs_of(Some("4000")), None);
        assert_eq!(secs_of(Some(" 30 ")), Some(30));
    }
}
