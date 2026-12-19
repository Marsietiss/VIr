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
//! Every build: the peak of the card's memory in use since play began (the first 5 s window
//! of 500 draws a frame or more), sampled once a frame (`crate::cardmem`), ends the host's
//! card memory line.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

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

/// The proof lines of the switches that are on and the holders' line, every 5 s (the host's
/// frame-rate report).
pub(crate) fn line() {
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
