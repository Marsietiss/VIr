//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   thread or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;

const BUFFER: u32 = 1;
/// The most upload bytes that wait for a submission; past it an event's
/// bytes are read and detiled at the drain instead.
const BOUND: u64 = 256 << 20;
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const ARENA: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;

/// LARP-RAM-CUT-1 (D87): `LARP_RAM_UPLOAD_BOUND_MB=<n>` lowers [`BOUND`]
/// (16..=256 MiB): the upload bytes that wait for a submission, the largest
/// share of the texture feed's upload heaps (the 12-11 ram-cap walk: 394 MB
/// of the "D3D12Core mapped" row made by `upload_then`, 368 MB of upload
/// pieces taken). Past it an event's bytes are read and detiled at the
/// drain, as past [`BOUND`] before. Unset: [`BOUND`], the old path.
fn bound_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n != 0)
        .map_or(BOUND, |n| n.clamp(16, BOUND >> 20) << 20)
}

fn bound_base() -> &'static u64 {
    static B: OnceLock<u64> = OnceLock::new();
    B.get_or_init(|| bound_of(std::env::var("LARP_RAM_UPLOAD_BOUND_MB").ok().as_deref()))
}

fn bound() -> u64 {
    let base = *bound_base();
    bound_in(base, play_bound(), crate::ramcut::in_play())
}

/// MEM-PRO2 round 7: `LARP_RAM_PLAY_UPLOAD_BOUND_MB=<n>` (16..=256; unset, 0 or not a number:
/// off). Once the world is in play (`crate::ramcut::in_play`) the upload bound is `n` MiB
/// (never over the load's [`bound`]); the load keeps its own. rv50f/rv50n: 352-384 MB of upload
/// pieces stayed taken through play (the "upload, staging" pool), made for the load's burst.
/// Past it an event's bytes are read and detiled at the drain, as past [`BOUND`] always was;
/// those are counted ([`PAST_PLAY_BOUND`]) for the proof line. Off: one load.
fn play_bound() -> Option<u64> {
    static P: OnceLock<Option<u64>> = OnceLock::new();
    *P.get_or_init(|| play_bound_of(std::env::var("LARP_RAM_PLAY_UPLOAD_BOUND_MB").ok().as_deref()))
}

pub(crate) fn play_bound_of(v: Option<&str>) -> Option<u64> {
    v.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n != 0).map(|n| n.clamp(16, BOUND >> 20) << 20)
}

/// The bound in force: the play bound in play (never over `base`), else `base`.
pub(crate) fn bound_in(base: u64, play: Option<u64>, in_play: bool) -> u64 {
    match play {
        Some(p) if in_play => p.min(base),
        _ => base,
    }
}

/// Whether `LARP_RAM_PLAY_UPLOAD_BOUND_MB` is set (for `crate::ramcut`).
pub(crate) fn play_bound_on() -> bool {
    play_bound().is_some()
}

/// MEM-PRO2 round 7: reads sent to the drain by the play bound only (they fit the load's).
static PAST_PLAY_BOUND: AtomicU64 = AtomicU64::new(0);
static PAST_PLAY_BOUND_BYTES: AtomicU64 = AtomicU64::new(0);

/// For the proof line: (reads, bytes) the play bound sent to the drain since the start.
pub(crate) fn past_play_bound() -> (u64, u64) {
    (PAST_PLAY_BOUND.load(Relaxed), PAST_PLAY_BOUND_BYTES.load(Relaxed))
}

/// The arena's size: [`ARENA`], or the upload heap's largest piece where
/// `LARP_RAM_PC_HEAP_MB` makes it smaller (an arena is one piece; a larger
/// one would be committed, outside the heaps that go back).
fn arena() -> u64 {
    ARENA.min(crate::heaps::most(crate::heaps::Kind::Upload))
}

/// LARP-RAM-CUT-1 (D87): `LARP_RAM_UPLOAD_CARD=1` makes the feed's upload
/// memory (arenas and own buffers) in card memory the CPU maps
/// (`Host::card_mapped_buffer_as`: `D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR,
/// or NVAPI's), so none of it is PC RAM; where the card offers none, the
/// upload heap as before. The copy reads it on the card. Off (unset): the
/// upload heap, the old path.
fn upload_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on_unless_off("LARP_RAM_UPLOAD_CARD"))
}

/// Upload memory made in card memory by [`upload_card`] since the start.
static UPLOAD_ON_CARD: AtomicU64 = AtomicU64::new(0);

/// For the RAM count's line: the upload bound in force, the arena's size
/// and the feed's upload memory made on the card since the start.
pub(crate) fn ram_counts() -> [u64; 3] {
    [bound(), arena(), UPLOAD_ON_CARD.load(Relaxed)]
}

/// MEM-PRO2 round 4: `LARP_RAM_UPLOAD_CARD_KEEP_MB=<n>` (with
/// `LARP_RAM_UPLOAD_CARD=1`; unset, 0 or not a number: off): the card
/// buffers [`upload_card`] makes are kept, up to `n` MB, and a later want of
/// one fits in a kept one no list holds any more (the submission that copied
/// from it finished: its retire let go of it). Why: each card buffer is a
/// committed `GPU_UPLOAD` resource (32 MB an arena); without this, its last
/// reference goes when its submission lands (`retire_unique_upload_buffers`),
/// so the driver's free of card memory and its CPU mapping ran on the thread
/// that lands flights: pc5-rv44-tracy, 434 made, "relay: land flights"
/// 24 ms a spike, >50 ms frames 20 vs 2 without the RAM switches. Kept ones
/// over the cap are let go here, on the feed's thread, only when idle. Off:
/// one load, made and let go as before.
fn card_keep() -> u64 {
    static K: OnceLock<u64> = OnceLock::new();
    *K.get_or_init(|| {
        let mb = card_keep_of(std::env::var("LARP_RAM_UPLOAD_CARD_KEEP_MB").ok().as_deref());
        if mb != 0 {
            tracing::info!(
                keep_mb = mb >> 20,
                upload_card = upload_card(),
                "MEM-PRO2 LARP_RAM_UPLOAD_CARD_KEEP_MB on: the feed's card upload buffers are kept and reused once no list holds them (no card free on the landing thread)"
            );
        }
        mb
    })
}

fn card_keep_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(16 << 10) << 20
}

/// A card buffer [`card_keep`] keeps (its own reference).
struct CardKept {
    buffer: ID3D12Resource,
    data: *mut u8,
    len: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping, read
// and written only by the one cut that took it.
unsafe impl Send for CardKept {}

static CARD_KEPT: Mutex<Vec<CardKept>> = Mutex::new(Vec::new());
/// Wants met from a kept card buffer, and kept ones let go over the cap.
static CARD_REUSED: AtomicU64 = AtomicU64::new(0);
static CARD_LET_GO: AtomicU64 = AtomicU64::new(0);

/// For the RAM count's line: reused, kept now (count, MB), let go.
pub(crate) fn card_keep_counts() -> Option<[u64; 4]> {
    (card_keep() != 0).then(|| {
        let kept = CARD_KEPT.lock().unwrap_or_else(|e| e.into_inner());
        [CARD_REUSED.load(Relaxed), kept.len() as u64, kept.iter().map(|k| k.len).sum(), CARD_LET_GO.load(Relaxed)]
    })
}

/// The references `r` has (AddRef, then Release's answer).
pub(crate) fn references(r: &ID3D12Resource) -> u32 {
    use windows::core::Interface;
    let raw = r.as_raw();
    // SAFETY: a live COM object; the pair leaves its count as it was.
    unsafe {
        let methods = *(raw as *const *const windows::core::IUnknown_Vtbl);
        ((*methods).AddRef)(raw);
        ((*methods).Release)(raw)
    }
}

/// Which kept buffer a want of `len` bytes takes: the smallest idle one (only
/// the keep's own reference) of at least `len` and at most twice it.
fn card_fit(kept: &[(u64, bool)], len: u64) -> Option<usize> {
    kept.iter()
        .enumerate()
        .filter(|(_, k)| k.1 && k.0 >= len && k.0 <= len.saturating_mul(2))
        .min_by_key(|(_, k)| k.0)
        .map(|(i, _)| i)
}

/// A card buffer of at least `len` bytes: a kept idle one, or a new one made
/// and kept (idle ones let go first while the keep would pass its cap).
fn card_buffer(len: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let cap = card_keep();
    let mut let_go = Vec::new();
    {
        let mut kept = CARD_KEPT.lock().unwrap_or_else(|e| e.into_inner());
        let looks: Vec<(u64, bool)> = kept.iter().map(|k| (k.len, references(&k.buffer) == 1)).collect();
        if let Some(i) = card_fit(&looks, len) {
            CARD_REUSED.fetch_add(1, Relaxed);
            return Some((kept[i].buffer.clone(), kept[i].data));
        }
        let mut total: u64 = kept.iter().map(|k| k.len).sum();
        let mut i = 0;
        while total + len > cap && i < kept.len() {
            if references(&kept[i].buffer) == 1 {
                total -= kept[i].len;
                let_go.push(kept.swap_remove(i));
                CARD_LET_GO.fetch_add(1, Relaxed);
            } else {
                i += 1;
            }
        }
    }
    // Idle (no list holds them): let go here, on the feed's thread.
    drop(let_go);
    card_make(len, cap)
}

#[test]
fn a_kept_card_buffer_is_taken_only_idle_and_of_a_fitting_size() {
    assert_eq!(card_keep_of(None), 0);
    assert_eq!(card_keep_of(Some("0")), 0);
    assert_eq!(card_keep_of(Some("x")), 0);
    assert_eq!(card_keep_of(Some(" 384 ")), 384 << 20);
    let mb = |n: u64| n << 20;
    // Must fail if a held one (a list still copies from it) were taken.
    assert_eq!(card_fit(&[(mb(32), false)], mb(32)), None);
    assert_eq!(card_fit(&[(mb(32), false), (mb(32), true)], mb(32)), Some(1));
    // Too small, or over twice the want: not taken; the smallest fit wins.
    assert_eq!(card_fit(&[(mb(8), true), (mb(64), true)], mb(16)), None);
    assert_eq!(card_fit(&[(mb(32), true), (mb(20), true)], mb(16)), Some(1));
}

/// [`card_buffer`]'s making: a new card buffer, kept while the keep is under
/// `cap` with it.
fn card_make(len: u64, cap: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = crate::host::host()?;
    let (buffer, data) = host.card_mapped_buffer_as(crate::hostmem::Pool::Upload, len, false)?;
    let mut kept = CARD_KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if kept.iter().map(|k| k.len).sum::<u64>() + len <= cap {
        kept.push(CardKept { buffer: buffer.clone(), data, len });
    }
    Some((buffer, data))
}

/// [`OWN_UPLOAD`], never over the arena (a cut fits an arena whole).
fn own_upload() -> u64 {
    OWN_UPLOAD.min(arena())
}
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
}

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }
}

/// The footprints of the subresources from `first` on of a texture with
/// the host description `d`, for title levels from `base` on: of one slice
/// (or a 3D texture) every subresource from `first`; of several slices the
/// levels from `first` of each slice.
fn footprints(d: &D3D12_RESOURCE_DESC, first: u32, base: u32) -> Option<Footprints> {
    let host = crate::host::host()?;
    let mips = u32::from(d.MipLevels).max(1);
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let subresources = mips * slices;
    // The ranges of subresources copied, each (first, count).
    let ranges: Vec<(u32, u32)> = if first == 0 || slices == 1 {
        let first = first.min(subresources - 1);
        vec![(first, subresources - first)]
    } else {
        let first = first.min(mips - 1);
        (0..slices).map(|s| (s * mips + first, mips - first)).collect()
    };
    let mut parts = Vec::with_capacity(subresources as usize);
    let mut subs = Vec::with_capacity(subresources as usize);
    let mut total = 0u64;
    for (start, count) in ranges {
        // (A next range starts on the placement alignment; the first at 0.)
        total = total.next_multiple_of(PLACEMENT);
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut bytes = 0;
        // SAFETY: outputs for `count` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                start,
                count,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut bytes),
            );
        }
        for (i, (mut footprint, rows)) in footprints.into_iter().zip(rows).enumerate() {
            footprint.Offset += total;
            let sub = start + i as u32;
            let (mip, slice) = if three_d { (sub, 0) } else { (sub % mips, sub / mips) };
            parts.push(crate::texture::Part { mip: base + mip, slice, footprint, rows });
            subs.push(sub);
        }
        total += bytes;
    }
    Some(Footprints { parts, subresources: subs, total })
}

/// The pieces of a texture's memory laid out as `layout` that hold its
/// levels from `first` on, (offset, length), smallest level first in each
/// slice: one run from 0 for one slice (`Layout::bytes_from`), one run per
/// slice for several (slice s at s times the slice's size, its levels from
/// `first` a prefix of it: `tex_mip_commit_levels_q` 0x1443C4850 reads and
/// maps them so per slice). `None` where the layout's slices are not the
/// title's (3D, thick blocks, several samples) and `first` is not 0.
fn runs(layout: &larp_formats::texture::Layout, first: u32) -> Option<Vec<(u64, u64)>> {
    let d = &layout.desc;
    if first == 0 || first >= d.mips {
        return Some(vec![(0, layout.size)]);
    }
    if layout.slices == 1 {
        return Some(vec![(0, layout.bytes_from(first))]);
    }
    if layout.thick || d.dimension == larp_formats::texture::Dimension::Tex3d || d.samples != 1 {
        return None;
    }
    let end = layout.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => layout.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes),
        })
        .max()
        .unwrap_or(layout.slice_size)
        .min(layout.slice_size);
    Some((0..u64::from(layout.slices)).map(|s| (s * layout.slice_size, end)).collect())
}

/// The textures the title placed in `[base, base + len)`, for the line of
/// the allocator whose arena that is (the textures of resources' chunks:
/// a mip texture is at a handle, not an address): how many, the bytes their
/// levels take there, and the bytes of the 4 KiB pages that lie wholly
/// inside them, textures that touch taken as one run.
pub(crate) fn placed_in(base: u64, len: u64) -> (u64, u64, u64) {
    fn pages((start, end): (u64, u64)) -> u64 {
        (end & !0xFFF).saturating_sub((start + 0xFFF) & !0xFFF)
    }
    with_registry(|r| {
        let (mut textures, mut bytes, mut whole) = (0u64, 0u64, 0u64);
        let mut run: Option<(u64, u64)> = None;
        for (&at, e) in r.entries.range(base..base.saturating_add(len)) {
            let end = at + e.shape.size as u64;
            textures += 1;
            bytes += e.shape.size as u64;
            run = match run {
                Some((start, reached)) if at <= reached => Some((start, reached.max(end))),
                Some(closed) => {
                    whole += pages(closed);
                    Some((at, end))
                }
                None => Some((at, end)),
            };
        }
        whole += run.map_or(0, pages);
        (textures, bytes, whole)
    })
}

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on (`crate::mips`).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    shape(key, first, true)
}

/// Several textures' runs at one address as one list: sorted, joined where
/// they meet.
fn union(mut all: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    all.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (at, len) in all {
        match out.last_mut() {
            Some((a, l)) if *a + *l >= at => *l = (*l).max(at + len - *a),
            _ => out.push((at, len)),
        }
    }
    out
}

/// The hash of the runs of `bytes`: of all of them as one when they are a
/// single run from 0.
fn hash_runs(bytes: &[u8], runs: &[(u64, u64)]) -> blake3::Hash {
    if let [(0, len)] = runs {
        return blake3::hash(&bytes[..*len as usize]);
    }
    let mut h = blake3::Hasher::new();
    for &(at, len) in runs {
        h.update(&bytes[at as usize..(at + len) as usize]);
    }
    h.finalize()
}

/// Whether the host takes block-compressed textures whose top level is no
/// multiple of the block.
fn unaligned_blocks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS8, (&raw mut o).cast(), size_of_val(&o) as u32)
        };
        let on = asked.is_ok() && o.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = on,
            "texture events: block-compressed host textures that start at a level smaller than the block{}",
            if on { " are made with that level on top" } else { " keep the title's top level" }
        );
        on
    })
}

/// Shapes by description key, first level shown and whether the texture is
/// a mip handle's (`crate::mips`); `None`: the layout library does not know
/// the description.
static SHAPES: Mutex<BTreeMap<([u32; 14], u32, bool), Option<Arc<Shape>>>> = Mutex::new(BTreeMap::new());

fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<Shape>> {
    if let Some(s) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).get(&(*key, first, handle)) {
        return s.clone();
    }
    let made = make_shape(key, first, handle).map(Arc::new);
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).insert((*key, first, handle), made.clone());
    made
}

/// The shape of a texture of description `key` whose view shows the levels
/// from `first` on. A placed texture holds them where the layout puts them
/// at the start of its memory (else all levels); a mip handle's texture
/// (`handle`) holds them always, of every slice: its levels come from the
/// handle's reads and card copies, not from title memory.
fn make_shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Shape> {
    let layout = crate::resource::placed_layout(key)?;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let shown = first > 0 && first < mips;
    let held = if shown && (layout.bytes_from(first) < layout.size || handle) { first } else { 0 };
    let block = layout.desc.block.max(1);
    let top = |n: u32| (n >> held).max(1);
    let unaligned = block > 1 && (top(layout.desc.width) % block != 0 || top(layout.desc.height) % block != 0);
    let base = if held > 0 && unaligned && !unaligned_blocks() { 0 } else { held };
    let size = layout.bytes_from(held);
    let (size, runs) = (size as usize, vec![(0, size)]);
    let len = crate::resource::placed_bytes_from(key, first).unwrap_or(size as u64);
    Some(Shape {
        base,
        held,
        levels: mips - base,
        size,
        runs,
        len,
        desc: crate::resource::placed_desc_from(key, base, mips),
        footprints: OnceLock::new(),
        layout,
    })
}

/// How an event found the registry: no entry at its address, the same
/// description with another first level, another description, the same
/// description and first level.
const NEW: usize = 0;
const LEVELS: usize = 1;
const OTHER: usize = 2;
const AGAIN: usize = 3;
/// The kind of a host texture made for a mip handle (`crate::mips`), in
/// [`Hosted`]'s counts (no event's kind is [`AGAIN`]).
const MIP_HANDLE: usize = 3;

/// A host texture of the registry.
///
/// The event that makes it only describes it. The texture itself is made
/// by the first that needs it ([`Hosted::texture`]): the texture thread,
/// handed the event's upload at once, before it reads the bytes; or, if
/// they come first, the drain that sends the upload or a bind or copy that
/// makes a slot showing it. Nothing of the title's call needs it: the call
/// writes a record, and the levels' footprints follow from the
/// description. Placing a texture in a heap in the title's call took 3.5
/// ms of a 20 ms stretch of the title's serial thread where many views
/// were written (a kernel trace).
pub(crate) struct Hosted {
    /// The host's description of it.
    desc: D3D12_RESOURCE_DESC,
    /// The title's description it is made from ([`Shape`]'s).
    title: [u32; 14],
    /// The texture and its bytes on the card, once settled; `None` inside:
    /// the host had no memory for it after the placed textures' allocator
    /// was made. Unset while that allocator is not made: a later ask retries
    /// (#4950).
    made: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Serializes creation between speculative [`Hosted::try_precreate`] and
    /// authoritative [`Hosted::texture`] while `LARP_MIP_PRECREATE` is on: at
    /// most one D3D12MA allocation runs per `Hosted`, and a successful
    /// pre-create is never raced or discarded by a concurrent `get_or_init`.
    /// [`Hosted::texture`] takes it on its first make, on either path, so a
    /// miss while the allocator is not made can stay unsettled (#4950).
    make_lock: std::sync::Mutex<()>,
    /// True once [`Hosted::try_precreate`] installed `made`; cleared on `Drop`.
    precreated_alive: AtomicBool,
    /// True while a pre-created texture has not yet been consumed by
    /// [`Hosted::texture`] or dropped.
    precreated_pending: AtomicBool,
    /// The kind of event that made it (not [`AGAIN`]), or [`MIP_HANDLE`].
    kind: usize,
    /// It has had a drain: it is in the shader-read state.
    ready: AtomicBool,
    /// The submission whose lists its first drain's copy went ahead of (0:
    /// not drained yet): a list of a submission before it may run before
    /// the copy ([`hold`]).
    sent: AtomicU64,
    /// Copies into it queued and not drained yet.
    queued: std::sync::atomic::AtomicU32,
    /// Its entry left the registry (released, or replaced by a later event
    /// at its address): a slot held for it is decided again ([`due`]). A
    /// mip handle's texture may be the entry of several handles at once, and
    /// leave and enter again (`crate::mips`, the kept textures): it has left
    /// when the last entry that held it has ([`Hosted::enter`],
    /// [`Hosted::leave`], under the registry's lock).
    left: AtomicBool,
    /// The registry's entries that hold it.
    entries: std::sync::atomic::AtomicU32,
    /// The state each drain leaves it in, where every slot showing it reads
    /// it: the shader-read state ([`SHADER_READ`]); with a copy source too
    /// for a loaded handle's texture ([`Hosted::for_loaded`]).
    rest: D3D12_RESOURCE_STATES,
    /// The heap of the layer's pools its texture was placed in
    /// (`crate::texheap::heap_of`), once made; 0: none of them (a heap of
    /// its own, or not made yet).
    heap: AtomicU64,
    /// Diagnostics: the first title level from which every level's bytes
    /// were there at its last read that went into a copy
    /// (`crate::texlevels::NEVER_READ`, `NONE_THERE`), for `crate::texlevels`.
    #[cfg(feature = "diagnostics")]
    present: std::sync::atomic::AtomicU32,
    /// Whether its copies may wait for a later drain (`crate::texdrain`).
    drain: crate::texdrain::Marks,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// The bounds of [`ALIVE_BY`]'s classes, in bytes. A texture placed at the
/// default alignment takes 64 KiB at least (`crate::texheap`).
const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
static MADE_BY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NOT_MADE: AtomicU64 = AtomicU64::new(0);
static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);
/// Live and peak `[count, gpu_bytes]` for textures installed via
/// [`Hosted::try_precreate`] (`LARP_MIP_PRECREATE`), over their full lifetime
/// (`LIVE`/`PEAK`) and strictly during the speculative window before
/// [`Hosted::texture`] consumes them (`PENDING`/`PEAK_PENDING`). Zero on the
/// off path (nothing pre-creates).
static PRECREATED_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PRECREATED_PEAK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PRECREATED_PENDING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PRECREATED_PEAK_PENDING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// The texture thread, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read the texture thread had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
    /// Speculative off-submit pre-creation for a mip handle change before
    /// the submit/drain path consumes it (`LARP_MIP_PRECREATE`).
    Precreate = 3,
}

/// `LARP_MIP_PRECREATE` (#2694): pre-create mip-drop/mip-upgrade host
/// textures off the submit thread. Off (the default): today's plain
/// `get_or_init` in [`Hosted::texture`], no lock, no pre-creation. Latched
/// at the first texture ask; a test override is per thread.
pub(crate) fn mip_precreate_on() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw("LARP_MIP_PRECREATE") {
        return larp_core::switch::on_unless_off_value("LARP_MIP_PRECREATE", v.as_deref());
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_unless_off("LARP_MIP_PRECREATE");
        if on {
            tracing::info!("texture events: mip host textures pre-created off the submit thread (LARP_MIP_PRECREATE)");
        }
        on
    })
}

/// `LARP_MIPS_AHEAD=1` (launch, off by default; `crate::mips` `ahead`): the
/// host texture of every queued mip-handle upload, card copy and showing
/// is made by one worker thread before the drain that sends it, with
/// [`Hosted::try_precreate`]. Read once; a test override is per thread.
/// `LARP_TEX_MAKE_AHEAD` (`crate::texdrain`, live) does so too.
pub(crate) fn mips_ahead_on() -> bool {
    crate::texdrain::make_ahead() || mips_ahead_at_launch()
}

fn mips_ahead_at_launch() -> bool {
    #[cfg(test)]
    if let Some(v) = larp_core::switch::override_raw("LARP_MIPS_AHEAD") {
        return larp_core::switch::on_value("LARP_MIPS_AHEAD", v.as_deref());
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_MIPS_AHEAD");
        if on {
            tracing::info!(
                "texture events: queued mip-handle textures made ahead of their drain on the thread larp-mips-ahead (LARP_MIPS_AHEAD)"
            );
        }
        on
    })
}

/// Whether a texture may be made speculatively beside its authoritative
/// maker (`LARP_MIP_PRECREATE` or `LARP_MIPS_AHEAD`): [`Hosted::texture`]
/// then takes the make lock and the pre-created counts are kept. False with
/// both off: the plain `get_or_init`, as before either switch. (The live
/// ones of `crate::texdrain` count from the first time they are on.)
fn precreates() -> bool {
    mip_precreate_on() || mips_ahead_at_launch() || crate::texdrain::made_ahead_ever()
}

/// Populates `cell` with `Some(v)` under `lock` if `make()` succeeds, without
/// caching a transient `None` failure. Returns `true` only when this call
/// installed the value.
fn try_init_non_caching<T>(
    cell: &OnceLock<Option<T>>,
    lock: &std::sync::Mutex<()>,
    make: impl FnOnce() -> Option<T>,
) -> bool {
    if cell.get().is_some() {
        return false;
    }
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if cell.get().is_some() {
        return false;
    }
    let Some(val) = make() else {
        return false;
    };
    cell.set(Some(val)).is_ok()
}

/// Authoritatively populates `cell` under `lock` (caching `None` on failure),
/// serialized against [`try_init_non_caching`].
/// [`get_or_init_serialized`] that leaves `cell` unset, and gives `None`,
/// when `make` gave nothing while `ready` (the placed textures' allocator is
/// made) was false before or after it: a failed allocator make is retried
/// after a rest (`texheap`, #4950), and a texture asked for meanwhile is
/// made at a later ask instead of being kept as refused for the run. A
/// refusal with the allocator there is kept, as before.
fn get_or_init_unless_unready<'a, T>(
    cell: &'a OnceLock<Option<T>>,
    lock: &std::sync::Mutex<()>,
    make: impl FnOnce() -> Option<T>,
    ready: impl Fn() -> bool,
) -> Option<&'a Option<T>> {
    if let Some(existing) = cell.get() {
        return Some(existing);
    }
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = cell.get() {
        return Some(existing);
    }
    let ready_before = ready();
    match make() {
        Some(made) => {
            let _ = cell.set(Some(made));
        }
        None if !(ready_before && ready()) => return None,
        None => {
            let _ = cell.set(None);
        }
    }
    cell.get()
}

#[cfg_attr(not(test), allow(dead_code))]
fn get_or_init_serialized<'a, T>(
    cell: &'a OnceLock<Option<T>>,
    lock: &std::sync::Mutex<()>,
    make: impl FnOnce() -> Option<T>,
) -> &'a Option<T> {
    if let Some(existing) = cell.get() {
        return existing;
    }
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    cell.get_or_init(make)
}

impl Hosted {
    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Hosted {
            desc,
            title: shape.desc,
            made: OnceLock::new(),
            make_lock: std::sync::Mutex::new(()),
            precreated_alive: AtomicBool::new(false),
            precreated_pending: AtomicBool::new(false),
            kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: SHADER_READ,
            heap: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
            drain: Default::default(),
        })
    }

    /// A copy of this one in `texture` (`bytes` on the card, placed in a
    /// fuller heap by `crate::texheap::relocate`, in the copy-destination
    /// state): the same description and resting state, made already, never
    /// drained. `crate::mips` copies every level into it and shows it in
    /// this one's place.
    pub(crate) fn moved(&self, texture: ID3D12Resource, bytes: u64) -> Arc<Hosted> {
        let heap = crate::texheap::heap_of(&texture).unwrap_or(0);
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        let made = OnceLock::new();
        let _ = made.set(Some((texture, bytes)));
        Arc::new(Hosted {
            desc: self.desc,
            title: self.title,
            made,
            // (Made already: nothing to make ahead, `Hosted::try_precreate`.)
            make_lock: Mutex::new(()),
            precreated_alive: AtomicBool::new(false),
            precreated_pending: AtomicBool::new(false),
            kind: self.kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: self.rest,
            heap: AtomicU64::new(heap),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(self.present.load(Relaxed)),
            drain: Default::default(),
        })
    }

    /// Remembers the heap its texture was placed in, as it is made: by the
    /// list that shows it first, or ahead of it (`Hosted::try_precreate`).
    fn note_heap(&self, texture: &ID3D12Resource) {
        self.heap.store(crate::texheap::heap_of(texture).unwrap_or(0), Relaxed);
    }

    /// The heap of the layer's pools its texture lies in; 0: none.
    pub(crate) fn heap(&self) -> u64 {
        self.heap.load(Relaxed)
    }

    /// Its first drain's copy is behind every list: what is in it now is
    /// on the card for any copy out of it.
    pub(crate) fn settled(&self) -> bool {
        self.copied_before_any_reader() && self.queued.load(Relaxed) == 0
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    ///
    /// With `LARP_LAYER_WAIT_FRESH` it rests as a loaded one does, so a copy
    /// of its levels into the next texture moves it to no other state while
    /// a flight may read it.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        if crate::layerwait::fresh_armed() {
            return Hosted::for_loaded(shape);
        }
        Hosted::make(shape, MIP_HANDLE).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        Some(Arc::new(hosted))
    }

    /// A mip-handle texture of the title's description `desc`, described
    /// but not made, for tests that drain [`crate::host::Host::mips_send`]
    /// without the title's handle machinery (no `Shape`'s layout needed:
    /// the copies name subresources directly).
    #[cfg(test)]
    pub(crate) fn for_test(desc: [u32; 14]) -> Option<Arc<Hosted>> {
        crate::host::host()?;
        let d = crate::resource::placed_host_desc(&desc)?;
        Some(Arc::new(Hosted {
            desc: d,
            title: desc,
            made: OnceLock::new(),
            make_lock: std::sync::Mutex::new(()),
            precreated_alive: AtomicBool::new(false),
            precreated_pending: AtomicBool::new(false),
            kind: MIP_HANDLE,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: SHADER_READ,
            heap: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
            drain: Default::default(),
        }))
    }

    /// Whether its copies may wait for a later drain.
    pub(crate) fn drain_marks(&self) -> &crate::texdrain::Marks {
        &self.drain
    }

    /// A mip-handle texture the host had no memory for, for tests with no
    /// device: a drain of it has no copy to make and asks for nothing.
    #[cfg(test)]
    pub(crate) fn refused_for_test(desc: [u32; 14]) -> Arc<Hosted> {
        Hosted::in_heap_for_test(desc, 0)
    }

    /// [`Hosted::refused_for_test`], said to lie in `heap`.
    #[cfg(test)]
    pub(crate) fn in_heap_for_test(desc: [u32; 14], heap: u64) -> Arc<Hosted> {
        let made = OnceLock::new();
        let _ = made.set(None);
        Arc::new(Hosted {
            desc: D3D12_RESOURCE_DESC::default(),
            title: desc,
            made,
            make_lock: std::sync::Mutex::new(()),
            precreated_alive: AtomicBool::new(false),
            precreated_pending: AtomicBool::new(false),
            kind: MIP_HANDLE,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            rest: SHADER_READ,
            heap: AtomicU64::new(heap),
            #[cfg(feature = "diagnostics")]
            present: std::sync::atomic::AtomicU32::new(crate::texlevels::NEVER_READ),
            drain: Default::default(),
        })
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set.
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
    }

    /// Diagnostics: a read of `shape`'s levels at `address` for a copy into
    /// it found `missing` bytes of them not there: the first level from
    /// which all were there is noted ([`complete_from`]).
    #[cfg(feature = "diagnostics")]
    fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.store(present, Relaxed);
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask; or the
    /// placed textures' allocator is not made (yet), and a later ask tries
    /// again (#4950).
    pub(crate) fn texture(&self, by: Maker) -> Option<&ID3D12Resource> {
        let refused = std::cell::Cell::new(false);
        let make = || {
            let _zone = larp_tracy::zone!("texture events: a host texture for the placement");
            let host = crate::host::host()?;
            let Some(texture) = crate::resource::placed_host_texture(&self.title) else {
                refused.set(true);
                return None;
            };
            // SAFETY: plain queries on a live resource and device.
            let (made, bytes) = unsafe {
                let made = texture.GetDesc();
                (made, host.device.GetResourceAllocationInfo(0, &[made]).SizeInBytes)
            };
            // What the footprints go by ([`footprints`]).
            let d = &self.desc;
            let unlike = (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
                != (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels)
                || (made.Format, made.SampleDesc.Count) != (d.Format, d.SampleDesc.Count);
            if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
                tracing::error!(
                    ?made,
                    described = ?d,
                    "texture events: a host texture was made with another description than the one its levels' \
                     footprints were worked out from (said once; counted)"
                );
            }
            ALIVE[0].fetch_add(1, Relaxed);
            ALIVE[1].fetch_add(bytes, Relaxed);
            let sized = &ALIVE_BY[size_class(bytes)];
            sized[0].fetch_add(1, Relaxed);
            sized[1].fetch_add(bytes, Relaxed);
            MADE[self.kind].fetch_add(1, Relaxed);
            MADE_BY[by as usize].fetch_add(1, Relaxed);
            self.note_heap(&texture);
            Some((texture, bytes))
        };
        // Serialized with a speculative try_precreate (LARP_MIP_PRECREATE) so
        // at most one allocation runs and a successful pre-create is never
        // discarded; a miss while the allocator is not made stays unsettled.
        let began = self.made.get().is_none().then(std::time::Instant::now);
        let made = get_or_init_unless_unready(&self.made, &self.make_lock, make, crate::texheap::allocator_ready);
        if let Some(began) = began {
            crate::texdrain::made(matches!(by, Maker::Drain), began.elapsed());
        }
        let made = made?;
        if made.is_none() && refused.get() {
            NOT_MADE.fetch_add(1, Relaxed);
        }
        made.as_ref().map(|(texture, bytes)| {
            if precreates() && self.precreated_pending.swap(false, Relaxed) {
                PRECREATED_PENDING[0].fetch_sub(1, Relaxed);
                PRECREATED_PENDING[1].fetch_sub(*bytes, Relaxed);
            }
            texture
        })
    }

    /// Speculatively pre-creates the host texture off the submit thread
    /// (`LARP_MIP_PRECREATE`) without caching transient allocation failures
    /// in `self.made`. Serialized via `self.make_lock` with [`Hosted::texture`]
    /// so at most one allocation runs per `Hosted` and a successful pre-create
    /// is never discarded. If allocation fails transiently (VRAM pressure
    /// before a trim), `self.made` stays uninitialized and `NOT_MADE` is not
    /// incremented, so the authoritative [`Hosted::texture`] call on the
    /// submit/drain path can still retry once memory frees up.
    pub(crate) fn try_precreate(&self) -> bool {
        let mut installed_bytes = 0u64;
        let began = std::time::Instant::now();
        let installed = try_init_non_caching(&self.made, &self.make_lock, || {
            let _zone = larp_tracy::zone!("texture events: eager host texture pre-create");
            let host = crate::host::host()?;
            let texture = crate::resource::placed_host_texture(&self.title)?;
            // SAFETY: plain queries on a live resource and device.
            let (made, bytes) = unsafe {
                let made = texture.GetDesc();
                (made, host.device.GetResourceAllocationInfo(0, &[made]).SizeInBytes)
            };
            let d = &self.desc;
            let unlike = (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
                != (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels)
                || (made.Format, made.SampleDesc.Count) != (d.Format, d.SampleDesc.Count);
            if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
                tracing::error!(
                    ?made,
                    described = ?d,
                    "texture events: a host texture was made with another description than the one its levels' \
                     footprints were worked out from (said once; counted)"
                );
            }
            installed_bytes = bytes;
            self.note_heap(&texture);
            Some((texture, bytes))
        });
        if installed {
            crate::texdrain::made(false, began.elapsed());
            ALIVE[0].fetch_add(1, Relaxed);
            ALIVE[1].fetch_add(installed_bytes, Relaxed);
            let sized = &ALIVE_BY[size_class(installed_bytes)];
            sized[0].fetch_add(1, Relaxed);
            sized[1].fetch_add(installed_bytes, Relaxed);
            MADE[self.kind].fetch_add(1, Relaxed);
            MADE_BY[Maker::Precreate as usize].fetch_add(1, Relaxed);
            self.precreated_alive.store(true, Relaxed);
            self.precreated_pending.store(true, Relaxed);
            let live_n = PRECREATED_LIVE[0].fetch_add(1, Relaxed) + 1;
            let live_b = PRECREATED_LIVE[1].fetch_add(installed_bytes, Relaxed) + installed_bytes;
            let prev_peak_b = PRECREATED_PEAK[1].fetch_max(live_b, Relaxed);
            PRECREATED_PEAK[0].fetch_max(live_n, Relaxed);
            let pend_n = PRECREATED_PENDING[0].fetch_add(1, Relaxed) + 1;
            let pend_b = PRECREATED_PENDING[1].fetch_add(installed_bytes, Relaxed) + installed_bytes;
            let prev_pend_b = PRECREATED_PEAK_PENDING[1].fetch_max(pend_b, Relaxed);
            PRECREATED_PEAK_PENDING[0].fetch_max(pend_n, Relaxed);
            if (live_b > prev_peak_b && (live_b >> 22) > (prev_peak_b >> 22))
                || (pend_b > prev_pend_b && (pend_b >> 19) > (prev_pend_b >> 19))
            {
                tracing::debug!(
                    peak_alive_count = PRECREATED_PEAK[0].load(Relaxed),
                    peak_alive_gpu_bytes = PRECREATED_PEAK[1].load(Relaxed),
                    peak_pending_count = PRECREATED_PEAK_PENDING[0].load(Relaxed),
                    peak_pending_gpu_bytes = PRECREATED_PEAK_PENDING[1].load(Relaxed),
                    "texture events: pre-created mip peak"
                );
            }
        }
        installed
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&ID3D12Resource> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// An upper estimate of its bytes on the card before it is made (4 bytes
    /// a texel over every slice, a third more for the levels below the
    /// first): the stream queue's byte cap (`crate::cpuhelp::stream`).
    pub(crate) fn estimate_bytes(&self) -> u64 {
        let d = &self.desc;
        let texels = d.Width.saturating_mul(u64::from(d.Height)).saturating_mul(u64::from(d.DepthOrArraySize.max(1)));
        texels.saturating_mul(4).saturating_mul(4) / 3
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// An entry of the registry holds it from now on.
    fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// Whether no drain has shown it yet ([`Hosted::set_sent`]): no slot
    /// names it ([`handle_shows`], [`hold`]), so nothing on the card reads it.
    pub(crate) fn unseen(&self) -> bool {
        self.sent.load(Relaxed) == 0
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(0, number, Relaxed, Relaxed);
        self.ready.store(true, Relaxed);
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, and every submission
    /// sent before it has finished (the host's one queue runs them in
    /// order).
    fn copied_before_any_reader(&self) -> bool {
        let sent = self.sent.load(Relaxed);
        sent != 0 && crate::host::finished() + 1 >= sent
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        // (One that left before any needed it was never made.)
        let Some(Some((texture, bytes))) = self.made.take() else { return };
        ALIVE[0].fetch_sub(1, Relaxed);
        ALIVE[1].fetch_sub(bytes, Relaxed);
        let by = &ALIVE_BY[size_class(bytes)];
        by[0].fetch_sub(1, Relaxed);
        by[1].fetch_sub(bytes, Relaxed);
        if precreates() {
            if self.precreated_pending.swap(false, Relaxed) {
                PRECREATED_PENDING[0].fetch_sub(1, Relaxed);
                PRECREATED_PENDING[1].fetch_sub(bytes, Relaxed);
            }
            if self.precreated_alive.swap(false, Relaxed) {
                PRECREATED_LIVE[0].fetch_sub(1, Relaxed);
                PRECREATED_LIVE[1].fetch_sub(bytes, Relaxed);
            }
        }
        RETIRED[self.kind].fetch_add(1, Relaxed);
        // A running submission may still read it.
        crate::host::retire(texture);
    }
}

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
struct Entry {
    key: [u32; 14],
    /// The first level its last event showed.
    first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: usize,
    shape: Arc<Shape>,
    hosted: Arc<Hosted>,
    /// The last upload a write of the layer's queued since its last event
    /// ([`ours`], with `LARP_TEX_DRAIN_OFFTHREAD`; upstream a53afb44, #489).
    last_write: std::sync::Weak<Late>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
}

/// VODKA-080 port (skuza-oss/vodka be442fa8, #4088 by QuantumOracle, GPL-3.0):
/// `LARP_TEX_FORGET_FILTER=1` (launch, off by default; runtime only). A title slot made again or
/// made null ([`unshown`], [`not_shown`]) takes the registry's lock only if the slot may be in
/// the registry: a 32,768-bucket count of the slots in `by_handle` and `lingering`, read without
/// the lock ([`shown::Filter`]). Most such slots never showed a texture of the registry and each
/// took the lock to find that out. [`hold`] and [`slot_freed`] claim the slot's bucket before they
/// take the lock, so a teardown beside them is never taken for "absent" while they change it.
/// Off: no count is kept, no claim made, and every teardown takes the lock, as before.
fn forget_filter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_TEX_FORGET_FILTER");
        if on {
            tracing::info!(
                "LARP_TEX_FORGET_FILTER=1 active: slot teardowns skip the texture registry's lock when no slot of their bucket is known (vodka be442fa8)"
            );
        }
        on
    })
}

/// `LARP_TEX_FORGET_FILTER`'s proof: teardowns that skipped the registry's lock, and those that
/// took it (the bucket may hold the slot).
static FORGET_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The proof line of `LARP_TEX_FORGET_FILTER` since the last: `None` with it off.
pub(crate) fn forget_filter_line() -> Option<String> {
    if !forget_filter() {
        return None;
    }
    let [skipped, locked] = FORGET_COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let busy = SHOWN.busy();
    Some(format!(
        "LARP_TEX_FORGET_FILTER: slot teardowns {skipped} skipped the texture registry's lock, {locked} took it; buckets in use {busy} of {}",
        shown::BUCKETS
    ))
}

/// Which title slots the registry may know, asked without its lock ([`forget_shown`]).
mod shown {
    use std::sync::atomic::{AtomicU16, Ordering};

    /// The filter helps only while most buckets are empty. With 10,000
    /// slots in tables of 24 spread over a heap, 74 % of 32,768 buckets
    /// (64 KiB) are.
    const BITS: u32 = 15;
    pub(super) const BUCKETS: usize = 1 << BITS;

    /// How many entries of the registry's `by_handle` and `lingering` have their slot in each
    /// bucket, and how many [`Claim`]s. A count is raised before its entry is in a map and
    /// lowered after it is out, so it is never below the entries there are; whoever may take a
    /// slot out and put it back under the lock claims it before taking the lock. So a bucket read
    /// as 0 without the lock says no slot of it is in a map and no thread that may note one has
    /// the lock.
    pub(super) struct Filter([AtomicU16; BUCKETS]);

    /// Until dropped, the bucket of the slot does not read 0 ([`Filter::claim`]).
    pub(super) struct Claim<'a> {
        filter: &'a Filter,
        handle: u64,
    }

    impl Drop for Claim<'_> {
        fn drop(&mut self) {
            self.filter.less(self.handle);
        }
    }

    /// A bucket that reached the top stays there: its slots are looked up under the lock.
    pub(super) const fn one_more(count: u16) -> u16 {
        count.saturating_add(1)
    }

    /// (From 0, which no removal can find: the count is wrong, so the bucket stays in use.)
    pub(super) const fn one_less(count: u16) -> u16 {
        match count {
            0 | u16::MAX => u16::MAX,
            n => n - 1,
        }
    }

    pub(super) const fn bucket(handle: u64) -> usize {
        (handle.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (u64::BITS - BITS)) as usize
    }

    impl Filter {
        pub(super) const fn new() -> Self {
            Self([const { AtomicU16::new(0) }; BUCKETS])
        }

        /// Whether the slot at `handle` may be in a map, or come to one under a lock taken
        /// already: never no for one that is or does. Every change is a read-modify-write, so a
        /// 0 read here comes after all that led to it.
        pub(super) fn may_have(&self, handle: u64) -> bool {
            self.0[bucket(handle)].load(Ordering::Acquire) != 0
        }

        /// To be called before the registry's lock is taken.
        pub(super) fn claim(&self, handle: u64) -> Claim<'_> {
            self.more(handle);
            Claim { filter: self, handle }
        }

        pub(super) fn more(&self, handle: u64) {
            self.change(handle, one_more);
        }

        pub(super) fn less(&self, handle: u64) {
            self.change(handle, one_less);
        }

        /// Buckets not at 0 (for the proof line; a walk of 64 KiB every 5 s).
        pub(super) fn busy(&self) -> usize {
            self.0.iter().filter(|c| c.load(Ordering::Relaxed) != 0).count()
        }

        /// (Claims come and go without the registry's lock: no plain store.)
        fn change(&self, handle: u64, next: fn(u16) -> u16) {
            let _ = self.0[bucket(handle)].fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| Some(next(n)));
        }

    }

    #[test]
    fn a_count_at_either_end_never_says_the_slot_is_absent() {
        assert_eq!((one_more(0), one_more(1), one_less(2), one_less(1)), (1, 2, 1, 0));
        assert_eq!(one_more(u16::MAX - 1), u16::MAX);
        assert_eq!((one_more(u16::MAX), one_less(u16::MAX)), (u16::MAX, u16::MAX));
        assert_eq!((one_less(0), one_more(one_less(0))), (u16::MAX, u16::MAX));
    }
}

/// [`REGISTRY`]'s count of slots, kept with `LARP_TEX_FORGET_FILTER` only.
static SHOWN: shown::Filter = shown::Filter::new();

/// A claim of the slot at `handle` ([`shown::Filter::claim`]) with `LARP_TEX_FORGET_FILTER`.
fn claim_shown(handle: u64) -> Option<shown::Claim<'static>> {
    forget_filter().then(|| SHOWN.claim(handle))
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    by_handle: BTreeMap<u64, Shown>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: BTreeMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: BTreeMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handle_sent`]).
    waiting: BTreeMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    cursor: u64,
    /// `by_handle` and `lingering` are counted in [`SHOWN`] (`LARP_TEX_FORGET_FILTER`, the
    /// process's registry only; one a test makes is not).
    counted: bool,
}

impl Registry {
    /// A slot is about to come to `by_handle` or `lingering` (counted first).
    fn count_in(&self, handle: u64) {
        if self.counted {
            SHOWN.more(handle);
        }
    }

    /// A slot left `by_handle` or `lingering` (counted after).
    fn count_out(&self, handle: u64) {
        if self.counted {
            SHOWN.less(handle);
        }
    }

    /// The slot at `handle` leaves `lingering`, if there.
    fn unlinger(&mut self, handle: u64) {
        if self.lingering.remove(&handle).is_some() {
            self.count_out(handle);
        }
    }

    /// The title slot at `handle` is made from `view` of the texture
    /// `found` has, or (none) shows no texture of the registry.
    fn show(&mut self, handle: u64, view: &View, found: &Found) {
        self.forget_slot(handle);
        let (Ok((hosted, resolved)), View::Placed(_, resource, desc)) = (&found.texture, view) else { return };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        // (Out of both maps above: a new entry.)
        self.count_in(handle);
        self.by_handle.insert(handle, Shown { resolved: *resolved, address: at, key: crate::resource::placed_desc_key(resource), view: words });
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn forget_slot(&mut self, handle: u64) {
        self.unlinger(handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else { return };
        self.count_out(handle);
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        self.remove_entry_with(address, drop);
    }

    /// [`Registry::remove_entry`]; each texture the entries held is `take`n.
    fn remove_entry_with(&mut self, address: u64, mut take: impl FnMut(Arc<Hosted>)) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
            take(e.hosted);
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
                take(e.hosted);
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self.entries.range(..start).next_back().filter(|(a, e)| e.shape.meets(**a, start, end)).map(|(a, _)| *a);
        before.into_iter().chain(self.entries.range(start..end).map(|(a, _)| *a)).collect()
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = crate::hitchline::lock(&REGISTRY, crate::hitchline::Wait::Registry);
    f(g.get_or_insert_with(|| Registry { counted: forget_filter(), ..Registry::default() }))
}

/// Bounded, default-off submit-drain witness (Dot, TD1 V2 D51714A1): `LARP_TEX_DRAIN_TRACE=1` in a
/// `tracy` build, with a profiler connected; compiled out of the others. Only `take`'s calling thread
/// writes rows. A seal identifies a host submission prelude, not a native
/// ExecuteCommandLists call or a displayed frame.
mod drain_trace {
    use std::sync::{OnceLock, atomic::{AtomicU64, Ordering::Relaxed}};
    use windows_sys::Win32::System::{
        Performance::{QueryPerformanceCounter, QueryPerformanceFrequency},
        Threading::GetCurrentThreadId,
    };

    const LIMIT: u64 = 512;
    const ROWS: usize = 24;
    static IDS: AtomicU64 = AtomicU64::new(1);
    static TICKETS: AtomicU64 = AtomicU64::new(0);

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        larp_tracy::ON && *ON.get_or_init(|| larp_core::switch::on("LARP_TEX_DRAIN_TRACE"))
    }

    pub(super) fn upload_id() -> u64 {
        if enabled() { IDS.fetch_add(1, Relaxed) } else { 0 }
    }

    pub(super) fn clock() -> i64 {
        let mut qpc = 0;
        // SAFETY: a valid output pointer on the calling thread.
        if unsafe { QueryPerformanceCounter(&mut qpc) } != 0 { qpc } else { 0 }
    }

    #[derive(Clone, Copy, Default)]
    struct Row {
        id: u64,
        kind: u8,
        state: u8,
        wakes: u32,
        start: i64,
        end: i64,
    }

    pub(super) struct Take {
        begin_tid: u32,
        ticket: u64,
        submit: u64,
        freq: i64,
        start: i64,
        rows: [Row; ROWS],
        n: usize,
        lost: bool,
    }

    impl Take {
        fn begin(submit: u64, start: i64) -> Option<Box<Self>> {
            static FREQ: OnceLock<i64> = OnceLock::new();
            let freq = *FREQ.get_or_init(|| {
                let mut freq = 0;
                // SAFETY: a valid output pointer on the calling thread.
                if unsafe { QueryPerformanceFrequency(&mut freq) } != 0 { freq } else { 0 }
            });
            if freq <= 0 || start <= 0 {
                return None;
            }
            let ticket = TICKETS.fetch_update(Relaxed, Relaxed, |n| (n < LIMIT).then_some(n + 1)).ok()?;
            // The work and the later publisher must be the same calling thread.
            // SAFETY: no preconditions on the calling thread.
            let begin_tid = unsafe { GetCurrentThreadId() };
            Some(Box::new(Self { begin_tid, ticket, submit, freq, start, rows: [Row::default(); ROWS], n: 0, lost: false }))
        }

        // state: Waiting, Read(Some), Read(None), Dropped; 4 for drain self.
        pub(super) fn span(&mut self, id: u64, kind: u8, state: u8, wakes: u32, start: i64, end: i64) {
            if id == 0 || start < self.start || end < start {
                self.lost = true;
            } else if end - start >= (self.freq / 20_000).max(1) {
                if let Some(row) = self.rows.get_mut(self.n) {
                    *row = Row { id, kind, state, wakes, start, end };
                    self.n += 1;
                } else {
                    self.lost = true;
                }
            }
        }

        pub(super) fn reading(&mut self, id: u64) -> Reading<'_> {
            Reading { take: self, id, start: clock() }
        }
    }

    pub(super) struct Reading<'a> {
        take: &'a mut Take,
        id: u64,
        start: i64,
    }

    impl Drop for Reading<'_> {
        fn drop(&mut self) {
            self.take.span(self.id, 1, 4, 0, self.start, clock());
        }
    }

    impl Take {
        fn emit(&self, end: i64) {
            // SAFETY: no preconditions on the calling thread.
            let tid = unsafe { GetCurrentThreadId() };
            if larp_core::switch::on("LARP_SUBMIT_INDEX_QPC") {
                // Independent TD producer process receipt, checked per sealed take.
                // Initialization and formatting occur after the outer submission lock.
                use windows_sys::Win32::{
                    Foundation::FILETIME,
                    System::Threading::{GetCurrentProcess, GetProcessTimes},
                };
                static BORN: OnceLock<u64> = OnceLock::new();
                let born = *BORN.get_or_init(|| {
                    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
                    // SAFETY: self process and valid output pointers.
                    if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } == 0 {
                        0
                    } else { (u64::from(c.dwHighDateTime) << 32) | u64::from(c.dwLowDateTime) }
                });
                larp_tracy::message!("TJ1|domain|{}|{}|{}|{}|{born}", self.ticket, self.submit, self.begin_tid, std::process::id());
            }
            for (i, row) in self.rows[..self.n].iter().enumerate() {
                larp_tracy::message!(
                    "TD1|row|{}|{}|{}|{i}|{}|{}|{}|{}|{}|{}",
                    self.ticket, self.submit, tid, row.id, row.kind, row.state, row.wakes, row.start, row.end
                );
            }
            larp_tracy::message!(
                "TD1|seal|{}|{}|{tid}|{}|{end}|{}|{}|{}",
                self.ticket, self.submit, self.start, self.freq, self.n, u8::from(self.lost || tid != self.begin_tid || end < self.start)
            );
        }
    }

    /// The caller owns the batch outside its stock SUBMITTED guard. Only raw,
    /// bounded records reach it while that guard is held.
    #[derive(Default)]
    pub(crate) struct Batch {
        pending: [Option<(Box<Take>, i64)>; 2],
    }

    impl Drop for Batch {
        fn drop(&mut self) {
            for (note, end) in self.pending.iter().flatten() {
                note.emit(*end);
            }
        }
    }

    /// Whether drains are taken down now. Beside the submit index capture
    /// (`crate::submitidx`) only from its start on: the two are joined, and
    /// this one's drains would be spent before it began.
    fn recording() -> bool {
        static JOINED: OnceLock<bool> = OnceLock::new();
        enabled()
            && larp_tracy::connected()
            && TICKETS.load(Relaxed) < LIMIT
            && (!*JOINED.get_or_init(|| larp_core::switch::on("LARP_SUBMIT_INDEX_QPC")) || crate::submitidx::began())
    }

    pub(super) struct Scope<'a> {
        batch: &'a mut Batch,
        submit: u64,
        /// When the drain began; 0: not taken down.
        start: i64,
        note: Option<Box<Take>>,
    }

    impl<'a> Scope<'a> {
        pub(super) fn begin(batch: &'a mut Batch, submit: u64) -> Self {
            Self { batch, submit, start: if recording() { clock() } else { 0 }, note: None }
        }

        /// The drain found uploads without their bytes: it gets a ticket. (A
        /// frame has some 57 submissions, nearly all with nothing to drain:
        /// given to each, the tickets would last nine frames.)
        pub(super) fn unread(&mut self) {
            if self.start != 0 && self.note.is_none() {
                self.note = Take::begin(self.submit, self.start);
            }
        }

        pub(super) fn get(&mut self) -> Option<&mut Take> {
            self.note.as_deref_mut()
        }
    }

    impl Drop for Scope<'_> {
        fn drop(&mut self) {
            let Some(note) = self.note.take() else { return };
            let end = clock();
            if let Some(slot) = self.batch.pending.iter_mut().find(|slot| slot.is_none()) {
                *slot = Some((note, end));
            }
            // An unsupported third group drops an already allocated ticket.
            // No seal is emitted, so the complete-prefix validator refuses it.
        }
    }
}

pub(crate) use drain_trace::Batch as DrainTraceBatch;

#[test]
fn drain_trace_is_off_without_a_profiler() {
    assert_eq!(drain_trace::upload_id(), 0);
    let mut batch = DrainTraceBatch::default();
    let mut scope = drain_trace::Scope::begin(&mut batch, 1);
    scope.unread();
    assert!(scope.get().is_none());
}

/// An upload waiting for a drain.
struct Pending {
    late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
struct Late {
    trace_id: u64,
    hosted: Arc<Hosted>,
    shape: Arc<Shape>,
    address: u64,
    state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the buffer and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`BOUND`].
    Read(Option<(ID3D12Resource, u64)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late {
            trace_id: drain_trace::upload_id(),
            hosted,
            shape,
            address,
            state: Mutex::new(Bytes::Waiting),
            settled: std::sync::Condvar::new(),
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn drop_for_release(state: &Mutex<Bytes>, settled: &std::sync::Condvar) -> Option<u64> {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let freed = match std::mem::replace(&mut *guard, Bytes::Dropped) {
        Bytes::Dropped => return None,
        Bytes::Read(_, bytes) => bytes,
        Bytes::Waiting | Bytes::Reading => 0,
    };
    drop(guard);
    settled.notify_all();
    Some(freed)
}

fn settle_reading(
    state: &Mutex<Bytes>,
    settled: &std::sync::Condvar,
    to: Bytes,
    reserved: u64,
    by_drain: bool,
    release_bytes: impl FnOnce(u64),
) -> bool {
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    let kept = matches!(*guard, Bytes::Reading);
    if kept {
        *guard = to;
    }
    drop(guard);
    settled.notify_all();
    if !kept && !by_drain {
        release_bytes(reserved);
    }
    kept
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
fn read_late(late: &Late, by_drain: bool, note: Option<&mut drain_trace::Take>) {
    read_late_as(late, by_drain, by_drain, note);
}

/// [`read_late`]; a texture thread that helps a drain (`LARP_TEX_DRAIN_OFFTHREAD`, [`help_drain`])
/// reads as the drain does, with no bound, but with `waits` false it waits for no other reader.
fn read_late_as(late: &Late, by_drain: bool, waits: bool, mut note: Option<&mut drain_trace::Take>) {
    let (claimed, span) = {
        let mut state = late.state();
        let mark = note.is_some() && by_drain && matches!(*state, Bytes::Reading);
        let start = if mark { drain_trace::clock() } else { 0 };
        let mut wakes = 0u32;
        while waits && matches!(*state, Bytes::Reading) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
            if mark {
                wakes = wakes.saturating_add(1);
            }
        }
        let span = mark.then(|| {
            let end = drain_trace::clock();
            let outcome = match &*state {
                Bytes::Waiting => 0,
                Bytes::Read(Some(_), _) => 1,
                Bytes::Read(None, _) => 2,
                Bytes::Dropped => 3,
                Bytes::Reading => unreachable!("drain wait ended still reading"),
            };
            (start, end, wakes, outcome)
        });
        let claimed = matches!(*state, Bytes::Waiting);
        if claimed {
            *state = Bytes::Reading;
        }
        (claimed, span)
    };
    if let Some((start, end, wakes, outcome)) = span
        && let Some(n) = note.as_deref_mut()
    {
        n.span(late.trace_id, 0, outcome, wakes, start, end);
    }
    if !claimed {
        return;
    }
    let _read_trace = note.map(|n| n.reading(late.trace_id));
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    let settle = |to: Bytes| settle_reading(&late.state, &late.settled, to, 0, true, |_| {});
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late.hosted.texture(if waits { Maker::Drain } else { Maker::Thread }).is_none() {
        if settle(Bytes::Read(None, 0)) {
            add(REFUSED, 1);
            let gone = with_registry(|r| {
                let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        }
        return;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let memory = footprints.and_then(|f| {
        upload_then(
            f.total,
            // A release may have dropped it while the host texture was made
            // (no lock held): no memory is cut and nothing reserved then.
            |q| q.may_reserve(matches!(*late.state(), Bytes::Reading), by_drain, f.total),
            |q, cut| {
                if !by_drain {
                    q.bytes += f.total;
                }
                (cut, q.epoch)
            },
        )
    });
    let (Some(f), Some(((buffer, offset, at), epoch))) = (footprints, memory) else {
        // No upload memory: the drain's turn, which goes without the copy.
        settle(if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting });
        return;
    };
    let mut hash = None;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    let counted = if by_drain { 0 } else { f.total };
    if !settle_reading(
        &late.state,
        &late.settled,
        Bytes::Read(detiled.then_some((buffer, offset)), counted),
        f.total,
        by_drain,
        |n| with_queue(|q| q.unreserve(epoch, n)),
    ) {
        // Released while it was read: the bytes may be anything; queue accounting was undone above.
        add(READ_RELEASED, 1);
        return;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return;
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    #[cfg(feature = "diagnostics")]
    late.hosted.read_for_copy(late.address, &late.shape, _missing);
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(r, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
                }
            }
        });
    }
}

/// UNNEEDED-WORK-1 (vfrcp-larp #4258, GPL-3.0-or-later): `LARP_DETILE_WORKERS=1` (launch,
/// default off) detiles the late uploads on `(logical CPUs / 8 + 1).min(4)` texture threads in
/// place of one (worker 0 at the frame threads' priority, the others normal), and a drain reads the
/// waiting ones from the tail while the workers take them from the head. The bytes each upload
/// gets are the same (one reader per upload, [`read_late`]'s state); `take` emits them in event
/// order as before. Off: one thread and the drain's loop, today's.
fn detile_workers() -> bool {
    #[cfg(test)]
    if let Some(value) = larp_core::switch::override_raw("LARP_DETILE_WORKERS") {
        return larp_core::switch::on_value("LARP_DETILE_WORKERS", value.as_deref());
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_DETILE_WORKERS"))
}

/// #4258: the texture threads for `logical_cpus` logical CPUs.
const fn texture_worker_count(logical_cpus: usize) -> usize {
    let scaled = logical_cpus / 8 + 1;
    if scaled > 4 { 4 } else { scaled }
}

/// #4258: what a texture thread keeps of its read scratch when its queue is empty, so several
/// threads do not each hold an outlier's megabytes.
const MAX_RETAINED_READ: usize = 4 << 20;

/// #4258: this thread's read scratch back to [`MAX_RETAINED_READ`] (with `LARP_DETILE_WORKERS` only).
fn shrink_read_scratch() {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.capacity() > MAX_RETAINED_READ {
            read.clear();
            read.shrink_to(MAX_RETAINED_READ);
        }
    });
}

/// #4258: visits every item of `unread`: those still waiting from the tail first (the workers
/// take the head), then the rest from the head up to the run handled from the tail (a reader in
/// progress is waited for there; a visit of one done already does nothing in [`read_late`]).
fn drain_unread_with<T>(unread: &[T], mut is_waiting: impl FnMut(&T) -> bool, mut visit: impl FnMut(&T)) {
    let mut handled_from_tail = unread.len();
    for (idx, item) in unread.iter().enumerate().rev() {
        if is_waiting(item) {
            visit(item);
            if idx + 1 == handled_from_tail {
                handled_from_tail = idx;
            }
        }
    }
    for item in &unread[..handled_from_tail] {
        visit(item);
    }
}

/// What the pool's threads read: an upload, weakly held (upstream a53afb44, #489: one drained or
/// dropped already keeps neither its texture nor its upload memory for the sake of a job that has
/// nothing to do), and whether a drain waits for it ([`help_drain`]).
type LateJobs = (Mutex<std::collections::VecDeque<(std::sync::Weak<Late>, bool)>>, std::sync::Condvar);

/// #4258: the pool of texture threads, started at the first use; `None` without a thread.
fn late_pool() -> Option<&'static Arc<LateJobs>> {
    type Shared = LateJobs;
    static POOL: OnceLock<Option<Arc<Shared>>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let count = std::thread::available_parallelism().map_or(1, |n| texture_worker_count(n.get()));
        let shared: Arc<Shared> = Arc::new((Mutex::new(std::collections::VecDeque::new()), std::sync::Condvar::new()));
        let mut spawned = 0usize;
        for i in 0..count {
            let shared = Arc::clone(&shared);
            let work = move || {
                if i == 0 {
                    crate::host::frame_thread();
                }
                let (lock, ready) = &*shared;
                loop {
                    let next = {
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if q.is_empty() {
                            drop(q);
                            shrink_read_scratch();
                            q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        }
                        while q.is_empty() {
                            q = ready.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        q.pop_front()
                    };
                    if let Some((late, help)) = next
                        && let Some(late) = late.upgrade()
                    {
                        read_late_as(&late, help, false, None);
                    }
                }
            };
            match std::thread::Builder::new().name(format!("larp-textures-{i}")).spawn(work) {
                Ok(_) => spawned += 1,
                Err(e) => {
                    tracing::warn!(worker = i, "texture events: could not start texture thread: {e}");
                    break;
                }
            }
        }
        if spawned == 0 {
            tracing::warn!("texture events: no texture threads, the drains read the textures' bytes");
        }
        (spawned > 0).then_some(shared)
    });
    pool.as_ref()
}

/// #4258: hands `late` to the pool of texture threads; `false` without a thread (the drain reads it).
fn send_late_pool(late: &Arc<Late>) -> bool {
    let Some(shared) = late_pool() else {
        return false;
    };
    let (lock, ready) = &**shared;
    lock.lock().unwrap_or_else(|e| e.into_inner()).push_back((Arc::downgrade(late), false));
    ready.notify_one();
    true
}

/// `LARP_TEX_DRAIN_OFFTHREAD`: the pool's threads read the `unread` uploads no thread has begun,
/// ahead of all else they have and in the drain's way (over the bound), from the first on, while the
/// drain reads them from the last and then waits for those under way ([`drain_unread_with`]). Whether
/// it was asked to: for one upload the drain needs no help.
fn help_drain(unread: &[Arc<Late>]) -> bool {
    let waiting: Vec<&Arc<Late>> = unread.iter().filter(|l| matches!(*l.state(), Bytes::Waiting)).collect();
    if waiting.len() < 2 {
        return false;
    }
    let Some(shared) = late_pool() else {
        return false;
    };
    let (lock, ready) = &**shared;
    help_first(&mut lock.lock().unwrap_or_else(|e| e.into_inner()), &waiting[..waiting.len() - 1]);
    ready.notify_all();
    true
}

/// Puts jobs that help a drain with `waiting` at the front of the pool's `jobs`, in their order.
fn help_first<T>(jobs: &mut std::collections::VecDeque<(std::sync::Weak<T>, bool)>, waiting: &[&Arc<T>]) {
    for late in waiting.iter().rev() {
        jobs.push_front((Arc::downgrade(late), true));
    }
}

/// Hands `late` to the texture thread, started at the first one. Without
/// the thread the drain reads it.
fn send_late(late: &Arc<Late>) {
    if detile_workers() {
        send_late_pool(late);
        return;
    }
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Arc<Late>>>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Arc<Late>>();
        let work = move || {
            crate::host::frame_thread();
            for late in receive {
                read_late(&late, false, None);
            }
        };
        match std::thread::Builder::new().name("larp-textures".into()).spawn(work) {
            Ok(_) => Some(Mutex::new(send)),
            Err(e) => {
                tracing::warn!("texture events: no texture thread, the drains read the textures' bytes: {e}");
                None
            }
        }
    });
    if let Some(send) = thread {
        let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send(late.clone());
    }
}

struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    used: u64,
}

#[derive(Default)]
struct Queue {
    uploads: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    mirrors: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    bytes: u64,
    /// Raised each time a drain takes the queue and sets `bytes` to 0
    /// ([`Queue::taken`]): bytes a read reserved in an earlier epoch are no
    /// longer in `bytes`, so its undo leaves `bytes` alone ([`Queue::unreserve`]).
    epoch: u64,
    arena: Option<Arena>,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]).
    objects: Vec<ObjectUpload>,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
enum Want {
    Own(u64),
    Arena,
}

/// Upload memory made for a [`Want`], outside the queue lock ([`make_upload`]).
enum Made {
    Own(ID3D12Resource, *mut u8),
    Arena(Arena),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    // LARP_RAM_UPLOAD_CARD=1: card memory the CPU maps first (no PC RAM),
    // the upload heap where there is none.
    let make = |len: u64| {
        upload_card()
            .then(|| {
                // MEM-PRO2 round 4 (`LARP_RAM_UPLOAD_CARD_KEEP_MB`): off, one load.
                if card_keep() != 0 {
                    card_buffer(len)
                } else {
                    host.card_mapped_buffer_as(crate::hostmem::Pool::Upload, len, false)
                }
            })
            .flatten()
            .inspect(|_| {
                UPLOAD_ON_CARD.fetch_add(1, Relaxed);
            })
            .or_else(|| host.upload_buffer(crate::hostmem::Pool::Upload, len))
    };
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = make(len)?;
            Made::Own(buffer, data)
        }
        Want::Arena => {
            let (buffer, data) = make(arena())?;
            crate::host::name(&buffer, || "texture events' upload memory".into());
            Made::Arena(Arena { buffer, data, used: 0 })
        }
    })
}

impl Queue {
    /// Whether a read of `total` bytes may cut upload memory now: only while
    /// its entry is still being read (`reading`: a release has not dropped
    /// it, so its memory is still the title's), and for the texture thread
    /// only within the upload bound. Decided under `QUEUE`, which a release
    /// also holds while it drops entries, so none drops it between this and
    /// the reservation.
    fn may_reserve(&self, reading: bool, by_drain: bool, total: u64) -> bool {
        let ok = reading && (by_drain || self.bytes == 0 || self.bytes + total <= bound());
        if !ok && reading && play_bound().is_some() {
            let base = *bound_base();
            if self.bytes + total <= base {
                PAST_PLAY_BOUND.fetch_add(1, Relaxed);
                PAST_PLAY_BOUND_BYTES.fetch_add(total, Relaxed);
            }
        }
        ok
    }

    /// Takes back `n` bytes reserved in `epoch`, unless a drain has taken
    /// the queue since (and with it every byte reserved before).
    fn unreserve(&mut self, epoch: u64, n: u64) {
        if self.epoch == epoch {
            self.bytes = self.bytes.saturating_sub(n);
        }
    }

    /// A drain took the queue: no byte reserved so far is waiting any more.
    fn taken(&mut self) {
        self.bytes = 0;
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > own_upload() {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > arena()) {
            match made {
                Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                _ => return Err(Want::Arena),
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        // SAFETY: inside the arena's mapping ([`arena`] bytes: `len` is at most
        // [`own_upload`], which is at most that, on [`PLACEMENT`]).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

// Do not queue behind a maker for an ordinary arena hit or a dedicated buffer.
// The gate is acquired only after releasing QUEUE. A drain never needs it.
static ARENA_MAKER: Mutex<()> = Mutex::new(());

fn guard_arena(want: &Want, enabled: bool) -> Option<std::sync::MutexGuard<'static, ()>> {
    (enabled && matches!(want, Want::Arena)).then(|| ARENA_MAKER.lock().unwrap_or_else(|e| e.into_inner()))
}

#[test]
fn arena_maker_only_guards_shared_misses_when_enabled() {
    assert!(guard_arena(&Want::Arena, false).is_none());
    assert!(guard_arena(&Want::Own(1), true).is_none());
    let guard = guard_arena(&Want::Arena, true).unwrap();
    assert!(ARENA_MAKER.try_lock().is_err());
    drop(guard);
    assert!(ARENA_MAKER.try_lock().is_ok());
}

/// `len` bytes of upload memory cut under `QUEUE`, and `then` run on the
/// queue with the cut in the same lock section. `may` decides under the
/// lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made with the lock let go
/// ([`make_upload`]), so that the drains are not held up by a creation;
/// then the lock is taken again, `may` decided again, and the cut made
/// with the new memory, which replaces the arena only if it still lacks
/// room (another cut may have made one meanwhile; the spare is let go after
/// the lock).
fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    let want = {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            return None;
        }
        match q.cut(len, None) {
            Ok((cut, _)) => return Some(then(q, cut)),
            Err(want) => want,
        }
    };
    static SINGLE: OnceLock<bool> = OnceLock::new();
    let maker = guard_arena(&want, *SINGLE.get_or_init(|| {
        let on = larp_core::switch::on_unless_off("LARP_TEX_ARENA_SINGLE");
        if on {
            tracing::info!("LARP_TEX_ARENA_SINGLE=1 active: serialize shared texture arena misses");
        }
        on
    }));
    if maker.is_some() {
        // Several I/O completions can observe the same exhausted arena. After
        // the first maker publishes it, reserve from that arena under QUEUE.
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            return None;
        }
        if let Ok((cut, _)) = q.cut(len, None) {
            drop(maker);
            return Some(then(q, cut));
        }
    }
    let made = make_upload(want)?;
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        drop(g);
        drop(made);
        return None;
    }
    let (cut, spare) = q.cut(len, Some(made)).ok()?;
    drop(maker);
    let r = then(q, cut);
    drop(g);
    drop(spare);
    Some(r)
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Queue::default))
}

/// Whether uploads wait for a submission ([`take`]).
pub(crate) fn uploads_waiting() -> bool {
    with_queue(|q| !q.uploads.is_empty())
}

/// One event at a time: its registry decision, host texture and upload.
static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros; counted by `reader`); the bytes between them are whatever this
/// thread's buffer held, and nothing may look at them. Also returns, in
/// diagnostics builds, the bytes of the runs that were not there (by
/// 64 KiB block, `crate::texture::mapped_bytes`; 0 in other builds).
fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> (R, u64) {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        #[cfg_attr(not(feature = "diagnostics"), allow(unused_mut))]
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            if !crate::host::read_title(from as *const u8, piece) {
                add(UNREADABLE + reader as usize, 1);
                #[cfg(feature = "diagnostics")]
                {
                    missing += (len as u64).saturating_sub(crate::texture::mapped_bytes(from as *const u8, len));
                }
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        (f(bytes), missing)
    })
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
fn not_there(r: &Registry, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described(r, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// Diagnostics: the first title level of `shape` from which every level's
/// bytes at `address` are there now (by 64 KiB block,
/// `crate::texture::mapped_bytes`), the levels from `l` on being the pieces
/// [`runs`] gives for `l` (the smaller levels first in each slice). Where
/// the layout's slices are not the title's (3D, thick), all or nothing.
/// `crate::texlevels::NONE_THERE`: not even the smallest level.
#[cfg(feature = "diagnostics")]
fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| crate::texture::mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(crate::texlevels::NONE_THERE)
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == crate::texlevels::NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = larp_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    let (kind, refill, others) = with_registry(|r| {
        let found = match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        };
        // Other entries this event's range meets, with their events.
        let others: Vec<(u64, u64)> = r
            .meeting(address, address + shape.len.max(1))
            .into_iter()
            .filter(|&a| a != address)
            .filter_map(|a| r.entries.get(&a).map(|e| (a, e.serial)))
            .collect();
        if !others.is_empty() {
            add(OVERLAPS, 1);
        }
        (found.0, found.1, others)
    });
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape, kind) {
            Some(h) => Arc::new(h),
            None => {
                add(REFUSED, 1);
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.)
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    with_registry(|r| {
        if !refilled {
            hosted.enter();
            let replaced = r.entries.insert(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    last_write: Default::default(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
            }
            told(address);
        } else if let Some(e) = r.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            e.last_write = Default::default();
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        // Each overlap is followed until one of the two entries has a later
        // event or leaves; so are shown levels not there at the read.
        #[cfg(feature = "diagnostics")]
        {
            for &other in &others {
                follow(OVERLAP, other, Some((address, serial)), frame, String::new());
            }
        }
        // Under the registry's lock: the queue's order is the registry's.
        hosted.queued.fetch_add(1, Relaxed);
        let late = Late::new(hosted, shape, address);
        with_queue(|q| q.uploads.push(Pending { late: late.clone(), frame }));
        let _zone = larp_tracy::zone!("texture events: the placement handed to the reader");
        send_late(&late);
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = others;
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_registry(|r| r.written.insert(handle, key));
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// A placed texture view the registry leaves at its 0x230 call, because a
/// texture object lies at its address (counted).
pub(crate) fn left(view: &View) {
    if let View::Placed(false, resource, desc) = view
        && resource[0] != BUFFER
    {
        match crate::resource::object_at(address(desc)) {
            Some(crate::resource::ObjectAt::HostWritten) => add(LEFT_HOST_WRITTEN, 1),
            Some(crate::resource::ObjectAt::Created) => add(LEFT_CREATED, 1),
            None => {}
        }
    }
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
fn told(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
}

/// Diagnostics, since the last line: copies drained by the frames from
/// their event (0, 1, 2, 3-4, 5-8, more), of an entry's first copy and of
/// a later one; the most frames; stage binds' picks of a registry texture
/// with a copy queued and not drained (its first, a later one), and picks
/// in all.
#[cfg(feature = "diagnostics")]
static WAITS: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
#[cfg(feature = "diagnostics")]
static WAIT_MOST: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PICKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics: a copy drained `frames` after its event; `later`: the
/// entry had had a drain before (a refill).
#[cfg(feature = "diagnostics")]
fn waited(frames: u64, later: bool) {
    let bucket = match frames {
        0..=2 => frames as usize,
        3..=4 => 3,
        5..=8 => 4,
        _ => 5,
    };
    WAITS[usize::from(later)][bucket].fetch_add(1, Relaxed);
    WAIT_MOST.fetch_max(frames, Relaxed);
}

/// Diagnostics: a stage bind reads `view` (`crate::draw` `readable`): if
/// it is a registry texture with a copy queued and not drained, counted
/// (the copy goes ahead of the submission the bind's list is in, so the
/// draw reads it; what the count shows is how often a draw is recorded
/// between an event and its drain).
#[cfg(feature = "diagnostics")]
pub(crate) fn picked(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    if resource[0] == BUFFER {
        return;
    }
    let key = crate::resource::placed_desc_key(resource);
    let Some((ready, queued)) = with_registry(|r| {
        r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| {
            drawn(view, e);
            (e.hosted.ready(), e.hosted.queued.load(Relaxed))
        })
    }) else {
        return;
    };
    PICKS[2].fetch_add(1, Relaxed);
    if queued > 0 {
        PICKS[usize::from(ready)].fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn waits_report(frames: f64) {
    let w = WAITS.each_ref().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames));
    let most = WAIT_MOST.swap(0, Relaxed);
    let picks = PICKS.each_ref().map(|n| n.swap(0, Relaxed) as f64 / frames);
    let row = |k: &[f64; 6]| format!("{:.1}/{:.1}/{:.1}/{:.1}/{:.1}/{:.1}", k[0], k[1], k[2], k[3], k[4], k[5]);
    tracing::debug!(
        "  texture events' copies per frame by frames from the event to the drain (0/1/2/3-4/5-8/more): an entry's \
         first {}, a later one {}; the most {most} frames; stage binds' picks of a registry texture {:.1}, of them \
         with a copy queued and not drained: its first {:.1}, a later one {:.1}",
        row(&w[0]),
        row(&w[1]),
        picks[2],
        picks[0],
        picks[1],
    );
}

/// Diagnostics: whether the registry's entry for `view` (at its address,
/// of its description) has had its first copy drained; `None`: no such
/// entry. Counts nothing, unlike [`lookup`].
#[cfg(feature = "diagnostics")]
pub(crate) fn peek_ready(view: &View) -> Option<bool> {
    let View::Placed(false, resource, desc) = view else { return None };
    let key = crate::resource::placed_desc_key(resource);
    with_registry(|r| r.entries.get(&address(desc)).filter(|e| e.key == key).map(|e| e.hosted.ready()))
}

/// The host texture and view description for a record of the registry's
/// (`View::Placed`): the entry's at the view's address if it has the
/// view's description, with the view's levels moved to the host texture's
/// and clamped to the levels it holds. Else why not (counted): no entry, one
/// of another description, no memory (address 0, not counted here), a mip
/// handle with no texture yet.
pub(crate) fn lookup(view: &View) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
    with_registry(|r| find(r, view)).take()
}

/// What the registry has for a record ([`find`]): the texture and the view
/// words, or why none; counted when a slot or a view is made from it
/// ([`Found::take`]), not when it is only judged ([`hold`]).
pub(crate) struct Found {
    texture: Result<(Arc<Hosted>, [u32; 10]), Miss>,
    /// The count a miss adds to.
    miss: Option<usize>,
    /// The view's first level is not the entry's.
    clamped: bool,
}

impl Found {
    fn none(miss: Miss, count: Option<usize>) -> Found {
        Found { texture: Err(miss), miss: count, clamped: false }
    }

    /// The texture and the view words, counted.
    pub(crate) fn take(self) -> Result<(Arc<Hosted>, [u32; 10]), Miss> {
        if self.clamped {
            add(CLAMPED, 1);
        }
        if let Some(count) = self.miss {
            add(count, 1);
        }
        self.texture
    }
}

/// [`lookup`], in the registry as it stands under its lock.
fn find(r: &Registry, view: &View) -> Found {
    let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
    let address = address(desc);
    if address == 0 {
        return Found::none(Miss::NoMemory, None);
    }
    let key = crate::resource::placed_desc_key(resource);
    let e = match r.entries.get(&address) {
        Some(e) if e.key == key => e,
        Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
        None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
        None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
    };
    let clamped = e.first != crate::resource::first_mip(desc);
    let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
        return Found { texture: Err(Miss::Other), miss: None, clamped };
    };
    if e.shape.held > 0 && !from_level(&mut words, e.shape.base, e.shape.held, e.shape.levels) {
        return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
    }
    Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
}

/// Moves a texture view's levels (description words) to a host texture
/// whose level 0 is the title's level `base`, which has `levels` levels and
/// was filled from title level `held` on: the most detailed level and the
/// level count, clamped to the levels filled, and the minimum level clamp.
/// False for a view that is not of a texture.
fn from_level(w: &mut [u32; 10], base: u32, held: u32, levels: u32) -> bool {
    // Where the minimum level clamp is, by view dimension (1D, 1D array,
    // 2D, 2D array, 3D, cube, cube array); the most detailed level and the
    // level count are words 4 and 5 in all of them.
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return false,
    };
    let levels = levels.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first.saturating_add(count).saturating_sub(base).saturating_sub(host_first).clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    w[clamp_at] = (clamp - base as f32).max(0.0).to_bits();
    true
}

/// The title slot at `handle`, noted by [`hold`] as showing the texture it
/// judged, was not made of it (the host had no memory for it, or the view
/// does not fit it): it reads null and shows no texture of the registry.
pub(crate) fn unshown(handle: u64) {
    forget_shown(handle);
}

/// The title slot at `handle` shows no texture of the registry any more.
pub(crate) fn not_shown(handle: u64) {
    forget_shown(handle);
    not_held(handle);
}

/// The registry forgets what the title slot at `handle` shows; with `LARP_TEX_FORGET_FILTER` its
/// lock is taken only if it may know the slot ([`shown::Filter`]).
///
/// The slot's own lock (`crate::descriptor::host`) does not keep [`hold`] out: title heaps may
/// overlap, each host heap with its own lock for the same handle. A slot comes to the registry
/// only in `hold`, which claims it before it takes the registry's lock: not known here and not
/// claimed, the lock taken now would find nothing to forget and come before that `hold`'s.
/// [`release`] moves a slot from `by_handle` to `lingering` with no moment without it,
/// [`slot_freed`] claims it, [`lingered`] only takes it out. Off: always the lock.
fn forget_shown(handle: u64) {
    if forget_filter() {
        if !SHOWN.may_have(handle) {
            FORGET_COUNTS[0].fetch_add(1, Relaxed);
            return;
        }
        FORGET_COUNTS[1].fetch_add(1, Relaxed);
    }
    with_registry(|r| r.forget_slot(handle));
}

/// The record at `handle` names a view that is not the registry's, or none:
/// a hold of the slot for a registry texture is over.
pub(crate) fn not_held(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
    }
}

/// The view a title slot's host slot was made from, when it shows a
/// texture of the registry: the view's address, its resource description
/// key and its view description words.
struct Shown {
    resolved: [u32; 10],
    address: u64,
    key: [u32; 14],
    view: [u32; 10],
}

/// What a slot showed when its host slot is to be made from a record of the
/// registry ([`hold`]): the texture it is to show (a refill, or a copy of a
/// record of the same entry); nothing of the registry (never made, made
/// null, a creation view's null, a view that is not the registry's); a
/// texture of the registry, but the record is not the slot's own (copied
/// into it) and does not name the mip handle the slot shows; another texture (another dimension, format, slices or
/// description); the same texture at the same address (at other levels: an
/// in-place swap or drop; at the same levels: dropped and loaded again, or
/// released and placed again, since the slot was made), at another address
/// (a fresh range).
const SHOWED_SAME: usize = 0;
const SHOWED_NOTHING: usize = 1;
const SHOWED_COPIED: usize = 2;
const SHOWED_OTHER: usize = 3;
const SHOWED_IN_PLACE: usize = 4;
const SHOWED_MOVED: usize = 5;
#[cfg(feature = "diagnostics")]
const SHOWED: usize = 6;

/// Why a hold ended without its flip: the slot shows nothing of the
/// registry now (made null since; made from its record at once); its record is copied or of
/// another texture now; its record names a view that is not the registry's,
/// or none; the texture it waited for left the registry; its record names
/// again the view the slot shows (written back); the drain's making of a due
/// slot found it still held (no shader-visible heap at the handle: none of
/// the others, so 0).
const GAVE_UP_NOTHING: usize = 0;
const GAVE_UP_OTHER: usize = 1;
const GAVE_UP_OTHER_VIEW: usize = 2;
const GAVE_UP_NO_TEXTURE: usize = 3;
const GAVE_UP_REVERTED: usize = 4;
const GAVE_UP_NOT_MADE: usize = 5;

/// A title slot whose host slot keeps showing the texture it showed
/// ([`hold`]).
struct Held {
    /// The record it is held from (the key `crate::descriptor::host`'s
    /// `made` has for it) and the texture that record shows.
    key: u64,
    hosted: Arc<Hosted>,
    /// Submissions started and the frame when the hold began.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    started: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The drain is making it now ([`due`]).
    due: bool,
    /// It showed nothing when the hold began: its making once the copy
    /// runs first is its flip, as the others' is.
    nothing: bool,
}

impl Held {
    /// Counted as a flip.
    fn flipped(&self) {
        add(FLIPS, 1);
        #[cfg(feature = "diagnostics")]
        {
            let subs = crate::host::started().saturating_sub(self.started);
            let frames = crate::frame::current().saturating_sub(self.frame);
            add(HELD_SUBMISSIONS, subs);
            add(HELD_FRAMES, frames);
            HELD_MOST[0].fetch_max(subs, Relaxed);
            HELD_MOST[1].fetch_max(frames, Relaxed);
        }
    }

    fn given_up(&self, why: usize) {
        add(GIVEN_UP + why, 1);
    }
}

static HELD: Mutex<BTreeMap<u64, Held>> = Mutex::new(BTreeMap::new());
/// How many [`HELD`] has: with none, a making does not take its lock.
static HOLDING: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// slot was held for.
#[cfg(feature = "diagnostics")]
static HELD_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn held() -> std::sync::MutexGuard<'static, BTreeMap<u64, Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// What [`hold`] decided for a making of a registry record.
pub(crate) enum Hold {
    Unchanged,
    /// The slot keeps showing what it shows.
    Keep,
    /// The slot is made from the record now, of what the registry had for
    /// it when that was decided ([`Found`]); with a texture of the registry
    /// to show, counted once it is made ([`slot_made`]).
    Make(Option<Making>, Found),
}

/// A making [`hold`] let through: what the slot showed (`SHOWED_SAME` and
/// the others), and whether a list that may run before the new texture's
/// copy was unfinished then (`early`; `Some(true)`: the copy was not sent
/// and nothing was running on the card, so no list could read the slot
/// before it).
#[derive(Clone, Copy)]
pub(crate) struct Making {
    class: usize,
    early: Option<bool>,
    /// Diagnostics (`crate::texlevels::exposed`): the slot's handle; the
    /// first submission whose lists the new texture's copy goes ahead of;
    /// for "another texture", whether the slot's old view is the new one
    /// but for its address, and its old texture still in the registry; for
    /// "nothing", what the slot was made from before; the new view's
    /// address, first level and description, and the address the slot
    /// showed.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    diag: MakingSeen,
}

#[cfg(not(feature = "diagnostics"))]
type MakingSeen = ();
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct MakingSeen {
    handle: u64,
    before_sub: u64,
    moved: Option<bool>,
    before: u8,
    address: u64,
    first: u32,
    key: [u32; 14],
    old_address: Option<u64>,
}

/// Whether a write that shows `new` in a slot now comes before every list
/// that can read the slot is ordered after its copy: `None` if not; else
/// whether nothing runs on the card (the copy not sent yet, every
/// submission started has finished).
fn exposure(new: &Hosted) -> Option<bool> {
    (!new.copied_before_any_reader()).then(|| crate::host::finished() >= crate::host::started())
}

/// Counts a write that came while a list could run before the copy (a
/// making or a hold begun), apart when nothing ran.
fn exposed(class: usize, early: Option<bool>) {
    match early {
        Some(false) => add(EXPOSED + class, 1),
        Some(true) => add(IDLE + class, 1),
        None => {}
    }
}

/// A making [`hold`] let through made the slot from a texture of the
/// registry (`crate::descriptor::host` `HostHeap::mirror`): counted, once.
pub(crate) fn slot_made(m: Making) {
    add(SLOT_MADE + m.class, 1);
    exposed(m.class, m.early);
    #[cfg(feature = "diagnostics")]
    if m.early == Some(false) && m.class != SHOWED_SAME {
        let d = m.diag;
        let in_flight = crate::texlevels::in_flight(d.handle, d.before_sub);
        let name = || {
            let (width, height, slices, mips, format) = crate::resource::ResourceDesc::brief_of(&d.key);
            format!(
                "{:#x} first level {} of {width}x{height}x{slices} format {format} levels {mips}; the slot showed {}",
                d.address,
                d.first,
                d.old_address.map_or("nothing of the registry".to_owned(), |a| format!("a texture at {a:#x}")),
            )
        };
        crate::texlevels::exposed(m.class, false, d.moved, d.before, in_flight, name);
    }
}

/// Diagnostics: the first submission whose lists `new`'s copy goes ahead
/// of: its drain's, or the next one if it has not been drained.
#[cfg(feature = "diagnostics")]
fn copy_before(new: &Hosted) -> u64 {
    match new.sent.load(Relaxed) {
        0 => crate::host::started() + 1,
        sent => sent,
    }
}

/// Whether a slot's view `old` (its resource description key and view
/// words) is `new` but for its address: the same description and view
/// (dimension, format, slices, first level). A fresh range's swap-in names
/// the texture so: a fresh -> fresh load's swap-in view the previous level
/// count over the new range, a fresh -> in-place load's at the new base, a
/// drop to fresh's the submit view's levels over the new range; the old
/// memory stays mapped until the release view two frames on.
/// At the same address it is the view the slot shows, written again
/// for a host texture made since: a drop and a load back to the levels
/// shown, both before the slot was made from the drop's record (the title
/// swaps one texture twice in a frame), or before the drop's
/// hold ended.
fn same_but_place(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    // The dimensions [`same_texture`] takes: 2D, 2D array, 3D, cube, cube
    // array.
    old_key == new_key
        && old[0] == new[0]
        && old[1] == new[1]
        && matches!(new[1], 4 | 5 | 8 | 9 | 10)
        && (!matches!(new[1], 5 | 10) || (old[6], old[7]) == (new[6], new[7]))
        && crate::resource::first_mip(old) == crate::resource::first_mip(new)
}

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's (`for_draw`), a copy's).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), the copied entries of
/// the title's tables among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handle_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handle_sent`]) makes it again ([`slots_showing_batch`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View, for_draw: bool, may_skip: bool) -> Hold {
    let View::Placed(false, resource, desc) = view else { return Hold::Make(None, Found::none(Miss::Other, None)) };
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().get(&handle)
        && h.key == key
        && !h.due
    {
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    // `LARP_TEX_FORGET_FILTER`: before the lock is taken, and until it is let go ([`forget_shown`]).
    let claim = claim_shown(handle);
    let judged = with_registry(|r| {
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let texture = find(r, view);
        // What the slot shows: a texture of the registry, or one whose
        // memory the title released since (`released`), which the slot
        // shows until it is made again or its lists have finished.
        let (showing, released) = match r.by_handle.get(&handle) {
            Some(s) => (r.by_address.get(&s.address).and_then(|v| v.iter().find(|(h, _)| *h == handle)).map(|(_, old)| (s, old)), false),
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true),
        };
        let Some(new) = r.entries.get(&address).filter(|e| e.key == new_key).map(|e| e.hosted.clone()) else {
            let released = released && showing.is_some();
            // (Kept on the released texture; else made null.)
            if !released {
                r.show(handle, view, &texture);
            }
            return Some((texture, Err(released)));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, &new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        if may_skip && class == SHOWED_SAME && !released && new.ready()
            && let Some((shown, _)) = showing
            && shown.address == address && shown.key == new_key
            && let Ok((_, resolved)) = &texture.texture
            && shown.resolved == *resolved
        {
            return None;
        }
        if released && showing.is_some() {
            add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
        }
        // Judged on the entry's texture while a newer one of the handle
        // waits for the drain that sends it ([`handle_shows`]).
        #[cfg(feature = "diagnostics")]
        if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
            add(HANDLE_MADE_WAITING, 1);
        }
        // The same texture at two residencies, a volume's ([`same_texture`]).
        if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
            add(VOLUME_SAME, 1);
        }
        #[cfg(feature = "diagnostics")]
        let diag = {
            let shown = showing.map(|(s, _)| s);
            let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                    r.entries.get(&s.address).is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                })
            });
            MakingSeen {
                handle,
                before_sub: copy_before(&new),
                moved,
                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                address,
                first: crate::resource::first_mip(desc),
                key: new_key,
                old_address: shown.map(|s| s.address),
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        let diag = ();
        // Held on what it shows (below), or made of `texture` and noted so.
        let early = if class == SHOWED_SAME { None } else { exposure(&new) };
        let keep = early.is_some() && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING);
        if !keep {
            r.show(handle, view, &texture);
        }
        Some((texture, Ok((new, class, early, keep, diag))))
    });
    drop(claim);
    let Some((texture, found)) = judged else { return Hold::Unchanged };
    let mut held = if HOLDING.load(Relaxed) > 0 { Some(held()) } else { None };
    let (new, class, early, keep, diag) = match found {
        Ok(found) => found,
        Err(released) => {
            // No texture to show: the making reads null (and counts why),
            // unless the slot shows a released texture: then it keeps it,
            // as the console's slot names memory with nothing loaded yet,
            // until its lists have finished ([`linger`]) or a record with
            // a texture comes.
            if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
                HOLDING.fetch_sub(1, Relaxed);
                h.given_up(GAVE_UP_NO_TEXTURE);
            }
            if released {
                add(LINGER_KEPT, 1);
                return Hold::Keep;
            }
            return Hold::Make(None, texture);
        }
    };
    if keep {
        let held = held.get_or_insert_with(self::held);
        match held.get_mut(&handle) {
            Some(h) => {
                if !Arc::ptr_eq(&h.hosted, &new) {
                    add(HELD_NEWER, 1);
                }
                (h.key, h.hosted, h.due) = (key, new, false);
                h.nothing &= class == SHOWED_NOTHING;
            }
            None => {
                held.insert(
                    handle,
                    Held {
                        key,
                        hosted: new,
                        started: crate::host::started(),
                        frame: crate::frame::current(),
                        due: false,
                        nothing: class == SHOWED_NOTHING,
                    },
                );
                HOLDING.fetch_add(1, Relaxed);
                exposed(class, early);
                #[cfg(feature = "diagnostics")]
                if early == Some(false) {
                    let in_flight = crate::texlevels::in_flight(handle, diag.before_sub);
                    crate::texlevels::exposed(class, true, diag.moved, 0, in_flight, String::new);
                }
            }
        }
        if for_draw {
            add(HELD_BINDS, 1);
        }
        return Hold::Keep;
    }
    if let Some(h) = held.as_mut().and_then(|h| h.remove(&handle)) {
        HOLDING.fetch_sub(1, Relaxed);
        match class {
            SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
            SHOWED_NOTHING if h.nothing => h.flipped(),
            SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
            // (The same texture: a later record names what it waited for.)
            SHOWED_SAME => h.flipped(),
            _ => h.given_up(GAVE_UP_OTHER),
        }
    }
    Hold::Make(Some(Making { class, early, diag }), texture)
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
pub(crate) fn due() -> Vec<u64> {
    let mut due = Vec::new();
    if HOLDING.load(Relaxed) > 0 {
        let mut held = held();
        due.extend(held.iter_mut().filter(|(_, h)| h.hosted.left.load(Relaxed) || h.hosted.copied_before_any_reader()).map(
            |(&handle, h)| {
                h.due = true;
                handle
            },
        ));
    }
    due
}

/// Slots that show a texture whose memory the title released: the
/// submission whose lists were the last sent when the drain heard of it,
/// the frame then, the slot and the texture.
static LINGER: Mutex<Vec<(u64, u64, u64, Arc<Hosted>)>> = Mutex::new(Vec::new());
static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Frames a slot keeps a released texture: the title's own wait between a
/// range's last view and its free (`g_frame_render_counter + 2`).
const LINGER_FRAMES: u64 = 2;

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// submission `number` and every one before it have finished and
/// [`LINGER_FRAMES`] frames have gone by ([`lingered`]).
pub(crate) fn linger(handle: u64, hosted: Arc<Hosted>, number: u64) {
    add(LINGER_BEGUN, 1);
    LINGER.lock().unwrap_or_else(|e| e.into_inner()).push((number, crate::frame::current(), handle, hosted));
    LINGERING.fetch_add(1, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let holding = (HOLDING.load(Relaxed) > 0).then(held);
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        // A freed slot held on it stays until its hold ends ([`freed_held`]).
        let freed_holding = (FREED_COUNT.load(Relaxed) > 0).then(freed);
        let freed_held = |handle: &u64| freed_holding.as_ref().is_some_and(|f| f.contains_key(handle));
        let mut i = 0;
        while i < all.len() {
            let (number, since, handle, _) = &all[i];
            if *number <= finished
                && since + LINGER_FRAMES <= frame
                && !holding.as_ref().is_some_and(|h| h.contains_key(handle))
                && !freed_held(handle)
            {
                let (_, _, handle, hosted) = all.swap_remove(i);
                over.push((handle, hosted));
            } else {
                i += 1;
            }
        }
    }
    drop(holding);
    if over.is_empty() {
        return over;
    }
    LINGERING.fetch_sub(over.len() as u64, Relaxed);
    with_registry(|r| {
        over.retain(|(handle, hosted)| {
            if r.lingering.get(handle).is_some_and(|(_, h)| Arc::ptr_eq(h, hosted)) {
                r.unlinger(*handle);
            }
            // One made again since shows what the registry records for it:
            // another texture, or this one again (a slot freed and given to
            // another view of a texture still loaded, [`slot_freed`]).
            !r.by_handle.contains_key(handle)
        });
    });
    over
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot. Lock order: the registry's, then [`HELD`]'s, then [`FREED`]'s.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle)
            && !(HOLDING.load(Relaxed) > 0 && held().contains_key(&handle))
            && !(FREED_COUNT.load(Relaxed) > 0 && freed().contains_key(&handle))
    })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_REVERTED);
    }
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
pub(crate) fn tried(handle: u64) {
    let mut held = held();
    if held.get(&handle).is_some_and(|h| h.due)
        && let Some(h) = held.remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_NOT_MADE);
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    release(start as u64, len as u64, RELEASES).reap();
}

/// The host textures a release of title memory let go of, to be dropped once the caller's locks are
/// let go ([`UnmapReap::reap`]): a texture's end may take the lock of its heap's pool
/// (`crate::texheap`), which a thread making a heap holds for as long as that takes. After upstream
/// a53afb44 (#489).
#[must_use = "reap() once the caller's locks are let go"]
#[derive(Default)]
pub struct UnmapReap {
    owners: Vec<Hosted>,
    bytes: usize,
}

impl UnmapReap {
    /// Those of `other` too.
    pub fn extend(&mut self, other: UnmapReap) {
        self.owners.extend(other.owners);
        self.bytes = self.bytes.saturating_add(other.bytes);
    }

    /// Drops them, on the reaper's thread where it has room (`crate::host::reap_now`), else here.
    pub fn reap(self) {
        crate::host::reap_now(self.bytes, self.owners);
    }
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes the lock of the
/// staged views' entries, then two locks of its own, and calls nothing
/// else; the textures it let go of are the caller's to drop after that lock.
pub fn unmapped(at: usize, len: usize) -> UnmapReap {
    release(at as u64, len as u64, UNMAPS)
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    let began = crate::host::started();
    let frame = crate::frame::current();
    // `LARP_TEX_FORGET_FILTER`: the slot leaves the maps before it is noted as freed; a teardown
    // beside this comes before both or after both ([`forget_shown`]).
    let claim = claim_shown(handle);
    let showed = with_registry(|r| {
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).and_then(|s| {
            let slots = r.by_address.get(&s.address)?;
            slots.iter().find(|(h, _)| *h == handle).map(|(_, hosted)| hosted.clone())
        });
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        // Under the registry's lock: a making judges the slot under it too.
        let mut freed = freed();
        if freed.contains_key(&handle) {
            // Freed again while held back from the pool: the title freed
            // it twice (must be 0).
            add(FREED_RENEWED, 1);
        } else if let Some(hosted) = &showed {
            freed.insert(handle, Freed { began, frame, showed: hosted.clone() });
            FREED_COUNT.fetch_add(1, Relaxed);
            add(FREED_BEGUN, 1);
        }
        showed.is_some()
    });
    drop(claim);
    if showed {
        add(FREED_SHOWING, 1);
    }
    if HOLDING.load(Relaxed) > 0
        && let Some(h) = held().remove(&handle)
    {
        HOLDING.fetch_sub(1, Relaxed);
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if FREED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let Some(f) = freed().remove(&handle) else { return };
    FREED_COUNT.fetch_sub(1, Relaxed);
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    frame: u64,
    /// The texture the slot shows, kept alive while it does.
    #[allow(dead_code)]
    showed: Arc<Hosted>,
}

/// By title slot. Lock order: the registry's lock, and [`HELD`]'s and
/// [`LINGER`]'s, before this one; none of the layer's is taken under it.
static FREED: Mutex<BTreeMap<u64, Freed>> = Mutex::new(BTreeMap::new());
/// How many [`FREED`] has: with none, a making does not take its lock.
static FREED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn freed() -> std::sync::MutexGuard<'static, BTreeMap<u64, Freed>> {
    FREED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    if FREED_COUNT.load(Relaxed) == 0 {
        return false;
    }
    let mut all = freed();
    if !all.contains_key(&handle) {
        return false;
    }
    if view.is_some() {
        all.remove(&handle);
        FREED_COUNT.fetch_sub(1, Relaxed);
        add(FREED_WRITTEN, 1);
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    // (Under the mip handles' lock: dropped here, not handed to the reaper, whose lock is not taken
    // under that one.)
    drop(release(handle, 1, HANDLE_RELEASES));
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handle_sent`]) and then the slots that show the
/// handle again ([`slots_showing_batch`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0 && r.entries.contains_key(&handle);
        if !waits {
            // Slots may be made of it from here on: if no drain has shown it, its copies go with the
            // next submission (`crate::texdrain`).
            hosted.drain.set_at_once();
        }
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            last_write: Default::default(),
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// A drain sent `hosted`'s copies ahead of its submission's lists
/// (`Host::mips_send`, after [`Hosted::set_sent`] and before it makes the
/// slots showing `handle` again): if it waits behind the handle's entry
/// ([`handle_shows`]), it is the entry from now on, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
pub(crate) fn handle_sent(handle: u64, hosted: &Arc<Hosted>) {
    let made = with_registry(|r| {
        let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
        let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
        let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
        if waiting.is_empty() {
            r.waiting.remove(&handle);
        }
        let Some(entry) = ahead.pop() else { return false };
        add(HANDLE_PASSED, ahead.len() as u64);
        for e in ahead {
            e.hosted.leave();
        }
        // (The handle's entry leaves only at its release, which takes
        // those waiting with it.)
        let Some(shown) = r.entries.get_mut(&handle) else {
            entry.hosted.leave();
            return false;
        };
        std::mem::replace(shown, entry).hosted.leave();
        add(HANDLE_SENT, 1);
        true
    });
    if made {
        told(handle);
    }
}

/// Collects every distinct title slot showing a texture at any of `addresses`,
/// preserving first-seen order without repeating duplicate addresses or slots.
fn collect_slots_showing<T>(
    addresses: &[u64],
    by_address: &BTreeMap<u64, Vec<(u64, T)>>,
) -> Vec<u64> {
    let mut seen_addrs = crate::host::FastSet::default();
    let mut seen_slots = crate::host::FastSet::default();
    let mut out = Vec::new();
    for &address in addresses {
        if !seen_addrs.insert(address) {
            continue;
        }
        if let Some(entries) = by_address.get(&address) {
            for &(slot, _) in entries {
                if seen_slots.insert(slot) {
                    out.push(slot);
                }
            }
        }
    }
    out
}

/// All distinct title slots whose host slot shows a texture at any of
/// `addresses`, gathered under one registry lock.
pub(crate) fn slots_showing_batch(addresses: &[u64]) -> Vec<u64> {
    if addresses.is_empty() {
        return Vec::new();
    }
    with_registry(|r| collect_slots_showing(addresses, &r.by_address))
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The textures nothing else
/// holds any more.
fn release(start: u64, len: u64, why: usize) -> UnmapReap {
    if len == 0 {
        return UnmapReap::default();
    }
    add(why, 1);
    let end = start.saturating_add(len);
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    let mut removed = Vec::new();
    with_registry(|r| {
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry_with(*a, |hosted| removed.push(hosted));
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        if r.entries.range(..start).next_back().is_some_and(|(a, e)| e.shape.meets(*a, start, end)) {
            add(OVERLAP_LEFT, 1);
        }
        let mut unbind = Vec::new();
        let counted = r.counted;
        for (_, bindings) in r.by_address.extract_if(start..end, |_, _| true) {
            for (handle, hosted) in bindings {
                // (Moved, not counted out and in: its bucket never reads 0 meanwhile.)
                if let Some(shown) = r.by_handle.remove(&handle)
                    && r.lingering.insert(handle, (shown, hosted.clone())).is_some()
                {
                    // Two entries of the slot are one now (`count_out`; `by_address` is borrowed here).
                    if counted {
                        SHOWN.less(handle);
                    }
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for p in q.uploads.iter().filter(|p| (start..end).contains(&p.late.address)) {
                let Some(bytes) = drop_for_release(&p.late.state, &p.late.settled) else { continue };
                freed += bytes;
                add(DROPPED, 1);
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
    });
    // Outside the registry's lock. (One held elsewhere too goes with its last holder.)
    let mut reap = UnmapReap::default();
    for hosted in removed.into_iter().filter_map(Arc::into_inner) {
        reap.bytes = reap.bytes.saturating_add(hosted.bytes().unwrap_or(0) as usize);
        reap.owners.push(hosted);
    }
    reap
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
///
/// With `LARP_TEX_DRAIN_OFFTHREAD` the uploads are the caller's to hand to
/// the texture threads ([`Told::send`]) once the bytes are in; and where
/// they are in already (`bytes_in`), a write into an entry whose last such
/// upload no thread has begun to read queues none: that read has these
/// bytes too (upstream a53afb44, #489, which does so for every write; one
/// told before its bytes are in might miss them so).
pub(crate) fn ours(at: usize, len: usize, bytes_in: bool) -> Told {
    let mut told = Told(Vec::new());
    if len == 0 {
        return told;
    }
    let ahead = crate::texdrain::offthread();
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get_mut(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {start:#x}+{:#x}", end - start),
                    );
                    if ahead && bytes_in && joins(&e.last_write) {
                        crate::texdrain::joined();
                        continue;
                    }
                    e.hosted.queued.fetch_add(1, Relaxed);
                    // (Read at the drain, after the write.)
                    let late = Late::new(e.hosted.clone(), e.shape.clone(), a);
                    if ahead {
                        e.last_write = Arc::downgrade(&late);
                        told.0.push(late.clone());
                    }
                    q.uploads.push(Pending { late, frame: crate::frame::current() });
                }
            });
        });
    }
    told
}

/// Whether the upload `last` is queued and no thread has begun to read it:
/// its read, still to come, has all that was written by now. (The locks:
/// the registry's, the queue's, the upload's.)
fn joins(last: &std::sync::Weak<Late>) -> bool {
    last.upgrade().is_some_and(|late| matches!(*late.state(), Bytes::Waiting))
}

/// The uploads a write of the layer's queued ([`ours`]); none with
/// `LARP_TEX_DRAIN_OFFTHREAD` off, when the next drain reads them.
#[must_use = "send() once the bytes are in"]
pub(crate) struct Told(Vec<Arc<Late>>);

impl Told {
    /// The bytes are in: the texture threads read them ahead of the drain.
    pub(crate) fn send(self) {
        if self.0.is_empty() {
            return;
        }
        crate::texdrain::early(self.0.len());
        for late in &self.0 {
            send_late(late);
        }
    }
}

/// Why the video write-back did nothing (`tex_bink_writeback_frame_planes`,
/// read by the front end's detour after the function ran).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSkip {
    /// The player has no plane textures of its own (byte player+408 is not
    /// 0): it decodes nothing and no texture is drawn.
    NoTextures,
    /// The player is not playing (byte player+452 is not 9): no frame is
    /// decoded.
    NotPlaying,
    /// The set index (player+108) is past the sets a player has.
    SetIndex,
}

/// The write-back did nothing, and why (counted).
pub fn video_skipped(why: VideoSkip) {
    add(
        match why {
            VideoSkip::NoTextures => VIDEO_SKIP_NO_TEXTURES,
            VideoSkip::NotPlaying => VIDEO_SKIP_NOT_PLAYING,
            VideoSkip::SetIndex => VIDEO_SKIP_SET,
        },
        1,
    );
}

/// An upload into a title texture object's host copy, which the lists'
/// state tracking moves ([`take_objects`]).
pub(crate) struct ObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    /// What the CPU helper's card class found for it (`LARP_CPU_HELP_CARD`;
    /// none while it is off).
    pub(crate) card: Option<crate::cpuhelp::CardTag>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ObjectUpload {}

/// What last filled the host copies of the textures at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Fill {
    /// A host copy was made, filled from what the memory holds (what the
    /// texture's last event left there).
    #[default]
    Made,
    /// The last Unmap closing locks of which one may have written.
    Unmap,
    /// The video write-back of plane `plane` (Y, cR, cB, A, H) of set `set`.
    Video { plane: u32, set: u32 },
}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Filled {
    fill: Fill,
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    told: bool,
    /// The first title level the last event showed (0: all), and the pieces
    /// of the memory that hold its levels ([`runs`]; none: all `size`).
    from: u32,
    runs: Vec<(u64, u64)>,
    /// Events at the address so far.
    events: u64,
    /// The bytes the last event's textures take (the runs lie in them),
    /// the hash of the runs read (with the check), its frame, and the frame
    /// of the last check at a use.
    size: usize,
    hash: Option<blake3::Hash>,
    frame: u64,
    checked: u64,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
struct Fed {
    host: std::sync::Weak<crate::resource::HostTexture>,
    layout: larp_formats::texture::Layout,
    /// By the first level uploaded (0: all).
    footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
struct Open {
    maps: Vec<u64>,
    written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open (counted).
const KEPT_OPEN: u64 = 2;

#[derive(Default)]
struct Objects {
    filled: BTreeMap<u64, Filled>,
    /// By resource.
    fed: crate::host::FastMap<usize, Fed>,
    /// By resource: Maps not yet closed by an Unmap.
    open: crate::host::FastMap<usize, Open>,
    /// Each video player's set at its last write-back.
    last_set: crate::host::FastMap<usize, u32>,
    /// With diagnostics: what is known of each title texture, by resource.
    #[cfg(feature = "diagnostics")]
    seen: crate::host::FastMap<usize, Seen>,
}

static OBJECTS: Mutex<Option<Objects>> = Mutex::new(None);

fn with_objects<R>(f: impl FnOnce(&mut Objects) -> R) -> R {
    let mut g = OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Objects::default))
}

/// Whether a host copy has ever been fed by an event: until then
/// [`serves`] answers without a lock.
static ANY_FED: AtomicBool = AtomicBool::new(false);

/// The lock mode `rage_tex_lock` +60 calls read (`tex_lock` never passes it
/// to Map).
const READ_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0:
    /// none): the detour in `apps/larp` `hooks.rs` leaves it for the
    /// Unmap the function makes.
    static UNLOCKING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The calling thread enters `tex_unlock` 0x144E8ABE0 with a lock of
/// `mode` (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard,
/// 5 no-overwrite), or (`None`) has left it. The Unmap it makes takes the
/// mode ([`object_unmapped`]).
pub fn unlocking(mode: Option<u8>) {
    UNLOCKING.set(mode.unwrap_or(0));
}

/// What is known of a title texture (diagnostics: `crate::resource::describe_at`,
/// the check's names).
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Seen {
    creation: Option<crate::resource::Creation>,
    /// The title's return chain at its creation.
    chain: [u64; crate::writers::DEPTH],
    maps: u64,
    /// Unmaps of a read lock, of a lock that may write, with no mode.
    unmaps: [u64; 3],
    /// Uploads at its events (its making included), and the frame of the
    /// last.
    fills: u64,
    filled: u64,
    /// The bytes of its last fill's read that were not there.
    missing: u64,
}

/// Diagnostics: a title texture as [`Seen`] has it.
#[cfg(feature = "diagnostics")]
pub(crate) fn seen(resource: crate::object::This) -> String {
    let frame = crate::frame::current();
    with_objects(|o| match o.seen.get(&(resource as usize)) {
        None => "nothing seen of it".into(),
        Some(s) => format!(
            "created {} (the title's return chain {}), maps {} ({} open), unmaps of a read lock {}, of a lock that \
             may write {}, with no lock mode {}, uploads at its events {} (the last {} frames ago)",
            s.creation.map_or("before the texture events", |c| c.name()),
            crate::writers::chain_text(&s.chain),
            s.maps,
            o.open.get(&(resource as usize)).map_or(0, |e| e.maps.len()),
            s.unmaps[0],
            s.unmaps[1],
            s.unmaps[2],
            s.fills,
            if s.fills > 0 { frame.saturating_sub(s.filled) } else { 0 },
        ),
    })
}

/// A title texture was created (`kind`); counted if the title fills it.
pub(crate) fn object_created(resource: crate::object::This, kind: crate::resource::Creation) {
    if crate::resource::title_fills(resource) {
        add(OBJECT_CREATED + kind.index(), 1);
    }
    // A new object of the title's at this memory: what an earlier object's
    // events said of the bytes there says nothing of this one's (seen in a run:
    // streamed textures created where another object had been filled by an
    // event were taken as filled at their making).
    if kind != crate::resource::Creation::PlacedView {
        if let Some((memory, _)) = crate::resource::texture_memory(resource) {
            with_objects(|o| {
                o.filled.remove(&(memory as u64));
            });
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let chain = crate::writers::title_chain();
        with_objects(|o| {
            o.seen.insert(resource as usize, Seen { creation: Some(kind), chain, ..Seen::default() });
        });
    }
}

/// The title released texture `resource`: what was kept for it goes.
pub(crate) fn object_released(resource: crate::object::This) {
    with_objects(|o| {
        let key = resource as usize;
        o.fed.remove(&key);
        o.open.remove(&key);
        #[cfg(feature = "diagnostics")]
        o.seen.remove(&key);
    });
}

/// A Map of texture `resource` gave the title its memory.
pub(crate) fn object_mapped(resource: crate::object::This) {
    // LARP_STREAM_NAME (STREAM-HELP-1): the title maps a texture to write it.
    crate::cpuhelp::stream::signal(resource, crate::cpuhelp::stream::S_MAP);
    let frame = crate::frame::current();
    with_objects(|o| {
        o.open.entry(resource as usize).or_default().maps.push(frame);
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.maps += 1;
        }
    });
}

/// The title unmapped texture `resource`. The last Unmap of the Maps open
/// on it, if one of their locks may have written (any mode but read; an
/// Unmap with no mode, one not made by `tex_unlock`, counts as a write for a
/// texture the title fills), is the event: the texture's memory goes up
/// whole into every host copy of a texture the title fills there (its own,
/// and for the title's object at an address those of the textures views
/// placed at its memory show), ahead of the next submission's lists. Neither
/// Map nor Unmap names what was written (the Scaleform path maps every level
/// as subresource 0), so the whole texture goes, never less than was
/// written. One the host writes or wrote goes into its own host copy if a
/// lock among them stated a mode that may write ([`lock_written`]); with no
/// mode stated it is not uploaded (counted).
pub(crate) fn object_unmapped(resource: crate::object::This) {
    let mode = UNLOCKING.get();
    let flagged = !crate::resource::title_fills(resource);
    let wrote = crate::texture::host_wrote(resource as usize);
    let host_side = flagged || wrote;
    add(UNMAPS_SEEN, 1);
    match mode {
        0 => add(UNMAP_NO_MODE + usize::from(host_side), 1),
        READ_LOCK => add(UNMAP_READ, 1),
        _ => {}
    }
    let written = mode != READ_LOCK;
    let stated = mode != 0 && mode != READ_LOCK;
    let frame = crate::frame::current();
    let last = with_objects(|o| {
        #[cfg(feature = "diagnostics")]
        if let Some(s) = o.seen.get_mut(&(resource as usize)) {
            s.unmaps[match mode {
                READ_LOCK => 0,
                0 => 2,
                _ => 1,
            }] += 1;
        }
        let key = resource as usize;
        match o.open.get_mut(&key) {
            // An Unmap with no Map seen: the last.
            None => Some((written, stated)),
            Some(e) => {
                e.maps.pop();
                e.written |= written;
                e.stated |= stated;
                let w = (e.written, e.stated);
                if e.maps.is_empty() {
                    o.open.remove(&key);
                    Some(w)
                } else if w.0 && !e.recent(frame) {
                    // The Maps left open are older than this one's: kept
                    // by their title (counted), not part of this write.
                    add(UNMAP_KEPT_OPEN, 1);
                    e.written = false;
                    e.stated = false;
                    Some(w)
                } else {
                    None
                }
            }
        }
    });
    let Some((written, stated)) = last else {
        add(UNMAP_NOT_LAST, 1);
        return;
    };
    if !written {
        return;
    }
    if host_side {
        add(UNMAP_HOST, 1);
        if stated {
            lock_written(resource, mode, flagged, wrote);
        }
        return;
    }
    if !crate::resource::evented(resource) {
        add(UNMAP_NOT_EVENTED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    add(UNMAPS_WRITTEN, 1);
    let address = memory as u64;
    let found = if crate::resource::addressed(resource) {
        crate::resource::textures_at(address)
    } else {
        vec![crate::resource::AtAddress::unpinned(resource, false, desc, crate::resource::host_copy_made(resource))]
    };
    if feed(address, found, Fill::Unmap, &UNMAP_COUNTS, 0) == 0 {
        add(UNMAP_NO_HOST, 1);
    }
}

/// The last Unmap of texture `resource` after a lock whose mode may write
/// (`mode`, the closing one's), of a texture whose contents are the host's
/// by its flags (`flagged`: target or unordered access) or because a host
/// copy or resolve wrote it (`wrote`). The lock is the title's statement
/// that the texture's memory holds its contents now, whoever wrote it
/// before: the memory goes up whole into the texture's own host copy, ahead
/// of the next submission's lists (`Host::object_send` moves the copy from
/// the state the queue leaves it in to the copy state and back), and from
/// now on a host copy made after such an event is filled from the memory
/// at its making (`crate::resource::follow_locks`). The texture stays the
/// host's otherwise: the host wrote it stays said (a copy into it recorded
/// before this Unmap and submitted after it lands after this upload, as on
/// the console).
///
/// What the layer cannot know: which bytes the lock wrote. Where a GPU
/// writer (a draw, dispatch or host copy) wrote bytes the CPU did not write
/// again, title memory does not hold them and the upload replaces them with
/// what the memory held. Counted with diagnostics as a list that recorded
/// the texture in a write state since its last such upload (a barrier into
/// a write state with no writer behind it counts too), the first named.
/// Depth and multisampled textures are left out
/// ([`crate::resource::lock_excluded`]).
fn lock_written(resource: crate::object::This, mode: u8, flagged: bool, wrote: bool) {
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    if let Some(why) = crate::resource::lock_excluded(resource) {
        add(LOCK_EXCLUDED, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::debug!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                mode,
                "texture events: a lock wrote a {why} texture the host writes; not uploaded (left out by design)"
            );
        }
        return;
    }
    let first = crate::resource::follow_locks(resource);
    let address = memory as u64;
    // Recorded before the host copy is looked for: one made from here on is
    // filled from this memory at its making (`object_made`).
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = Fill::Unmap;
        p.told = true;
    });
    let host = crate::resource::host_copy_made(resource);
    if wrote {
        add(LOCK_OF_HOST_WROTE, 1);
    }
    #[cfg(feature = "diagnostics")]
    let list_wrote = host.as_ref().is_some_and(|h| h.take_list_write());
    #[cfg(not(feature = "diagnostics"))]
    let list_wrote = false;
    if first {
        static NAMED: AtomicU64 = AtomicU64::new(0);
        if NAMED.fetch_add(1, Relaxed) < 64 {
            #[cfg(feature = "diagnostics")]
            let seen = seen(resource);
            #[cfg(not(feature = "diagnostics"))]
            let seen = "(its creation chain: diagnostics builds)";
            tracing::debug!(
                resource = ?resource,
                at = format_args!("{address:#x}"),
                shape = %crate::resource::shape(resource),
                condition = match (flagged, wrote) {
                    (true, true) => "its flags (target or unordered access) and a host copy or resolve into it",
                    (true, false) => "its flags (target or unordered access)",
                    _ => "a host copy or resolve into it (host_wrote)",
                },
                mode,
                host_copy = %host.as_ref().map_or_else(
                    || "none yet (its making fills it)".to_string(),
                    |h| format!("made, in host layouts {:?}", h.layouts())
                ),
                seen = %seen,
                "texture events: the first lock that writes a texture the host writes or wrote: its lock writes go into \
                 its host copy from now on"
            );
        }
    }
    if list_wrote {
        add(LOCK_GPU_WROTE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                resource = ?resource,
                shape = %crate::resource::shape(resource),
                host_wrote = wrote,
                mode,
                "texture events: a lock wrote a texture a list recorded in a write state since its last upload at a \
                 lock (or since its host copy was made): what a GPU writer left where the lock did not write is \
                 replaced by title memory's bytes"
            );
        }
    }
    let Some(host) = host else {
        add(LOCK_NO_HOST, 1);
        return;
    };
    let t = crate::resource::AtAddress::unpinned(resource, false, desc, Some(host));
    feed(address, vec![t], Fill::Unmap, &LOCK_COUNTS, 0);
}

/// The host copy `host` of texture `resource`, whose contents come from the
/// title's events, was just made (`crate::resource` `hosted`, under its
/// lock): it is filled whole from the texture's memory, which holds what
/// its last event left there, ahead of the next submission's lists, and is
/// fed from then on. One the host wrote is left to the host.
pub(crate) fn object_made(resource: crate::object::This, host: &Arc<crate::resource::HostTexture>) {
    if crate::texture::host_wrote(resource as usize) {
        add(MADE_HOST_WROTE, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    // Until an event of the title's has filled this memory, its making says
    // nothing of when the bytes are complete (seen in a run: streamed textures
    // made for placed views were filled at making and changed some 70 frames
    // later with no event): the copy holds zeros until the first event.
    let Some(from) = with_objects(|o| o.filled.get(&(memory as u64)).filter(|p| p.told).map(|p| p.from)) else {
        return;
    };
    let kind = crate::resource::creation(resource);
    add(OBJECT_MADE + kind.index(), 1);
    let placed = kind == crate::resource::Creation::PlacedView;
    let t = crate::resource::AtAddress::unpinned(resource, placed, desc, Some(host.clone()));
    feed(memory as u64, vec![t], Fill::Made, &MADE_COUNTS, from);
}

/// Where one class of event counts its uploads: textures uploaded, their
/// bytes, and textures not uploaded, each two (by kind: a texture placed
/// views show, the title's own object).
/// `host_wrote`: whether a texture the host wrote is uploaded too (a
/// lock's write, [`lock_written`]) rather than left to the host.
struct Counts {
    textures: usize,
    bytes: usize,
    left: usize,
    host_wrote: bool,
}

const VIDEO_COUNTS: Counts =
    Counts { textures: VIDEO_TEXTURES, bytes: VIDEO_BYTES, left: VIDEO_LEFT, host_wrote: false };
const UNMAP_COUNTS: Counts =
    Counts { textures: UNMAP_TEXTURES, bytes: UNMAP_BYTES, left: UNMAP_LEFT, host_wrote: false };
const MADE_COUNTS: Counts = Counts { textures: MADE_TEXTURES, bytes: MADE_BYTES, left: MADE_LEFT, host_wrote: false };
const LOCK_COUNTS: Counts = Counts { textures: LOCK_TEXTURES, bytes: LOCK_BYTES, left: LOCK_LEFT, host_wrote: true };

/// The texture memory at `address` (window B) goes up whole, read once,
/// into the host copy of every texture of `found` (textures the title fills
/// whose memory starts there, each detiled in its own layout), ahead of the
/// next submission's lists ([`take_objects`]):
/// at the event, never deferred. Each host copy uploaded is fed from then
/// on ([`serves`]). Not uploaded (counted by kind): a texture with
/// no host copy (its making fills it), one the host wrote (unless `counts`
/// takes those: a lock's write), one with no
/// console layout, a texture made for placed views that does not take its
/// contents from this memory's events. No event is skipped as a repeat.
/// With `from` above 0 only the levels from `from` of each slice go, and
/// only their runs of the memory are read ([`runs`]; a texture whose slices
/// are not the title's goes whole). The textures uploaded.
///
/// A texture of `found` with no host copy and slots waiting for one
/// (`crate::descriptor` `WAITING`) gets its copy here, once the statement is
/// recorded and with no lock of the objects' held: its making fills it from
/// the statement ([`object_made`]) and notes it made, so the next submission
/// makes those slots and then sends the fill, both ahead of its lists.
fn feed(address: u64, found: Vec<crate::resource::AtAddress>, fill: Fill, counts: &Counts, from: u32) -> usize {
    let mut unmade = Vec::new();
    let uploaded = feed_made(address, found, fill, counts, from, &mut unmade);
    for resource in unmade {
        if crate::resource::host_copy_stated(resource) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::MAKINGS[crate::descriptor::COPY_AT_STATEMENT].fetch_add(1, Relaxed);
        }
    }
    uploaded
}

/// [`feed`] of the textures that have a host copy; `unmade` takes those that
/// have none.
fn feed_made(
    address: u64,
    found: Vec<crate::resource::AtAddress>,
    fill: Fill,
    counts: &Counts,
    from: u32,
    unmade: &mut Vec<crate::object::This>,
) -> usize {
    let mut jobs = Vec::with_capacity(found.len());
    for t in found {
        let kind = usize::from(!t.placed);
        let Some(host) = t.host else {
            add(counts.left + kind, 1);
            unmade.push(t.resource);
            continue;
        };
        if !counts.host_wrote && crate::texture::host_wrote(t.resource as usize)
            || t.placed && !crate::resource::evented(t.resource)
        {
            add(counts.left + kind, 1);
            continue;
        }
        let key = t.resource as usize;
        let known = with_objects(|o| {
            o.fed.get(&key).filter(|f| std::ptr::eq(f.host.as_ptr(), Arc::as_ptr(&host))).map(|f| f.layout.clone())
        });
        let layout = known.or_else(|| {
            let layout = crate::resource::texture_layout(&t.desc)?.planes.first()?.layout.clone();
            if layout.desc.swizzle.xor() {
                return None;
            }
            with_objects(|o| {
                o.fed.insert(key, Fed { host: Arc::downgrade(&host), layout: layout.clone(), footprints: Vec::new() })
            });
            Some(layout)
        });
        let Some(layout) = layout else {
            add(counts.left + kind, 1);
            continue;
        };
        if from >= layout.desc.mips {
            add(counts.left + kind, 1);
            continue;
        }
        // The levels from `from` of each slice, where its slices are the
        // title's; else all of it.
        let (first, runs) = match runs(&layout, from) {
            Some(r) => (from, r),
            None => (0, vec![(0, layout.size)]),
        };
        let cached = with_objects(|o| {
            o.fed.get(&key).and_then(|f| f.footprints.iter().find(|(at, _)| *at == first).map(|(_, f)| f.clone()))
        });
        let footprints = cached.or_else(|| {
            // SAFETY: a live resource.
            let f = Arc::new(footprints(&unsafe { host.texture.GetDesc() }, first, 0)?);
            with_objects(|o| {
                if let Some(fed) = o.fed.get_mut(&key) {
                    fed.footprints.push((first, f.clone()));
                }
            });
            Some(f)
        });
        let Some(footprints) = footprints else {
            add(counts.left + kind, 1);
            continue;
        };
        jobs.push((t.resource, kind, host, layout, footprints, runs, first));
    }
    if jobs.is_empty() {
        stated(address, fill, from);
        return 0;
    }
    let size = jobs.iter().map(|(_, _, _, layout, _, _, _)| layout.size as usize).max().unwrap_or(0);
    let runs = union(jobs.iter().flat_map(|(.., runs, _)| runs.iter().copied()).collect());
    let mut hash = None;
    let mut fed = Vec::with_capacity(jobs.len());
    let ((), _missing) = with_runs(address, size, &runs, Reader::Object, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &runs));
        }
        for (resource, kind, host, layout, f, job_runs, first) in jobs {
            // LARP_CPU_HELP_CARD: the digest of the bytes this upload copies;
            // the send leaves the card's copy out where the host copy holds
            // them already (`crate::host` `object_send`). Off: not looked at.
            let card = (crate::cpuhelp::card_mode() != crate::cpuhelp::CardMode::Off).then(|| {
                crate::cpuhelp::card_tag(
                    &host,
                    crate::texture::host_wrote(resource as usize),
                    first,
                    layout.size,
                    &job_runs,
                    tiled,
                )
            });
            // A host copy fed already that misses an event keeps the last
            // one's contents: counted apart.
            let Some((buffer, offset, data)) = upload_then(f.total, |_| true, |_, cut| cut) else {
                add(if host.fed() { EVENT_LOST } else { counts.left + kind }, 1);
                continue;
            };
            if !crate::texture::detile_into(&layout, &tiled[..layout.size as usize], data, &f.parts) {
                add(NOT_DETILED, 1);
                if host.fed() {
                    add(EVENT_LOST, 1);
                }
                continue;
            }
            let copies = f
                .parts
                .iter()
                .zip(&f.subresources)
                .map(|(p, &sub)| {
                    let mut footprint = p.footprint;
                    footprint.Offset += offset;
                    (sub, footprint)
                })
                .collect();
            add(counts.textures + kind, 1);
            add(counts.bytes + kind, f.total);
            // Queued before the host copy is said fed: a list that finds it
            // fed is submitted after this upload's drain.
            with_queue(|q| q.objects.push(ObjectUpload { host: host.clone(), buffer, copies, card }));
            fed.push((resource, host));
        }
    });
    let uploaded = fed.len();
    if uploaded == 0 {
        stated(address, fill, from);
        return 0;
    }
    for (_resource, host) in fed {
        if !host.feed() {
            ANY_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            let frame = crate::frame::current();
            with_objects(|o| {
                if let Some(s) = o.seen.get_mut(&(_resource as usize)) {
                    s.fills += 1;
                    s.filled = frame;
                    s.missing = _missing;
                }
            });
        }
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told |= !matches!(fill, Fill::Made);
        p.from = from;
        p.runs = runs;
        p.events += 1;
        p.size = size;
        p.hash = hash;
        p.frame = frame;
        p.checked = 0;
    });
    uploaded
}

/// Whether an event of the title's has said the memory of texture object
/// `resource` written ([`Filled`] `told`): a host copy made from here on is
/// filled from it ([`object_made`]).
pub(crate) fn object_told(resource: crate::object::This) -> bool {
    crate::resource::texture_memory(resource)
        .is_some_and(|(memory, _)| with_objects(|o| o.filled.get(&(memory as u64)).is_some_and(|p| p.told)))
}

/// An event of the title's (`fill`, from level `from`) said the memory at
/// `address` written and no texture there was uploaded (none has a host
/// copy yet, or none could take it). The statement stands whoever heard it:
/// a host copy made from here on is filled from this memory at its making
/// ([`object_made`]), as after an event that uploaded. A texture the title
/// makes, locks, fills and unlocks before its first use is such a one.
/// Nothing is read, so the check has no hash of this event.
fn stated(address: u64, fill: Fill, from: u32) {
    if matches!(fill, Fill::Made) {
        return;
    }
    let frame = crate::frame::current();
    with_objects(|o| {
        let p = o.filled.entry(address).or_default();
        p.fill = fill;
        p.told = true;
        p.from = from;
        p.runs.clear();
        p.events += 1;
        p.size = 0;
        p.hash = None;
        p.frame = frame;
        p.checked = 0;
    });
}

/// The video player wrote back the set `set` of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, at the end of
/// `tex_bink_decode_frame` after the decode was waited for): `planes` are
/// its present planes, (index in the set, pointer in window A). Each plane
/// is read whole at its window-B address, where the title created its
/// texture, and detiled into upload memory for every title texture there
/// that has a host copy (the title's own object, and the textures placed
/// views of its memory show); the copies go ahead of the next submission's
/// lists ([`take_objects`]). No event is skipped as a repeat.
pub fn video_written(windows: crate::streamed::Windows, player: usize, set: u32, planes: &[(u32, usize)]) {
    let _zone = larp_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    add(VIDEO_WRITEBACKS, 1);
    if with_objects(|o| o.last_set.insert(player, set)) == Some(set) {
        add(VIDEO_SAME_SET, 1);
    }
    for &(plane, at) in planes {
        let address = windows.bound(at) as u64;
        video_plane(address, at, plane, set);
    }
    #[cfg(feature = "diagnostics")]
    add(VIDEO_US, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `address` (window-A `at`).
fn video_plane(address: u64, at: usize, plane: u32, set: u32) {
    let found = crate::resource::textures_at(address);
    if found.is_empty() {
        add(VIDEO_NO_TEXTURE, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{address:#x}"),
                window_a = format_args!("{at:#x}"),
                plane,
                set,
                object_at_window_a = !crate::resource::textures_at(at as u64).is_empty(),
                "texture events: a video plane written back with no texture the title fills at its address"
            );
        }
        return;
    }
    if feed(address, found, Fill::Video { plane, set }, &VIDEO_COUNTS, 0) > 0 {
        add(VIDEO_PLANES, 1);
    }
}

/// Whether `resource`'s host copy gets its contents at the title's events
/// (it is fed: [`feed`]), asked at a use (`crate::texture::used`).
/// Counted, and with the check its memory is compared, once a frame, with
/// its hash at the address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(resource: crate::object::This) -> bool {
    if !ANY_FED.load(Relaxed) || !crate::resource::host_copy_made(resource).is_some_and(|h| h.fed()) {
        return false;
    }
    add(SERVED, 1);
    if check_on() {
        fed_check(resource);
    }
    true
}

/// Fed textures found changed after their event at a use, since the start:
/// video planes, other texture objects.
#[cfg(feature = "diagnostics")]
static CHANGED_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The check at a use of a fed texture: its memory now against its hash at
/// the address's last event, at most once a frame per address. A
/// difference is a write after the event with no event after it, as seen
/// by a list recorded now: counted once per change, the first 16 of each
/// kind named. A texture with a Map open is not looked at (counted): its
/// event, the Unmap, is still to come. Of textures other than video planes
/// at most `OBJECT_BYTES` are hashed a frame (the rest counted).
#[cfg(feature = "diagnostics")]
fn fed_check(resource: crate::object::This) {
    const OBJECT_BYTES: u64 = 64 << 20;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(resource) else { return };
    let address = memory as u64;
    let frame = crate::frame::current();
    if FRAME.swap(frame, Relaxed) != frame {
        SPENT.store(0, Relaxed);
    }
    let Some((size, runs, hash, events, fill)) = with_objects(|o| {
        if o.open.get(&(resource as usize)).is_some_and(|e| e.recent(frame)) {
            add(CHECK_MAPPED, 1);
            return None;
        }
        let p = o.filled.get_mut(&address)?;
        if p.checked == frame {
            return None;
        }
        let video = matches!(p.fill, Fill::Video { .. });
        if !video && SPENT.load(Relaxed) + p.size as u64 > OBJECT_BYTES {
            add(CHECK_OVER, 1);
            return None;
        }
        p.checked = frame;
        let runs = if p.runs.is_empty() { vec![(0, p.size as u64)] } else { p.runs.clone() };
        Some((p.size, runs, p.hash?, p.events, p.fill))
    }) else {
        return;
    };
    let video = matches!(fill, Fill::Video { .. });
    if !video {
        SPENT.fetch_add(size as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let (now, _) = with_runs(address, size, &runs, Reader::Check, |b| hash_runs(b, &runs));
    add(CHECK_BYTES, runs.iter().map(|r| r.1).sum());
    add(if video { VIDEO_CHECKED } else { OBJECT_CHECKED }, 1);
    if now != hash {
        // Counted once per change: the hash now stands for the event's.
        let since = with_objects(|o| {
            let p = o.filled.get_mut(&address)?;
            (p.events == events).then(|| {
                p.hash = Some(now);
                frame.saturating_sub(p.frame)
            })
        });
        if let Some(since) = since {
            add(if video { VIDEO_CHANGED } else { OBJECT_CHANGED }, 1);
            CHANGED_ALL[usize::from(!video)].fetch_add(1, Relaxed);
            static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            if SAID[usize::from(!video)].fetch_add(1, Relaxed) < 16 {
                match fill {
                    Fill::Video { plane, set } => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        plane,
                        set,
                        frames_since_event = since,
                        "texture events: a video plane changed after its event (its bytes at a use differ from those \
                         its last write-back uploaded, and no write-back came since)"
                    ),
                    _ => tracing::warn!(
                        address = format_args!("{address:#x}"),
                        size,
                        event = ?fill,
                        frames_since_event = since,
                        texture = %crate::resource::describe_at(address, Some(resource)),
                        "texture events: a texture object changed after its event (its bytes at a use differ from \
                         those its last event uploaded, and no event came since: a writer with no event)"
                    ),
                }
            }
        }
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// The uploads into title texture objects' host copies that wait (`Host::
/// object_send`, ahead of the submission's lists: their copy takes each
/// texture from the layouts the lists submitted so far left it in and
/// back).
pub(crate) fn take_objects() -> Vec<ObjectUpload> {
    with_queue(|q| std::mem::take(&mut q.objects))
}

/// `LARP_SKIP_SUPERSEDED` (upstream larpcity/larp #528, 94f0f1fb, GPL-3.0-or-later): whether
/// `Host::object_send` leaves out the copy into a level that a later upload of the same send writes
/// again. Off unless set to an on word.
pub(crate) fn skip_superseded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_SKIP_SUPERSEDED"))
}

/// Takes out of `uploads` (the texture's identity, its copies; in the order they are recorded) each
/// copy into a subresource that a later one writes: every copy of an [`ObjectUpload`] is of the whole
/// subresource (the footprints of its shape, from its origin). An upload left with no copy stays, for
/// its texture's layouts and its upload memory.
pub(crate) fn drop_superseded<'a, T: 'a>(uploads: impl DoubleEndedIterator<Item = (usize, &'a mut Vec<(u32, T)>)>) {
    let mut seen = std::collections::HashSet::new();
    let mut gone = 0u64;
    for (host, copies) in uploads.rev() {
        let before = copies.len();
        copies.retain(|&(subresource, _)| seen.insert((host, subresource)));
        gone += (before - copies.len()) as u64;
    }
    if gone != 0 {
        static GONE: AtomicU64 = AtomicU64::new(0);
        let was = GONE.fetch_add(gone, Relaxed);
        let copies = was + gone;
        // (a line at the first, then each time the count has doubled from 1024 on)
        if was == 0 || copies >= 1024 && was.max(1).ilog2() != copies.ilog2() {
            tracing::info!(copies, "LARP_SKIP_SUPERSEDED: texture copies a later one of the same send writes again, left out (running total)");
        }
    }
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    from: Option<(ID3D12Resource, u64, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<ID3D12Resource> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(&self) -> Option<(&ID3D12Resource, Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(|(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.Offset += offset;
                (sub, footprint)
            })
            .collect();
        Some((buffer, copies))
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Vec<u64>,
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
pub(crate) fn take(submission: u64, trace: &mut DrainTraceBatch) -> Option<Drained> {
    let mut note = drain_trace::Scope::begin(trace, submission);
    let _zone = larp_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame();
        }
    }
    let began = std::time::Instant::now();
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture thread has not reached, and waits for the one it is in.
    let (pending, mirrors, unbind) = loop {
        let unread: Vec<Arc<Late>> = with_queue(|q| {
            let unread = |p: &&Pending| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading);
            q.uploads.iter().filter(unread).map(|p| p.late.clone()).collect()
        });
        if !unread.is_empty() {
            note.unread();
        }
        let helped = crate::texdrain::offthread() && help_drain(&unread);
        if helped || detile_workers() {
            drain_unread_with(&unread, |late| matches!(*late.state(), Bytes::Waiting), |late| read_late(late, true, note.get()));
            if !unread.is_empty() {
                shrink_read_scratch();
            }
        } else {
            for late in &unread {
                read_late(late, true, note.get());
            }
        }
        let taken = with_queue(|q| {
            if q.uploads.iter().any(|p| matches!(*p.late.state(), Bytes::Waiting | Bytes::Reading)) {
                return None;
            }
            if q.uploads.is_empty() && q.mirrors.is_empty() && q.unbind.is_empty() {
                return Some(None);
            }
            q.taken();
            Some(Some((std::mem::take(&mut q.uploads), std::mem::take(&mut q.mirrors), std::mem::take(&mut q.unbind))))
        });
        match taken {
            Some(taken) => break taken?,
            None => continue,
        }
    };
    add(DRAINS, 1);
    let first = pending.iter().filter(|p| !p.late.hosted.ready()).count();
    crate::texdrain::placed(first as u64, (pending.len() - first) as u64, began.elapsed());
    let mut uploads = Vec::with_capacity(pending.len());
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _) => Some((buffer, offset, late.shape.clone())),
            _ => None,
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        uploads.push(Upload { hosted: late.hosted.clone(), from });
    }
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained { unbind, uploads, mirrors })
}

/// The host state of the registry's textures after a drain.
pub(crate) fn shader_read() -> D3D12_RESOURCE_STATES {
    SHADER_READ
}

/// Diagnostics builds check: the bytes of every entry are hashed at its
/// upload and again, round robin, at the first drain of each frame.
const fn check_on() -> bool {
    cfg!(feature = "diagnostics")
}

/// The check's part of a frame: up to `CHECK_BYTES_A_FRAME` of entries'
/// bytes hashed again, each compared with its hash at its upload. A change
/// is followed ([`follow`]): a later event at the entry's address settles
/// it (a creation view written before its bytes, which the swap-in's view
/// supersedes); one with none is a class with no event.
#[cfg(feature = "diagnostics")]
fn check(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: check");
    const CHECK_BYTES_A_FRAME: usize = 64 << 20;
    if !check_on() {
        return;
    }
    let batch: Vec<(u64, Arc<Shape>, blake3::Hash, u64)> = with_registry(|r| {
        let mut batch = Vec::new();
        let mut sum = 0;
        let cursor = r.cursor;
        let mut last = None;
        for (&a, e) in r.entries.range(cursor..).chain(r.entries.range(..cursor)) {
            if sum >= CHECK_BYTES_A_FRAME {
                break;
            }
            last = Some(a);
            if let Some(hash) = e.hash {
                sum += e.shape.size;
                batch.push((a, e.shape.clone(), hash, e.serial));
            }
        }
        r.cursor = last.map_or(0, |a| a + 1);
        batch
    });
    let began = std::time::Instant::now();
    for (address, shape, hash, serial) in batch {
        let (now, _) = with_runs(address, shape.size, &shape.runs, Reader::Check, |b| hash_runs(b, &shape.runs));
        add(CHECK_BYTES, shape.runs.iter().map(|r| r.1).sum());
        if now == hash {
            continue;
        }
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&address)
                && e.serial == serial
            {
                e.hash = Some(now);
                let seen = format!("changed {} frames after its event", frame.saturating_sub(e.frame));
                follow(CHANGED, (address, serial), None, frame, seen);
            }
        });
    }
    add(CHECK_US, began.elapsed().as_micros() as u64);
}

/// What an entry is doubted for: its bytes changed after its event (the
/// check), an event named memory it holds, a write of ours landed in it,
/// the levels it shows were not all there at its read.
#[cfg(feature = "diagnostics")]
const CHANGED: usize = 0;
#[cfg(feature = "diagnostics")]
const OVERLAP: usize = 1;
#[cfg(feature = "diagnostics")]
const OWN_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
const NOT_THERE: usize = 3;
#[cfg(feature = "diagnostics")]
const DOUBTS: usize = 4;

/// Frames a doubt is followed before it is said to stand: no later event
/// came at the entry's address (or, for an overlap, at either entry's).
#[cfg(feature = "diagnostics")]
const WAIT: u64 = 120;

/// A doubt about an entry (address, the number of its event), and for an
/// overlap the other entry; the frame it was found in and what was seen.
#[cfg(feature = "diagnostics")]
struct Doubt {
    kind: usize,
    entry: (u64, u64),
    other: Option<(u64, u64)>,
    found: u64,
    seen: String,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Doubts {
    open: Vec<Doubt>,
    /// The open ones and those found standing: a doubt is followed once.
    known: std::collections::HashSet<(usize, (u64, u64), Option<(u64, u64)>)>,
}

#[cfg(feature = "diagnostics")]
static DOUBTED: Mutex<Option<Doubts>> = Mutex::new(None);

/// Since the start, per kind of doubt: found, settled by a later event at
/// the address, settled by the entry leaving (a release), standing after
/// [`WAIT`] frames, not followed (over the bound); the most frames a
/// settled one took.
#[cfg(feature = "diagnostics")]
static FOLLOWED: [[AtomicU64; 7]; DOUBTS] = [const { [const { AtomicU64::new(0) }; 7] }; DOUBTS];
#[cfg(feature = "diagnostics")]
const FOUND: usize = 0;
#[cfg(feature = "diagnostics")]
const SUPERSEDED: usize = 1;
#[cfg(feature = "diagnostics")]
const LEFT: usize = 2;
#[cfg(feature = "diagnostics")]
const STANDING: usize = 3;
#[cfg(feature = "diagnostics")]
const UNFOLLOWED: usize = 4;
#[cfg(feature = "diagnostics")]
const LONGEST: usize = 5;
/// The frames the settled ones took, summed.
#[cfg(feature = "diagnostics")]
const TOOK: usize = 6;

/// Doubts followed at once, at most.
#[cfg(feature = "diagnostics")]
const OPEN_BOUND: usize = 1 << 16;

/// Follows a doubt about `entry` (and `other`) found in `frame`. Called
/// with the registry's lock held.
#[cfg(feature = "diagnostics")]
fn follow(kind: usize, entry: (u64, u64), other: Option<(u64, u64)>, found: u64, seen: String) {
    let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Doubts::default);
    if !d.known.insert((kind, entry, other)) {
        return;
    }
    FOLLOWED[kind][FOUND].fetch_add(1, Relaxed);
    if d.open.len() >= OPEN_BOUND {
        d.known.remove(&(kind, entry, other));
        FOLLOWED[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    d.open.push(Doubt { kind, entry, other, found, seen });
}

/// How an entry stands against a doubt about its event `serial`: still
/// that event's (`None`), or settled: by a later event at its address
/// (true), by leaving the registry (false).
#[cfg(feature = "diagnostics")]
fn settled(r: &Registry, (address, serial): (u64, u64)) -> Option<bool> {
    match r.entries.get(&address) {
        Some(e) if e.serial == serial => None,
        Some(_) => Some(true),
        None => Some(false),
    }
}

/// An entry as a log line says it.
#[cfg(feature = "diagnostics")]
fn described(r: &Registry, address: u64, frame: u64) -> String {
    const KINDS: [&str; 4] = ["new address", "same address other levels", "same address another texture", "same texture again"];
    match r.entries.get(&address) {
        Some(e) => format!(
            "{address:#x}+{:#x} (read {:#x}) first level {} of {}, by a {} event {} frames ago (the title's return \
             chain {}), description {:x?}",
            e.shape.len,
            e.shape.size,
            e.first,
            e.shape.layout.desc.mips,
            KINDS[e.kind],
            frame.saturating_sub(e.frame),
            crate::writers::chain_text(&e.chain),
            e.key,
        ),
        None => format!("{address:#x} (no entry)"),
    }
}

/// Settles the doubts a later event or a release answered, and says the
/// first that stood for [`WAIT`] frames.
#[cfg(feature = "diagnostics")]
fn settle(frame: u64) {
    let _zone = larp_tracy::zone!("texture events: settle");
    const SAID_BOUND: u64 = 32;
    static SAID: [AtomicU64; DOUBTS] = [const { AtomicU64::new(0) }; DOUBTS];
    let open = {
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        match d.as_mut() {
            Some(d) if !d.open.is_empty() => std::mem::take(&mut d.open),
            _ => return,
        }
    };
    with_registry(|r| {
        let mut kept = Vec::with_capacity(open.len());
        let mut done = Vec::new();
        for doubt in open {
            let answer = match doubt.other {
                // An overlap stands while both entries are there and their
                // ranges meet, whatever events came at their addresses (the
                // same view written again leaves it as it was).
                Some(other) if doubt.kind == OVERLAP => {
                    let range = |a: u64| r.entries.get(&a).map(|e| (a, a + e.shape.len.max(1)));
                    match (range(doubt.entry.0), range(other.0)) {
                        (Some(a), Some(b)) => (a.1 <= b.0 || b.1 <= a.0).then_some(true),
                        _ => Some(false),
                    }
                }
                _ => settled(r, doubt.entry),
            };
            let took = frame.saturating_sub(doubt.found);
            let count = &FOLLOWED[doubt.kind];
            match answer {
                Some(superseded) => {
                    count[if superseded { SUPERSEDED } else { LEFT }].fetch_add(1, Relaxed);
                    count[LONGEST].fetch_max(took, Relaxed);
                    count[TOOK].fetch_add(took, Relaxed);
                    done.push((doubt.kind, doubt.entry, doubt.other));
                }
                None if took >= WAIT => {
                    count[STANDING].fetch_add(1, Relaxed);
                    if SAID[doubt.kind].fetch_add(1, Relaxed) < SAID_BOUND {
                        let what = [
                            "an entry's bytes changed after its event and no later event came at its address (a class \
                             with no event)",
                            "an event named memory an entry of another start holds and neither has had a later event \
                             or left (a release with no event, or shown ranges that overlap)",
                            "a write of ours landed in an entry's range and it has had no later event (a level shown \
                             before its bytes, or a release with no event)",
                            "the levels an entry shows were not all there at its read and it has had no later event \
                             or release (zeros shown where the bytes were missing)",
                        ][doubt.kind];
                        tracing::warn!(
                            entry = %described(r, doubt.entry.0, frame),
                            other = %doubt.other.map_or(String::new(), |(a, _)| described(r, a, frame)),
                            seen = %doubt.seen,
                            frames_since_found = took,
                            "texture events: {what}, {WAIT} frames on"
                        );
                    }
                }
                None => kept.push(doubt),
            }
        }
        let mut d = DOUBTED.lock().unwrap_or_else(|e| e.into_inner());
        let d = d.get_or_insert_with(Doubts::default);
        for key in done {
            d.known.remove(&key);
        }
        // (Found during the settling: after the ones kept.)
        kept.append(&mut d.open);
        d.open = kept;
    });
}

// Per-frame counts (diagnostics builds).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod at {
    /// Four, by [`super::NEW`] and the others.
    pub(super) const EVENTS: usize = 0;
    pub(super) const LEFT_HOST_WRITTEN: usize = 4;
    pub(super) const LEFT_CREATED: usize = 5;
    pub(super) const NO_LAYOUT: usize = 6;
    pub(super) const REFUSED: usize = 7;
    pub(super) const BYTES_AT_EVENT: usize = 8;
    pub(super) const BYTES_AT_DRAIN: usize = 9;
    pub(super) const DEFERRED: usize = 10;
    /// Reads of an entry (at its event or the drain) with bytes of its
    /// shown levels not there, and those bytes.
    pub(super) const MISSING_READS: usize = 11;
    pub(super) const NOT_DETILED: usize = 12;
    pub(super) const DRAINS: usize = 13;
    pub(super) const COPIES: usize = 14;
    pub(super) const NO_TEXTURE_OTHER: usize = 15;
    pub(super) const NO_TEXTURE_NONE: usize = 16;
    pub(super) const CLAMPED: usize = 17;
    pub(super) const OVERLAPS: usize = 18;
    pub(super) const OWN_WRITES: usize = 19;
    pub(super) const RELEASES: usize = 20;
    pub(super) const UNMAPS: usize = 21;
    pub(super) const REMOVED: usize = 22;
    pub(super) const OVERLAP_LEFT: usize = 23;
    pub(super) const DROPPED: usize = 24;
    pub(super) const NULLED: usize = 25;
    pub(super) const CHECK_BYTES: usize = 26;
    pub(super) const EVENT_US: usize = 27;
    pub(super) const DRAIN_US: usize = 28;
    pub(super) const CHECK_US: usize = 29;
    pub(super) const NO_MEMORY: usize = 30;
    /// Records of a mip handle with no texture yet (made null); releases of
    /// mip handles.
    pub(super) const CREATION_NULL: usize = 34;
    pub(super) const HANDLE_RELEASES: usize = 35;
    pub(super) const VIDEO_WRITEBACKS: usize = 39;
    pub(super) const VIDEO_SAME_SET: usize = 40;
    pub(super) const VIDEO_PLANES: usize = 41;
    /// Two each: textures placed views show, the title's own objects.
    pub(super) const VIDEO_TEXTURES: usize = 42;
    pub(super) const VIDEO_BYTES: usize = 44;
    pub(super) const VIDEO_LEFT: usize = 46;
    pub(super) const VIDEO_NO_TEXTURE: usize = 48;
    pub(super) const VIDEO_SKIP_NO_TEXTURES: usize = 49;
    pub(super) const VIDEO_SKIP_NOT_PLAYING: usize = 50;
    pub(super) const VIDEO_SKIP_SET: usize = 51;
    /// Uses of any fed host copy.
    pub(super) const SERVED: usize = 52;
    pub(super) const VIDEO_US: usize = 53;
    pub(super) const VIDEO_CHECKED: usize = 54;
    pub(super) const VIDEO_CHANGED: usize = 55;
    /// Four each, by `crate::resource::Creation`: texture objects the title
    /// fills created, host copies made with an upload.
    pub(super) const OBJECT_CREATED: usize = 56;
    pub(super) const OBJECT_MADE: usize = 60;
    /// Two each, as the video ones.
    pub(super) const MADE_TEXTURES: usize = 64;
    pub(super) const MADE_BYTES: usize = 66;
    pub(super) const MADE_LEFT: usize = 68;
    pub(super) const MADE_HOST_WROTE: usize = 70;
    pub(super) const UNMAPS_SEEN: usize = 71;
    pub(super) const UNMAP_READ: usize = 72;
    /// Two: of title-filled textures, of textures the host writes or wrote.
    pub(super) const UNMAP_NO_MODE: usize = 73;
    pub(super) const UNMAP_NOT_LAST: usize = 75;
    pub(super) const UNMAP_HOST: usize = 76;
    pub(super) const UNMAP_NOT_EVENTED: usize = 77;
    pub(super) const UNMAPS_WRITTEN: usize = 78;
    pub(super) const UNMAP_NO_HOST: usize = 79;
    /// Two each, as the video ones.
    pub(super) const UNMAP_TEXTURES: usize = 80;
    pub(super) const UNMAP_BYTES: usize = 82;
    pub(super) const UNMAP_LEFT: usize = 84;
    pub(super) const OBJECT_CHECKED: usize = 86;
    pub(super) const OBJECT_CHANGED: usize = 87;
    pub(super) const CHECK_MAPPED: usize = 88;
    pub(super) const CHECK_OVER: usize = 89;
    pub(super) const UNMAP_KEPT_OPEN: usize = 90;
    /// Events a fed host copy missed (no upload memory, not detiled).
    pub(super) const EVENT_LOST: usize = 91;
    /// Mip handles' textures (`super::handle_shows`): exchanged while no
    /// drain had sent them, so waiting behind the handle's entry; made the
    /// entry by the drain that sent them (`super::handle_sent`); passed
    /// over, never the entry (a later one made it first); makings judged on
    /// the entry's texture while one waited.
    pub(super) const HANDLE_WAITED: usize = 92;
    pub(super) const HANDLE_SENT: usize = 93;
    pub(super) const HANDLE_PASSED: usize = 94;
    pub(super) const HANDLE_MADE_WAITING: usize = 95;
    /// Makings of a volume's view judged the same texture at another
    /// residency (`super::same_texture`, `super::same_but_place`).
    pub(super) const VOLUME_SAME: usize = 96;
    /// Two each, as the video ones (of them only the title's objects): a
    /// lock's write of a texture the host writes or wrote, uploaded into its
    /// own host copy ([`super::lock_written`]).
    pub(super) const LOCK_TEXTURES: usize = 107;
    pub(super) const LOCK_BYTES: usize = 109;
    pub(super) const LOCK_LEFT: usize = 111;
    /// Of those Unmaps: with no host copy yet (its making fills it); of a
    /// depth or multisampled texture (left out); of a texture the host
    /// wrote by a copy or resolve; of a texture a GPU writer also wrote.
    pub(super) const LOCK_NO_HOST: usize = 113;
    pub(super) const LOCK_EXCLUDED: usize = 114;
    pub(super) const LOCK_OF_HOST_WROTE: usize = 115;
    pub(super) const LOCK_GPU_WROTE: usize = 116;
    /// Six each, by what the slot showed (`super::SHOWED_SAME` and the
    /// others): host slots made from a record of the registry (once each);
    /// writes (makings, and holds begun) that came while a list that may run
    /// before the new texture's copy was unfinished; of the same, those that
    /// came with the copy not sent and nothing running on the card.
    pub(super) const SLOT_MADE: usize = 117;
    pub(super) const EXPOSED: usize = 123;
    pub(super) const IDLE: usize = 129;
    /// Holds: renewed for a later texture; flips; their submissions and
    /// frames held, summed; six ways given up (`super::GAVE_UP_NOTHING`
    /// and the others); binds that found their slot held (the old texture
    /// shown, the record naming the new); microseconds of the drain's
    /// makings of due slots.
    pub(super) const HELD_NEWER: usize = 135;
    pub(super) const FLIPS: usize = 136;
    pub(super) const HELD_SUBMISSIONS: usize = 137;
    pub(super) const HELD_FRAMES: usize = 138;
    pub(super) const GIVEN_UP: usize = 139;
    pub(super) const HELD_BINDS: usize = 145;
    pub(super) const FLIP_US: usize = 146;
    /// Slots showing a texture whose memory the title released
    /// (`super::linger`): kept on it at the drain; made from a record with
    /// a texture while they showed it, at once and (the next) held on it;
    /// left on it by a record with no texture yet.
    pub(super) const LINGER_BEGUN: usize = 155;
    pub(super) const LINGER_MADE: usize = 156;
    pub(super) const LINGER_KEPT: usize = 158;
    /// Four, by `super::Reader`: pieces of title memory [`super::with_runs`]
    /// found not all there.
    pub(super) const UNREADABLE: usize = 147;
    pub(super) const MISSING_BYTES: usize = 151;
    /// Reads of an upload's bytes thrown away: their memory was released
    /// while they were read.
    pub(super) const READ_RELEASED: usize = 152;
    /// Microseconds the texture thread, and the drains, read and detiled.
    pub(super) const LATE_US: usize = 153;
    pub(super) const DRAIN_READ_US: usize = 154;
    /// Slots the title freed (`super::slot_freed`) while they showed a
    /// texture of the registry or a released one; of slots freed, those
    /// held then.
    pub(super) const FREED_SHOWING: usize = 159;
    pub(super) const FREED_HELD: usize = 160;
    /// Freed slots held on what they showed (`super::freed_held`): holds
    /// begun; freed again while held (must be 0); ended with the slot made
    /// from its record (null) as `crate::slotfree` gave it back, and their
    /// submissions and frames from the free, summed; ended by a view
    /// written there while the pool did not have the slot (must be 0);
    /// binds that found their slot so held.
    pub(super) const FREED_BEGUN: usize = 161;
    pub(super) const FREED_RENEWED: usize = 162;
    pub(super) const FREED_ENDED: usize = 163;
    pub(super) const FREED_SUBMISSIONS: usize = 164;
    pub(super) const FREED_FRAMES: usize = 165;
    pub(super) const FREED_WRITTEN: usize = 166;
    pub(super) const FREED_BINDS: usize = 168;
    /// Of the slots made null at the end of a linger, those whose record
    /// names a mip handle the registry has a texture for (`super::nulled_naming`).
    pub(super) const NULLED_NAMING: usize = 169;
    pub(super) const COUNTS: usize = 170;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// A slot showing a released texture was made null (`Host::texture_send`).
pub(crate) fn nulled() {
    add(NULLED, 1);
}

/// Diagnostics: a slot showing a released texture is made null at the end
/// of its linger, its record naming `view` (`crate::descriptor::host`
/// `HostHeap::unmake_shown`); counted if that is a view of a mip handle the
/// registry has a texture of its description for. Must be none: a making
/// notes the slot under the handle's texture as it judges it ([`hold`]), so
/// the slot lingers only after the handle's release, and a released
/// handle's index comes back under another generation (`crate::mips`).
#[cfg(feature = "diagnostics")]
pub(crate) fn nulled_naming(view: Option<&View>) {
    if let Some(view) = view
        && let View::Placed(false, _, desc) = view
        && crate::mips::is_handle(address(desc))
        && peek_ready(view).is_some()
    {
        add(NULLED_NAMING, 1);
    }
}

/// The frame lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    mips::report(frames);
    waits_report(frames);
    crate::texlevels::report(frames);
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let (entries, slots) = with_registry(|r| (r.entries.len(), r.by_handle.len()));
    let (waiting, mb_waiting) = with_queue(|q| (q.uploads.len(), q.bytes as f64 / 1e6));
    tracing::debug!(
        "  texture events per frame, placed views: new address {:.1}, same address other \
         levels {:.1}, same address another texture {:.1}, same texture again {:.1}; read and detiled {:.2} MB by the \
         texture thread in {:.2} ms, {:.2} MB by a drain in {:.2} ms ({:.1} uploads a drain reached first or over \
         the upload bound), {:.2} reads thrown away (their memory released meanwhile); {:.2} ms in events; left to \
         the texture object at their address: {:.1} of a texture the host writes, {:.1} of a resource object's memory; no \
         console layout {:.2}, host texture refused {:.2}, not detiled {:.2}; reads of pieces not all there: an entry's \
         by the texture thread {:.2}, by a drain {:.2}, a texture object's host copy's {:.2}, the check's {:.2}; entries read \
         with bytes of their shown levels not there {:.2}, {:.3} MB of them (zeros shown until a later event: \
         followed, the line \"texture events followed\"); views of no \
         memory (address 0: a mip slot's texture before its first levels), no entry, their slots null {:.2}",
        per(EVENTS + NEW),
        per(EVENTS + LEVELS),
        per(EVENTS + OTHER),
        per(EVENTS + AGAIN),
        mb(BYTES_AT_EVENT),
        c[LATE_US] as f64 / 1e3 / frames,
        mb(BYTES_AT_DRAIN),
        c[DRAIN_READ_US] as f64 / 1e3 / frames,
        per(DEFERRED),
        per(READ_RELEASED),
        c[EVENT_US] as f64 / 1e3 / frames,
        per(LEFT_HOST_WRITTEN),
        per(LEFT_CREATED),
        per(NO_LAYOUT),
        per(REFUSED),
        per(NOT_DETILED),
        per(UNREADABLE),
        per(UNREADABLE + 1),
        per(UNREADABLE + 2),
        per(UNREADABLE + 3),
        per(MISSING_READS),
        mb(MISSING_BYTES),
        per(NO_MEMORY),
    );
    tracing::debug!(
        "  texture events per frame: drains {:.2} ({:.1} subresource copies, {:.2} ms); records made with no host \
         texture: another description {:.1}, no entry {:.1} (expected 0 in a settled frame), a mip handle with no \
         texture yet (its creation view) {:.1} (null by design, not counted with them); views of another first level, clamped to the levels held \
         {:.1}; events naming memory an entry of another start holds {:.2}, writes of ours into an entry's range \
         {:.2} (each followed: the line \"texture events followed\")",
        per(DRAINS),
        per(COPIES),
        c[DRAIN_US] as f64 / 1e3 / frames,
        per(NO_TEXTURE_OTHER),
        per(NO_TEXTURE_NONE),
        per(CREATION_NULL),
        per(CLAMPED),
        per(OVERLAPS),
        per(OWN_WRITES),
    );
    let by = |at: usize, n: usize| (0..n).map(|i| format!("{:.1}", per(at + i))).collect::<Vec<_>>().join("/");
    let flips = c[FLIPS].max(1) as f64;
    let most = HELD_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::debug!(
        "  texture events per frame, host slots made from a record of the registry (by what the slot showed: the \
         same texture/nothing/a texture, the record copied into the slot/another texture/the same texture in place, \
         at other levels or the same (dropped and loaded again)/at another address, at other levels or the same (a \
         fresh range's swap-in)): {}; of them and of the holds begun, written while a list that may run \
         before the new texture's copy was unfinished (the copy not sent, or sent behind a submission not finished: \
         a list could read the texture unfilled; the exposure without holds; the last two are held): {}; written \
         with the copy not sent and nothing running on the card (no list could read it early; the last two held all \
         the same): {}; holds begun again for a later texture {:.2}; \
         flips {:.1}, held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; binds that \
         found their slot held (the old texture shown, the record naming the new) {:.1}; given up: the slot made \
         null (its old texture released; made from its record then) {:.2}, its record copied or of another texture \
         now {:.2}, of a view not the registry's {:.2}, the texture left the registry {:.2}, its record written back \
         to the view shown {:.2}, nothing made at the drain {:.2} (expected 0); held now {}; {:.3} ms of the drain's \
         makings of due slots",
        by(SLOT_MADE, SHOWED),
        by(EXPOSED, SHOWED),
        by(IDLE, SHOWED),
        per(HELD_NEWER),
        per(FLIPS),
        c[HELD_SUBMISSIONS] as f64 / flips,
        most[0],
        c[HELD_FRAMES] as f64 / flips,
        most[1],
        per(HELD_BINDS),
        per(GIVEN_UP + GAVE_UP_NOTHING),
        per(GIVEN_UP + GAVE_UP_OTHER),
        per(GIVEN_UP + GAVE_UP_OTHER_VIEW),
        per(GIVEN_UP + GAVE_UP_NO_TEXTURE),
        per(GIVEN_UP + GAVE_UP_REVERTED),
        per(GIVEN_UP + GAVE_UP_NOT_MADE),
        HOLDING.load(Relaxed),
        c[FLIP_US] as f64 / 1e3 / frames,
    );
    let handles_waiting = with_registry(|r| r.waiting.values().map(Vec::len).sum::<usize>());
    tracing::debug!(
        "  texture events per frame, mip handles' textures exchanged before any drain sent them (waiting behind the \
         handle's entry, which makings show until the drain that sends them) {:.2}: made the entry by that drain \
         {:.2}, passed over for a later one {:.2}; makings judged on the entry while one waited {:.2}; waiting now \
         {handles_waiting}; makings of a volume's view judged the same texture at another residency {:.2}",
        per(HANDLE_WAITED),
        per(HANDLE_SENT),
        per(HANDLE_PASSED),
        per(HANDLE_MADE_WAITING),
        per(VOLUME_SAME),
    );
    tracing::debug!(
        "  texture events per frame, slots showing a texture whose memory the title released (the console's slot \
         names it until the title writes the slot): kept on it at the drain {:.2}; made from a record with a texture \
         while they showed it: at once (another texture) {:.2}, held on it until the new copy runs first (the same \
         texture) {:.2}; left on it by a record with no texture yet {:.2}; made null once the lists sent by then \
         had finished and two frames gone by {:.2}, of them with a record naming a mip handle the registry has a \
         texture for {:.2} (expected 0); showing one now {}",
        per(LINGER_BEGUN),
        per(LINGER_MADE),
        per(LINGER_MADE + 1),
        per(LINGER_KEPT),
        per(NULLED),
        per(NULLED_NAMING),
        LINGERING.load(Relaxed),
    );
    let ended = c[FREED_ENDED].max(1) as f64;
    let freed_most = FREED_MOST.each_ref().map(|n| n.swap(0, Relaxed));
    let freed_held_now = freed().len();
    tracing::debug!(
        "  texture events per frame, view slots the title freed while they showed a texture of the registry or a \
         released one (shown nothing of it from there on: the next record there is another view's) {:.2}; slots \
         freed while held on their old texture for a record (among the holds given up for a view not the \
         registry's) {:.2}; freed slots kept on what they showed until the title's pool has them back: begun \
         {:.2}, freed again while held {:.2} (expected 0), ended made null as the slot went back to the pool {:.2}, \
         held for {:.1} submissions (the most {}) and {:.2} frames (the most {}) on average; ended by a view \
         written there while held {:.2} (expected 0); binds that found their slot so held (the old texture shown) \
         {:.2}; held now {freed_held_now}",
        per(FREED_SHOWING),
        per(FREED_HELD),
        per(FREED_BEGUN),
        per(FREED_RENEWED),
        per(FREED_ENDED),
        c[FREED_SUBMISSIONS] as f64 / ended,
        freed_most[0],
        c[FREED_FRAMES] as f64 / ended,
        freed_most[1],
        per(FREED_WRITTEN),
        per(FREED_BINDS),
    );
    let kinds = |a: &[AtomicU64; 4]| a.iter().map(|n| n.load(Relaxed).to_string()).collect::<Vec<_>>().join("/");
    // Off: today's three makers, unchanged. On: the fourth (off-submit
    // pre-create) and the retained pre-created pool, so the off-path report
    // is byte-identical.
    let by_who = if precreates() {
        format!("the texture thread/a drain/a bind or copy making a slot/off-submit pre-create {}", kinds(&MADE_BY))
    } else {
        format!(
            "the texture thread/a drain/a bind or copy making a slot {}/{}/{}",
            MADE_BY[0].load(Relaxed), MADE_BY[1].load(Relaxed), MADE_BY[2].load(Relaxed)
        )
    };
    let precreate_tail = if precreates() {
        format!(
            "; pre-created retained: alive {} ({:.1} MB, peak {} / {:.1} MB GPU), pending before submit {} \
             ({:.1} MB, peak {} / {:.1} MB GPU)",
            PRECREATED_LIVE[0].load(Relaxed),
            PRECREATED_LIVE[1].load(Relaxed) as f64 / 1e6,
            PRECREATED_PEAK[0].load(Relaxed),
            PRECREATED_PEAK[1].load(Relaxed) as f64 / 1e6,
            PRECREATED_PENDING[0].load(Relaxed),
            PRECREATED_PENDING[1].load(Relaxed) as f64 / 1e6,
            PRECREATED_PEAK_PENDING[0].load(Relaxed),
            PRECREATED_PEAK_PENDING[1].load(Relaxed) as f64 / 1e6,
        )
    } else {
        String::new()
    };
    let by_size = ALIVE_BY
        .iter()
        .map(|by| format!("{} ({:.0} MB)", by[0].load(Relaxed), by[1].load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::debug!(
        "  texture events per frame, releases: chunk releases {:.1}, pager unmaps {:.1}, mip handles released {:.1}; \
         entries removed by all {:.2}, entries meeting a released range from before it left {:.2}, queued uploads \
         dropped {:.2}, slots made null {:.2}; now {entries} entries (mip handles' among them), {slots} slots \
         showing entries, {} host textures alive ({:.1} MB; by what each takes of its heap, up to 16/32/64/128/256 \
         KiB/1/4 MiB/more: {by_size}), {waiting} uploads waiting ({mb_waiting:.1} MB); since \
         the start host textures made by new address/other levels/another texture/a mip handle {}, retired {}; made \
         by who needed them \
         first, {by_who}, the host had no memory for {}, made with \
         another description than their footprints' {} (expected 0){precreate_tail}",
        per(RELEASES),
        per(UNMAPS),
        per(HANDLE_RELEASES),
        per(REMOVED),
        per(OVERLAP_LEFT),
        per(DROPPED),
        per(NULLED),
        ALIVE[0].load(Relaxed),
        ALIVE[1].load(Relaxed) as f64 / 1e6,
        kinds(&MADE),
        kinds(&RETIRED),
        NOT_MADE.load(Relaxed),
        MADE_UNLIKE.load(Relaxed),
    );
    tracing::debug!(
        "  texture events per frame, video planes (tex_bink_writeback_frame_planes): write-backs {:.2}, of them of the \
         same set as the player's last {:.2}; planes uploaded {:.2}, into the textures placed views show {:.2} \
         ({:.2} MB) and into the title's own objects {:.2} ({:.2} MB), {:.2} ms in the write-backs; planes with no \
         texture at their address {:.2} (expected 0); textures at a plane not uploaded (no host copy yet, \
         no console layout, or written by the host): placed views' {:.2}, the title's objects' {:.2}; write-backs \
         that did nothing: no plane textures of its own (player+408) {:.2}, not playing (player+452) {:.2}, set \
         index past the sets {:.2}",
        per(VIDEO_WRITEBACKS),
        per(VIDEO_SAME_SET),
        per(VIDEO_PLANES),
        per(VIDEO_TEXTURES),
        mb(VIDEO_BYTES),
        per(VIDEO_TEXTURES + 1),
        mb(VIDEO_BYTES + 1),
        c[VIDEO_US] as f64 / 1e3 / frames,
        per(VIDEO_NO_TEXTURE),
        per(VIDEO_LEFT),
        per(VIDEO_LEFT + 1),
        per(VIDEO_SKIP_NO_TEXTURES),
        per(VIDEO_SKIP_NOT_PLAYING),
        per(VIDEO_SKIP_SET),
    );
    let four = |i: usize| format!("{:.2}/{:.2}/{:.2}/{:.2}", per(i), per(i + 1), per(i + 2), per(i + 3));
    tracing::debug!(
        "  texture events per frame, texture objects the title fills (created at an address/committed/in a \
         heap/for placed views at an object's memory): created {}; host copies made, filled from memory {} \
         ({:.2} into the title's objects, {:.2} MB; {:.2} for placed views, {:.2} MB; not filled: \
         the title's {:.2}, placed views' {:.2}; written by the host {:.2}); unmaps of textures {:.2}: of read \
         locks {:.2}, with no lock mode (not through tex_unlock) of title-filled textures {:.2} (taken as writes) \
         and of textures the host writes or wrote {:.2} (expected 0), not the last open map {:.2}; the last after \
         a lock that may write {:.2} (of them with older maps kept open {:.2}): of a texture the host writes or \
         wrote {:.2} (uploaded into its own host copy at the lock {:.2}, {:.2} MB; no host copy yet, its making \
         fills it {:.2}; not uploaded: no console layout or upload memory {:.2}, depth or multisampled {:.2}, no \
         lock mode stated: the count above; of them of a texture the host wrote by a copy {:.2}, of a texture a \
         list recorded in a write state since its last such upload {:.2}: a GPU writer's bytes the lock did not \
         write again are replaced), of one not \
         following events {:.2}, uploaded {:.2} into the title's objects ({:.2} MB) and {:.2} into the \
         textures placed views show ({:.2} MB), with no host copy (its making fills it) {:.2}; textures at its \
         memory not uploaded (no host copy yet: its making fills it; no console layout, written by the host, or \
         a texture for placed views that does not follow the object's events): the title's {:.2}, placed views' \
         {:.2}; uses of a texture served by its \
         events, video planes included {:.1}; events a fed texture missed \
         (no upload memory, not detiled) {:.2} (expected 0)",
        four(OBJECT_CREATED),
        four(OBJECT_MADE),
        per(MADE_TEXTURES + 1),
        mb(MADE_BYTES + 1),
        per(MADE_TEXTURES),
        mb(MADE_BYTES),
        per(MADE_LEFT + 1),
        per(MADE_LEFT),
        per(MADE_HOST_WROTE),
        per(UNMAPS_SEEN),
        per(UNMAP_READ),
        per(UNMAP_NO_MODE),
        per(UNMAP_NO_MODE + 1),
        per(UNMAP_NOT_LAST),
        per(UNMAPS_WRITTEN) + per(UNMAP_HOST) + per(UNMAP_NOT_EVENTED),
        per(UNMAP_KEPT_OPEN),
        per(UNMAP_HOST),
        per(LOCK_TEXTURES + 1),
        mb(LOCK_BYTES + 1),
        per(LOCK_NO_HOST),
        per(LOCK_LEFT + 1),
        per(LOCK_EXCLUDED),
        per(LOCK_OF_HOST_WROTE),
        per(LOCK_GPU_WROTE),
        per(UNMAP_NOT_EVENTED),
        per(UNMAP_TEXTURES + 1),
        mb(UNMAP_BYTES + 1),
        per(UNMAP_TEXTURES),
        mb(UNMAP_BYTES),
        per(UNMAP_NO_HOST),
        per(UNMAP_LEFT + 1),
        per(UNMAP_LEFT),
        per(SERVED),
        per(EVENT_LOST),
    );
    if check_on() {
        tracing::debug!(
            "  texture events checked per frame: {:.1} MB hashed again in {:.2} ms on the \
             submitting thread and at uses of fed textures (the check's own cost); video planes checked at a use \
             {:.2}, changed after their event {:.2} (expected 0; {} since the start, the first 16 named); other \
             texture objects checked at a use {:.2}, changed after their event {:.2} (expected 0: a writer with no \
             event; {} since the start, the first 16 named), not looked at with a map open {:.2}, over the bytes a \
             frame {:.2}",
            mb(CHECK_BYTES),
            c[CHECK_US] as f64 / 1e3 / frames,
            per(VIDEO_CHECKED),
            per(VIDEO_CHANGED),
            CHANGED_ALL[0].load(Relaxed),
            per(OBJECT_CHECKED),
            per(OBJECT_CHANGED),
            CHANGED_ALL[1].load(Relaxed),
            per(CHECK_MAPPED),
            per(CHECK_OVER),
        );
    }
    let f = |k: usize| {
        let n = |i: usize| FOLLOWED[k][i].load(Relaxed);
        let settled = n(SUPERSEDED) + n(LEFT);
        format!(
            "found {}, settled by a later event at the address {} or by a release {} (the longest after {} frames, \
             {:.1} on average), standing {} (expected 0), not followed {}",
            n(FOUND),
            n(SUPERSEDED),
            n(LEFT),
            n(LONGEST),
            if settled > 0 { n(TOOK) as f64 / settled as f64 } else { 0.0 },
            n(STANDING),
            n(UNFOLLOWED)
        )
    };
    let open = DOUBTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |d| d.open.len());
    tracing::debug!(
        "  texture events followed since the start (an entry doubted is settled by a later event at its address or \
         by its release, or stands after {WAIT} frames; the first 32 standing of each kind are logged): bytes changed \
         after the event (the check) {}; events naming memory another entry holds (settled when the two ranges no \
         longer meet, or one entry left) {}; writes of ours into an entry \
         {}; shown levels not there at the entry's read (zeros shown until it is settled) {}; {open} followed now",
        f(CHANGED),
        f(OVERLAP),
        f(OWN_WRITE),
        f(NOT_THERE),
    );
}

/// Diagnostics: mip streaming followed per mip slot, and the title's
/// stream-memory state, from the detours in `apps/larp` `hooks.rs`
/// (`mip_counts`). A mip slot is named by the title's index (the u16 at
/// texinfo+6, an index into `g_tex_mip_slots`). Read in the title's code.
/// A level here is a
/// level count, as the title keeps them (more is finer; 0 none).
#[cfg(feature = "diagnostics")]
pub mod mips {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A load then a drop of a slot, or the reverse, this many frames apart
    /// or fewer, is a reversal.
    const REVERSAL: u64 = 120;
    /// Events of a slot kept for its history.
    const HISTORY: usize = 12;

    /// The title's addresses (absolute) the counts read.
    #[derive(Clone, Copy, Debug)]
    pub struct Globals {
        /// `g_tex_mip_slots`: a pointer to the 16-byte slots.
        pub slots: usize,
        /// `g_tex_mip_class_table`: 56-byte classes.
        pub classes: usize,
        /// The three job limits (u32, 4 apart).
        pub limits: usize,
        /// `g_mem_stream_starved` (u8), `g_mem_stream_pressure` (u8),
        /// `g_mem_stream_pressure_reserve` (u64 bytes),
        /// `g_mem_stream_pool_used` (u64 bytes), `g_mem_stream_pool_budget`
        /// (u64 bytes), `g_frame_step_ms_q` (u32).
        pub starved: usize,
        pub pressure: usize,
        pub reserve: usize,
        pub used: usize,
        pub budget: usize,
        pub step: usize,
        /// The streaming tick's viewport (f32 field of view, f32 aspect,
        /// u32 width); four f32 (the projected scale at 3840x2160, the
        /// current viewport's, exp2(-mip bias) and its square); the
        /// samplers' global mip bias (f32).
        pub view: usize,
        pub scales: usize,
        pub mip_bias: usize,
        /// The streaming motion state (`tex_stream_motion_state_update_q`):
        /// +0x10 the speed (f32), +0x1D the byte that lets a rising band
        /// be lowered at speed, +0x30 the speed it is lowered from (f32).
        pub motion: usize,
    }

    static AT: std::sync::OnceLock<Globals> = std::sync::OnceLock::new();

    /// The detours are placed; `at` the title's addresses.
    pub fn hooked(at: Globals) {
        let _ = AT.set(at);
    }

    /// # Safety
    /// `at` is a title address of a live `T`.
    unsafe fn read<T: Copy>(at: usize) -> T {
        // SAFETY: as the caller says.
        unsafe { std::ptr::read_volatile(at as *const T) }
    }

    /// A slot's (texture, requested +12, last queued +13, resident +14).
    fn slot(at: &Globals, index: u16) -> Option<(usize, u8, u8, u8)> {
        // SAFETY: the title's slot array pointer and, when set, its slots
        // (the index is the title's own).
        unsafe {
            let base = read::<usize>(at.slots);
            if base == 0 {
                return None;
            }
            let s = base + 16 * usize::from(index);
            Some((read::<usize>(s), read::<u8>(s + 12), read::<u8>(s + 13), read::<u8>(s + 14)))
        }
    }

    #[derive(Default)]
    struct Slot {
        /// (frame, event): `+n` / `-n` a swap-in to n levels (a load, a
        /// drop), `=n` one with no change, `?n` asked for n.
        history: VecDeque<(u64, char, u8)>,
        /// The last swap-in's level, its direction (1 load, -1 drop) and
        /// frame.
        level: Option<u8>,
        direction: i8,
        changed: u64,
        /// Since the last line: swap-ins, reversals; since the start:
        /// reversals.
        swaps: u32,
        reversals: u32,
        reversals_all: u64,
        /// The texture's width, height, format (the title's code) and
        /// levels, from its `rage_tex_desc` at the last swap-in.
        shape: (u16, u16, u8, u8),
    }

    impl Slot {
        fn note(&mut self, frame: u64, what: char, level: u8) {
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back((frame, what, level));
        }
    }

    static SLOTS: Mutex<Option<HashMap<u16, Slot>>> = Mutex::new(None);

    fn with_slot<R>(index: u16, f: impl FnOnce(&mut Slot) -> R) -> R {
        let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        f(g.get_or_insert_with(HashMap::new).entry(index).or_default())
    }

    /// Counts since the last line.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    enum N {
        /// `tex_mip_job_add_entry_q`: asked; added, refused for the job's
        /// pages, refused for its ring; asks for more levels than the
        /// slot's last queued, for fewer.
        Asked,
        Added,
        AskPages,
        AskRing,
        AskMore,
        AskFewer,
        /// `tex_mip_request_eligible_q`: calls; refusals unforced by the
        /// fresh-load limit, the entry limit, the page limit, one job per
        /// texture; refusals with force (one job per texture).
        Eligible,
        RefusedFresh,
        RefusedEntries,
        RefusedPages,
        RefusedOneJob,
        RefusedForced,
        /// Swap-ins: loads, drops, no change.
        Loads,
        Drops,
        Same,
        /// Reversals of a slot.
        Reversals,
        /// `tex_stream_budget_lower_caps`: calls with a shortfall, the
        /// shortfall's bytes, the bytes the lowered caps save.
        LowerCalls,
        LowerShortfall,
        LowerSaved,
        /// `tex_stream_handle_release` of a live handle inside
        /// `tex_stream_records_expire_q` (a record timed out); elsewhere;
        /// `tex_stream_record_init_q` calls (records made).
        Expired,
        ReleasedElsewhere,
        RecordsMade,
        /// `tex_stream_owner_set_band` changes: to a finer band, to a
        /// coarser one (band 4, none, the coarsest).
        BandFiner,
        BandCoarser,
        /// Frames sampled; of them with the starved byte set, with
        /// pressure.
        Frames,
        StarvedFrames,
        PressureFrames,
        Count,
    }

    static C: [AtomicU64; N::Count as usize] = [const { AtomicU64::new(0) }; N::Count as usize];
    /// The frame step's least and most over the frames sampled.
    static STEP: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
    /// Frames sampled in which the title's speed was at or over the one
    /// it lowers rising bands from, with the byte that lets it set; and
    /// the greatest speed sampled, in thousandths.
    static AT_SPEED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn add(n: N, v: u64) {
        C[n as usize].fetch_add(v, Relaxed);
    }

    /// `tex_mip_job_add_entry_q(job, texinfo, target, prio)` returned
    /// `outcome`; `queued` is the slot's +13 byte before the call.
    pub fn asked(texinfo: usize, target: u8, queued: u8, outcome: u32) {
        add(N::Asked, 1);
        add(
            match outcome {
                0 => N::Added,
                1 => N::AskPages,
                _ => N::AskRing,
            },
            1,
        );
        if target > queued {
            add(N::AskMore, 1);
        } else if target < queued {
            add(N::AskFewer, 1);
        }
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let frame = crate::frame::current();
        with_slot(index, |s| s.note(frame, '?', target));
    }

    /// The slot's +13 byte (last queued), before `tex_mip_job_add_entry_q`.
    pub fn queued(texinfo: usize) -> u8 {
        let Some(at) = AT.get() else { return 0 };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        slot(at, index).map_or(0, |s| s.2)
    }

    /// `tex_mip_request_eligible_q(class, slot, job, target, force)`
    /// returned `passed`.
    pub fn eligible(class: u32, index: u16, job: usize, target: u8, force: bool, passed: bool) {
        add(N::Eligible, 1);
        if passed {
            return;
        }
        if force {
            add(N::RefusedForced, 1);
            return;
        }
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's job, classes and limits, as the function
        // read them (`MipCounts::eligible`).
        let (fresh_n, entries, pages, limits, n) = unsafe {
            let job = |o: usize| read::<u32>(job + o);
            let limits = [read::<u32>(at.limits), read::<u32>(at.limits + 4), read::<u32>(at.limits + 8)];
            let n = (read::<u32>(at.classes + 56 * (class as usize & 0xFFF) + 4) >> 24) & 7;
            (job(0x90), job(0x70), job(0x74), limits, n)
        };
        let requested = slot(at, index).map_or(0, |s| s.1);
        let why = if (requested == 0 || n >= u32::from(target)) && fresh_n >= limits[0] {
            N::RefusedFresh
        } else if entries >= limits[1] {
            N::RefusedEntries
        } else if pages > limits[2] {
            N::RefusedPages
        } else {
            N::RefusedOneJob
        };
        add(why, 1);
    }

    /// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's
    /// texture took `wanted` levels.
    pub fn swapped(texinfo: usize, wanted: u8) {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's texinfo, alive through its own call.
        let index = unsafe { read::<u16>(texinfo + 6) };
        let Some((texture, _, _, _)) = slot(at, index) else { return };
        // SAFETY: the slot's texture object (checked non-null), whose
        // `rage_tex_desc` is at +0x38.
        let shape = (texture != 0).then(|| unsafe {
            let d = texture + 0x38;
            (read::<u16>(d), read::<u16>(d + 2), read::<u8>(d + 7), read::<u8>(d + 10))
        });
        let frame = crate::frame::current();
        let reversed = with_slot(index, |s| {
            if let Some(shape) = shape {
                s.shape = shape;
            }
            s.swaps += 1;
            let direction: i8 = match s.level {
                Some(was) if wanted > was => 1,
                Some(was) if wanted < was => -1,
                _ => 0,
            };
            s.note(frame, ['-', '=', '+'][(direction + 1) as usize], wanted);
            s.level = Some(wanted);
            if direction == 0 {
                add(N::Same, 1);
                return false;
            }
            add(if direction > 0 { N::Loads } else { N::Drops }, 1);
            let reversed = s.direction == -direction && frame.saturating_sub(s.changed) <= REVERSAL;
            if reversed {
                s.reversals += 1;
                s.reversals_all += 1;
            }
            (s.direction, s.changed) = (direction, frame);
            reversed
        });
        if reversed {
            add(N::Reversals, 1);
        }
    }

    /// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`: `saved`
    /// moved by `delta` bytes.
    pub fn lowered(shortfall: i64, delta: i64) {
        if shortfall == 0 {
            return;
        }
        add(N::LowerCalls, 1);
        add(N::LowerShortfall, shortfall.unsigned_abs());
        add(N::LowerSaved, delta.unsigned_abs());
    }

    thread_local! {
        static EXPIRING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// The calling thread enters (true) or leaves `tex_stream_records_expire_q`.
    pub fn expiring(entering: bool) {
        EXPIRING.set(if entering { EXPIRING.get() + 1 } else { EXPIRING.get().saturating_sub(1) });
    }

    /// `tex_stream_handle_release(handle)` of a live handle.
    pub fn released() {
        add(if EXPIRING.get() > 0 { N::Expired } else { N::ReleasedElsewhere }, 1);
    }

    /// `tex_stream_record_init_q` was called.
    pub fn record_made() {
        add(N::RecordsMade, 1);
    }

    /// `tex_stream_owner_set_band(owner, band)` from band `old` (bands
    /// 0..3, 3 the finest; 4 none).
    pub fn band_set(old: u8, new: u8) {
        let rank = |b: u8| if b >= 4 { -1 } else { i32::from(b) };
        match rank(new).cmp(&rank(old)) {
            std::cmp::Ordering::Greater => add(N::BandFiner, 1),
            std::cmp::Ordering::Less => add(N::BandCoarser, 1),
            std::cmp::Ordering::Equal => {}
        }
    }

    /// Once a frame (the frame's first drain of the texture events): the
    /// starved and pressure bytes and the frame step, sampled.
    pub(crate) fn frame() {
        let Some(at) = AT.get() else { return };
        // SAFETY: the title's globals.
        let (starved, pressure, step) = unsafe { (read::<u8>(at.starved), read::<u8>(at.pressure), read::<u32>(at.step)) };
        add(N::Frames, 1);
        add(N::StarvedFrames, u64::from(starved != 0));
        add(N::PressureFrames, u64::from(pressure != 0));
        STEP[0].fetch_min(u64::from(step), Relaxed);
        STEP[1].fetch_max(u64::from(step), Relaxed);
        // SAFETY: the title's globals.
        let (speed, lets, from) =
            unsafe { (read::<f32>(at.motion + 0x10), read::<u8>(at.motion + 0x1D), read::<f32>(at.motion + 0x30)) };
        AT_SPEED[0].fetch_add(u64::from(lets == 1 && speed >= from), Relaxed);
        AT_SPEED[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
    }

    /// The lines, at each report.
    pub(crate) fn report(frames: f64) {
        let Some(at) = AT.get() else { return };
        let c: [u64; N::Count as usize] = std::array::from_fn(|i| C[i].swap(0, Relaxed));
        let per = |n: N| c[n as usize] as f64 / frames;
        let step = [STEP[0].swap(u64::MAX, Relaxed), STEP[1].swap(0, Relaxed)];
        // SAFETY: the title's globals.
        let (starved, pressure, reserve, used, budget, step_now) = unsafe {
            (
                read::<u8>(at.starved),
                read::<u8>(at.pressure),
                read::<u64>(at.reserve),
                read::<u64>(at.used),
                read::<u64>(at.budget),
                read::<u32>(at.step),
            )
        };
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let (changed, reversing, reversals, mut top) = {
            let mut g = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let slots = g.get_or_insert_with(HashMap::new);
            let changed = slots.values().filter(|s| s.swaps > 0).count();
            let reversing = slots.values().filter(|s| s.reversals > 0).count();
            let reversals: u64 = slots.values().map(|s| u64::from(s.reversals)).sum();
            let mut top: Vec<(u16, u32, u64, (u16, u16, u8, u8), String)> = slots
                .iter()
                .filter(|(_, s)| s.reversals > 0)
                .map(|(&i, s)| {
                    let history: Vec<String> = s.history.iter().map(|&(f, w, l)| format!("{w}{l}@{f}")).collect();
                    (i, s.reversals, s.reversals_all, s.shape, history.join(" "))
                })
                .collect();
            for s in slots.values_mut() {
                s.swaps = 0;
                s.reversals = 0;
            }
            (changed, reversing, reversals, std::mem::take(&mut top))
        };
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then(a.0.cmp(&b.0)));
        tracing::debug!(
            "  mip slots: changed {changed} (swap-ins per frame: loads {:.1}, drops {:.1}, no change {:.1}); reversed \
             within {REVERSAL} frames {reversing} slots, {reversals} times; asks per frame {:.1} (added {:.1}, refused \
             for the job's pages {:.2}, its ring {:.2}; for more levels than last queued {:.1}, fewer {:.1}); \
             eligibility per frame {:.1}, refused unforced by the fresh-load limit {:.2}, the entry limit {:.2}, the \
             page limit {:.2}, one job per texture {:.2}, forced {:.2}",
            per(N::Loads),
            per(N::Drops),
            per(N::Same),
            per(N::Asked),
            per(N::Added),
            per(N::AskPages),
            per(N::AskRing),
            per(N::AskMore),
            per(N::AskFewer),
            per(N::Eligible),
            per(N::RefusedFresh),
            per(N::RefusedEntries),
            per(N::RefusedPages),
            per(N::RefusedOneJob),
            per(N::RefusedForced),
        );
        // SAFETY: the title's globals.
        let (view, scales, bias) = unsafe {
            (read::<[f32; 2]>(at.view), read::<[f32; 4]>(at.scales), read::<f32>(at.mip_bias))
        };
        // SAFETY: the same.
        let width = unsafe { read::<u32>(at.view + 8) };
        tracing::debug!(
            "  mip stream scales, as the title holds them now: viewport {width} wide, aspect {:.3}, field of view \
             {:.2}; projected scale {:.4} against {:.4} at 3840x2160 (the scan's distance scale {:.3}); the \
             samplers' global mip bias {bias:.3}, so the bands' scale {:.3}; the title's speed at or over the \
             one it lowers rising bands from ({:.2}) in {} of {} frames, the greatest {:.2}",
            view[1],
            view[0],
            scales[1],
            scales[0],
            if scales[0] != 0.0 { scales[1] / scales[0] } else { 0.0 },
            scales[3],
            // SAFETY: the title's global.
            unsafe { read::<f32>(at.motion + 0x30) },
            AT_SPEED[0].swap(0, Relaxed),
            c[N::Frames as usize],
            AT_SPEED[1].swap(0, Relaxed) as f64 / 1000.0,
        );
        tracing::debug!(
            "  mip stream memory: starved now {starved}, in {} of {} frames; pressure now {pressure}, in {} frames; \
             reserve {:.1} MB; pool used {:.1} MB of a budget of {:.1} MB; frame step {step_now} ms (least {}, most \
             {}); budget lowering per frame {:.2} calls, shortfall {:.2} MB, saved {:.2} MB; records timed out per \
             frame {:.1}, other handle releases {:.1}, records made {:.1}; owner band changes per frame finer {:.1}, \
             coarser {:.1}",
            c[N::StarvedFrames as usize],
            c[N::Frames as usize],
            c[N::PressureFrames as usize],
            mb(reserve),
            mb(used),
            mb(budget),
            if step[0] == u64::MAX { 0 } else { step[0] },
            step[1],
            per(N::LowerCalls),
            mb(c[N::LowerShortfall as usize]) / frames,
            mb(c[N::LowerSaved as usize]) / frames,
            per(N::Expired),
            per(N::ReleasedElsewhere),
            per(N::RecordsMade),
            per(N::BandFiner),
            per(N::BandCoarser),
        );
        for (index, reversals, all, (w, h, format, levels), history) in top.iter().take(16) {
            tracing::debug!(
                "  mip slot {index} reversed {reversals} times ({all} since the start): {w}x{h} format {format} {levels} \
                 levels; last events (+n load to n levels, -n drop, =n no change, ?n asked, @frame) {history}"
            );
        }
    }
}

#[cfg(test)]
mod superseded_tests {
    #[test]
    fn a_copy_goes_only_for_a_later_one_into_the_same_level_of_the_same_texture() {
        assert!(std::env::var_os("LARP_SKIP_SUPERSEDED").is_some() || !super::skip_superseded());
        let c = |of: &[u32]| of.iter().map(|&s| (s, ())).collect::<Vec<_>>();
        let mut send = [(1usize, c(&[0])), (1, c(&[3, 0, 2, 1])), (2, c(&[0])), (1, c(&[0, 2]))];
        super::drop_superseded(send.iter_mut().map(|(h, copies)| (*h, copies)));
        let left = send.map(|(_, copies)| copies.into_iter().map(|x| x.0).collect::<Vec<_>>());
        assert_eq!(left, [vec![], vec![3, 1], vec![0], vec![0, 2]]);
        // The next send's are its own.
        let mut next = [(1usize, c(&[0]))];
        super::drop_superseded(next.iter_mut().map(|(h, copies)| (*h, copies)));
        assert_eq!(next[0].1.len(), 1);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Condvar, Mutex};

    use super::{BOUND, Bytes, Queue, drop_for_release, settle_reading};

    /// A read released after it reserved, across a drain and a new
    /// reservation (`release -> drain -> reserve -> settle_reading`): its
    /// undo belongs to the taken epoch and leaves the new bytes alone.
    #[test]
    fn a_release_across_a_drain_does_not_take_a_newer_reservation() {
        let (f_total, newer) = (16384u64, 4096u64);
        let mut q = Queue::default();
        q.bytes += f_total;
        let reserved_in = q.epoch;
        let state = Mutex::new(Bytes::Reading);
        let settled = Condvar::new();
        assert_eq!(drop_for_release(&state, &settled), Some(0));
        q.taken();
        assert_eq!(q.bytes, 0);
        q.bytes += newer;
        let kept = settle_reading(&state, &settled, Bytes::Read(None, f_total), f_total, false, |n| {
            q.unreserve(reserved_in, n)
        });
        assert!(!kept);
        assert_eq!(q.bytes, newer);

        // In the same epoch the undo takes back exactly the read's bytes.
        q.bytes += f_total;
        let now = q.epoch;
        q.unreserve(now, f_total);
        assert_eq!(q.bytes, newer);
    }

    /// A read released while its host texture was made
    /// (`release -> upload_then`): no upload memory is cut for it and
    /// nothing is reserved, by the texture thread or a drain.
    #[test]
    fn a_dropped_read_reserves_nothing() {
        let q = Queue { bytes: 0, ..Queue::default() };
        for by_drain in [false, true] {
            assert!(!q.may_reserve(false, by_drain, 16384));
            assert!(q.may_reserve(true, by_drain, 16384));
        }
        let full = Queue { bytes: BOUND, ..Queue::default() };
        assert!(!full.may_reserve(true, false, 1));
        assert!(full.may_reserve(true, true, 1));
    }

    #[test]
    fn read_late_release_during_read_restores_queue_bytes_without_affecting_unrelated_uploads() {
        let unrelated = 4096u64;
        let f_total = 16384u64;

        // Non-drain thread reserves f.total in q.bytes, is released while Bytes::Reading,
        // and settle_reading undoes only f.total while preserving unrelated upload bytes.
        let mut q_bytes = unrelated + f_total;
        let state = Mutex::new(Bytes::Reading);
        let settled = Condvar::new();

        // Release during Reading keeps reservation untouched until settle_reading observes it.
        assert_eq!(drop_for_release(&state, &settled), Some(0));
        assert!(matches!(*state.lock().unwrap(), Bytes::Dropped));
        assert_eq!(q_bytes, unrelated + f_total);

        let kept = settle_reading(&state, &settled, Bytes::Read(None, f_total), f_total, false, |n| {
            q_bytes = q_bytes.saturating_sub(n);
        });
        assert!(!kept);
        assert_eq!(q_bytes, unrelated);

        // Drain path does not reserve q.bytes and must not subtract f.total on release.
        let drain_state = Mutex::new(Bytes::Reading);
        let drain_settled = Condvar::new();
        assert_eq!(drop_for_release(&drain_state, &drain_settled), Some(0));
        let mut drain_q_bytes = unrelated;
        let kept_drain = settle_reading(&drain_state, &drain_settled, Bytes::Read(None, 0), f_total, true, |n| {
            drain_q_bytes = drain_q_bytes.saturating_sub(n);
        });
        assert!(!kept_drain);
        assert_eq!(drain_q_bytes, unrelated);

        // Normal completion without release keeps the reservation until a later release.
        let mut normal_q_bytes = unrelated + f_total;
        let normal_state = Mutex::new(Bytes::Reading);
        let normal_settled = Condvar::new();
        let kept_normal =
            settle_reading(&normal_state, &normal_settled, Bytes::Read(None, f_total), f_total, false, |n| {
                normal_q_bytes = normal_q_bytes.saturating_sub(n);
            });
        assert!(kept_normal);
        assert_eq!(normal_q_bytes, unrelated + f_total);
        let freed = drop_for_release(&normal_state, &normal_settled).expect("Read transitions to Dropped");
        normal_q_bytes = normal_q_bytes.saturating_sub(freed);
        assert_eq!(normal_q_bytes, unrelated);
    }

    #[test]
    fn drop_for_release_handles_waiting_and_is_idempotent_when_already_dropped() {
        let state = Mutex::new(Bytes::Waiting);
        let settled = Condvar::new();
        assert_eq!(drop_for_release(&state, &settled), Some(0));
        assert!(matches!(*state.lock().unwrap(), Bytes::Dropped));
        assert_eq!(drop_for_release(&state, &settled), None);
    }
}

#[cfg(test)]
mod slots_showing_batch_tests {
    use std::collections::BTreeMap;

    use super::collect_slots_showing;

    #[test]
    fn collects_distinct_slots_across_addresses_and_skips_duplicates() {
        let mut by_address: BTreeMap<u64, Vec<(u64, ())>> = BTreeMap::new();
        by_address.insert(0x1000, vec![(11, ()), (12, ())]);
        by_address.insert(0x2000, vec![(12, ()), (13, ())]);
        by_address.insert(0x3000, vec![(14, ())]);

        // Duplicate address 0x1000 and shared slot 12 are each emitted once,
        // preserving first-seen order; missing address 0x9999 is ignored.
        let slots = collect_slots_showing(&[0x1000, 0x9999, 0x2000, 0x1000], &by_address);
        assert_eq!(slots, vec![11, 12, 13]);
        assert!(collect_slots_showing(&[], &by_address).is_empty());
    }
}

/// The drain of the placed textures' uploads and what feeds it, with `LARP_TEX_DRAIN_OFFTHREAD` off and
/// on (`crate::texdrain`), with no device: the host has no memory for any texture here.
#[cfg(test)]
mod drain_switch_tests {
    use super::*;

    const SWITCH: &str = "LARP_TEX_DRAIN_OFFTHREAD";
    static SERIAL_TESTS: Mutex<()> = Mutex::new(());

    /// A linear texture of 64 x 64 texels of 4 bytes.
    fn words() -> [u32; 14] {
        let mut words = [0u32; 14];
        words[0] = 3;
        words[4] = 64;
        words[6] = 64;
        words[7] = 1 | (1 << 16);
        words[8] = 28;
        words[9] = 1;
        words[11] = 1;
        words
    }

    fn test_shape() -> Arc<Shape> {
        Arc::new(make_shape(&words(), 0, false).expect("a layout"))
    }

    fn entry(hosted: &Arc<Hosted>) -> Entry {
        hosted.enter();
        Entry {
            key: words(),
            first: 0,
            serial: SERIAL.fetch_add(1, Relaxed),
            kind: NEW,
            shape: test_shape(),
            hosted: hosted.clone(),
            last_write: Default::default(),
            hash: None,
            frame: 0,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        }
    }

    fn pending_at(address: u64) -> Vec<Arc<Late>> {
        with_queue(|q| q.uploads.iter().filter(|p| p.late.address == address).map(|p| p.late.clone()).collect())
    }

    /// Off and on: one drain takes every upload there is, in the order of the events, whoever read them;
    /// none is counted as waiting after it, and nothing is left for the next.
    #[test]
    fn a_drain_takes_the_whole_queue_in_the_events_order_and_its_count_is_whole() {
        let _serial = SERIAL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        for on in ["0", "1"] {
            larp_core::switch::set_override(SWITCH, Some(on));
            let hosted: Vec<Arc<Hosted>> = (0..24).map(|_| Hosted::refused_for_test(words())).collect();
            let epoch = with_queue(|q| {
                q.uploads.clear();
                for (i, h) in hosted.iter().enumerate() {
                    h.queued.fetch_add(1, Relaxed);
                    let late = Late::new(h.clone(), test_shape(), 0x7e57_1000_0000 + i as u64 * 0x10000);
                    if i % 5 == 4 {
                        *late.state() = Bytes::Read(None, 1000);
                    }
                    q.uploads.push(Pending { late, frame: 0 });
                }
                q.bytes = 4000;
                q.epoch
            });
            let drained = take(1, &mut DrainTraceBatch::default()).expect("uploads waited");
            assert_eq!(drained.uploads.len(), hosted.len());
            for (i, (u, h)) in drained.uploads.iter().zip(&hosted).enumerate() {
                assert!(Arc::ptr_eq(&u.hosted, h), "upload {i} is out of its place ({SWITCH}={on})");
                assert_eq!(h.queued.load(Relaxed), 0);
            }
            with_queue(|q| {
                assert!(q.uploads.is_empty());
                assert_eq!((q.bytes, q.epoch), (0, epoch.wrapping_add(1)));
            });
            assert!(take(2, &mut DrainTraceBatch::default()).is_none());
        }
        larp_core::switch::set_override(SWITCH, None);
    }

    /// Off: an upload for each write, as ever, none of them the caller's to send. On: a write whose bytes
    /// are in joins the entry's last one while no thread reads it; one told before its bytes never does.
    #[test]
    fn writes_share_an_upload_not_begun_only_with_the_switch_and_their_bytes_in() {
        const A: u64 = 0x7e57_2000_0000;
        let _serial = SERIAL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let hosted = Hosted::refused_for_test(words());
        with_registry(|r| r.entries.insert(A, entry(&hosted)));
        let write = |bytes_in: bool| ours(A as usize + 64, 32, bytes_in).0.len();
        let clear = || with_queue(|q| q.uploads.clear());

        larp_core::switch::set_override(SWITCH, None);
        assert_eq!((write(true), write(true), write(false)), (0, 0, 0));
        assert_eq!(pending_at(A).len(), 3);
        clear();

        larp_core::switch::set_override(SWITCH, Some("1"));
        assert_eq!((write(true), write(true)), (1, 0), "the second joins the first");
        assert_eq!(pending_at(A).len(), 1);
        assert_eq!(write(false), 1, "its bytes are not in: the read waiting may go before them");
        assert_eq!(pending_at(A).len(), 2);
        *pending_at(A)[1].state() = Bytes::Reading;
        assert_eq!(write(true), 1, "a read under way may have passed them");
        assert_eq!(pending_at(A).len(), 3);
        assert_eq!(ours(A as usize + 0x100_0000, 32, true).0.len(), 0, "no entry there");

        larp_core::switch::set_override(SWITCH, None);
        clear();
        with_registry(|r| r.remove_entry(A));
    }

    /// The texture that becomes a handle's entry with no drain behind it must go with the next
    /// submission; one that waits behind an entry may wait, and slots are made of the entry's.
    #[test]
    fn only_a_texture_slots_can_show_is_marked_to_go_at_once() {
        let _serial = SERIAL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let handle = 1 << 62 | 0x7e57_0000_0000;
        let shows = |h: &Arc<Hosted>| handle_shows(handle, words(), 0, test_shape(), h.clone());
        let shown = || with_registry(|r| r.entries.get(&handle).map(|e| Arc::as_ptr(&e.hosted)));
        let [first, second, third] = [(); 3].map(|()| Hosted::refused_for_test(words()));
        shows(&first);
        assert!(first.drain_marks().at_once(), "the handle's first: slots are made of it from now on");
        assert_eq!(shown(), Some(Arc::as_ptr(&first)));
        first.set_sent(5);
        shows(&second);
        assert!(!second.drain_marks().at_once());
        assert_eq!(shown(), Some(Arc::as_ptr(&first)), "the older texture is shown until the drain");
        // Kept and drained before: it is the entry at once, and sent, so nothing of it is urgent.
        third.set_sent(3);
        shows(&third);
        assert_eq!(shown(), Some(Arc::as_ptr(&third)));
        assert!(!third.unseen());
        with_registry(|r| r.remove_entry(handle));
    }

    #[test]
    fn a_drains_helpers_go_ahead_of_the_pools_other_work_in_order() {
        let items = [1, 2, 3, 4].map(Arc::new);
        let mut jobs = std::collections::VecDeque::from([(Arc::downgrade(&items[3]), false)]);
        help_first(&mut jobs, &[&items[0], &items[1], &items[2]]);
        let order: Vec<(i32, bool)> = jobs.iter().map(|(w, help)| (*w.upgrade().unwrap(), *help)).collect();
        assert_eq!(order, [(1, true), (2, true), (3, true), (4, false)]);
        // A job does not keep its upload.
        drop(items);
        assert!(jobs.iter().all(|(w, _)| w.upgrade().is_none()));
    }

    /// A release hands the textures only it held to the caller, to drop after its locks (upstream #489).
    #[test]
    fn a_release_leaves_the_textures_it_alone_held_to_its_caller() {
        const A: u64 = 0x7e57_3000_0000;
        let _serial = SERIAL_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let kept = Hosted::refused_for_test(words());
        with_registry(|r| {
            r.entries.insert(A, entry(&Hosted::refused_for_test(words())));
            r.entries.insert(A + 0x10000, entry(&kept));
            r.entries.insert(A + 0x20000, entry(&Hosted::refused_for_test(words())));
        });
        let mut reap = unmapped(A as usize, 0x20000);
        assert_eq!(reap.owners.len(), 1, "the other is held elsewhere");
        assert_eq!(Arc::strong_count(&kept), 1);
        with_registry(|r| assert!(!r.entries.contains_key(&A) && r.entries.contains_key(&(A + 0x20000))));
        reap.extend(unmapped(A as usize + 0x20000, 0x10000));
        assert_eq!(reap.owners.len(), 2);
        reap.reap();
    }
}

#[cfg(test)]
mod precreate_tests {
    use super::{get_or_init_serialized, get_or_init_unless_unready, try_init_non_caching};
    use std::sync::{Arc, Barrier, Mutex, OnceLock};

    /// #4950: a texture missed while the placed textures' allocator is not
    /// made (before or after the try) stays unsettled and is made at a later
    /// ask; a refusal with the allocator there is kept for the run. Must
    /// fail with the plain `get_or_init` (the first miss was kept).
    #[test]
    fn a_miss_while_the_allocator_is_not_made_is_retried() {
        let lock = Mutex::new(());
        let cell: OnceLock<Option<u32>> = OnceLock::new();
        assert_eq!(get_or_init_unless_unready(&cell, &lock, || None, || false), None);
        assert!(cell.get().is_none());
        // Made while this try ran: still not settled as refused.
        let ready = std::cell::Cell::new(false);
        let got = get_or_init_unless_unready(
            &cell,
            &lock,
            || {
                ready.set(true);
                None
            },
            || ready.get(),
        );
        assert_eq!(got, None);
        assert!(cell.get().is_none());
        assert_eq!(get_or_init_unless_unready(&cell, &lock, || Some(7), || true), Some(&Some(7)));
        assert_eq!(get_or_init_unless_unready(&cell, &lock, || Some(8), || true), Some(&Some(7)));

        let refused: OnceLock<Option<u32>> = OnceLock::new();
        assert_eq!(get_or_init_unless_unready(&refused, &lock, || None, || true), Some(&None));
        assert_eq!(get_or_init_unless_unready(&refused, &lock, || Some(1), || true), Some(&None));
    }

    #[test]
    fn transient_failure_does_not_poison_oncelock() {
        let cell: OnceLock<Option<u32>> = OnceLock::new();
        let lock = Mutex::new(());
        assert!(!try_init_non_caching(&cell, &lock, || None));
        // Must remain uninitialized so `unmade()` stays false and a later
        // authoritative `get_or_init_serialized` can still succeed once VRAM frees up.
        assert!(cell.get().is_none());
        let val = get_or_init_serialized(&cell, &lock, || Some(42));
        assert_eq!(*val, Some(42));
    }

    #[test]
    fn successful_precreate_installs_once_without_overwriting() {
        let cell: OnceLock<Option<u32>> = OnceLock::new();
        let lock = Mutex::new(());
        assert!(try_init_non_caching(&cell, &lock, || Some(7)));
        assert_eq!(cell.get(), Some(&Some(7)));
        // Second call sees cell already populated and returns false without
        // invoking the closure or overwriting the value.
        let mut called = false;
        assert!(!try_init_non_caching(&cell, &lock, || {
            called = true;
            Some(99)
        }));
        assert!(!called);
        assert_eq!(cell.get(), Some(&Some(7)));
    }

    #[test]
    fn concurrent_precreate_and_authoritative_none_ends_with_some() {
        let state = Arc::new((OnceLock::<Option<u32>>::new(), Mutex::new(())));
        let entered = Arc::new(Barrier::new(2));

        let s_pre = state.clone();
        let b_pre = entered.clone();
        let pre = std::thread::spawn(move || {
            try_init_non_caching(&s_pre.0, &s_pre.1, || {
                // Signal the authoritative caller while holding `make_lock`.
                b_pre.wait();
                std::thread::sleep(std::time::Duration::from_millis(20));
                Some(42)
            })
        });

        entered.wait();
        // Concurrent authoritative caller whose allocation would fail (`None`)
        // must wait on `make_lock` and observe `Some(42)` without running its
        // closure or poisoning `OnceLock` with `Some(None)`.
        let mut auth_ran = false;
        let got = get_or_init_serialized(&state.0, &state.1, || {
            auth_ran = true;
            None
        });
        assert!(pre.join().unwrap());
        assert!(!auth_ran);
        assert_eq!(*got, Some(42));
        assert_eq!(state.0.get(), Some(&Some(42)));
    }
}

/// The `LARP_MIP_PRECREATE` gate on a real device: pre-create installs the
/// texture and `texture()` consumes the pending window; off pre-creates
/// nothing. Fails if the gate, the serialization or the counters break.
#[cfg(test)]
mod precreate_device_tests {
    use super::*;

    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn test_desc() -> [u32; 14] {
        let mut words = [0u32; 14];
        words[0] = 3; // TEXTURE_2D
        words[4] = 64;
        words[6] = 64;
        words[7] = 1 | (1 << 16);
        words[8] = 28; // R8G8B8A8_UNORM
        words[9] = 1;
        words[11] = 1; // linear
        words
    }

    #[test]
    fn precreate_installs_and_texture_consumes_pending() {
        let _serial = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _host = crate::host::host().expect("a D3D12 device");
        larp_core::switch::set_override("LARP_MIP_PRECREATE", Some("1"));
        let h = Hosted::for_test(test_desc()).expect("a test host texture");
        assert!(h.made().is_none());
        let before = PRECREATED_PENDING[0].load(Relaxed);
        assert!(h.try_precreate(), "pre-create installs the texture");
        assert!(h.made().is_some());
        assert_eq!(PRECREATED_PENDING[0].load(Relaxed), before + 1);
        // The authoritative ask consumes the pending pre-create.
        assert!(h.texture(Maker::Drain).is_some());
        assert_eq!(PRECREATED_PENDING[0].load(Relaxed), before);
        // A second pre-create does not re-install or re-count.
        assert!(!h.try_precreate());
        assert_eq!(PRECREATED_PENDING[0].load(Relaxed), before);
        larp_core::switch::set_override("LARP_MIP_PRECREATE", None);
    }

    #[test]
    fn off_path_texture_makes_without_precreate_counters() {
        let _serial = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _host = crate::host::host().expect("a D3D12 device");
        larp_core::switch::set_override("LARP_MIP_PRECREATE", Some("0"));
        let h = Hosted::for_test(test_desc()).expect("a test host texture");
        let live = PRECREATED_LIVE[0].load(Relaxed);
        assert!(h.texture(Maker::Drain).is_some());
        assert_eq!(PRECREATED_LIVE[0].load(Relaxed), live, "off path pre-creates nothing");
        larp_core::switch::set_override("LARP_MIP_PRECREATE", None);
    }
}

#[cfg(test)]
mod ram_cut_tests {
    use super::{ARENA, BOUND, OWN_UPLOAD, bound_in, bound_of, play_bound_of};

    #[test]
    fn the_play_bound_is_off_unless_set_and_only_in_play() {
        assert_eq!(play_bound_of(None), None);
        assert_eq!(play_bound_of(Some("0")), None);
        assert_eq!(play_bound_of(Some("x")), None);
        assert_eq!(play_bound_of(Some("64")), Some(64 << 20));
        assert_eq!(play_bound_of(Some("1")), Some(16 << 20));
        assert_eq!(play_bound_of(Some("9999")), Some(BOUND));
        assert_eq!(bound_in(BOUND, Some(64 << 20), false), BOUND, "the load keeps its bound");
        assert_eq!(bound_in(BOUND, Some(64 << 20), true), 64 << 20);
        assert_eq!(bound_in(32 << 20, Some(64 << 20), true), 32 << 20, "never over the load's");
        assert_eq!(bound_in(BOUND, None, true), BOUND, "off: as before");
    }

    /// LARP-RAM-CUT-1 (D87): the upload bound is the old one unless set;
    /// set, clamped to 16..=256 MiB (must-fail half: a set value is used).
    #[test]
    fn the_upload_bound_is_off_by_default_and_clamped() {
        assert_eq!(bound_of(None), BOUND);
        assert_eq!(bound_of(Some("0")), BOUND);
        assert_eq!(bound_of(Some("x")), BOUND);
        assert_eq!(bound_of(Some("64")), 64 << 20);
        assert_ne!(bound_of(Some("64")), BOUND);
        assert_eq!(bound_of(Some("1")), 16 << 20);
        assert_eq!(bound_of(Some("9999")), BOUND);
        // With no heap switch an own buffer and the arena keep their sizes,
        // and a cut always fits an arena.
        assert!(OWN_UPLOAD <= ARENA);
    }
}

#[cfg(test)]
mod detile_workers_tests {
    use super::{drain_unread_with, texture_worker_count};

    #[test]
    fn detile_workers_drain_visits_every_waiting_item_and_counts_workers() {
        assert_eq!(texture_worker_count(1), 1);
        assert_eq!(texture_worker_count(7), 1);
        assert_eq!(texture_worker_count(8), 2);
        assert_eq!(texture_worker_count(16), 3);
        assert_eq!(texture_worker_count(24), 4);
        assert_eq!(texture_worker_count(128), 4);
        // Every waiting item is read once by the tail pass or visited by the head pass; a
        // reader in progress (not waiting) is visited in the head pass (the drain waits there).
        for mask in 0u32..(1 << 8) {
            let items: Vec<(usize, bool)> = (0..8).map(|i| (i, mask & (1 << i) != 0)).collect();
            let seen: Vec<std::cell::Cell<u32>> = (0..8).map(|_| std::cell::Cell::new(0)).collect();
            let done: Vec<std::cell::Cell<bool>> = (0..8).map(|_| std::cell::Cell::new(false)).collect();
            drain_unread_with(&items, |&(i, waiting)| waiting && !done[i].get(), |&(i, _)| {
                seen[i].set(seen[i].get() + 1);
                done[i].set(true);
            });
            for (i, waiting) in &items {
                assert!(seen[*i].get() >= 1, "item {i} (waiting {waiting}) never visited, mask {mask:08b}");
            }
        }
        // Must fail: a drain that took the tail pass alone leaves a reader in progress unvisited
        // (its wait is the drain's guarantee that every upload has its bytes).
        let items = [(0usize, false), (1usize, true)];
        let mut seen = [0u32; 2];
        for &(i, waiting) in items.iter().rev() {
            if waiting {
                seen[i] += 1;
            }
        }
        assert_eq!(seen[0], 0, "the tail pass alone leaves the reader in progress unwaited");
    }
}
