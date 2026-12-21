//! The frame without the interface, and the interface alone, for Streamline's DLSS-G (upstream #136,
//! 1498da69, Logan1h, moistman7, gamerzjet, vanya890, GPL-3.0-or-later): `LARP_SL_HUDLESS`, off.
//!
//! Streamline's DLSS-G was given the back buffer with the interface drawn in, so it moved the
//! interface along with the scene in the frames it generates (minimap, prompts and text smear when
//! the camera turns). With the switch the title's picture before its interface is drawn a second
//! time, as the window's picture is, into a texture of ours and tagged as the HUD-less colour; where
//! the interface is a plane of its own it is drawn alone too and tagged (`LARP_SL_UI=0` leaves that
//! out), and after a few such presents DLSS-G is asked to lay it over what it generates.
//!
//! The textures are used in turn and only again once the graphics queue's fence behind the present
//! that read them is reached; a present never waits for one: with none free it has no tag.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::buffers;

/// `LARP_SL_HUDLESS`: the module comment. Off unless set to an on word; nothing is captured, drawn
/// or tagged then, and the options DLSS-G is given are as before.
pub(crate) fn tags_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_SL_HUDLESS"))
}

/// A removed device's fence reads all bits set: no value reached.
fn fence_device_removed(completed: u64) -> bool {
    completed == u64::MAX
}

fn fence_reached(completed: u64, target: u64) -> bool {
    !fence_device_removed(completed) && completed >= target
}

const QUARANTINED: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotAction {
    Reuse(usize),
    Grow,
    Unavailable,
}

fn max_ring_len(buffers: u32) -> usize {
    (buffers as usize).saturating_add(8).max(ring_len(buffers))
}

fn slot_is_busy(
    graphics_busy: u64,
    present_busy: u64,
    graphics_completed: u64,
    present_completed: Option<u64>,
) -> bool {
    if graphics_busy == QUARANTINED || present_busy == QUARANTINED {
        return true;
    }
    if graphics_busy > graphics_completed {
        return true;
    }
    present_busy > 0 && !present_completed.is_some_and(|p| fence_reached(p, present_busy))
}

#[cfg(test)]
fn select_or_grow_slot(
    busy_until: &[(u64, u64)],
    next: usize,
    graphics_completed: u64,
    present_completed: Option<u64>,
    max_len: usize,
) -> SlotAction {
    select_or_grow_slot_by(
        busy_until.len(),
        next,
        graphics_completed,
        present_completed,
        max_len,
        |idx| busy_until[idx],
    )
}

/// Selects a completed slot without copying the ring's fence values into a
/// temporary allocation. At capacity, a busy ring is unavailable: the
/// present path must skip capture rather than wait for GPU work.
fn select_or_grow_slot_by(
    len: usize,
    next: usize,
    graphics_completed: u64,
    present_completed: Option<u64>,
    max_len: usize,
    mut busy_at: impl FnMut(usize) -> (u64, u64),
) -> SlotAction {
    for offset in 0..len {
        let idx = (next + offset) % len;
        let (gfx, pres) = busy_at(idx);
        if !slot_is_busy(gfx, pres, graphics_completed, present_completed) {
            return SlotAction::Reuse(idx);
        }
    }
    if len < max_len {
        SlotAction::Grow
    } else {
        SlotAction::Unavailable
    }
}

struct RingSlot<T> {
    texture: T,
    busy_until: u64,
    present_busy_until: u64,
}

/// The frames without the interface, drawn as the window's picture is (the
/// same planes pass: exposure, letterboxing), in textures of ours at rest in
/// `NON_PIXEL_SHADER_RESOURCE` (`kBufferTypeHUDLessColor`).
struct HudlessState<T> {
    /// Textures used in turn, gated by GPU fence completion so none is
    /// redrawn while a queued present can still read it.
    ring: Vec<RingSlot<T>>,
    /// Their size and format (`DXGI_FORMAT`).
    size: [u32; 2],
    format: i32,
    /// The next of `ring` to probe.
    next: usize,
    /// Textures and capture sources of an earlier size/format or draw, kept
    /// until both `graphics_completed >= busy_until` and any `present_busy_until`
    /// is reached on the dedicated present queue.
    retired: Vec<(T, u64, u64)>,
    /// Capture sources used for the pending present, moved to `retired` once
    /// the present's fence signal succeeds (or `quarantined_sources` if it fails).
    pending_sources: Vec<T>,
    /// Capture sources whose fence signal failed; held until a recovery signal
    /// succeeds and completes.
    quarantined_sources: Vec<T>,
    /// Fence signalled on `GRAPHICS` after each present that consumes a slot.
    fence: Option<ID3D12Fence>,
    signalled: u64,
    pending_slot: Option<usize>,
    needs_recovery_signal: bool,
    device_removed: bool,
    /// Signalled fence generation; bumped whenever `ring` is rebuilt so an
    /// in-flight `after_present` never updates a newly rebuilt ring slot.
    generation: u64,
    /// The texture drawn for the present about to be made, with its size.
    drawn: Option<(T, [u32; 2])>,
    /// Where `drawn` came from (the frame without the interface only).
    kind: Option<Bare>,
}

type Hudless = HudlessState<ID3D12Resource>;

impl<T: Clone> HudlessState<T> {
    const fn new() -> Self {
        HudlessState {
            ring: Vec::new(),
            size: [0, 0],
            format: 0,
            next: 0,
            retired: Vec::new(),
            pending_sources: Vec::new(),
            quarantined_sources: Vec::new(),
            fence: None,
            signalled: 0,
            pending_slot: None,
            needs_recovery_signal: false,
            device_removed: false,
            generation: 0,
            drawn: None,
            kind: None,
        }
    }

    fn check_completed_value(&mut self, val: u64) -> Option<u64> {
        if self.device_removed {
            return None;
        }
        if val == u64::MAX {
            self.device_removed = true;
            return None;
        }
        Some(val)
    }

    /// Removes retired textures whose GPU fences have completed (never on device
    /// removal) and returns them so callers can drop COM resources outside the lock.
    fn age_retired_at(&mut self, completed: u64, present_completed: Option<u64>) -> Vec<T> {
        if self.check_completed_value(completed).is_none() {
            return Vec::new();
        }
        if present_completed.is_some_and(fence_device_removed) {
            self.device_removed = true;
            return Vec::new();
        }
        let mut dropped = Vec::new();
        let entries = std::mem::take(&mut self.retired);
        for entry in entries {
            if slot_is_busy(entry.1, entry.2, completed, present_completed) {
                self.retired.push(entry);
            } else {
                dropped.push(entry.0);
            }
        }
        dropped
    }

    fn prepare_signal_state(&mut self, completed: u64) -> Option<(u64, Option<usize>, u64)> {
        self.check_completed_value(completed)?;
        if self.pending_slot.is_none() && !self.needs_recovery_signal {
            return None;
        }
        let idx = self.pending_slot.take();
        let val = self.signalled.saturating_add(1);
        self.signalled = val;
        // Mark the slot and pending sources quarantined immediately under the lock so
        // any concurrent Rebuild between prepare and finish keeps them alive in retired.
        if let Some(i) = idx
            && i < self.ring.len()
        {
            self.ring[i].busy_until = QUARANTINED;
            self.ring[i].present_busy_until = QUARANTINED;
        }
        self.quarantined_sources.extend(self.pending_sources.drain(..));
        Some((self.generation, idx, val))
    }

    fn finish_signal(
        &mut self,
        generation: u64,
        idx: Option<usize>,
        val: u64,
        present_val: u64,
        ok: bool,
    ) {
        if ok {
            self.needs_recovery_signal = false;
            if self.generation == generation
                && let Some(i) = idx
                && i < self.ring.len()
            {
                self.ring[i].busy_until = val;
                self.ring[i].present_busy_until = present_val;
            }
            for slot in &mut self.ring {
                if slot.busy_until == QUARANTINED || slot.present_busy_until == QUARANTINED {
                    slot.busy_until = val;
                    slot.present_busy_until = present_val;
                }
            }
            for (_, gfx_busy, pres_busy) in &mut self.retired {
                if *gfx_busy == QUARANTINED || *pres_busy == QUARANTINED {
                    *gfx_busy = val;
                    *pres_busy = present_val;
                }
            }
            self.retired.extend(self.quarantined_sources.drain(..).map(|r| (r, val, present_val)));
        } else {
            self.needs_recovery_signal = true;
            if self.generation == generation
                && let Some(i) = idx
                && i < self.ring.len()
            {
                self.ring[i].busy_until = QUARANTINED;
                self.ring[i].present_busy_until = if present_val > 0 { QUARANTINED } else { 0 };
            }
        }
    }

    fn claim_slot(&mut self, idx: usize) -> T {
        self.next = (idx + 1) % self.ring.len();
        self.pending_slot = Some(idx);
        self.ring[idx].texture.clone()
    }
}

impl Hudless {
    fn create_ring_texture(
        host: &crate::host::Host,
        size: [u32; 2],
        format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
        what: &str,
    ) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        let ok = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                None,
                &mut made,
            )
        };
        ok.ok().and(made).or_else(|| {
            tracing::warn!("Streamline: no texture for {what}");
            None
        })
    }
}

fn query_fence_values(fence: Option<&ID3D12Fence>) -> (u64, Option<u64>) {
    // SAFETY: plain fence queries on live host / Streamline fence objects.
    let completed = fence.map_or(0, |f| unsafe { f.GetCompletedValue() });
    // Streamline's swap chain presents on the graphics queue here (upstream's
    // `LARP_SL_PRESENT_QUEUE` is not in this tree): no fence of a present queue.
    (completed, None)
}

fn clear_and_age_unlocked(mutex: &Mutex<Hudless>) {
    let (old_drawn, fence_snap) = {
        let mut held = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let old_drawn = held.drawn.take();
        held.kind = None;
        let snap = (!held.device_removed && !held.retired.is_empty()).then(|| held.fence.clone());
        (old_drawn, snap)
    };
    drop(old_drawn);
    let Some(fence_opt) = fence_snap else { return };
    let (completed, present_completed) = query_fence_values(fence_opt.as_ref());
    let dropped = {
        let mut held = mutex.lock().unwrap_or_else(|e| e.into_inner());
        held.age_retired_at(completed, present_completed)
    };
    drop(dropped);
}

fn ensure_fence_unlocked(mutex: &Mutex<Hudless>, host: &crate::host::Host) -> Option<ID3D12Fence> {
    {
        let held = mutex.lock().unwrap_or_else(|e| e.into_inner());
        if held.device_removed {
            return None;
        }
        if let Some(f) = &held.fence {
            return Some(f.clone());
        }
    }
    // SAFETY: plain fence creation on live host device (outside ring lock).
    let created = match unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!("Streamline: could not create HUD-less ring fence ({e})");
            return None;
        }
    };
    let mut unused: Option<ID3D12Fence> = None;
    let chosen = {
        let mut held = mutex.lock().unwrap_or_else(|e| e.into_inner());
        if held.device_removed {
            unused = Some(created);
            None
        } else if let Some(existing) = &held.fence {
            unused = Some(created);
            Some(existing.clone())
        } else {
            held.fence = Some(created.clone());
            Some(created)
        }
    };
    drop(unused);
    chosen
}

/// Acquires the next completed (or newly grown) texture from `mutex` of `size`
/// and `format`, keeping all D3D12 host calls, fence queries, and COM drops
/// outside `mutex`.
fn acquire_ring_texture(
    mutex: &Mutex<Hudless>,
    host: &crate::host::Host,
    size: [u32; 2],
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    what: &str,
) -> Option<ID3D12Resource> {
    enum RingPlan {
        Reuse(ID3D12Resource),
        Rebuild(usize),
        Grow,
        Unavailable,
    }

    let fence = ensure_fence_unlocked(mutex, host)?;
    let (completed, present_completed) = query_fence_values(Some(&fence));
    let (plan, old_drawn, dropped) = {
        let mut held = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let old_drawn = held.drawn.take();
        held.kind = None;
        let dropped = held.age_retired_at(completed, present_completed);
        let plan = if held.check_completed_value(completed).is_none() {
            RingPlan::Unavailable
        } else if present_completed.is_some_and(fence_device_removed) {
            held.device_removed = true;
            RingPlan::Unavailable
        } else {
            let bufs = buffers();
            if held.size != size || held.format != format.0 || held.ring.is_empty() {
                RingPlan::Rebuild(ring_len(bufs))
            } else {
                let action = select_or_grow_slot_by(
                    held.ring.len(),
                    held.next,
                    completed,
                    present_completed,
                    max_ring_len(bufs),
                    |idx| {
                        let slot = &held.ring[idx];
                        (slot.busy_until, slot.present_busy_until)
                    },
                );
                match action {
                    SlotAction::Reuse(i) => RingPlan::Reuse(held.claim_slot(i)),
                    SlotAction::Grow => RingPlan::Grow,
                    SlotAction::Unavailable => RingPlan::Unavailable,
                }
            }
        };
        (plan, old_drawn, dropped)
    };
    drop(old_drawn);
    drop(dropped);

    match plan {
        RingPlan::Reuse(tex) => return Some(tex),
        RingPlan::Unavailable => return None,
        RingPlan::Rebuild(count) => {
            let mut created = Vec::with_capacity(count);
            for _ in 0..count {
                let Some(t) = Hudless::create_ring_texture(host, size, format, what) else {
                    drop(created);
                    return None;
                };
                created.push(t);
            }
            let (tex, discarded) = {
                let mut held = mutex.lock().unwrap_or_else(|e| e.into_inner());
                if held.device_removed {
                    (None, created)
                } else if held.size != size || held.format != format.0 || held.ring.is_empty() {
                    let old: Vec<_> = held
                        .ring
                        .drain(..)
                        .map(|s| (s.texture, s.busy_until, s.present_busy_until))
                        .collect();
                    held.retired.extend(old);
                    held.pending_slot = None;
                    held.generation = held.generation.saturating_add(1);
                    for t in created {
                        held.ring.push(RingSlot {
                            texture: t,
                            busy_until: 0,
                            present_busy_until: 0,
                        });
                    }
                    held.size = size;
                    held.format = format.0;
                    held.next = 0;
                    let tex = if held.ring.is_empty() { None } else { Some(held.claim_slot(0)) };
                    (tex, Vec::new())
                } else {
                    // Another thread already rebuilt to matching size/format; try reusing its free slot.
                    let action = select_or_grow_slot_by(
                        held.ring.len(),
                        held.next,
                        completed,
                        present_completed,
                        max_ring_len(buffers()),
                        |idx| {
                            let slot = &held.ring[idx];
                            (slot.busy_until, slot.present_busy_until)
                        },
                    );
                    let tex = match action {
                        SlotAction::Reuse(i) if held.pending_slot != Some(i) => {
                            Some(held.claim_slot(i))
                        }
                        _ => None,
                    };
                    (tex, created)
                }
            };
            drop(discarded);
            return tex;
        }
        RingPlan::Grow => {
            let t = Hudless::create_ring_texture(host, size, format, what)?;
            let mut discarded = None;
            let tex = {
                let mut held = mutex.lock().unwrap_or_else(|e| e.into_inner());
                let max_len = max_ring_len(buffers());
                if !held.device_removed
                    && held.size == size
                    && held.format == format.0
                    && held.ring.len() < max_len
                {
                    held.ring.push(RingSlot {
                        texture: t,
                        busy_until: 0,
                        present_busy_until: 0,
                    });
                    let i = held.ring.len() - 1;
                    Some(held.claim_slot(i))
                } else {
                    discarded = Some(t);
                    None
                }
            };
            drop(discarded);
            return tex;
        }
    }
}

pub(super) static HUDLESS: Mutex<Hudless> = Mutex::new(Hudless::new());

/// The interface alone, premultiplied by its alpha (0 where
/// there is none), drawn as the window's picture draws it over the frame
/// without it, for DLSS-G's `kBufferTypeUIColorAndAlpha`: with both tagged,
/// DLSS-G generates the frame without the interface and lays the interface
/// over it again (user interface recomposition), so the interface is not
/// warped along the scene's motion in the generated frames.
pub(super) static UI: Mutex<Hudless> = Mutex::new(Hudless::new());

/// Where the title's picture stands for [`draw_hudless`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scene {
    /// The interface is drawn into it (one plane): no use without a capture.
    WithInterface,
    /// The interface is a plane of its own and the picture is readable by
    /// pixel shaders: drawn through the planes pass.
    Readable,
    /// The interface is a plane of its own and the picture is copied whole
    /// to the window (its size and format, no exposure or letterboxing),
    /// at rest as a copy's source: copied as it is.
    Whole,
}

/// Records on `list` the frame without the interface into our texture of
/// the window's `size` and format `out`, drawn as the window's picture is:
/// from `copy` (the title's picture before its interface composite,
/// `crate::hudless`, a copy's destination at rest) through the planes pass,
/// else from `scene` (the title's picture, `scene_format`) as [`Scene`] says.
/// Nothing without either. Streamline compares it with the back buffer to
/// tell the interface, so both must be drawn alike.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_hudless(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    out: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    scene: &ID3D12Resource,
    scene_format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    scene_kind: Scene,
    copy: Option<ID3D12Resource>,
) {
    clear_and_age_unlocked(&HUDLESS);
    // `LARP_FG_HUDLESS=0` leaves it out, as for larp's own frame generation.
    if !tags_wanted() || !crate::hudless::wanted() {
        return;
    }
    record_hudless(host, list, size, out, scene, scene_format, scene_kind, copy);
}

#[allow(clippy::too_many_arguments)]
fn record_hudless(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    out: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    scene: &ID3D12Resource,
    scene_format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    scene_kind: Scene,
    copy: Option<ID3D12Resource>,
) {
    let Some(bare) = bare_from(copy.is_some(), scene_kind) else { return };
    let Some(target) = acquire_ring_texture(&HUDLESS, host, size, out, "the frame without the interface") else { return };
    let t = crate::host::transition;
    let copy_source = if bare == Bare::Copy { copy.clone() } else { None };
    // SAFETY: an open list of ours; our texture at rest; the copy at rest as
    // a copy's destination, or the scene in the state `scene_kind` says.
    let drawn = unsafe {
        match bare {
            Bare::Copy | Bare::Scene => {
                let source = match bare {
                    Bare::Copy => copy_source.clone().expect("a copy"),
                    _ => scene.clone(),
                };
                // On the stack: the source's barrier is used only for the
                // copy (`transition` borrows, so an unused one costs nothing).
                let n = if bare == Bare::Copy { 2 } else { 1 };
                let before = [
                    t(&target, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    t(&source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                ];
                list.ResourceBarrier(&before[..n]);
                let drawn = crate::planes::record(host, list, &target, size, out, &source, scene_format, false);
                let after = [
                    t(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    t(&source, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                ];
                list.ResourceBarrier(&after[..n]);
                drawn
            }
            Bare::Whole => {
                // As the window's picture is made: the same copy, which
                // needs the window's size and a format of its family
                // ("copied whole" in `crate::host` means both). A copy that
                // does not fit does nothing, and the texture would hold an
                // earlier frame: then none is tagged.
                let d = scene.GetDesc();
                let fits = d.Width == u64::from(size[0]) && d.Height == size[1] && crate::host::swap_format(d.Format) == Some(out);
                debug_assert!(fits, "a whole-copied picture of {}x{} format {} for a window of {size:?} format {}", d.Width, d.Height, d.Format.0, out.0);
                if fits {
                    list.ResourceBarrier(&[t(&target, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    list.CopyResource(&target, scene);
                    list.ResourceBarrier(&[t(&target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                } else {
                    static SAID: AtomicBool = AtomicBool::new(false);
                    if !SAID.swap(true, Relaxed) {
                        tracing::warn!(picture = ?(d.Width, d.Height, d.Format.0), window = ?(size, out.0), "Streamline: the whole-copied picture does not fit the window; no frame without the interface tagged (said once)");
                    }
                }
                fits
            }
        }
    };
    #[cfg(feature = "diagnostics")]
    if drawn {
        tracing::trace!(?bare, ?size, format = out.0, "Streamline HUD-less input recorded");
    }
    let prev_drawn = {
        let mut held = HUDLESS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(source) = copy_source {
            held.pending_sources.push(source);
        }
        if drawn {
            if held.kind != Some(bare) {
                tracing::info!(?bare, ?size, format = out.0, "Streamline: HUD-less source kind");
            }
            held.kind = Some(bare);
            held.drawn.replace((target, size))
        } else {
            None
        }
    };
    drop(prev_drawn);
}

/// The format of the interface's texture for DLSS-G
/// ([`UI`]). Its alpha needs more than R10G10B10A2's 2 bits and DLSS-G takes
/// no FP16, so 8 bits a channel, holding the colours the window's picture is
/// made of (HDR10's PQ codes under HDR), as #1971 found.
const UI_FORMAT: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT =
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

/// Draws the interface alone for DLSS-G ([`UI`]) after
/// [`draw_hudless`], with `draw` (the interface planes drawn as over the
/// window's picture, into the target and format it is given; false if
/// none was drawn). Only where the frame without the interface was drawn
/// from the title's picture with the interface in planes of its own (not
/// a capture, whose interface the title drew into the picture), and not
/// while a panel of the layer's own is shown (`overlay`: drawn into the
/// back buffer alone, it would be in neither texture and missing from the
/// generated frames). `LARP_SL_UI=0` leaves it out.
pub(crate) fn draw_ui(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    overlay: bool,
    draw: impl FnOnce(&ID3D12Resource, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool,
) {
    clear_and_age_unlocked(&UI);
    if overlay || !tags_wanted() || !ui_wanted() {
        return;
    }
    let bare = {
        let hudless = HUDLESS.lock().unwrap_or_else(|e| e.into_inner());
        hudless.drawn.as_ref().filter(|(_, s)| *s == size).and(hudless.kind)
    };
    if !matches!(bare, Some(Bare::Scene | Bare::Whole)) {
        return;
    }
    let Some(target) = acquire_ring_texture(&UI, host, size, UI_FORMAT, "the interface alone") else { return };
    let t = crate::host::transition;
    let rtv = host.rtv(0, Some(&target), None);
    // SAFETY: an open list of ours; our texture at rest.
    unsafe {
        list.ResourceBarrier(&[t(&target, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        list.ClearRenderTargetView(rtv, &[0.0; 4], None);
    }
    let drawn = draw(&target, UI_FORMAT);
    // SAFETY: as above.
    unsafe {
        list.ResourceBarrier(&[t(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
    }
    if drawn {
        let prev_drawn = UI.lock().unwrap_or_else(|e| e.into_inner()).drawn.replace((target, size));
        drop(prev_drawn);
    }
}

/// An off word in `LARP_SL_UI` leaves the interface alone out ([`draw_ui`]);
/// unset or empty, it is drawn. Read once, not at each present.
fn ui_wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| larp_core::switch::asked("LARP_SL_UI").unwrap_or(true))
}

/// The interface alone drawn for the present about to be made, once.
pub(super) fn take_ui() -> Option<(ID3D12Resource, [u32; 2])> {
    UI.lock().unwrap_or_else(|e| e.into_inner()).drawn.take()
}

/// Initial HUD-less ring capacity for a swap chain with the given back-buffer count.
/// Reuse is governed by the graphics and (when enabled) present fences, not
/// by a fixed number of presents. The ring may grow while slots are busy; at
/// its cap, capture is skipped instead of blocking the present thread.
fn ring_len(buffers: u32) -> usize {
    buffers as usize + 1
}

#[cfg(test)]
#[test]
fn hudless_ring_starts_with_one_spare_slot() {
    for buffers in 2..=8u32 {
        assert_eq!(ring_len(buffers), buffers as usize + 1);
    }
}

/// Where the frame without the interface comes from ([`draw_hudless`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bare {
    /// The capture of the title's picture before its interface composite.
    Copy,
    /// The title's picture itself, through the planes pass.
    Scene,
    /// The title's picture itself, copied whole.
    Whole,
}

/// The capture when there is one (`copy`), else the scene when it has no
/// interface drawn in, else nothing.
fn bare_from(copy: bool, scene: Scene) -> Option<Bare> {
    match (copy, scene) {
        (true, _) => Some(Bare::Copy),
        (false, Scene::Readable) => Some(Bare::Scene),
        (false, Scene::Whole) => Some(Bare::Whole),
        (false, Scene::WithInterface) => None,
    }
}

#[cfg(test)]
#[test]
fn the_frame_without_the_interface_is_the_capture_then_the_scene() {
    assert_eq!(bare_from(true, Scene::WithInterface), Some(Bare::Copy));
    assert_eq!(bare_from(true, Scene::Readable), Some(Bare::Copy));
    assert_eq!(bare_from(true, Scene::Whole), Some(Bare::Copy));
    assert_eq!(bare_from(false, Scene::Readable), Some(Bare::Scene));
    // Several planes copied whole (a native ultrawide): the scene, copied.
    assert_eq!(bare_from(false, Scene::Whole), Some(Bare::Whole));
    // The interface drawn into the scene and no capture: no tag, not the scene.
    assert_eq!(bare_from(false, Scene::WithInterface), None);
}

#[cfg(test)]
#[test]
fn hudless_ring_grows_or_skips_until_both_fences_complete() {
    let busy = [(10, 20), (11, 0), (12, 0), (13, 0)];

    assert_eq!(select_or_grow_slot(&busy, 0, 9, None, 8), SlotAction::Grow);
    assert_eq!(
        select_or_grow_slot(&busy, 0, 10, Some(19), 4),
        SlotAction::Unavailable
    );
    assert_eq!(
        select_or_grow_slot(&busy, 0, 9, Some(20), 4),
        SlotAction::Unavailable
    );
    assert_eq!(
        select_or_grow_slot(&busy, 0, 10, Some(20), 4),
        SlotAction::Reuse(0)
    );

    let quarantined = [(QUARANTINED, 0), (10, 0), (QUARANTINED, 0)];
    assert_eq!(
        select_or_grow_slot(&quarantined, 0, 9, None, 3),
        SlotAction::Unavailable
    );
}

#[cfg(test)]
#[test]
fn hudless_capture_source_stays_alive_across_pool_replacement_until_fence_completes() {
    use std::sync::Arc;
    let mut state: HudlessState<Arc<&'static str>> = HudlessState::new();
    let pool_tex = Arc::new("pool_v1");
    let src = Arc::new("capture_src_v1");
    state.ring.push(RingSlot {
        texture: Arc::clone(&pool_tex),
        busy_until: 0,
        present_busy_until: 0,
    });
    state.size = [1920, 1080];
    state.format = 28;
    let _ = state.claim_slot(0);
    state.pending_sources.push(Arc::clone(&src));

    // Signal succeeds before completion; source moves to retired under fence 1.
    let (ring_gen, idx, val) = state.prepare_signal_state(0).expect("pending signal");
    state.finish_signal(ring_gen, idx, val, 0, true);
    assert_eq!(val, 1);

    // Simulate capture pool replacement dropping the original producer reference.
    drop(pool_tex);
    let weak_src = Arc::downgrade(&src);
    drop(src);
    assert!(weak_src.upgrade().is_some(), "source must stay alive while fence 1 is pending");

    // Still pending at completed=0 (even without a new frame token).
    state.age_retired_at(0, None);
    assert!(weak_src.upgrade().is_some());

    // Fence completes -> source is returned to caller for unlocked drop.
    let dropped = state.age_retired_at(1, None);
    assert_eq!(dropped.len(), 1);
    drop(dropped);
    assert!(weak_src.upgrade().is_none(), "source must drop once fence 1 completes");
}

#[cfg(test)]
#[test]
fn hudless_quarantines_failed_signals_and_recovers_all_slots_when_queue_recovers() {
    use std::sync::Arc;
    let mut state: HudlessState<Arc<u32>> = HudlessState::new();
    for i in 0..12u32 {
        state.ring.push(RingSlot { texture: Arc::new(i), busy_until: 0, present_busy_until: 0 });
    }
    let src = Arc::new(99);
    let weak_src = Arc::downgrade(&src);

    // Fill all 12 slots with failed signals.
    for slot in 0..12 {
        let busy: Vec<(u64, u64)> =
            state.ring.iter().map(|s| (s.busy_until, s.present_busy_until)).collect();
        assert_eq!(
            select_or_grow_slot(&busy, state.next, 0, None, 12),
            SlotAction::Reuse(slot)
        );
        let _ = state.claim_slot(slot);
        if slot == 0 {
            state.pending_sources.push(Arc::clone(&src));
        }
        let (ring_gen, idx, val) = state.prepare_signal_state(0).expect("pending");
        state.finish_signal(ring_gen, idx, val, 0, false);
        assert_eq!(state.ring[slot].busy_until, QUARANTINED);
    }
    drop(src);
    assert!(weak_src.upgrade().is_some(), "quarantined source must stay alive");

    // Next draw sees Unavailable (no 5s stall) and no new pending_slot.
    let busy: Vec<(u64, u64)> =
        state.ring.iter().map(|s| (s.busy_until, s.present_busy_until)).collect();
    assert_eq!(select_or_grow_slot(&busy, state.next, 0, None, 12), SlotAction::Unavailable);

    // after_present still schedules a recovery signal when needs_recovery_signal is set.
    let (ring_gen, idx, val) = state.prepare_signal_state(0).expect("recovery signal");
    assert_eq!(idx, None);
    assert_eq!(val, 13);
    state.finish_signal(ring_gen, idx, val, 0, true);
    assert!(!state.needs_recovery_signal);
    assert!(state.ring.iter().all(|s| s.busy_until == 13));

    // Once recovery fence 13 completes, all 12 slots and quarantined source are returned.
    let dropped = state.age_retired_at(13, None);
    assert_eq!(dropped.len(), 1);
    drop(dropped);
    assert!(weak_src.upgrade().is_none());
    let busy: Vec<(u64, u64)> =
        state.ring.iter().map(|s| (s.busy_until, s.present_busy_until)).collect();
    assert_eq!(select_or_grow_slot(&busy, state.next, 13, None, 12), SlotAction::Reuse(0));
}

#[cfg(test)]
#[test]
fn hudless_device_removal_stops_reuse_and_retains_retired_resources() {
    use std::sync::Arc;
    let mut state: HudlessState<Arc<u32>> = HudlessState::new();
    let tex = Arc::new(7);
    let weak_tex = Arc::downgrade(&tex);
    state.retired.push((tex, 1, 0));

    // u64::MAX indicates D3D12 device removal: must NOT drop retired resources.
    assert!(state.age_retired_at(u64::MAX, None).is_empty());
    assert!(state.device_removed);
    assert!(weak_tex.upgrade().is_some());
    assert!(state.prepare_signal_state(u64::MAX).is_none());
    assert!(state.prepare_signal_state(1).is_none());
}

#[cfg(test)]
#[test]
fn dedicated_present_queue_holds_slot_and_sources_until_present_fence_completes() {
    use std::sync::Arc;
    let mut state: HudlessState<Arc<&'static str>> = HudlessState::new();
    let ring_tex = Arc::new("ring_tex");
    let src = Arc::new("capture_src");
    let weak_tex = Arc::downgrade(&ring_tex);
    let weak_src = Arc::downgrade(&src);
    state.ring.push(RingSlot { texture: ring_tex, busy_until: 0, present_busy_until: 0 });
    let _ = state.claim_slot(0);
    state.pending_sources.push(src);

    let (ring_gen, idx, gfx_val) = state.prepare_signal_state(0).expect("pending");
    let pres_val = 42u64;
    state.finish_signal(ring_gen, idx, gfx_val, pres_val, true);
    assert_eq!(state.ring[0].busy_until, gfx_val);
    assert_eq!(state.ring[0].present_busy_until, pres_val);

    // Retire the ring slot (simulating resize) so both texture and capture source live in retired.
    let old: Vec<_> =
        state.ring.drain(..).map(|s| (s.texture, s.busy_until, s.present_busy_until)).collect();
    state.retired.extend(old);

    // Graphics fence completes (`gfx_val`), but present fence is still pending (`pres_val - 1`):
    // slot and capture source must stay retained.
    let busy = [(gfx_val, pres_val)];
    assert_eq!(
        select_or_grow_slot(&busy, 0, gfx_val, Some(pres_val - 1), 1),
        SlotAction::Unavailable
    );
    let pending_drop = state.age_retired_at(gfx_val, Some(pres_val - 1));
    assert!(pending_drop.is_empty());
    assert!(weak_tex.upgrade().is_some());
    assert!(weak_src.upgrade().is_some());

    // Device removal on present fence (`u64::MAX`) must retain everything and refuse reuse.
    assert_eq!(
        select_or_grow_slot(&busy, 0, gfx_val, Some(u64::MAX), 1),
        SlotAction::Unavailable
    );
    let mut removed_state: HudlessState<Arc<&'static str>> = HudlessState::new();
    let kept = Arc::new("kept_on_removal");
    let weak_kept = Arc::downgrade(&kept);
    removed_state.retired.push((kept, gfx_val, pres_val));
    assert!(removed_state.age_retired_at(gfx_val, Some(u64::MAX)).is_empty());
    assert!(removed_state.device_removed);
    assert!(weak_kept.upgrade().is_some());

    // Present fence completes (`pres_val`): slot is reusable and retired texture + source are returned for unlocked drop.
    assert_eq!(
        select_or_grow_slot(&busy, 0, gfx_val, Some(pres_val), 1),
        SlotAction::Reuse(0)
    );
    let released = state.age_retired_at(gfx_val, Some(pres_val));
    assert_eq!(released.len(), 2);
    assert!(weak_tex.upgrade().is_some(), "COM/resource drop must happen outside age_retired_at");
    drop(released);
    assert!(weak_tex.upgrade().is_none());
    assert!(weak_src.upgrade().is_none());
}

#[cfg(test)]
#[test]
fn prepare_signal_state_monotonically_advances_and_survives_rebuild_before_finish() {
    use std::sync::Arc;
    let mut state: HudlessState<Arc<&'static str>> = HudlessState::new();
    let old_tex = Arc::new("old_ring_tex");
    let weak_old = Arc::downgrade(&old_tex);
    state.ring.push(RingSlot { texture: old_tex, busy_until: 0, present_busy_until: 0 });
    let _ = state.claim_slot(0);

    // Simulate `after_present` preparing signal 1 before a concurrent Rebuild occurs.
    let (gen1, idx1, val1) = state.prepare_signal_state(0).expect("first signal");
    assert_eq!((gen1, idx1, val1), (0, Some(0), 1));
    assert_eq!(state.ring[0].busy_until, QUARANTINED);

    // Concurrent Rebuild moves old ring to retired, bumps generation, installs new ring.
    let old: Vec<_> =
        state.ring.drain(..).map(|s| (s.texture, s.busy_until, s.present_busy_until)).collect();
    state.retired.extend(old);
    state.generation += 1;
    let new_tex = Arc::new("new_ring_tex");
    state.ring.push(RingSlot { texture: new_tex, busy_until: 0, present_busy_until: 0 });

    // Even if `age_retired_at(100, None)` runs before `finish_signal`, old_tex stays alive.
    assert!(state.age_retired_at(100, None).is_empty());
    assert!(weak_old.upgrade().is_some());

    // `finish_signal` for old generation updates retired entry to `val1` without touching new ring[0].
    state.finish_signal(gen1, idx1, val1, 0, true);
    assert_eq!(state.ring[0].busy_until, 0);
    assert_eq!(state.retired[0].1, val1);

    // Once `val1` completes, old_tex is returned for unlocked drop.
    let dropped = state.age_retired_at(val1, None);
    assert_eq!(dropped.len(), 1);
    drop(dropped);
    assert!(weak_old.upgrade().is_none());

    // Concurrent recovery calls get strictly increasing fence values.
    state.needs_recovery_signal = true;
    let (_, _, val2) = state.prepare_signal_state(val1).expect("recovery 2");
    state.needs_recovery_signal = true;
    let (_, _, val3) = state.prepare_signal_state(val1).expect("recovery 3");
    assert_eq!((val2, val3), (2, 3));
}

/// The frame without the interface drawn for the present about to be made,
/// once, with its size.
pub(super) fn take_hudless() -> Option<(ID3D12Resource, [u32; 2])> {
    HUDLESS.lock().unwrap_or_else(|e| e.into_inner()).drawn.take()
}

/// The format of the interface alone (`DXGI_FORMAT`), 0
/// before the first is drawn: `ui_buffer_format` for `slDLSSGSetOptions`.
pub(super) fn ui_format() -> u32 {
    let held = UI.lock().unwrap_or_else(|e| e.into_inner());
    if held.ring.is_empty() { 0 } else { held.format as u32 }
}

/// Presents in a row with the interface tagged before DLSS-G is asked to
/// lay it over the generated frames again.
pub(super) const RECOMPOSE_AFTER: u32 = 8;

/// Whether user interface recomposition is to be on, given the presents in
/// a row the interface was tagged at (`run`, this one counted) and whether
/// it is on: on after [`RECOMPOSE_AFTER`], kept while the run goes on, off
/// at once when it breaks.
pub(super) fn wants_recomposition(run: u32, on: bool) -> bool {
    run > 0 && (on || run >= RECOMPOSE_AFTER)
}

#[cfg(test)]
#[test]
fn recomposition_waits_for_a_run_of_interfaces_and_stops_at_once() {
    assert!(!wants_recomposition(0, false));
    assert!(!wants_recomposition(0, true));
    assert!(!wants_recomposition(RECOMPOSE_AFTER - 1, false));
    assert!(wants_recomposition(RECOMPOSE_AFTER, false));
    assert!(wants_recomposition(1, true));
}

/// The format of the frames without the interface (`DXGI_FORMAT`), 0 before
/// the first is drawn: `hud_less_buffer_format` for `slDLSSGSetOptions`.
pub(super) fn hudless_format() -> u32 {
    let held = HUDLESS.lock().unwrap_or_else(|e| e.into_inner());
    if held.ring.is_empty() { 0 } else { held.format as u32 }
}

/// Behind the present that read them: each ring's fence is signalled on the graphics queue, and the
/// texture given to this present is free again once that is reached.
pub(super) fn presented(host: &crate::host::Host) {
    for (mutex, label) in [(&HUDLESS, "HUD-less"), (&UI, "UI")] {
        let fence = {
            let held = mutex.lock().unwrap_or_else(|e| e.into_inner());
            if held.device_removed || (held.pending_slot.is_none() && !held.needs_recovery_signal) {
                None
            } else {
                held.fence.clone()
            }
        };
        let Some(fence) = fence else { continue };
        // SAFETY: plain fence query outside the ring lock.
        let completed = unsafe { fence.GetCompletedValue() };
        let prepared = mutex.lock().unwrap_or_else(|e| e.into_inner()).prepare_signal_state(completed);
        let Some((generation, idx, val)) = prepared else { continue };
        let signalled = host.signal_graphics_fence(&fence, val);
        if let Err(e) = &signalled {
            tracing::warn!("Streamline: could not signal {label} ring fence ({e})");
        }
        mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finish_signal(generation, idx, val, 0, signalled.is_ok());
    }
}

#[cfg(test)]
#[test]
fn quarantined_retired_outputs_release_after_recovery_on_resize_and_format_change() {
    use std::sync::Arc;
    let mut hudless: HudlessState<Arc<u32>> = HudlessState::new();
    let mut ui: HudlessState<Arc<u32>> = HudlessState::new();

    for (ring_idx, state) in [&mut hudless, &mut ui].into_iter().enumerate() {
        let mut weak_retired = Vec::new();
        for cycle in 0..4u32 {
            let tex = Arc::new(cycle + (ring_idx as u32) * 100);
            weak_retired.push(Arc::downgrade(&tex));
            state.ring.push(RingSlot { texture: tex, busy_until: 0, present_busy_until: 0 });
            let _ = state.claim_slot(0);
            let (ring_gen, idx, val) = state.prepare_signal_state(0).expect("pending");
            state.finish_signal(ring_gen, idx, val, 0, false);
            assert_eq!(state.ring[0].busy_until, QUARANTINED);

            // Simulate resize (both rings) or format-only change (HUD-less): drain old ring into retired.
            let old: Vec<_> = state
                .ring
                .drain(..)
                .map(|s| (s.texture, s.busy_until, s.present_busy_until))
                .collect();
            state.retired.extend(old);
            state.pending_slot = None;
        }
        // Recovery signal succeeds: quarantined retired outputs must receive recovery fence `val`.
        let (ring_gen, idx, val) = state.prepare_signal_state(0).expect("recovery");
        assert_eq!(idx, None);
        state.finish_signal(ring_gen, idx, val, 0, true);
        assert!(state.retired.iter().all(|&(_, busy, _)| busy == val));

        // Before `val` completes, retired outputs remain alive; once `val` completes, all release.
        assert!(state.age_retired_at(val - 1, None).is_empty());
        assert!(weak_retired.iter().all(|w| w.upgrade().is_some()));
        let dropped = state.age_retired_at(val, None);
        assert_eq!(dropped.len(), 4);
        drop(dropped);
        assert!(weak_retired.iter().all(|w| w.upgrade().is_none()));
    }
}
