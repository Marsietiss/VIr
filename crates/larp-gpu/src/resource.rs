//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use larp_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK,
    Table, This, guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

impl ResourceDesc {
    /// Diagnostics: width, height, depth or slices, levels and format.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief(&self) -> (u64, u32, u32, u32, u32) {
        (self.width, self.height, u32::from(self.depth_or_array_size), u32::from(self.mip_levels), self.format)
    }

    /// Diagnostics: [`ResourceDesc::brief`] of a description as words.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief_of(desc: &[u32; 14]) -> (u64, u32, u32, u32, u32) {
        // SAFETY: 56 bytes in the description's layout.
        unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() }.brief()
    }

    /// The bind flags (target 0x1, depth 0x2, unordered access 0x4).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn samples(&self) -> u32 {
        self.sample_count
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`larp-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The console also renders to and writes R9G9B9E5 (67): the output of
/// the title's FidelityFX path is such a texture, and no pass of its
/// other path made one (one run: the host refused the texture, so the
/// upscaler had nothing to write). There 16-bit float RGBA stands in:
/// every value of the format is a 16-bit float exactly (nine bits of
/// mantissa, from 2^-24 to 65408).
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    use windows::Win32::Graphics::Direct3D12::*;
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let refused = REFUSED.get_or_init(|| {
        STAND_INS.map(|(f, stand_in)| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            };
            let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
            let refused = asked.is_err() || support.Support1.0 & both != both;
            if refused {
                tracing::debug!(
                    format = f,
                    stand_in,
                    "formats: the host does not render to this one: another stands in (28: 8-bit RGBA, 10: 16-bit float RGBA)"
                );
            }
            refused
        })
    });
    if refused[i] {
        return STAND_INS[i].1;
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Cached copyable footprints for the stencil plane's mips and slices
    /// in [`Twin::through`], computed once at twin creation.
    pub(crate) through_rows: Box<[windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
    /// Diagnostics: `colour` and `plane` were handed out for an unordered
    /// access view or an unordered access barrier ([`twin_resource`],
    /// [`twin_plane_resource`]) since they were made: what shaders write a
    /// twin through. For the memory line ([`census`]): twins made with
    /// their depth texture that nothing ever asked for.
    #[cfg(feature = "diagnostics")]
    asked: [std::sync::atomic::AtomicBool; 2],
    /// What its textures and the buffer `through` take on the card.
    bytes: u64,
    /// Something that uses a twin asked for it ([`twinned`]: the only way to
    /// one for a view, a copy, a barrier). Set under the lock of
    /// [`Hosted::made`], and never unset: a twin without it holds the zeros
    /// it was made with and no list names it.
    used: std::sync::atomic::AtomicBool,
    /// One of those asks was a use of what it holds ([`WHY_USE`]), not only
    /// the making of a view slot. Set as `used` is, and never unset.
    taken: std::sync::atomic::AtomicBool,
}

impl Twin {
    fn used(&self) -> bool {
        self.used.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn taken(&self) -> bool {
        self.taken.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Asked for at `at` for the reason `why` ([`TWIN_WHY`]).
    fn asked_by(&self, at: &'static std::panic::Location<'static>, why: u8) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.used() {
            self.uses();
            note_asker(&ASKERS[0], at, why);
        }
        if why == WHY_USE && !self.taken.swap(true, Relaxed) {
            TWIN_BYTES[3].fetch_add(1, Relaxed);
            TWIN_BYTES[4].fetch_add(self.bytes, Relaxed);
            note_asker(&ASKERS[1], at, why);
        }
    }

    /// Asked for by something that uses it.
    fn uses(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.used.swap(true, Relaxed) {
            TWIN_BYTES[1].fetch_add(1, Relaxed);
            TWIN_BYTES[2].fetch_add(self.bytes, Relaxed);
        }
    }
}

impl Drop for Twin {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        TWINS[0].fetch_sub(1, Relaxed);
        TWIN_BYTES[0].fetch_sub(self.bytes, Relaxed);
        if self.used() {
            TWIN_BYTES[1].fetch_sub(1, Relaxed);
            TWIN_BYTES[2].fetch_sub(self.bytes, Relaxed);
        }
        if self.taken() {
            TWIN_BYTES[3].fetch_sub(1, Relaxed);
            TWIN_BYTES[4].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// Why a twin is asked for: something uses what it holds (a draw or a
/// dispatch whose tables name it, a barrier into unordered access).
const WHY_USE: u8 = 0;
/// Why a twin is asked for: a view slot is made, at the title's write of it.
pub(crate) const WHY_WRITTEN: u8 = 1;
/// A view slot is made that had waited for the depth texture's host copy
/// (`crate::descriptor::make_waiting`).
pub(crate) const WHY_WAITED: u8 = 2;
/// A view slot is made by a submission's drain.
pub(crate) const WHY_DRAIN: u8 = 3;

thread_local! {
    /// Why this thread asks for twins now ([`ForSlot`]).
    static TWIN_WHY: std::cell::Cell<u8> = const { std::cell::Cell::new(WHY_USE) };
}

/// While it lives, this thread's asks for twins ([`twinned`]) are for the
/// making of a view slot, not for a use.
pub(crate) struct ForSlot(u8);

impl ForSlot {
    /// `why`: [`WHY_WRITTEN`], [`WHY_WAITED`] or [`WHY_DRAIN`]. Inside
    /// another the outer one's reason stays.
    pub(crate) fn new(why: u8) -> Self {
        let was = TWIN_WHY.get();
        if was == WHY_USE {
            TWIN_WHY.set(why);
        }
        Self(was)
    }
}

impl Drop for ForSlot {
    fn drop(&mut self) {
        TWIN_WHY.set(self.0);
    }
}

/// Places in the layer, why each asked, and how often.
type Askers = std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, u8, u64)>>;

/// Where in the layer twins were first asked for ([0]) and first used ([1]),
/// and why, since the start: a step or two in a twin's life, so the lock
/// costs nothing.
static ASKERS: [Askers; 2] = [const { std::sync::Mutex::new(Vec::new()) }; 2];

fn note_asker(askers: &Askers, at: &'static std::panic::Location<'static>, why: u8) {
    let mut askers = askers.lock().unwrap_or_else(|e| e.into_inner());
    match askers.iter_mut().find(|a| a.0 == at && a.1 == why) {
        Some(a) => a.2 += 1,
        None => askers.push((at, why, 1)),
    }
}

/// The most frequent of `askers`, as "`count` file:line (why)".
fn askers_text(askers: &Askers) -> String {
    use std::fmt::Write;
    const MOST: usize = 5;
    let mut all = askers.lock().unwrap_or_else(|e| e.into_inner()).clone();
    all.sort_by_key(|a| std::cmp::Reverse(a.2));
    let mut s = String::new();
    for (at, why, n) in all.iter().take(MOST) {
        let file = at.file().rsplit(['/', '\\']).next().unwrap_or_default();
        let why = match *why {
            WHY_WRITTEN => " (a view slot the title wrote)",
            WHY_WAITED => " (a view slot that had waited for the texture)",
            WHY_DRAIN => " (a view slot made by a drain)",
            _ => "",
        };
        let _ = write!(s, "{}{n} {file}:{}{why}", if s.is_empty() { "" } else { ", " }, at.line());
    }
    if all.len() > MOST {
        let _ = write!(s, ", {} more places", all.len() - MOST);
    }
    s
}

/// The depth textures with unordered access whose twins are not made
/// (`LARP_RAM_TWIN_LAZY`): how many, and about the bytes they would take
/// ([`twin_estimate`]).
static TWINS_LEFT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What one texture adds to [`TWINS_LEFT`]: 0 for none.
#[derive(Default)]
struct LeftOut(std::sync::atomic::AtomicU64);

impl LeftOut {
    /// Its twins are left out, of about `bytes` (0: they are made, refused or
    /// gone with the texture).
    fn set(&self, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let was = self.0.swap(bytes, Relaxed);
        TWINS_LEFT[0].fetch_add(u64::from(bytes != 0), Relaxed);
        TWINS_LEFT[0].fetch_sub(u64::from(was != 0), Relaxed);
        TWINS_LEFT[1].fetch_add(bytes, Relaxed);
        TWINS_LEFT[1].fetch_sub(was, Relaxed);
    }
}

impl Drop for LeftOut {
    fn drop(&mut self) {
        self.set(0);
    }
}

/// About what the twins of a depth texture described by `desc` take on the
/// card: its texels in the twins' formats ([`twin_texture`]), each twin
/// rounded up to 64 KiB (never 0).
fn twin_estimate(desc: &ResourceDesc) -> u64 {
    const STEP: u64 = 64 << 10;
    let texels = (0..u32::from(desc.mip_levels).clamp(1, 16))
        .map(|mip| (desc.width >> mip).max(1) * u64::from((desc.height >> mip).max(1)))
        .sum::<u64>()
        * u64::from(desc.depth_or_array_size.max(1));
    let of = |bytes: u64| (texels * bytes).next_multiple_of(STEP).max(STEP);
    match family(pc_format(desc.format)) {
        53 => of(2),
        // The stencil plane's twin, the buffer it is copied through and the
        // depth plane's twin.
        19 | 44 => of(1) * 2 + of(if (118..=120).contains(&desc.format) { 2 } else { 4 }),
        _ => of(4),
    }
}

/// Of the twins alive (`TWINS[0]`): their bytes, how many were ever asked
/// for ([`Twin::uses`]), and those ones' bytes; how many of them by a use
/// ([`WHY_USE`]), not only for a view slot, and those ones' bytes.
static TWIN_BYTES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// For the card memory lines (`crate::vramcut::line`): the twins alive and
/// what of them nothing ever asked for, which is what `LARP_RAM_TWIN_LAZY=1`
/// saves, and what only view slots asked for, which is what `=2` saves; who
/// asked first and who used them first; and with the switch on what it
/// holds back, and what the twins made late cost the threads that made them.
/// Empty while there is none and none waits.
pub(crate) fn twins_text() -> String {
    use std::fmt::Write;
    use std::sync::atomic::Ordering::Relaxed;
    let alive = TWINS[0].load(Relaxed);
    let [bytes, used, used_bytes, taken, taken_bytes] = TWIN_BYTES.each_ref().map(|c| c.load(Relaxed));
    let level = twin_level();
    let lazy = level > TWINS_WITH_COPY;
    if alive == 0 && !lazy {
        return String::new();
    }
    let mut s = format!(
        "depth twins {alive}, {} MB, of them never asked for {}, {} MB, asked for by view slots alone (no draw, dispatch or \
         barrier) {}, {} MB",
        bytes >> 20,
        alive.saturating_sub(used),
        bytes.saturating_sub(used_bytes) >> 20,
        used.saturating_sub(taken),
        used_bytes.saturating_sub(taken_bytes) >> 20
    );
    if lazy {
        let [left, left_bytes] = TWINS_LEFT.each_ref().map(|c| c.load(Relaxed));
        let [us, most, slow] = TWINS_LATE.each_ref().map(|c| c.load(Relaxed));
        let _ = write!(
            s,
            " (LARP_RAM_TWIN_LAZY={level}: held back now {left}, about {} MB; since the start left out {}, made at a first \
             ask {} in {:.1} ms, the slowest {:.2} ms, {slow} over 1 ms; barriers out of unordered access that made none {}",
            left_bytes >> 20,
            TWINS_DEFERRED.load(Relaxed),
            TWINS_LAZY[0].load(Relaxed),
            us as f64 / 1e3,
            most as f64 / 1e3,
            TWIN_BARRIERS_LEFT.load(Relaxed)
        );
        if level >= TWINS_AT_USE {
            let [slots, many] = crate::descriptor::twin_slots_waiting();
            let _ = write!(s, ", view slots waiting {slots}, twins made because too many waited {many}");
        }
        if level >= TWINS_GIVEN_BACK {
            let [times, bytes, again] = TWINS_GIVEN.each_ref().map(|c| c.load(Relaxed));
            let _ = write!(
                s,
                ", given back {times}, {} MB, of textures shaders had not written for {} s or more, made again since {again}; out of \
                 unordered access into a layout that reads with no twin made {}",
                bytes >> 20,
                TWIN_REST_MS / 1000,
                TWIN_READ_LEFT.load(Relaxed)
            );
        }
        s.push(')');
    } else {
        s.push_str(
            " (LARP_RAM_TWIN_LAZY=1 leaves out those never asked for, =2 those of view slots too, =3 those of textures created \
             in unordered access too, and gives back the ones at rest)",
        );
    }
    s.push_str(&turns_text());
    for (what, askers) in [("first asked for by", &ASKERS[0]), ("first used by", &ASKERS[1])] {
        let text = askers_text(askers);
        if !text.is_empty() {
            let _ = write!(s, "; {what}: {text}");
        }
    }
    s
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The twin's texture, for the unordered access views of `this`.
#[track_caller]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = twinned(this)?;
    #[cfg(feature = "diagnostics")]
    if let Some(t) = &twin {
        t.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it, or for
    // the seconds between two looks of `give_back_twins` after it took it:
    // the caller makes a view of it now.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[track_caller]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = twinned(this)?;
    let twin = twin?;
    #[cfg(feature = "diagnostics")]
    if twin.plane.is_some() {
        twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// `LARP_RAM_TWIN_LAZY=1` (MEM-PRO3, off by default): a depth texture's
/// twins ([`Twin`]) are made at the first ask that needs them (an unordered
/// access view, an unordered access barrier, [`host_side_twinned`]) rather
/// than with its host copy: depth textures the title creates with
/// unordered access but never writes so keep no twins (an R32 or R16 colour
/// copy, or an R8 stencil twin, its copy-through buffer and an R16/R32
/// depth-plane twin, on the card). A twin made late starts as one made
/// early does: its first barrier into unordered access fills it.
///
/// The picture is the same either way. A twin holds the zeros it was made
/// with until a barrier of the title's copies the depth texture into it or a
/// shader writes it, and both reach it through [`twinned`] alone, which makes
/// it first: one nothing asked for was never written, never read and is in
/// no list. (A barrier between two other layouts asks for none; with a twin
/// there it also records a wait, `crate::barriers`, which a twin nothing
/// wrote does not need.)
///
/// `LARP_RAM_TWIN_LAZY=2` (VRAM2): a view slot is no such ask either. The
/// title writes every texture's views when it creates the texture, so with
/// `=1` each slot made its twin, used or not. A slot of an unordered view of
/// a depth texture whose twins are not made stays null and waits, as a slot
/// of a texture with no host copy does (`crate::descriptor`
/// `TWIN_WAITING`). The twins are made by what uses them: a draw or a
/// dispatch whose tables name the view, or the title's barrier into
/// unordered access, which stands before every shader write of a texture the
/// title did not create in that layout (one it did create so is not left
/// out, [`twin_left`]); the slots that waited are made before the next
/// submission runs, as those of a texture are. So a shader that picks the
/// view by an index finds it. A barrier out of unordered access of a texture
/// with no twin copies nothing back: no shader can have written one.
///
/// `LARP_RAM_TWIN_LAZY=3` (VRAM3): as `=2`, and two things more.
///
/// 1. A texture the title created in the unordered access layout is left out
///    too. In r132 (`=2`) 312 of the 315 were such ones, so nearly every twin
///    was made with its view slots while the world loaded, 265 MB; the title
///    used that layout as a texture's first state only: in the frame graphs
///    it states a barrier into unordered access before each dispatch that
///    writes a depth texture, and 2 to 6 of them a frame. The one case this
///    leaves open: a shader that writes such a texture through a view it
///    picks by an index, before the title's first barrier of the texture (a
///    write through a table makes the twin). That write would be lost. A
///    barrier out of unordered access into a layout that reads, with no twin
///    there, is how it would show: said by name and counted
///    ([`TWIN_READ_LEFT`]).
/// 2. A twin whose texture has been in no layout shaders write for
///    [`TWIN_REST_MS`] is given back ([`give_back_twins`]), whatever made
///    it. What it holds is dead there: it went into the depth texture at the
///    barrier out, and the barrier into unordered access fills it again (or
///    the title discards it). The next such barrier, or a table that names
///    the view, makes it again; one made again waits twice as long
///    ([`TwinTurn::rest_ms`]).
///
/// Also over the control port (`twin_lazy`, [`set_twin_lazy_live`]).
pub(crate) fn twin_lazy() -> bool {
    twin_level() > TWINS_WITH_COPY
}

/// [`twin_level`]: twins are made with the host copy, at the first ask, or at
/// the first use.
const TWINS_WITH_COPY: u8 = 0;
const TWINS_AT_ASK: u8 = 1;
const TWINS_AT_USE: u8 = 2;
/// And those of textures created in unordered access, and given back at rest.
const TWINS_GIVEN_BACK: u8 = 3;

/// `LARP_RAM_TWIN_LAZY` ([`twin_lazy`]): 0 to 3.
fn twin_level() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    match TWIN_LAZY.load(Relaxed) {
        0 => {
            let level = twin_level_of(std::env::var("LARP_RAM_TWIN_LAZY").ok().as_deref());
            // (A value set live meanwhile stays.)
            if TWIN_LAZY.compare_exchange(0, 1 + level, Relaxed, Relaxed).is_ok() && level > TWINS_WITH_COPY {
                tracing::info!(
                    "LARP_RAM_TWIN_LAZY={level}: depth textures' twins are made at their first unordered access {}, not \
                     with the host copy (said once)",
                    match level {
                        TWINS_AT_USE => "use (a view slot is none)",
                        TWINS_GIVEN_BACK => "use (a view slot is none, nor a creation in unordered access), and given back at rest",
                        _ => "ask",
                    }
                );
            }
            TWIN_LAZY.load(Relaxed) - 1
        }
        v => v - 1,
    }
}

fn twin_level_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => TWINS_AT_ASK,
        Some("2") => TWINS_AT_USE,
        Some("3") => TWINS_GIVEN_BACK,
        _ => TWINS_WITH_COPY,
    }
}

/// [`twin_level`]: 0 not read yet, else the level and 1.
static TWIN_LAZY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether twins left out wait for a use (`LARP_RAM_TWIN_LAZY=2` and 3).
pub(crate) fn twins_wait_for_use() -> bool {
    twin_level() >= TWINS_AT_USE
}

/// Whether at `level` the twins of a texture the title created in `layout`
/// wait for a use: at 2 not those of one created in a layout shaders write,
/// as no barrier need stand before the write ([`twin_lazy`]).
fn waits_at(level: u8, layout: u32) -> bool {
    level >= TWINS_GIVEN_BACK || level == TWINS_AT_USE && !crate::barriers::writes_unordered(layout)
}

/// Whether an unordered view of texture `this` waits for a use to make the
/// twins it would show (`LARP_RAM_TWIN_LAZY=2` and 3): a depth texture that
/// has its host copy, and whose twins were left out, created in a layout
/// whose textures wait ([`waits_at`]). (One with no host copy waits for that,
/// [`host_waits`].)
pub(crate) fn twin_left(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !twins_wait_for_use() {
        return false;
    }
    let r = resource(this);
    r.desc.flags & 6 == 6
        && r.host.twin_waits.load(Relaxed)
        && (waits_at(twin_level(), r.host.layout) || r.host.turn.governed.load(Relaxed))
        && matches!(&*r.host.made.lock().unwrap_or_else(|e| e.into_inner()), Some((_, None)))
}

/// [`twin_left`] of the texture at `address`, if a live title texture is
/// there: for a caller that does not know it alive. The caller holds no
/// table's lock ([`host_copy_stated`]).
pub(crate) fn twin_left_at(address: usize) -> bool {
    twins_wait_for_use() && held_texture(address).is_some_and(|title| twin_left(title.get()))
}

/// Barriers out of unordered access of a texture whose twins were left out,
/// since the start: nothing to copy back, and no twin made for them.
static TWIN_BARRIERS_LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host side of `this`, with its twins, for a barrier of the title's
/// that takes it into unordered access (`into`), or only out of it or
/// between two writes; with `LARP_RAM_TWIN_LAZY=2` and 3 the latter makes no
/// twin ([`twin_left`]).
#[track_caller]
pub(crate) fn host_side_at_barrier(this: This, into: bool) -> Option<Made> {
    if !into && twins_wait_for_use() {
        let made = host_side(this);
        if twin_left(this) {
            TWIN_BARRIERS_LEFT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return made;
        }
    }
    host_side_twinned(this)
}

/// Where a depth texture with unordered access stands between the title's
/// barriers into the layouts shaders write it in and those out of them:
/// what its twins hold is of use in between alone ([`give_back_twins`]).
#[derive(Default)]
struct TwinTurn {
    /// The barriers into such a layout less those out of one, and one more
    /// for a texture created in one: over 0, shaders may write it. Lists are
    /// recorded in another order than they run in; a sum does not mind. A
    /// barrier out of the undefined layout says what it is outright.
    open: std::sync::atomic::AtomicI32,
    /// When ([`crate::host::now_ms`]) the last of those barriers was, or its
    /// twin was made.
    at: std::sync::atomic::AtomicU64,
    /// One of them took a part of the texture: the sum does not say.
    partly: std::sync::atomic::AtomicBool,
    /// It had one already.
    met: std::sync::atomic::AtomicBool,
    /// Its twins were given back so many times.
    given: std::sync::atomic::AtomicU32,
    /// Once by `LARP_VRAM_GOV`: at level 2 too they wait for a use, whatever layout the title created
    /// the texture in. (A barrier took it out of that layout before it rested, so one into it stands
    /// before the next write.)
    governed: std::sync::atomic::AtomicBool,
}

/// How long a texture's twins rest before they are given back
/// ([`TwinTurn::rest_ms`]).
const TWIN_REST_MS: u64 = 10_000;

impl TwinTurn {
    /// Of a texture the title creates in `layout`.
    fn created_in(layout: u32) -> Self {
        Self { open: i32::from(crate::barriers::writes_unordered(layout)).into(), ..Self::default() }
    }

    /// The title's barrier `from` one layout `to` another, of the `whole`
    /// texture, at `now`: its kind in [`TURNS`] and whether it was the
    /// texture's first, unless it is none of the two sides' business.
    fn barrier(&self, [from, to]: [u32; 2], whole: bool, now: u64) -> Option<(usize, bool)> {
        use crate::barriers::{LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNDEFINED, writes_unordered};
        use std::sync::atomic::Ordering::Relaxed;
        let undefined = from == LAYOUT_UNDEFINED;
        let (was, is) = (writes_unordered(from), writes_unordered(to));
        if !undefined && was == is {
            return None;
        }
        if !whole {
            self.partly.store(true, Relaxed);
        } else if undefined {
            self.open.store(is.into(), Relaxed);
        } else {
            self.open.fetch_add(if is { 1 } else { -1 }, Relaxed);
        }
        self.at.store(now, Relaxed);
        if !(was || is) {
            return None;
        }
        let kind = match (is, undefined, to) {
            (true, true, _) => 0,
            (true, false, _) => 1,
            (false, _, LAYOUT_UNDEFINED) => 2,
            (false, _, LAYOUT_DEPTH_STENCIL_WRITE) => 3,
            _ => TURN_READ,
        };
        Some((kind, !self.met.swap(true, Relaxed)))
    }

    /// How long it rests: twice as long each time its twins had to be made
    /// again, so that a use every so often does not make them each time.
    fn rest_ms(&self, rest: u64) -> u64 {
        rest << self.given.load(std::sync::atomic::Ordering::Relaxed).min(6)
    }

    /// Whether shaders have not been able to write it for its rest at `now` ([`TWIN_REST_MS`]).
    fn rests(&self, now: u64) -> bool {
        self.rests_for(TWIN_REST_MS, now)
    }

    /// [`TwinTurn::rests`] with a `rest` of its own.
    fn rests_for(&self, rest: u64, now: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        self.open.load(Relaxed) <= 0
            && !self.partly.load(Relaxed)
            && now.saturating_sub(self.at.load(Relaxed)) >= self.rest_ms(rest)
    }
}

/// [`TURNS`]' barriers out into a layout that reads.
const TURN_READ: usize = 4;

/// The title's barriers of depth textures with unordered access since the
/// start: into the layouts shaders write from undefined ([0]) and from
/// another ([1]), out of them to undefined ([2]), to depth writes ([3]) and
/// to a layout that reads ([4]); and those that were a texture's first.
static TURNS: [[std::sync::atomic::AtomicU64; 5]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 2];

/// Barriers out of unordered access into a layout that reads, of a texture
/// created in unordered access whose twins were not made: what shaders wrote
/// before them by a picked view, if any did, is missing ([`twin_lazy`], 3).
static TWIN_READ_LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For [`twins_text`]: [`TURNS`].
fn turns_text() -> String {
    let [all, first] = TURNS.each_ref().map(|t| t.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)));
    if all.iter().all(|&n| n == 0) {
        return String::new();
    }
    let of = |i: usize| format!("{} ({} a texture's first)", all[i], first[i]);
    format!(
        "; the title's barriers of these textures into unordered access: from undefined {}, from another layout {}; out of it: \
         to undefined {}, to depth writes {}, to reads {}",
        of(0),
        of(1),
        of(2),
        of(3),
        of(TURN_READ)
    )
}

/// Whether the range `sub` of a barrier takes the whole of a texture
/// described by `desc`.
fn takes_whole(desc: &ResourceDesc, sub: [u32; 6]) -> bool {
    let [mips, slices] = [u32::from(desc.mip_levels).max(1), u32::from(desc.depth_or_array_size).max(1)];
    let planes = if matches!(family(pc_format(desc.format)), 19 | 44) { 2 } else { 1 };
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == 0 && mips * slices * planes == 1;
    }
    sub[0] == 0 && sub[1] >= mips && sub[2] == 0 && sub[3] >= slices && sub[4] == 0 && sub[5] >= planes
}

/// The title's barrier of the subresources `sub` of depth texture `this`
/// with unordered access, `from` one layout `to` another: told before its
/// twins are asked for ([`host_side_at_barrier`]), so that
/// [`give_back_twins`] sees it, or the asker finds them gone and makes them.
pub(crate) fn twin_barrier(this: This, layouts: [u32; 2], sub: [u32; 6]) {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    let turn = &r.host.turn;
    let Some((kind, first)) = turn.barrier(layouts, takes_whole(&r.desc, sub), crate::host::now_ms()) else { return };
    TURNS[0][kind].fetch_add(1, Relaxed);
    TURNS[1][kind].fetch_add(first.into(), Relaxed);
    // (One given back since was whole in the depth texture: nothing is missing.)
    if kind == TURN_READ && first && crate::barriers::writes_unordered(r.host.layout) && twin_left(this) {
        let n = TWIN_READ_LEFT.fetch_add(1, Relaxed) + 1;
        if n <= 8 {
            tracing::warn!(
                resource = ?this,
                desc = ?r.desc,
                to = layouts[1],
                name = crate::object::title_name(this).unwrap_or_default(),
                "LARP_RAM_TWIN_LAZY=3: a depth texture the title created in unordered access goes to a layout that reads, and no \
                 table named it for a write: what a shader wrote to it through a view picked by index, if one did, is missing \
                 (the first 8 are said)"
            );
        }
    }
}

/// The textures whose twins were made at a use or an ask: what
/// [`give_back_twins`] looks at. (A released one leaves at the next look.)
static TWINNED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Twins given back at rest since the start, their bytes, and how many were
/// made again.
static TWINS_GIVEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Texture `this` got its twins late: [`give_back_twins`] looks at it.
fn note_twinned(this: This) {
    let mut all = TWINNED.lock().unwrap_or_else(|e| e.into_inner());
    if !all.contains(&(this as usize)) {
        all.push(this as usize);
    }
}

/// With `LARP_RAM_TWIN_LAZY=3`: the thread that gives the twins at rest back,
/// started once. It looks every [`TWIN_LOOK`].
fn twin_thread() {
    const TWIN_LOOK: std::time::Duration = std::time::Duration::from_secs(2);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let looks = || loop {
            std::thread::sleep(TWIN_LOOK);
            if twin_level() >= TWINS_GIVEN_BACK {
                give_back_twins(crate::host::now_ms());
            }
        };
        if let Err(e) = std::thread::Builder::new().name("larp-twins".into()).spawn(looks) {
            tracing::warn!("LARP_RAM_TWIN_LAZY=3: no thread to give twins back, they stay: {e}");
        }
    });
}

/// Gives back the twins of the textures at rest at `now`
/// ([`TwinTurn::rests`]): how many, and their bytes. A barrier that takes
/// such a texture into unordered access meanwhile says so first and asks for
/// the twins then, under the lock this takes them under: either it is seen
/// here, or it makes them anew.
///
/// The twins taken go at the look after this one ([`TWINS_TAKEN`]): a thread
/// that asked for one just before has made its view by then.
fn give_back_twins(now: u64) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let taken = std::mem::take(&mut *TWINS_TAKEN.lock().unwrap_or_else(|e| e.into_inner()));
    if !taken.is_empty() {
        unshow(&taken);
        taken.into_iter().for_each(crate::host::retire);
    }
    let gone = twins_at_rest(|turn| turn.rests(now), false);
    if gone.is_empty() {
        return (0, 0);
    }
    let (count, bytes) = (gone.len() as u64, gone.iter().map(|t| t.bytes).sum::<u64>());
    TWINS_TAKEN.lock().unwrap_or_else(|e| e.into_inner()).extend(gone);
    TWINS_GIVEN[0].fetch_add(count, Relaxed);
    TWINS_GIVEN[1].fetch_add(bytes, Relaxed);
    tracing::info!(
        twins = count,
        mb = bytes >> 20,
        since_start = TWINS_GIVEN[0].load(Relaxed),
        "LARP_RAM_TWIN_LAZY=3: depth twins given back, their textures out of unordered access for {} s or more",
        TWIN_REST_MS / 1000
    );
    (count, bytes)
}

/// Takes the twins out of the textures that are at `rest`, their view slots made again to wait for the
/// next use; `governed`: for `LARP_VRAM_GOV` ([`TwinTurn::governed`]). The caller lets them go.
fn twins_at_rest(rest: impl Fn(&TwinTurn) -> bool, governed: bool) -> Vec<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    let all = TWINNED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let leaves = |at: usize| TWINNED.lock().unwrap_or_else(|e| e.into_inner()).retain(|&a| a != at);
    let (mut gone, mut held) = (Vec::new(), Vec::new());
    for at in all {
        let Some(title) = held_texture(at) else {
            leaves(at);
            continue;
        };
        let r = resource(title.get());
        if !rest(&r.host.turn) {
            continue;
        }
        // One being made or asked for now keeps what it has.
        let Ok(mut made) = r.host.made.try_lock() else { continue };
        let Some((_, twin)) = made.as_mut() else { continue };
        let Some(twin) = let_go_unused(twin, &r.host.twin_waits, |_| !rest(&r.host.turn)) else { continue };
        r.host.twin_left.set(twin.bytes);
        if governed {
            r.host.turn.governed.store(true, Relaxed);
        }
        r.host.turn.given.fetch_add(1, Relaxed);
        leaves(at);
        drop(made);
        held.push(title);
        gone.push(twin);
    }
    if !gone.is_empty() {
        unshow(&gone);
        TWINS_DEFERRED.fetch_add(gone.len() as u64, Relaxed);
    }
    drop(held);
    gone
}

/// Whether `LARP_VRAM_GOV` gives twins at rest back, and if not why, for its line: only at level 2,
/// where a view slot can wait for the twin's next use; at 3 they go by themselves.
pub(crate) fn twins_governed() -> Result<(), &'static str> {
    match twin_level() {
        TWINS_AT_USE => Ok(()),
        TWINS_GIVEN_BACK => Err("; twins are given back by LARP_RAM_TWIN_LAZY=3 itself and not counted here"),
        _ => Err("; twins stay (LARP_RAM_TWIN_LAZY=2 lets them go)"),
    }
}

/// Twins `LARP_VRAM_GOV` took out of their textures: let go a look later, as [`TWINS_TAKEN`] are.
pub(crate) struct TwinsTaken(Vec<std::sync::Arc<Twin>>);

impl TwinsTaken {
    /// How many, and their bytes.
    pub(crate) fn size(&self) -> (u64, u64) {
        (self.0.len() as u64, self.0.iter().map(|t| t.bytes).sum())
    }

    /// Behind the submissions running now.
    pub(crate) fn let_go(&mut self) {
        unshow(&self.0);
        self.0.drain(..).for_each(crate::host::retire);
    }
}

/// `LARP_VRAM_GOV`: takes the twins of the textures that have been at rest for `rest_ms` at `now`
/// (longer for those made again before, [`TwinTurn::rest_ms`]); `None`: there is none.
pub(crate) fn take_twins(now: u64, rest_ms: u64) -> Option<TwinsTaken> {
    let gone = twins_at_rest(|turn| turn.rests_for(rest_ms, now), true);
    (!gone.is_empty()).then_some(TwinsTaken(gone))
}

/// `LARP_VRAM_GOV`, as its tier leaves calm: the textures that have their twins are looked at from now
/// on (below level 3 none was noted as it got them with the switch off). A pass over the textures.
pub(crate) fn note_twins_made() {
    if twins_governed().is_err() {
        return;
    }
    let all: Vec<usize> = textures().iter().copied().collect();
    for at in all {
        let Some(title) = held_texture(at) else { continue };
        let r = resource(title.get());
        // (One being made now is noted as it is.)
        if r.desc.flags & 6 == 6 && r.host.made.try_lock().is_ok_and(|made| matches!(&*made, Some((_, Some(_))))) {
            note_twinned(title.get());
        }
    }
}

/// The twins [`give_back_twins`] took at its last look.
static TWINS_TAKEN: std::sync::Mutex<Vec<std::sync::Arc<Twin>>> = std::sync::Mutex::new(Vec::new());

/// The view slots that show one of the twins `gone`, which were taken out of
/// their textures, are made again: they wait for the next use.
fn unshow(gone: &[std::sync::Arc<Twin>]) {
    let shown: Vec<usize> = gone
        .iter()
        .filter(|t| t.used())
        .flat_map(|t| [Some(&t.colour), t.plane.as_ref()])
        .flatten()
        .map(|t| windows::core::Interface::as_raw(&t.texture) as usize)
        .collect();
    if !shown.is_empty() {
        crate::descriptor::remake_showing(&shown);
    }
}

/// `LARP_RAM_TWIN_LAZY` set live over the control port (0 to 3): what it
/// was, and the twins let go now with their bytes. 1: the twins nothing ever
/// asked for go, behind the submissions running now, and wait for a first
/// ask as if left out. 2: so do those only view slots asked for, and the
/// slots wait too. 3: so do those of textures created in unordered access,
/// and the rest go once their textures rest. 0: textures made from now on get theirs with their host
/// copy; the ones left out until then are still made at their first ask.
/// Slots that wait for a use are made, with their twins, before the next
/// submission if at the level they no longer wait.
pub fn set_twin_lazy_live(level: u8) -> (u8, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let was = twin_level();
    let level = level.min(TWINS_GIVEN_BACK);
    TWIN_LAZY.store(1 + level, Relaxed);
    if level < was.max(TWINS_AT_USE) {
        // (Those that still wait at the level go on waiting.)
        crate::descriptor::twin_slots_go_on();
    }
    if level >= TWINS_GIVEN_BACK {
        twin_thread();
    }
    if level == TWINS_WITH_COPY {
        return (was, 0, 0);
    }
    let (mut gone, mut held) = (Vec::new(), Vec::new());
    let all: Vec<usize> = textures().iter().copied().collect();
    for at in all {
        let Some(title) = held_texture(at) else { continue };
        let r = resource(title.get());
        // One being made or asked for now keeps what it has.
        let Ok(mut made) = r.host.made.try_lock() else { continue };
        let Some((_, twin)) = made.as_mut() else { continue };
        let keeps = |t: &Twin| if waits_at(level, r.host.layout) { t.taken() } else { t.used() };
        let Some(twin) = let_go_unused(twin, &r.host.twin_waits, keeps) else {
            if twin.is_some() && level >= TWINS_GIVEN_BACK {
                // (From now on: the barriers before this were seen too.)
                note_twinned(title.get());
            }
            continue;
        };
        r.host.twin_left.set(twin.bytes);
        drop(made);
        held.push(title);
        gone.push(twin);
    }
    unshow(&gone);
    // (Held until their slots were made again.)
    drop(held);
    let (count, bytes) = (gone.len() as u64, gone.iter().map(|t| t.bytes).sum());
    TWINS_DEFERRED.fetch_add(count, Relaxed);
    gone.into_iter().for_each(crate::host::retire);
    (was, count, bytes)
}

/// The twin in `slot`, asked for by a use: made by `make` if it `waits` for
/// this, and marked used (`uses`). Under the lock of the slot. One the host
/// refuses waits no longer, and a caller without the lock may tell by that
/// alone that there is none: after a success `waits` stays, so one that
/// looked at the slot just before finds the twin by looking again.
fn asked_for<T>(
    slot: &mut Option<std::sync::Arc<T>>,
    waits: &std::sync::atomic::AtomicBool,
    make: impl FnOnce() -> Option<std::sync::Arc<T>>,
    uses: impl FnOnce(&T),
) {
    use std::sync::atomic::Ordering::Relaxed;
    if slot.is_none() && waits.load(Relaxed) {
        *slot = make();
        if slot.is_none() {
            waits.store(false, Relaxed);
        }
    }
    if let Some(t) = slot {
        uses(t);
    }
}

/// The twin in `slot` if nothing `used` it, taken out to be made again at
/// the next ask. Under the lock of the slot.
fn let_go_unused<T>(
    slot: &mut Option<std::sync::Arc<T>>,
    waits: &std::sync::atomic::AtomicBool,
    used: impl FnOnce(&T) -> bool,
) -> Option<std::sync::Arc<T>> {
    if used(slot.as_deref()?) {
        return None;
    }
    waits.store(true, std::sync::atomic::Ordering::Relaxed);
    slot.take()
}

/// MEM-PRO2 round 4: host copies of depth textures with unordered access made without their
/// twins (`LARP_RAM_TWIN_LAZY`).
pub(crate) static TWINS_DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the RAM count's line with `LARP_RAM_TWIN_LAZY` on: (deferred, made late, MB made late).
pub(crate) fn twin_lazy_counts() -> Option<(u64, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    twin_lazy().then(|| (TWINS_DEFERRED.load(Relaxed), TWINS_LAZY[0].load(Relaxed), TWINS_LAZY[1].load(Relaxed) >> 20))
}

/// What making twins late took the threads that asked: µs since the start,
/// the slowest, and how many took over 1 ms.
static TWINS_LATE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Twins made late (`LARP_RAM_TWIN_LAZY`): how many, and their bytes.
pub(crate) static TWINS_LAZY: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The host side of title texture `this` with its twins, the twins made now
/// if `LARP_RAM_TWIN_LAZY` left them out ([`twin_lazy`]): for the asks that
/// use the twin. Made once per host copy, under its lock, as [`hosted`]
/// makes them; a twin the host refuses is not asked for again.
#[track_caller]
fn twinned(this: This) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let at = std::panic::Location::caller();
    let made = hosted(this, true)?;
    let r = resource(this);
    match &made.1 {
        // (Used once, it stays until the title releases the texture. One only
        // view slots asked for may go at a live change of the switch: a use
        // marks it first.)
        Some(twin) if twin.taken() || twin.used() && TWIN_WHY.get() != WHY_USE => return Some(made),
        None if !r.host.twin_waits.load(Relaxed) => return Some(made),
        _ => {}
    }
    // Its first use, or it was made since `hosted` looked: what the slot holds.
    let mut slot = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let (host, twin) = slot.as_mut()?;
    let make = || {
        let since = std::time::Instant::now();
        let twin = twin_texture(&r.desc, &host.texture);
        let us = since.elapsed().as_micros() as u64;
        TWINS_LATE[0].fetch_add(us, Relaxed);
        TWINS_LATE[1].fetch_max(us, Relaxed);
        TWINS_LATE[2].fetch_add(u64::from(us > 1000), Relaxed);
        r.host.twin_left.set(0);
        // The slots that waited for it are made before the next submission
        // runs (they stay null if the host refused it).
        crate::descriptor::texture_made(this as usize);
        let by_level = twin_level() >= TWINS_GIVEN_BACK;
        if twin.is_some() && (by_level || crate::cardmem::governor::on()) {
            r.host.turn.at.store(crate::host::now_ms(), Relaxed);
            if r.host.turn.given.load(Relaxed) > 0 {
                TWINS_GIVEN[2].fetch_add(1, Relaxed);
            }
            note_twinned(this);
            if by_level {
                twin_thread();
            }
        }
        if let Some(t) = &twin {
            if r.host.turn.governed.load(Relaxed) {
                crate::cardmem::governor::made(crate::cardmem::governor::Origin::Twins, t.bytes);
            }
            TWINS_LAZY[0].fetch_add(1, Relaxed);
            TWINS_LAZY[1].fetch_add(t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes), Relaxed);
            let n = TWINS_LAZY[0].load(Relaxed);
            if n.is_power_of_two() {
                tracing::info!(
                    made = n,
                    mib = TWINS_LAZY[1].load(Relaxed) >> 20,
                    "LARP_RAM_TWIN_LAZY: depth twins made at their first unordered access ask (said at powers of two)"
                );
            }
        }
        twin
    };
    asked_for(twin, &r.host.twin_waits, make, |t| t.asked_by(at, TWIN_WHY.get()));
    slot.clone()
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. Without a twin such views stay null.
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::hostmem::with_sub(crate::hostmem::Sub::DepthTwin, || {
        crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture)
    });
    crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let (through, through_rows) = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
        let mut bytes = 0;
        // SAFETY: a plain query; `rows` has `planes` entries and `bytes` is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                Some(rows.as_mut_ptr()),
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = crate::hostmem::with_sub(crate::hostmem::Sub::StencilThrough, || {
            host.uav_buffer(crate::hostmem::Pool::Textures, bytes)
        }) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        (Some(buffer), rows.into_boxed_slice())
    } else {
        (None, Vec::new().into_boxed_slice())
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    let plane = if stencil {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            crate::hostmem::with_sub(crate::hostmem::Sub::DepthTwin, || {
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture)
            });
            crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    let colour = std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS));
    // SAFETY: a plain query of a live buffer.
    let copied_through = through.as_ref().map_or(0, |b| unsafe { b.GetDesc() }.Width.next_multiple_of(64 << 10));
    let bytes = colour.bytes + plane.as_ref().map_or(0, |p| p.bytes) + copied_through;
    TWINS[0].fetch_add(1, Relaxed);
    TWIN_BYTES[0].fetch_add(bytes, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour,
        through,
        through_rows,
        plane,
        #[cfg(feature = "diagnostics")]
        asked: Default::default(),
        bytes,
        used: std::sync::atomic::AtomicBool::new(false),
        taken: std::sync::atomic::AtomicBool::new(false),
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

/// Bytes, width and height of one complete storage block. Packed RGB
/// (`R8G8_B8G8_UNORM` / `G8R8_G8B8_UNORM`, DXGI 68/69) shares two color
/// components across two adjacent texels on the same row.
fn texel_block(format: u32) -> Option<(u64, u64, u64)> {
    if matches!(format, 68 | 69) {
        return Some((4, 2, 1));
    }
    let (bytes, block) = element(format)?;
    Some((bytes, block, block))
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block_w, block_h) = texel_block(self.format)?;
        let lines = u64::from(self.height).div_ceil(block_h) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block_w).checked_mul(element)?;
        u64::from(self.row_pitch)
            .checked_mul(lines.saturating_sub(1))?
            .checked_add(last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block_w, block_h) = texel_block(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block_h) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block_w).checked_mul(element)?;
        let pitch = row.max(1).checked_next_multiple_of(256)?;
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((
            host,
            [pitch.checked_mul(lines)?, row, lines, u64::from(self.row_pitch)],
        ))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.checked_next_multiple_of(PITCH)?).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block_width, block_height) = texel_block(format)?;
    let width = desc
        .width
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .checked_next_multiple_of(block_width)?;
    let height = u64::from(desc.height)
        .checked_shr(mip)
        .unwrap_or(0)
        .max(1)
        .checked_next_multiple_of(block_height)?;
    let depth = if desc.dimension == TEXTURE_3D {
        u32::from(desc.depth_or_array_size)
            .checked_shr(mip)
            .unwrap_or(0)
            .max(1)
    } else {
        1
    };
    let row_size = (width / block_width).checked_mul(element)?;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.checked_next_multiple_of(pitch_alignment)?).ok()?,
    };
    Some((
        footprint,
        u32::try_from(height / block_height).ok()?,
        row_size,
    ))
}

/// Device method: places subresources at 512-byte boundaries relative to the
/// caller's base. Row pitch is aligned to 512 bytes for depth/stencil planes
/// and 256 bytes otherwise. Unknown or overflowing sizes give the documented
/// all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = 0u64;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.filter(|_| known).and_then(|d| {
            let index = first.checked_add(i)?;
            let (mut footprint, row_count, row_size) = subresource(d, index)?;
            let offset = end.checked_next_multiple_of(PLACEMENT)?;
            footprint.offset = base.checked_add(offset)?;
            let pitch = u64::from(footprint.row_pitch);
            let lines = u64::from(row_count).checked_mul(u64::from(footprint.depth))?;
            let span = pitch
                .checked_mul(lines.saturating_sub(1))?
                .checked_add(row_size)?;
            let next_end = offset.checked_add(span)?;
            base.checked_add(next_end)?;
            end = next_end;
            Some((footprint, row_count, row_size))
        });
        let (layout, row_count, row_size) = match one {
            Some(placed) => placed,
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter().copied().map(Some), |_, _| ())) };
    out
}

/// The newer description (`D3D12_RESOURCE_DESC1`, its layout checked against
/// the windows crate's type below): the plain description and the sampler
/// feedback mip region.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc1 {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    mip_region: [u32; 3],
}
const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1};

    assert!(size_of::<ResourceDesc1>() == 64);
    assert!(size_of::<ResourceDesc1>() == size_of::<D3D12_RESOURCE_DESC1>());
    assert!(align_of::<ResourceDesc1>() == align_of::<D3D12_RESOURCE_DESC1>());
    assert!(offset_of!(ResourceDesc1, dimension) == offset_of!(D3D12_RESOURCE_DESC1, Dimension));
    assert!(offset_of!(ResourceDesc1, alignment) == offset_of!(D3D12_RESOURCE_DESC1, Alignment));
    assert!(offset_of!(ResourceDesc1, width) == offset_of!(D3D12_RESOURCE_DESC1, Width));
    assert!(offset_of!(ResourceDesc1, height) == offset_of!(D3D12_RESOURCE_DESC1, Height));
    assert!(
        offset_of!(ResourceDesc1, depth_or_array_size)
            == offset_of!(D3D12_RESOURCE_DESC1, DepthOrArraySize)
    );
    assert!(offset_of!(ResourceDesc1, mip_levels) == offset_of!(D3D12_RESOURCE_DESC1, MipLevels));
    assert!(offset_of!(ResourceDesc1, format) == offset_of!(D3D12_RESOURCE_DESC1, Format));
    assert!(
        offset_of!(ResourceDesc1, sample_count)
            == offset_of!(D3D12_RESOURCE_DESC1, SampleDesc.Count)
    );
    assert!(
        offset_of!(ResourceDesc1, sample_quality)
            == offset_of!(D3D12_RESOURCE_DESC1, SampleDesc.Quality)
    );
    assert!(offset_of!(ResourceDesc1, layout) == offset_of!(D3D12_RESOURCE_DESC1, Layout));
    assert!(offset_of!(ResourceDesc1, flags) == offset_of!(D3D12_RESOURCE_DESC1, Flags));
    assert!(
        offset_of!(ResourceDesc1, mip_region)
            == offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion)
    );
    assert!(size_of::<[u32; 3]>() == size_of::<D3D12_MIP_REGION>());
};

impl ResourceDesc1 {
    fn is_sampler_feedback(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE,
        };
        self.format == DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE.0 as u32
            || self.format == DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE.0 as u32
    }

    /// Projects a non-sampler-feedback `D3D12_RESOURCE_DESC1` onto the 56-byte
    /// [`ResourceDesc`]. `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are
    /// rejected at every [`ResourceDesc1`] entry point (`u64::MAX` from
    /// [`allocation_info2`], [`E_NOTIMPL`] from [`create_committed3`] and
    /// [`create_at_address`]) before calling `as_desc`, so
    /// `SamplerFeedbackMipRegion` is never discarded on sampler-feedback
    /// resources.
    fn as_desc(self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            sample_quality: self.sample_quality,
            layout: self.layout,
            flags: self.flags,
        }
    }

    fn from_desc(desc: ResourceDesc) -> Self {
        Self {
            dimension: desc.dimension,
            alignment: desc.alignment,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: desc.depth_or_array_size,
            mip_levels: desc.mip_levels,
            format: desc.format,
            sample_count: desc.sample_count,
            sample_quality: desc.sample_quality,
            layout: desc.layout,
            flags: desc.flags,
            mip_region: [0; 3],
        }
    }
}

/// Reads a canonical 14-word `D3D12_RESOURCE_DESC` image from a raw 64-byte
/// `D3D12_RESOURCE_DESC1` pointer before struct conversion: word 1 (alignment
/// padding after `dimension`) is left untouched via `MaybeUninit<u32>` so
/// uninitialized struct padding bytes are never read as `u32`, and word 13
/// (`SamplerFeedbackMipRegion.Width` in `DESC1`, tail padding in `DESC`) is
/// zeroed. `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are rejected at every
/// [`ResourceDesc1`] entry point (`E_NOTIMPL` / `u64::MAX`) before reaching
/// `desc1_words`, so `SamplerFeedbackMipRegion` is never discarded on
/// sampler-feedback resources.
unsafe fn desc1_words(desc: *const ResourceDesc1) -> [u32; 14] {
    // SAFETY: caller ensures `desc` points to a readable 64-byte `ResourceDesc1`.
    let raw = unsafe {
        desc.cast::<[std::mem::MaybeUninit<u32>; 16]>()
            .read_unaligned()
    };
    let mut words = [0u32; 14];
    // SAFETY: word 0 (`dimension`) and words 2..13 (`alignment`..`flags`) are
    // initialized non-padding fields of `ResourceDesc1`.
    unsafe {
        words[0] = raw[0].assume_init();
        for i in 2..13 {
            words[i] = raw[i].assume_init();
        }
    }
    words
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8::GetResourceAllocationInfo2`, inferred
/// from the title's calls): [`allocation_info`] for 64-byte
/// `D3D12_RESOURCE_DESC1` descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let count = if descs.is_null() { 0 } else { count as usize };
    let total = place(
        (0..count).map(|i| {
            // SAFETY: the title passes `count` contiguous 64-byte descriptions.
            let desc1 = unsafe { descs.add(i).read_unaligned() };
            if desc1.is_sampler_feedback() {
                tracing::warn!(?desc1, "sampler feedback resources are not supported");
                None
            } else {
                Some(desc1.as_desc())
            }
        }),
        |i, info| {
            if !each.is_null() {
                // SAFETY: the title passes room for `count` entries.
                unsafe { each.add(i).write(info) };
            }
        },
    );
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give `u64::MAX`.
fn place(
    descs: impl Iterator<Item = Option<ResourceDesc>>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some((desc, one)) = desc.and_then(|desc| {
            let Some(one) = footprint(&desc) else {
                tracing::warn!(?desc, "no size for this resource");
                return None;
            };
            Some((desc, one))
        }) else {
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::trace!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heaps: the title makes one"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// No memory: an object at a loaded handle (`crate::mips`), whose
    /// texture is the handle's ([`create_at_address`]). The handle stands
    /// where an address would be.
    Handle(u64),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// For a title texture's host copy: the layout the title's barriers in
    /// the lists submitted so far left each subresource in, as the host
    /// has it (`crate::barriers`; applied as each list is submitted,
    /// `HostList::layouts_submitted`, under the submission lock). What the
    /// layer records of its own on the texture at a submission brackets
    /// from it (`crate::barriers::bracket`).
    layouts: std::sync::Mutex<Layouts>,
    /// Its mips, array slices (one for a volume) and planes.
    shape: [u32; 3],
    /// The bytes the host gives it.
    bytes: u64,
    /// The host texture's resource flags, as made (a description never
    /// changes): what the list's moves and [`HostTexture::title_written`]
    /// read in place of asking the texture (`GetDesc`) at every use.
    flags: u32,
    /// Whether its contents come from title memory ([`fills`]), for the
    /// memory line ([`census`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    filled: bool,
    /// Its contents went up at one of the title's events (`crate::texevents`,
    /// the video write-back) since it was made.
    fed: std::sync::atomic::AtomicBool,
    /// Diagnostics: a list recorded it in a write state since its last
    /// upload at a lock of a texture the host writes (`crate::texevents`
    /// `lock_written`; set in `HostList::uses`).
    #[cfg(feature = "diagnostics")]
    list_wrote: std::sync::atomic::AtomicBool,
    /// The formats outside its family it was made castable to
    /// (`crate::formatviews`): views in them are made of it
    /// (`crate::descriptor::host` `fits`). Empty for most.
    casts: Box<[u32]>,
    /// A view in one of [`HostTexture::casts`] was made of it
    /// ([`cast_at`]): counted while it lives.
    cast_viewed: std::sync::atomic::AtomicBool,
    /// For a texture of the layer's own, which no barrier of the title's
    /// is passed to: the legacy state it is in whenever no command of a
    /// list is using it otherwise. A list that needs another state for a
    /// use moves it there and back before it closes
    /// (`HostList::own_use`), so every list finds it there with no word
    /// from another. A depth texture's twins (unordered access), and the
    /// texture of a loaded handle (`crate::mips`) whose object this is
    /// ([`HostTexture::at_handle`]: the state its uploads' drains leave it
    /// in, which holds the views' reads and the copies out of it). None
    /// for a title texture's host copy.
    rest: Option<u32>,
    /// It lies in the alias pool's heap (`crate::poolheap::pooled`).
    pooled: bool,
}

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
struct Layouts {
    all: u32,
    each: Vec<u32>,
}

impl Layouts {
    fn new(layout: u32) -> Self {
        Self { all: layout, each: Vec::new() }
    }

    fn ranges(&self) -> Vec<([u32; 6], u32)> {
        if self.each.is_empty() {
            vec![(crate::barriers::WHOLE, self.all)]
        } else {
            self.each.iter().enumerate().map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout)).collect()
        }
    }

    fn stated(&mut self, shape: [u32; 3], sub: [u32; 6], layout: u32) {
        if sub[1] == 0 && sub[0] == u32::MAX {
            self.all = layout;
            self.each.clear();
            return;
        }
        let [mips, slices, planes] = shape;
        let Some(total) = (mips as usize)
            .checked_mul(slices as usize)
            .and_then(|n| n.checked_mul(planes as usize))
        else {
            return;
        };
        if total == 0 {
            return;
        }
        if sub[1] == 0 {
            let index = sub[0] as usize;
            if index >= total {
                return;
            }
            if self.each.is_empty() {
                if self.all == layout {
                    return;
                }
                self.each = vec![self.all; total];
            }
            if let Some(l) = self.each.get_mut(index) {
                *l = layout;
            }
        } else {
            // Enhanced-barrier counts can be `u32::MAX` (all remaining), so clamp
            // with saturating addition before comparing against shape bounds.
            let p_end = sub[4].saturating_add(sub[5]).min(planes);
            let s_end = sub[2].saturating_add(sub[3]).min(slices);
            let m_end = sub[0].saturating_add(sub[1]).min(mips);
            if sub[4] >= p_end || sub[2] >= s_end || sub[0] >= m_end {
                return;
            }
            if sub[4] == 0 && p_end == planes && sub[2] == 0 && s_end == slices && sub[0] == 0 && m_end == mips {
                self.all = layout;
                self.each.clear();
                return;
            }
            if self.each.is_empty() {
                if self.all == layout {
                    return;
                }
                self.each = vec![self.all; total];
            }
            let mips_len = mips as usize;
            let plane_stride = mips_len * (slices as usize);
            for plane in sub[4]..p_end {
                for slice in sub[2]..s_end {
                    let row = (slice as usize) * mips_len + (plane as usize) * plane_stride;
                    for mip in sub[0]..m_end {
                        if let Some(l) = self.each.get_mut(row + (mip as usize)) {
                            *l = layout;
                        }
                    }
                }
            }
        }
        if self.each.iter().all(|&l| l == layout) {
            self.all = layout;
            self.each.clear();
        }
    }
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only when the
    /// title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with.
    layout: u32,
    clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its twins were left out (`LARP_RAM_TWIN_LAZY`) or let go unused, and
    /// are made at the first ask ([`twinned`]); unset again only if the host
    /// refuses them. Written under the lock of `made`.
    twin_waits: std::sync::atomic::AtomicBool,
    /// Its part of [`TWINS_LEFT`] while they are.
    twin_left: LeftOut,
    /// Whether shaders may write it now, as the title's barriers say.
    turn: TwinTurn,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    locked: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    casts: Box<[u32]>,
    /// `LARP_CPU_HELP_TEXTURES` (CPU-HELP-2): where the making of its host
    /// copy ahead of first use stands (`crate::cpuhelp` `A_*`), and the
    /// helper's clock (µs) when it was queued or made ahead. Untouched with
    /// the class off.
    ahead: std::sync::atomic::AtomicU8,
    ahead_us: std::sync::atomic::AtomicU64,
    /// `LARP_STREAM_NAME` (STREAM-HELP-1): the helper's clock (µs) of each
    /// signal that named it before its first use (`crate::cpuhelp::stream`
    /// `S_*`). Untouched with the switch off.
    signal_us: [std::sync::atomic::AtomicU64; crate::cpuhelp::stream::SIGNALS],
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => Creation::PlacedView,
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null() && resource(this).host.evented.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_)) && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
fn evented_from_creation(this: This, kind: Creation) {
    evented_from_creation_inner(this, kind);
    // LARP_STREAM_NAME (STREAM-HELP-1): the creation's signal, once the
    // texture is in the table and marked as its events make it (a copy made
    // from here on is filled as a first use's would be).
    if !this.is_null() {
        crate::cpuhelp::stream::signal(this, crate::cpuhelp::stream::S_CREATE);
    }
}

fn evented_from_creation_inner(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    let placed = placed_at(address);
    for p in placed {
        let p = p as This;
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            crate::texevents::object_made(p, &host);
        }
    }
}

/// Whether placed texture `placed` lies within `size` bytes of its start.
fn within(placed: This, size: u64) -> bool {
    footprint(&resource(placed).desc).is_some_and(|f| f.size <= size)
}

/// For the memory line: host copies of title textures made since the
/// start.
pub(crate) static COPIES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every title texture alive (not buffers), by address: for the statements
/// that find a texture by address after the fact ([`host_copy_stated`]) and
/// the memory line. A texture leaves the table before it is freed.
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other's contents are the title memory's, which
/// nothing writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light.
/// With `crate::formatviews` such a view of a pair its table casts is a
/// view of the written texture itself ([`cast_at`]), and has no texture of
/// its own.
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one_texture(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    same_shape(&resource(other).desc, &r.desc).then_some(other)
}

/// Whether `d` describes a texture of a counted level chain and layers
/// and one sample (a level count of 0 asks for a full chain: not counted
/// here).
fn one_texture(d: &ResourceDesc) -> bool {
    d.dimension != BUFFER && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1
}

/// Whether a texture the host writes, described by `written`, and a view's
/// texture placed in its memory, described by `read`, have the same
/// dimension, size, levels and layers and uncompressed texels of one width
/// ([`alias_of`], [`cast_at`]).
fn same_shape(written: &ResourceDesc, read: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    one_texture(written)
        && written.dimension == read.dimension
        && written.width == read.width
        && written.height == read.height
        && written.mip_levels == read.mip_levels
        && written.depth_or_array_size == read.depth_or_array_size
        && written.flags & DEPTH == 0
        && target_format(written.format) == written.format
        && element(written.format).is_some_and(|e| e.1 == 1 && Some(e) == element(read.format))
}

/// Why a shader view placed in the memory of a texture the host writes, in
/// a format the pair table casts that texture's format to
/// (`crate::formatviews`), is left to the copy ([`cast_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// A shape [`alias_of`] would not take either.
    Shape,
    /// The texture's host copy is not castable to the format (made before
    /// the rule, without the host's answer, or refused).
    NotCastable,
}

/// For a shader view placed at `address` with the resource description
/// `desc` (words), in `format` (the view's): the title texture the host
/// writes there, if the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok`: that texture and its host copy (made now
/// if it is not: whether it is castable is known only once it is made),
/// castable to `format`, of the shape [`alias_of`] takes: the view is a
/// view of it. `Err`: why the view is left to the copy. `None`: no such
/// pair at that address.
#[track_caller]
pub(crate) fn cast_at(
    address: u64,
    desc: &[u32; 14],
    format: u32,
) -> Option<Result<(This, std::sync::Arc<HostTexture>), Left>> {
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let written = {
        // Under the table's lock: a texture leaves it before it is freed.
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        let written = *targets.get(&address)? as This;
        let w = &resource(written).desc;
        if !crate::formatviews::pair(w.format, format) {
            return None;
        }
        if !fills(&read) || !one_texture(&read) || !same_shape(w, &read) {
            return Some(Err(Left::Shape));
        }
        written
    };
    // shortcut: as for `alias_of`'s answer, the texture is used after the
    // table's lock is let go: the title releases a texture only after the
    // lists that name it ran, and rewrites the views placed at it.
    match hosted(written, true) {
        Some((copy, _)) if copy.casts().contains(&format) => Some(Ok((written, copy))),
        _ => Some(Err(Left::NotCastable)),
    }
}

/// Whether `texture` is the host copy of the title texture the host writes
/// at `address`. Makes none, and waits for none being made, which is then
/// taken for `texture`.
pub(crate) fn written_is(address: u64, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    // Under the table's lock to the end: a texture leaves it before it is
    // freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&at) = targets.get(&address) else { return false };
    // (Not waited for: the lock is held over a copy's making, which takes
    // the table's.)
    let made = match resource(at as This).host.made.try_lock() {
        Ok(made) => made,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return true,
    };
    made.as_ref().is_some_and(|(copy, _)| copy.texture == *texture)
}

/// Whether `this` is a texture [`texture_at`] made for views placed in
/// memory (not a title object).
pub(crate) fn made_for_views(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The title wrote texture `this`, one the host writes or wrote, by a lock:
/// its lock writes are its content events from now on ([`Hosted::locked`]).
/// Whether this is the first.
pub(crate) fn follow_locks(this: This) -> bool {
    !this.is_null() && !resource(this).host.locked.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Why a lock's write of texture `this` cannot go into its host copy, if
/// it cannot: a depth texture (the host copies whole subresources of depth
/// only, and one shaders also write has a colour twin the copy would miss;
/// the title locks none for writing) or one of several samples (no copy
/// from a buffer reaches it).
pub(crate) fn lock_excluded(this: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let d = &resource(this).desc;
    if d.flags & DEPTH != 0 {
        Some("depth")
    } else if d.sample_count > 1 {
        Some("multisampled")
    } else {
        None
    }
}

/// Texture `this`'s description as a line names it: dimension, width x
/// height x depth or layers, levels, format, flags, samples.
pub(crate) fn shape(this: This) -> String {
    let d = &resource(this).desc;
    let dimension = match d.dimension {
        2 => "1D",
        3 => "2D",
        TEXTURE_3D => "3D",
        _ => "?",
    };
    format!(
        "{dimension} {}x{}x{} levels {} format {} flags {:#x} samples {}",
        d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count
    )
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be; host copies are made on first use): a descriptor slot written
/// with a view of it waits (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
/// (`#[track_caller]`: `LARP_STREAM_NAME` counts the title-thread first uses
/// by the call site that asked.)
#[track_caller]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let site = std::panic::Location::caller();
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    // `LARP_CPU_HELP_TEXTURES` (CPU-HELP-2): uses are counted (a use of a
    // copy the helper is making waits for it here, timed).
    let counting = make && crate::cpuhelp::tex_mode() != crate::cpuhelp::TexMode::Off;
    let before = if counting { r.host.ahead.load(Relaxed) } else { 0 };
    let waited_since = if counting { crate::cpuhelp::use_begins(before) } else { None };
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if counting && made.is_some() {
        crate::cpuhelp::used(&r.host.ahead, &r.host.ahead_us, &r.host.signal_us, waited_since);
    }
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let started = counting.then(std::time::Instant::now);
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // In the layout the title created it with, as the host has that
        // layout (`crate::barriers`): the title's barriers of it start
        // there.
        let layout = crate::barriers::made_in(r.host.layout, r.desc.flags & 6 == 6);
        // A title's object at an address may be a member of the alias
        // pool, placed in its heap (`crate::poolheap`).
        let at = match r.backing {
            Backing::Address(at) if !r.host.placed.load(Relaxed) => at as usize,
            _ => 0,
        };
        let Some((texture, casts)) = host_texture(&r.desc, layout, clear, Some(&r.host.casts), at) else {
            r.host.refused.store(true, Relaxed);
            if let Some(t) = started {
                crate::cpuhelp::copy_made(&r.host.ahead, &r.host.ahead_us, &r.host.signal_us, site, before, None, t.elapsed());
            }
            return None;
        };
        crate::vramcut::census::made_by(windows::core::Interface::as_raw(&texture) as usize, site);
        // Over the name `host_texture` gave it: the title's object, and the
        // name the title gave that, for a report of a fault on the card.
        crate::host::name(&texture, || {
            format!(
                "title texture {this:p} {}x{} f{} flags {:#x}{}",
                r.desc.width,
                r.desc.height,
                r.desc.format,
                r.desc.flags,
                crate::object::title_name(this).map(|n| format!(" \"{n}\"")).unwrap_or_default()
            )
        });
        // (`LARP_RAM_TWIN_LAZY`: made at the first ask that needs it, `twinned`)
        let twin = if twin_lazy() {
            // MEM-PRO2 round 4: the depth textures with unordered access whose twins wait for
            // a first ask (the saving is these less [`TWINS_LAZY`]), for the RAM count's line.
            if r.desc.flags & 6 == 6 {
                TWINS_DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                r.host.twin_waits.store(true, Relaxed);
                r.host.twin_left.set(twin_estimate(&r.desc));
            }
            None
        } else {
            twin_texture(&r.desc, &texture)
        };
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::debug!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth textures: one with unordered access made"
            );
        }
        let mut host = HostTexture::new(texture, layout);
        host.filled = fills(&r.desc);
        if !casts.is_empty() {
            use crate::formatviews::{N, add};
            add(N::Made, 1);
            add(N::Alive, 1);
            add(N::AliveBytes, host.bytes);
            host.casts = casts;
        }
        COPIES_MADE.fetch_add(1, Relaxed);
        if let Some(t) = started {
            crate::cpuhelp::copy_made(
                &r.host.ahead,
                &r.host.ahead_us,
                &r.host.signal_us,
                site,
                before,
                Some(host.bytes),
                t.elapsed(),
            );
        }
        let host = std::sync::Arc::new(host);
        // A texture of the title's events: filled whole from title memory
        // now (what its last event left there), ahead of the next
        // submission, and fed from then on. Under the lock: a thread that
        // asks for the host copy finds it fed once its upload is queued.
        // So is one the host writes that the title wrote by a lock.
        if r.host.evented.load(Relaxed) || r.host.locked.load(Relaxed) {
            crate::texevents::object_made(this, &host);
        }
        *made = Some((host, twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    made.clone()
}

/// A statement of the title's said the memory of texture `resource` written
/// while it had no host copy (`crate::texevents` `feed`), or a slot made
/// inside a submission's drain found it so (`crate::descriptor`
/// `stated_late`): if slots wait for its copy, the copy is made now, and its
/// making fills it from the statement. Whether it was. `resource` may be
/// gone by now (whoever found it holds nothing of it): it is looked up and
/// held under the table's lock, which a texture leaves before it is freed,
/// and made with the lock let go (upstream #484). Letting the hold go may be
/// the last release: no caller holds a table's lock or is in `with_objects`.
#[track_caller]
pub(crate) fn host_copy_stated(resource: This) -> bool {
    let Some(title) = held_texture(resource as usize) else { return false };
    crate::descriptor::waits(resource as usize) && host_waits(title.get()) && hosted(title.get(), true).is_some()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// For the memory line ([`Census::by`]): the kinds of title textures by
/// the bind flags the title gave them (depth; else render target; else
/// unordered access; else none of these).
#[cfg(feature = "diagnostics")]
pub(crate) const KINDS: [&str; 4] = ["depth", "render target", "unordered access only", "none of these"];

/// For the memory line ([`Census::by`]): the size classes of host copies,
/// by their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) const SIZES: [&str; 5] = ["under 1 MiB", "1 to 4 MiB", "4 to 16 MiB", "16 to 64 MiB", "64 MiB and over"];

/// What [`census`] finds.
#[cfg(feature = "diagnostics")]
pub(crate) struct Census {
    /// Title textures with a host copy the host renders to or writes and
    /// those copies' bytes (colour twins included); title textures without
    /// a host copy and the bytes of title memory they are; host copies of
    /// textures the title fills and their bytes; of all title textures,
    /// the placed ones with a host copy; the bytes of the colour twins
    /// alone (the layer's own: the console has no second texture for a
    /// depth texture shaders write); and, of the host copies of placed
    /// textures the title fills, the bytes of those whose title memory is
    /// not mapped any more and of those a descriptor slot still shows (the
    /// card holds a texture the title has given up for as long as a slot
    /// shows it). The last two are estimates from every 16th such texture:
    /// asking Windows about the memory of all 16,000 takes too long.
    pub(crate) counts: [u64; 10],
    /// Title textures with a host copy, by where the title's object lies
    /// (0: in the alias pool's reservation, `crate::regions::pool_ranges`;
    /// 1: elsewhere), by [`KINDS`] and by the [`SIZES`] of the host copy:
    /// how many, and the host copies' bytes (twins not included).
    pub(crate) by: [[[[u64; 2]; SIZES.len()]; KINDS.len()]; 2],
    /// Title textures with no host copy yet, by the same place: how many,
    /// and the bytes of title memory they are.
    pub(crate) unmade: [[u64; 2]; 2],
    /// The largest host copies, largest first: their bytes and what they
    /// are.
    pub(crate) largest: Vec<(u64, String)>,
    /// Depth textures' twins ([`Twin`]): colour twins, depth plane twins
    /// and through buffers, how many and their bytes (0 to 5); the colour
    /// twins and the plane twins ever asked for ([`Twin::asked`]), how many
    /// and their bytes (6 to 9); the depth textures none of whose twins was
    /// ever asked for, and the bytes of all their twins and through
    /// buffers (10, 11).
    pub(crate) twins: [u64; 12],
    /// The textures with a host copy whose object lies in the alias pool:
    /// their title memory (start, end) and their host copies' bytes.
    pub(crate) in_pool: Vec<(usize, usize, u64)>,
    /// Every texture whose object lies in the alias pool, with a host copy
    /// or not: its title memory (start, end), its host copy's bytes (0:
    /// none yet) and its kind (an index of [`KINDS`]).
    pub(crate) pool_all: Vec<(usize, usize, u64, usize)>,
}

/// For the memory lines: the title textures alive and their host copies
/// ([`Census`]), in one walk of the table.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> Census {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 16;
    const LARGEST: usize = 10;
    const MIB: u64 = 1 << 20;
    let mut c = Census {
        counts: [0; 10],
        by: [[[[0; 2]; SIZES.len()]; KINDS.len()]; 2],
        unmade: [[0; 2]; 2],
        largest: Vec::new(),
        twins: [0; 12],
        in_pool: Vec::new(),
        pool_all: Vec::new(),
    };
    let count = &mut c.counts;
    let mut placed_filled = 0u64;
    // Asked before the table is locked: no lock of the reservations' is
    // held with it.
    let pool = crate::regions::pool_ranges();
    let mut sizes: Vec<(u64, usize)> = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let start = r.data() as usize;
        let place = usize::from(!(matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e)));
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if place == 0 {
            let kind = match r.desc.flags {
                f if f & 2 != 0 => 0,
                f if f & 1 != 0 => 1,
                f if f & 4 != 0 => 2,
                _ => 3,
            };
            let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
            c.pool_all.push((start, start + title, made.as_ref().map_or(0, |(host, _)| host.bytes), kind));
        }
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
                let kind = match r.desc.flags {
                    f if f & 2 != 0 => 0,
                    f if f & 1 != 0 => 1,
                    f if f & 4 != 0 => 2,
                    _ => 3,
                };
                let size = match host.bytes {
                    b if b < MIB => 0,
                    b if b < 4 * MIB => 1,
                    b if b < 16 * MIB => 2,
                    b if b < 64 * MIB => 3,
                    _ => 4,
                };
                let cell = &mut c.by[place][kind][size];
                cell[0] += 1;
                cell[1] += host.bytes;
                sizes.push((host.bytes, at));
                if place == 0 {
                    let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
                    c.in_pool.push((start, start + title, host.bytes));
                }
                if let Some(t) = twin {
                    let mut all_bytes = t.colour.bytes;
                    c.twins[0] += 1;
                    c.twins[1] += t.colour.bytes;
                    let colour_asked = t.asked[0].load(Relaxed);
                    if colour_asked {
                        c.twins[6] += 1;
                        c.twins[7] += t.colour.bytes;
                    }
                    let mut plane_asked = false;
                    if let Some(p) = &t.plane {
                        all_bytes += p.bytes;
                        c.twins[2] += 1;
                        c.twins[3] += p.bytes;
                        plane_asked = t.asked[1].load(Relaxed);
                        if plane_asked {
                            c.twins[8] += 1;
                            c.twins[9] += p.bytes;
                        }
                    }
                    if let Some(through) = &t.through {
                        // As `crate::hostmem` counts a buffer.
                        // SAFETY: a plain query of a live resource.
                        let bytes = unsafe { through.GetDesc() }.Width.next_multiple_of(KIB_64);
                        all_bytes += bytes;
                        c.twins[4] += 1;
                        c.twins[5] += bytes;
                    }
                    if !colour_asked && !plane_asked {
                        c.twins[10] += 1;
                        c.twins[11] += all_bytes;
                    }
                }
            }
            None => {
                let bytes = footprint(&r.desc).map_or(0, |f| f.size);
                count[2] += 1;
                count[3] += bytes;
                c.unmade[place][0] += 1;
                c.unmade[place][1] += bytes;
            }
        }
    }
    sizes.sort_unstable_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
    for &(bytes, at) in sizes.iter().take(LARGEST) {
        // SAFETY: as above, under the same lock.
        let r = unsafe { &*(at as *const Resource) };
        let (width, height, slices, mips, format) = r.desc.brief();
        let start = r.data() as usize;
        let in_pool = matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e);
        let twin = r
            .host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|(_, t)| t.as_ref().map(|t| t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes)));
        c.largest.push((
            bytes,
            format!(
                "{width}x{height}x{slices} {mips} mips f{format}{} flags {:#x}, {:.1} MiB{} ({:.1} MiB of title memory), {}, \
                 {} at {start:#x}",
                if r.desc.sample_count > 1 { format!(" {} samples", r.desc.sample_count) } else { String::new() },
                r.desc.flags,
                bytes as f64 / MIB as f64,
                twin.map_or(String::new(), |t| format!(" and twins {:.1} MiB", t as f64 / MIB as f64)),
                footprint(&r.desc).map_or(0, |f| f.size) as f64 / MIB as f64,
                creation(at as This).name(),
                if in_pool { "in the alias pool" } else { "outside the alias pool" },
            ),
        ));
    }
    c
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for a texture described by `desc`.
fn host_bytes(desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: a plain query on a live device.
    unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
}

impl HostTexture {
    /// The host copy of a title texture, made in host layout `layout`.
    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = host_bytes(desc);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            layouts: std::sync::Mutex::new(Layouts::new(layout)),
            shape: shape_of(&texture, &desc),
            pooled: crate::poolheap::pooled(&texture),
            texture,
            bytes,
            flags: desc.Flags.0 as u32,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
        }
    }

    /// A texture of the layer's own that rests in legacy state `rest`
    /// ([`HostTexture::rest`]).
    fn own(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        let mut own = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    /// The host copy of a resource object at a loaded handle
    /// (`crate::mips`): the handle's own texture, which rests in `rest`
    /// ([`HostTexture::rest`]). Its bytes on the card are counted with the
    /// handle's texture (`crate::texevents`), not here.
    fn at_handle(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own
    }

    /// The state it rests in, if it is a texture of the layer's own
    /// ([`HostTexture::rest`]).
    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// Whether it lies in the alias pool's heap, where its memory may be
    /// other members' too.
    pub(crate) fn pooled(&self) -> bool {
        self.pooled
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        self.layouts.lock().unwrap_or_else(|e| e.into_inner()).ranges()
    }

    /// A barrier of the title's in a list now submitted leaves the
    /// subresources `sub` (a barrier's range) in host layout `layout`.
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32) {
        self.layouts.lock().unwrap_or_else(|e| e.into_inner()).stated(self.shape, sub, layout);
    }

    /// The layout of flattened subresource `subresource` after the lists
    /// submitted so far, or `None` if out of range for `self.shape`.
    pub(crate) fn layout_of(&self, subresource: u32) -> Option<u32> {
        let [mips, slices, planes] = self.shape;
        let total = mips.checked_mul(slices)?.checked_mul(planes)?;
        if subresource >= total {
            return None;
        }
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if layouts.each.is_empty() {
            Some(layouts.all)
        } else {
            layouts.each.get(subresource as usize).copied()
        }
    }

    /// Its mips, array slices and planes.
    pub(crate) fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// The bytes the host gives it ([`HostTexture::bytes`]).
    pub(crate) fn host_bytes(&self) -> u64 {
        self.bytes
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self.cast_viewed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote.swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

/// Host textures for CPU tests of what a list says of them: no device, and
/// an interface that answers its reference counting alone.
#[cfg(test)]
pub(crate) mod host_texture_test_support {
    use super::{HOST_TEXTURES, HostTexture, Layouts};
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::core::{GUID, HRESULT, Interface};

    type This = *mut core::ffi::c_void;

    #[repr(C)]
    struct Vtbl {
        query: unsafe extern "system" fn(This, *const GUID, *mut This) -> HRESULT,
        add_ref: unsafe extern "system" fn(This) -> u32,
        release: unsafe extern "system" fn(This) -> u32,
    }

    unsafe extern "system" fn query(_: This, _: *const GUID, out: *mut This) -> HRESULT {
        // SAFETY: the caller's out pointer.
        unsafe { *out = std::ptr::null_mut() };
        HRESULT(0x8000_4002_u32 as i32)
    }

    unsafe extern "system" fn count(_: This) -> u32 {
        1
    }

    static VTBL: Vtbl = Vtbl { query, add_ref: count, release: count };

    /// One of the layer's own with `flags`, resting in legacy state `rest`.
    pub(crate) fn resting_texture(rest: u32, flags: u32) -> std::sync::Arc<HostTexture> {
        let mut t = std::sync::Arc::try_unwrap(host_texture([1, 1, 1], flags)).ok().expect("just made");
        t.rest = Some(rest);
        std::sync::Arc::new(t)
    }

    /// A resource that is nothing but its identity: no method but `IUnknown`'s may be called.
    pub(crate) fn resource_interface() -> ID3D12Resource {
        let object: &'static &'static Vtbl = Box::leak(Box::new(&VTBL));
        // SAFETY: an interface pointer whose IUnknown slots answer and which is never freed.
        unsafe { ID3D12Resource::from_raw(std::ptr::from_ref(object).cast_mut().cast()) }
    }

    /// One of `shape` and `flags`, in layout COMMON.
    pub(crate) fn host_texture(shape: [u32; 3], flags: u32) -> std::sync::Arc<HostTexture> {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::sync::Arc::new(HostTexture {
            texture: resource_interface(),
            layouts: std::sync::Mutex::new(Layouts::new(crate::barriers::LAYOUT_COMMON)),
            shape,
            bytes: 0,
            flags,
            filled: false,
            fed: false.into(),
            #[cfg(feature = "diagnostics")]
            list_wrote: false.into(),
            casts: Box::default(),
            cast_viewed: false.into(),
            rest: None,
            pooled: false,
        })
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
    }
}

/// How many planes `format` has, kept in `slots` (upstream #527); 1 where `probe` has no answer.
fn plane_count(slots: &[std::sync::OnceLock<u8>], format: i32, probe: impl FnOnce() -> Option<u8>) -> u8 {
    match slots.get(format as usize) {
        Some(slot) => crate::host::cached_feature(slot, probe),
        None => probe(),
    }
    .unwrap_or(1)
    .max(1)
}

#[cfg(test)]
mod plane_count_tests {
    use super::plane_count;
    use std::sync::OnceLock;

    #[test]
    fn caches_success_by_device_and_format_and_retries_errors() {
        let a = [const { OnceLock::new() }; 3];
        let b = [const { OnceLock::new() }; 3];
        assert_eq!(plane_count(&a, 1, || None), 1);
        assert_eq!(plane_count(&a, 1, || Some(2)), 2);
        assert_eq!(plane_count(&a, 2, || Some(1)), 1);
        assert_eq!(plane_count(&b, 1, || Some(1)), 1);
        assert_eq!(plane_count(&a, 1, || panic!("re-probed a cached format")), 2);
        assert_eq!(plane_count(&[], 1, || Some(2)), 2);
    }
}

/// The mips, array slices (one for a volume) and planes of host texture
/// `texture`, of description `desc`.
fn shape_of(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> [u32; 3] {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_RESOURCE_DIMENSION_TEXTURE3D, ID3D12Device,
    };
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: texture is live and the output owns the returned device reference.
    let planes = if unsafe { texture.GetDevice(&mut device) }.is_ok()
        && let Some(device) = device
    {
        // Both references are live during the comparison. Foreign devices
        // (including test devices) must never populate the host's slots.
        let slots = crate::host::host_if_initialized()
            .filter(|host| windows::core::Interface::as_raw(&host.device) == windows::core::Interface::as_raw(&device))
            .map_or(&[][..], |host| host.plane_counts());
        plane_count(slots, desc.Format.0, || {
            let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 1 };
            // SAFETY: info is writable and matches FORMAT_INFO and its size.
            unsafe {
                device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut info).cast(), size_of_val(&info) as u32)
            }.ok()?;
            Some(info.PlaneCount)
        })
    } else {
        1
    };
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    [u32::from(desc.MipLevels).max(1), slices.max(1), u32::from(planes)]
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory lines.
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[track_caller]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// A title texture's host copy, shared, for a list to hold.
#[track_caller]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// Keeps a title texture referenced until dropped.
pub(crate) struct Held(This);

// SAFETY: `This` is a synchronized refcounted title resource address.
unsafe impl Send for Held {}

impl Held {
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// Pins a live title texture at `address` if it is still registered in [`TEXTURES`].
pub(crate) fn held_texture(address: usize) -> Option<Held> {
    if address == 0 {
        return None;
    }
    let all = textures();
    let this = address as This;
    // Built only when pinned: `then_some(Held(..))` built (and dropped, so
    // released) a `Held` on every refusal, a release of a reference never
    // taken on a texture that may be freed (found by CPU-HELP-2's test of a
    // refused pin, 12-11; the DLSS-RR pins were exposed to it too).
    if all.contains(&address) && object::add_ref_alive(this) { Some(Held(this)) } else { None }
}

impl Held {
    /// Lets the texture go, with what the release returns (0: this was its
    /// last reference and it is freed now, on this thread).
    pub(crate) fn release(self) -> u32 {
        let this = self.0;
        std::mem::forget(self);
        resource_release(this)
    }
}

/// CPU-HELP-2: the class state of title texture `this` (`crate::cpuhelp`
/// `A_*`) and its clock, unless it is a buffer or the host refused it.
/// `this` is alive (named by the title in a call, or pinned).
pub(crate) fn ahead_cell<'a>(
    this: This,
) -> Option<(&'a std::sync::atomic::AtomicU8, &'a std::sync::atomic::AtomicU64)> {
    let r = resource(this);
    (r.desc.dimension != BUFFER && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed))
        .then_some((&r.host.ahead, &r.host.ahead_us))
}

/// STREAM-HELP-1: the signal clocks of title texture `this` (`None` for a
/// buffer). `this` is alive (named by the title in the call that signals).
pub(crate) fn signal_cells<'a>(
    this: This,
) -> Option<&'a [std::sync::atomic::AtomicU64; crate::cpuhelp::stream::SIGNALS]> {
    let r = resource(this);
    (r.desc.dimension != BUFFER).then_some(&r.host.signal_us)
}

/// LARP-RAM-CUT-1 (`crate::ramcut`): the title memory `[start, end)` of every
/// title texture whose host copy is made (the card holds its texels), sorted
/// by start; objects at a loaded handle hold no title memory and are left out.
pub(crate) fn hosted_title_ranges() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let all = textures();
    for &at in all.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        if matches!(r.backing, Backing::Handle(_)) {
            continue;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        let size = footprint_size(&r.desc);
        if made && size != 0 {
            let start = r.data() as usize;
            out.push((start, start + size));
        }
    }
    drop(all);
    out.sort_unstable();
    out
}

/// STREAM-HELP-1: the bytes texture `desc` takes in title memory (0 for a
/// layout the host does not know).
pub(crate) fn footprint_size(desc: &ResourceDesc) -> usize {
    footprint(desc).map_or(0, |f| f.size as usize)
}

/// CPU-HELP-2: whether title texture `this` has its host copy; `None` while
/// another thread holds its copy's lock (not waited for on the title's
/// thread: asked again at its next naming).
pub(crate) fn has_copy(this: This) -> Option<bool> {
    match resource(this).host.made.try_lock() {
        Ok(made) => Some(made.is_some()),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner().is_some()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// CPU-HELP-2: the helper makes pinned title texture `this`'s host copy
/// ahead of its first use, by the first use's own path ([`hosted`]).
pub(crate) fn make_ahead(this: This) -> crate::cpuhelp::AheadMade {
    use crate::cpuhelp::{A_AHEAD, A_USED, AheadMade};
    let r = resource(this);
    match hosted(this, true) {
        None => AheadMade::Refused,
        // Made by this call (the helper's making marks it made ahead), or
        // by a first use that came first.
        Some(_) if matches!(r.host.ahead.load(std::sync::atomic::Ordering::Relaxed), A_AHEAD | A_USED) => AheadMade::Made,
        Some(_) => AheadMade::Already,
    }
}

/// CPU-HELP-2's positive control (`LARP_CPU_HELP_PLANT=1`) and its tests: a
/// title texture object as the title's creation makes one (64x64 RGBA8, at
/// memory of its own, in the table of textures, one reference), never handed
/// to the title.
pub(crate) fn plant_texture() -> This {
    const TEXTURE2D: u32 = 3;
    const RGBA8: u32 = 28;
    let desc = ResourceDesc {
        dimension: TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: RGBA8,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0,
    };
    let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    // Its memory: 16 KB of its own for the run (a planted object is made
    // twice a run at most).
    let memory: &'static mut [u8] = Box::leak(vec![0u8; 64 * 64 * 4].into_boxed_slice());
    let resource = new_resource(desc, heap, 0, Backing::Address(memory.as_mut_ptr()), 0, std::ptr::null(), &[]);
    let this: This = Box::into_raw(resource).cast::<Object>().cast_const();
    textures().insert(this as usize);
    object::add_ref(this);
    this
}

/// Tests: texture `this` as the host refusing it leaves it (its first use's
/// path would create the host device, which tests must not).
#[cfg(test)]
pub(crate) fn refuse_for_test(this: This) {
    resource(this).host.refused.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// A title object's release, as the title's Release calls it: the references
/// left.
pub(crate) fn release_title_object(this: This) -> u32 {
    resource_release(this)
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
#[track_caller]
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

/// [`host_side`], with the texture's twins made now if `LARP_RAM_TWIN_LAZY`
/// left them out ([`twinned`]): for the asks that use the twin (an
/// unordered access view or barrier of a depth texture). As [`host_side`]
/// with the switch off.
#[track_caller]
pub(crate) fn host_side_twinned(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    twinned(this)
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    !this.is_null() && !resource(this).host.host_written.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    resource(this).host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// The host description `d` ([`host_desc`]) of a texture in the alias pool,
/// with the render target flag added where `rule` (flags, format, samples)
/// takes it ([`crate::barriers::clearable`]): its zeros are then made by a
/// clear instead of a copy. [`host_desc`] itself stays as it is, as it also
/// describes textures outside the pool, and a texture is made with this
/// description only where the pool places it ([`host_texture`]): the member
/// the pool lays out and the copy placed for it must agree on the flags
/// (`crate::poolheap` compares them).
fn clearable_desc_with(mut d: ResourceDesc, rule: impl Fn(u32, u32, u32) -> bool) -> ResourceDesc {
    const TARGET: u32 = 1;
    if rule(d.flags, d.format, d.sample_count) {
        d.flags |= TARGET;
    }
    d
}

/// [`clearable_desc_with`] by the host's own rule.
fn clearable_desc(d: ResourceDesc) -> ResourceDesc {
    clearable_desc_with(d, crate::barriers::clearable)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Box<[u32]>)> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let d = host_desc(desc);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() { "texture" } else { "placed texture" };
    let name = |t: &ID3D12Resource, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                d.flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = larp_tracy::zone!("host texture: placed in a heap");
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32);
        let texture = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        name(&texture, false);
        crate::host::note_texture(what, &texture);
        return Some((texture, Box::default()));
    };
    let device = host.device10()?;
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let pooled = std::cell::Cell::new(false);
    // In the pool the copy is made with the render target flag where the
    // rule gives it ([`clearable_desc`]), as the member was laid out. Where
    // the pool gives it no place, the copy is made as ever, without the
    // flag, and is given its zeros by a copy; so is one the pool's heap
    // refuses below.
    let flagged = at != 0 && clearable_desc(d).flags != d.flags;
    let pool_plain = if flagged {
        D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAGS(plain.Flags.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0), ..plain }
    } else {
        plain
    };
    let pool_desc1 = D3D12_RESOURCE_DESC1 { Flags: pool_plain.Flags, ..desc1 };
    let in_pool = if at != 0 { crate::poolheap::texture(at, &pool_plain) } else { None };
    let make = |casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> =
            casts.iter().map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32)).collect();
        let mut texture: Option<ID3D12Resource> = None;
        if let Some((pool_heap, offset)) = &in_pool {
            let _zone = larp_tracy::zone!("host texture: CreatePlacedResource2");
            // SAFETY: as the committed creation below, in a live heap at
            // an offset of its layout's.
            let _slow = crate::slowcalls::within("CreatePlacedResource2 (a texture in the alias pool)");
            let made = unsafe {
                device.CreatePlacedResource2(
                    pool_heap,
                    *offset,
                    &pool_desc1,
                    D3D12_BARRIER_LAYOUT(state as i32),
                    clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                    (!formats.is_empty()).then_some(formats.as_slice()),
                    &mut texture,
                )
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if crate::poolheap::hold(&t, pool_heap) => {
                    pooled.set(true);
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        let _zone = larp_tracy::zone!("host texture: CreateCommittedResource3");
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let mut slow = crate::slowcalls::within("CreateCommittedResource3");
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                (!formats.is_empty()).then_some(formats.as_slice()),
                &mut texture,
            )
        };
        slow.ended(|| crate::slowcalls::resource(&plain, "on its own"));
        made.map(|()| texture)
    };
    let mut made = make(&casts);
    if !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        made = make(&casts);
    }
    match made {
        Ok(Some(t)) => {
            // (One placed in the alias pool's heap is counted with the heap.)
            if !pooled.get() {
                // LARP_CPU_HELP_CARD: a committed host copy (no other resource
                // shares its memory) may have same-bytes copies left out.
                crate::cpuhelp::note_committed(&t);
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
                if let Some(priority) = crate::residency::for_texture_flags(d.flags) {
                    crate::residency::set_resource(&host.device, &t, priority);
                }
            }
            name(&t, !casts.is_empty());
            crate::host::note_texture(what, &t);
            Some((t, casts.into_boxed_slice()))
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// SHADER-PGO (`crate::shaderprofile`): a texture's dimension (2 one, 3 two, 4 three), its
/// width, height and depth or layers, its levels and its format; `None` for buffers.
pub(crate) fn texture_shape(this: This) -> Option<(u32, [u32; 3], u32, u32)> {
    if this.is_null() {
        return None;
    }
    let d = &resource(this).desc;
    (d.dimension != BUFFER).then(|| (d.dimension, [d.width as u32, d.height, d.depth_or_array_size.into()], d.mip_levels.into(), d.format))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            // Not memory: what the object's GPU address answers.
            Backing::Handle(handle) => handle as *mut u8,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let resource = new_resource(desc, heap, heap_flags, backing, state, clear, casts);
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        if !fills(&desc) {
            TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(resource.data() as u64, at);
            object_changed(resource.data() as u64);
        }
    }
    // A buffer at a piece's address (`crate::pieces`) is no title buffer:
    // binds there are the piece's buffer's.
    if desc.dimension == BUFFER && !crate::pieces::holds(resource.data() as u64, desc.width) {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// A resource of the layer's, not yet in any table and not handed out.
fn new_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
) -> Box<Resource> {
    Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            made: std::sync::Mutex::new(None),
            layout,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            refused: std::sync::atomic::AtomicBool::new(false),
            twin_waits: std::sync::atomic::AtomicBool::new(false),
            twin_left: LeftOut::default(),
            turn: TwinTurn::created_in(layout),
            placed: std::sync::atomic::AtomicBool::new(false),
            evented: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            locked: std::sync::atomic::AtomicBool::new(false),
            casts: casts.into(),
            ahead: std::sync::atomic::AtomicU8::new(0),
            ahead_us: std::sync::atomic::AtomicU64::new(0),
            signal_us: [const { std::sync::atomic::AtomicU64::new(0) }; crate::cpuhelp::stream::SIGNALS],
        },
    })
}

impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: whoever looks at the ones in
        // it does so under its lock.
        if self.desc.dimension != BUFFER {
            textures().remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            crate::texevents::object_released(std::ptr::from_ref::<Resource>(self).cast());
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                    targets.remove(&at);
                    object_changed(at);
                }
            }
            // One the title created at an address ([`ADDRESSED`]; those
            // `texture_at` makes are marked placed).
            if let Backing::Address(at) = self.backing
                && self.desc.dimension != BUFFER
                && !self.host.placed.load(std::sync::atomic::Ordering::Relaxed)
            {
                let mut addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(objects) = addressed.get_mut(&(at as u64)) {
                    let this = std::ptr::from_ref::<Resource>(self) as usize;
                    objects.retain(|&o| o != this);
                    if objects.is_empty() {
                        addressed.remove(&(at as u64));
                        object_changed(at as u64);
                    }
                }
            }
        }
        // Retire staged views before taking the host copy: kept views hold a
        // host resource clone that must drop first.
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        // CPU-HELP-2: a texture queued to be made ahead leaves the queue
        // (under its lock) before it is freed; one made ahead and never used
        // is counted.
        if self.desc.dimension != BUFFER {
            let state = self.host.ahead.load(std::sync::atomic::Ordering::Relaxed);
            if state != crate::cpuhelp::A_NONE {
                crate::cpuhelp::texture_freed(
                    std::ptr::from_ref::<Resource>(self) as usize,
                    state,
                    made.as_ref().map_or(0, |(h, _)| h.bytes),
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault). (A staged
            // view of the texture not yet let go holds it too,
            // `crate::descriptor::stage`'s `Kept::texture`.)
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::debug!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset holds its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::copyback::buffers::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // After the tables above: this release may bring a look at the slots
        // of a replaced pool layout, on any thread, and that look asks the
        // shadow table whether a slot still shows this buffer's copy
        // (`crate::descriptor`'s `still_shows`). Told first, the look could
        // find the buffer still registered, keep the slot and hand the heap
        // to eviction. A texture left its table at its last release
        // ([`unlist`]), before this drop.
        if let Backing::Address(at) = self.backing {
            crate::poolheap::gone(std::ptr::from_ref::<Resource>(self) as usize, at as usize);
        }
        // The title's last Release of an object at a loaded handle: the
        // object names the handle no longer (its host copy, the handle's
        // texture, was retired above with the lists that hold it).
        if let Backing::Handle(handle) = self.backing {
            crate::mips::object_gone(handle);
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(heap, heap_flags, desc, crate::barriers::state_layout(state), clear, &[], iid, out)
}

/// [`create_committed`] with the title's castable formats (`casts`), a
/// texture in `layout` (a `D3D12_BARRIER_LAYOUT`).
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn committed(
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let made = hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        layout,
        clear,
        casts,
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Committed);
    }
    made
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked. The
/// castable formats are kept for the host copy (`crate::formatviews`;
/// the title's calls read pass none: counted, the first said).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let desc = if desc.is_null() {
        None
    } else {
        // SAFETY: when non-null, the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
        let desc1 = unsafe { desc.read_unaligned() };
        if desc1.is_sampler_feedback() {
            tracing::warn!(?desc1, "sampler feedback resources are not supported");
            if !out.is_null() {
                // SAFETY: checked non-null; the title passes room for a pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return E_NOTIMPL;
        }
        Some(desc1.as_desc())
    };
    let casts: &[u32] = if castable_count == 0 || castable.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }
    };
    if !casts.is_empty() {
        crate::formatviews::add(crate::formatviews::N::TitleLists, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::debug!(
                ?desc,
                ?casts,
                "format views: the title made a committed resource with a castable list (said once; counted)"
            );
        });
    }
    let desc_ptr = desc.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    committed(heap, heap_flags, desc_ptr, layout, clear, casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptors are rejected at
/// every [`ResourceDesc1`] entry point (`E_NOTIMPL` / `u64::MAX`), so
/// `SamplerFeedbackMipRegion` is never discarded on sampler-feedback
/// resources.
pub(crate) extern "system" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc1,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is non-null; the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
    let desc1 = unsafe { desc.read_unaligned() };
    if desc1.is_sampler_feedback() {
        tracing::warn!(?desc1, "sampler feedback resources are not supported");
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(std::ptr::null()) };
        }
        return E_NOTIMPL;
    }
    // Read raw words from the caller's `D3D12_RESOURCE_DESC1` pointer before
    // `as_desc()` constructs a Rust `ResourceDesc` with uninitialized padding.
    // SAFETY: `desc` is non-null; the title passes a readable 64-byte `D3D12_RESOURCE_DESC1`.
    let (words, desc) = (unsafe { desc1_words(desc) }, desc1.as_desc());
    if address == 0 {
        return E_INVALIDARG;
    }
    if crate::mips::is_handle(address) {
        return at_handle(address, desc, &words, layout, clear, iid, out);
    }
    // A texture object of the title's in the streaming arena: in a
    // resource's chunk, where a loaded texture's object is at its handle,
    // it is counted (`crate::mips::arena_texture`).
    if !this.is_null() && desc.dimension != BUFFER && crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, false, &words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let made = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        layout,
        clear,
        &[],
        iid,
        out,
    );
    // A member of the alias pool, if it lies there (`crate::poolheap`):
    // with its host copy's description, a buffer's as
    // `crate::shadow` makes the copy of memory the GPU owns.
    if made == S_OK && !this.is_null() && !out.is_null() {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        if desc.dimension == BUFFER {
            let size = desc.width.next_multiple_of(1 << 16);
            crate::poolheap::member(
                object,
                address as usize,
                (address + desc.width) as usize,
                crate::poolheap::buffer_desc(size),
                Box::default(),
            );
        } else if let Some(title) = footprint(&desc) {
            // (With the flag [`host_texture`] adds to the copy placed in the
            // pool: the layout is made for that description.)
            let d = clearable_desc(host_desc(&desc));
            // SAFETY: the description has the host layout (as in
            // `host_texture`).
            let plain = unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() };
            // (The title gives an object at an address no castable list.)
            let casts = if crate::formatviews::casting().is_some() {
                crate::formatviews::casts_for(d.format, d.flags, d.sample_count, &[])
            } else {
                Vec::new()
            };
            crate::poolheap::member(object, address as usize, (address + title.size) as usize, plain, casts.into_boxed_slice());
        }
    }
    // The title's own texture objects at addresses (not those `texture_at`
    // makes, which pass no device): placed views of their memory are
    // theirs ([`object_at`]).
    if made == S_OK && !this.is_null() && desc.dimension != BUFFER {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        ADDRESSED.lock().unwrap_or_else(|e| e.into_inner()).entry(address).or_default().push(object);
        object_changed(address);
        evented_from_creation(object as This, Creation::Address);
    }
    made
}

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
fn at_handle(
    handle: u64,
    desc: ResourceDesc,
    words: &[u32; 14],
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let (texture, rest) = match crate::mips::object_asked(handle, words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest) => (texture, rest),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let mut resource = new_resource(desc, DEFAULT, 0, Backing::Handle(handle), COMMON, clear, &[]);
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest));
    *resource.host.made.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((host, None));
    resource.host.host_written.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
static ADDRESSED: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A texture at an address ([`textures_at`]). An entry of the title's own
/// holds its resource until the entry drops (upstream #484); those made for
/// placed views live for the run.
pub(crate) struct AtAddress {
    _pin: Option<Held>,
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there).
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

impl AtAddress {
    /// For callers that keep the resource alive themselves until the entry drops.
    pub(crate) fn unpinned(
        resource: This,
        placed: bool,
        desc: ResourceDesc,
        host: Option<std::sync::Arc<HostTexture>>,
    ) -> Self {
        Self { _pin: None, resource, placed, desc, host }
    }
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
///
/// Dropping an entry may be the last release of the title's object: callers
/// drop them with no table's lock and not inside `with_objects`.
pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    let at = |this: This, pin: Option<Held>| {
        let r = resource(this);
        let host = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.clone());
        AtAddress { placed: pin.is_none(), _pin: pin, resource: this, desc: r.desc, host }
    };
    // Kept for the run ([`PLACED_TEXTURES`]).
    let mut found: Vec<AtAddress> = placed_at(address).into_iter().map(|r| at(r as This, None)).collect();
    // Held under the table's lock (a texture leaves it before it is freed); a
    // copy another thread is making is waited for with the lock let go.
    let held: Vec<Held> = ADDRESSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&address)
        .into_iter()
        .flatten()
        .filter(|&&r| object::add_ref_alive(r as This))
        .map(|&r| Held(r as This))
        .collect();
    found.extend(held.into_iter().map(|pin| at(pin.get(), Some(pin))));
    found.retain(|t| fills(&t.desc));
    found
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&address) {
        return Some(ObjectAt::HostWritten);
    }
    ADDRESSED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&address)
        .then_some(ObjectAt::Created)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let fed = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) { "the title fills it" } else { "the host writes it" },
            if evented(this) { "from the title's events" } else { "not from the title's events" },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed); the textures for placed
    // views are kept for the run.
    if let Some(v) = viewed {
        let all = textures();
        if all.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        for &o in addressed.get(&address).into_iter().flatten().filter(|&&o| Some(o as This) != viewed) {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    let placed = placed_at(address);
    for p in placed.into_iter().filter(|&p| Some(p as This) != viewed) {
        let _ = write!(out, "; for placed views {}", one(p as This));
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): a staged view of a placed texture there
/// (`crate::descriptor::stage`) is made again at its next use.
fn object_changed(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture: width and height
/// halved `first` times (at least 1), `first` fewer levels.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // SAFETY: 56 bytes in the description's layout.
    let mut d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    d.width = (d.width >> first.min(63)).max(1);
    d.height = (d.height >> first.min(31)).max(1);
    d.mip_levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX)) as u16;
    let mut out = [0u32; 14];
    // SAFETY: as above, into 56 bytes.
    unsafe { out.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(d) };
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&d)?;
    Some(t.planes.first()?.layout.clone())
}

/// The description [`placed_host_texture`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d = host_desc(&d);
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    Some(unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() })
}

/// A host texture for a texture the title placed in memory, with the
/// resource description `desc` (words), made in the copy destination state.
pub(crate) fn placed_host_texture(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    const COPY_DEST: u32 = 0x400;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    host_texture(&d, COPY_DEST, std::ptr::null(), None, 0).map(|(t, _)| t)
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address),
/// and so is its host texture once made.
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), Placed>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Only a concurrent miss needs a shared wait cell. Ready lookups copy
/// the pointer alone. The table owns the initial reference for the run.
#[derive(Clone)]
enum Placed {
    Making(std::sync::Arc<std::sync::OnceLock<Option<usize>>>),
    Ready(usize),
}

impl Placed {
    fn resolve(self) -> Option<usize> {
        match self {
            Self::Ready(p) => Some(p),
            Self::Making(cell) => *cell.wait(),
        }
    }
}

fn placed_at(address: u64) -> Vec<usize> {
    // An event racing creation must reach the new texture too. Wait for
    // publication outside the table so the maker can finish listing it.
    let entries: Vec<_> = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
        .range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .map(|(_, p)| p.clone())
        .collect();
    entries.into_iter().filter_map(Placed::resolve).collect()
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: the filler is whatever the title's stack held, so the set has an
/// entry for every value it ever saw there and none ever leaves it, and
/// only the memory line reads the count.
#[cfg(feature = "diagnostics")]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// A placed texture's size, levels and format ([`texture_shape`]'s, from its description); `None`
/// for a buffer.
pub(crate) fn placed_shape(desc: &[u32; 14]) -> Option<([u32; 3], u32, u32)> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    (d.dimension != BUFFER).then(|| ([d.width as u32, d.height, d.depth_or_array_size.into()], d.mip_levels.into(), d.format))
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if first == 0 || d.dimension == BUFFER {
        return placed_bytes(desc);
    }
    let whole = placed_bytes(desc)?;
    let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
        return Some(whole);
    };
    let bytes = t.planes[0].layout.bytes_from(first);
    Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC510) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [_, TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY, _, _, first, ..] => {
            first.min(15)
        }
        _ => 0,
    }
}

fn parse_texture_at_cache(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

/// Opt-in per-thread cache for [`texture_at`] (`LARP_TEXTURE_AT_CACHE`, default
/// off / `0`; `1`/`on`/`true`/`yes` enables).
fn texture_at_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_texture_at_cache(std::env::var("LARP_TEXTURE_AT_CACHE").ok().as_deref());
        if on {
            tracing::info!("resource: LARP_TEXTURE_AT_CACHE=1, per-thread texture_at cache enabled");
        }
        on
    })
}

/// Maximum entries kept per thread in [`TextureAtCache`] before clearing.
const TEXTURE_AT_TLS_MAX: usize = 16_384;

/// Bounded per-thread cache mapping canonicalized `(address, placed_desc_key)`
/// to `PLACED_TEXTURES` entries (`PLACED_TEXTURES` is append-only for the life
/// of the process).
struct TextureAtCache {
    entries: crate::host::FastMap<(u64, [u32; 14]), usize>,
    max: usize,
}

impl TextureAtCache {
    fn new(max: usize) -> Self {
        Self { entries: crate::host::FastMap::default(), max }
    }

    fn get_or_insert_with(
        &mut self,
        address: u64,
        key: [u32; 14],
        lookup: impl FnOnce(u64, &[u32; 14]) -> Option<usize>,
    ) -> Option<usize> {
        if let Some(&r) = self.entries.get(&(address, key)) {
            return Some(r);
        }
        let r = lookup(address, &key)?;
        if self.entries.len() >= self.max {
            self.entries.clear();
        }
        self.entries.insert((address, key), r);
        Some(r)
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
///
/// With `LARP_TEXTURE_AT_CACHE=1` (opt-in, default off), each recording thread
/// caches canonicalized `(address, placed_desc_key(desc)) -> This` entries
/// locally to avoid locking `PLACED_TEXTURES` and walking its 15-word
/// `BTreeMap` on repeated draws. `PLACED_TEXTURES` is append-only for the
/// lifetime of the process, so cached non-null pointers remain valid for the run.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if !texture_at_cache_on() {
        return texture_at_table(address, &key);
    }
    thread_local! {
        static SEEN: std::cell::RefCell<TextureAtCache> =
            std::cell::RefCell::new(TextureAtCache::new(TEXTURE_AT_TLS_MAX));
    }
    SEEN.with(|s| {
        s.borrow_mut()
            .get_or_insert_with(address, key, |a, k| texture_at_table(a, k).map(|p| p as usize))
            .map(|r| r as This)
    })
}

/// [`texture_at`] from the shared `PLACED_TEXTURES` table (expects
/// canonicalized `desc` from [`placed_desc_key`]).
fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<This> {
    placed_or_make((address, *desc), || make_placed_texture(address, desc))
}

struct PlacedReservation {
    key: (u64, [u32; 14]),
    cell: std::sync::Arc<std::sync::OnceLock<Option<usize>>>,
    done: bool,
}

impl Drop for PlacedReservation {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        // Leave any newer reservation alone. Readers can still be waiting
        // on this cell after the entry has gone.
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(map.get(&self.key), Some(Placed::Making(cell)) if std::sync::Arc::ptr_eq(cell, &self.cell)) {
            map.remove(&self.key);
        }
        drop(map);
        let _ = self.cell.set(None);
    }
}

fn placed_or_make(key: (u64, [u32; 14]), make: impl FnOnce() -> Option<This>) -> Option<This> {
    let cell = {
        let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&key).cloned() {
            drop(map);
            return entry.resolve().map(|p| p as This);
        }
        let cell = std::sync::Arc::new(std::sync::OnceLock::new());
        map.insert(key, Placed::Making(cell.clone()));
        cell
    };
    let mut reservation = PlacedReservation { key, cell, done: false };
    // Only the reserving thread creates and lists the resource. A losing
    // creation could otherwise replace the winner in TARGETS_AT.
    let made = make();
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = made {
        map.insert(key, Placed::Ready(p as usize));
    } else {
        map.remove(&key);
    }
    drop(map);
    let _ = reservation.cell.set(made.map(|p| p as usize));
    reservation.done = true;
    made
}

/// The resource [`texture_at_table`] lists for a description not listed yet,
/// made with no lock over the table.
fn make_placed_texture(address: u64, desc: &[u32; 14]) -> Option<This> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d1 = ResourceDesc1::from_desc(d);
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d1,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK || out.is_null() {
        return None;
    }
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = ADDRESSED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| evented(o as This) && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size)));
        if covered {
            resource(out).host.evented.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    let made = hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        crate::barriers::state_layout(state),
        clear,
        &[],
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Heap);
    }
    made
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    // An object at a loaded handle has no memory: the title's use of the
    // pointer faults at the instruction that names the reader (said here
    // first, counted).
    if let Backing::Handle(handle) = resource(this).backing {
        crate::mips::object_mapped(handle);
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(handle as *mut u8) };
        }
        return S_OK;
    }
    if !out.is_null() {
        // A buffer at a piece's address (`crate::pieces`): its system copy.
        let data = resource(this).data();
        let data = if resource(this).desc.dimension == BUFFER && crate::pieces::holds(data as u64, 1) {
            crate::pieces::readable(data as u64, resource(this).desc.width, crate::pieces::Reader::Map) as *mut u8
        } else {
            data
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
        // A texture's map opens (its Unmap is the event, `crate::texevents`).
        if resource(this).desc.dimension != BUFFER {
            crate::texevents::object_mapped(this);
        }
        // A read lock of a texture the GPU writes: answered with its
        // readback buffer (`crate::copyback::mapped`).
        if resource(this).desc.dimension != BUFFER
            && let Some(buffer) = crate::copyback::mapped(this, read, out)
        {
            // SAFETY: as above.
            unsafe { out.write(buffer) };
        }
    }
    S_OK
}
/// A texture's Unmap after a lock that may have written it is the title's
/// statement that its memory holds new contents (`crate::texevents`); the
/// written range is not used (the title passes none for textures).
extern "system" fn unmap(this: This, _sub: u32, _written: *const c_void) {
    if resource(this).desc.dimension != BUFFER && !matches!(resource(this).backing, Backing::Handle(_)) {
        crate::texevents::object_unmapped(this);
    }
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    // (An object at a loaded handle answers with the handle: no title code
    // left standing asks a loaded texture's object for it, and one not found
    // faults on the value.)
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 && !matches!(r.backing, Backing::Handle(_)) {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            Backing::Handle(_) => "at a loaded handle".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

/// A title texture of depth and unordered access with a host copy (on WARP)
/// and its twins left out, as `LARP_RAM_TWIN_LAZY` leaves them. For tests,
/// which must not ask for its twins: that makes the real host.
#[cfg(test)]
pub(crate) struct Twinless(pub(crate) This);

#[cfg(test)]
impl Twinless {
    /// Created by the title in `layout`. `None` without WARP.
    pub(crate) fn new(layout: u32) -> Option<Self> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain DXGI and D3D12 calls with live arguments.
        unsafe {
            let adapter: IDXGIAdapter = CreateDXGIFactory1::<IDXGIFactory4>().ok()?.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            device?
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut texture)
                .ok()?;
        }
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let copy = HostTexture {
            layouts: std::sync::Mutex::new(Layouts::new(crate::barriers::LAYOUT_COMMON)),
            shape: [1, 1, 1],
            bytes: 0,
            flags: 2,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
            pooled: false,
            texture: texture?,
        };
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 40,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 6,
        };
        let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        // (An address no test maps: nothing reads it.)
        let backing = Backing::Address(0x7e57_4000_0000 as *mut u8);
        let title = new_resource(desc, heap, 0, backing, layout, std::ptr::null(), &[]);
        *title.host.made.lock().unwrap() = Some((std::sync::Arc::new(copy), None));
        title.host.twin_waits.store(true, std::sync::atomic::Ordering::Relaxed);
        title.host.twin_left.set(twin_estimate(&title.desc));
        let this = Box::into_raw(title) as This;
        // (The title's reference: an object is made with none.)
        assert_eq!(object::add_ref(this), 1);
        textures().insert(this as usize);
        Some(Self(this))
    }

    /// Its twins were asked for and the host refused them: for what waits for
    /// them the same as made.
    pub(crate) fn refused(&self) {
        resource(self.0).host.twin_waits.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
impl Drop for Twinless {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// `LARP_RAM_TWIN_LAZY` at `level` for one test at a time, off after it.
#[cfg(test)]
pub(crate) struct TwinLevel(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(test)]
impl TwinLevel {
    pub(crate) fn new(level: u8) -> Self {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let this = Self(one);
        this.set(level);
        this
    }

    pub(crate) fn set(&self, level: u8) {
        TWIN_LAZY.store(1 + level, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
impl Drop for TwinLevel {
    fn drop(&mut self) {
        self.set(TWINS_WITH_COPY);
    }
}

/// Who asks for a depth texture's twins, and what `LARP_RAM_TWIN_LAZY=2` leaves to a use.
#[cfg(test)]
mod twin_use_tests {
    use super::*;
    use crate::barriers::{LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS};
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn the_twin_switch_is_off_unless_asked_and_two_is_a_level_of_its_own() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("4"), Some("x")] {
            assert_eq!(twin_level_of(off), TWINS_WITH_COPY, "{off:?}");
        }
        assert_eq!(["1", " 2 ", "3"].map(|v| twin_level_of(Some(v))), [TWINS_AT_ASK, TWINS_AT_USE, TWINS_GIVEN_BACK]);
    }

    /// Must fail: the making of a slot for a draw-like pass inside `make_waiting` counted as a use.
    #[test]
    fn the_outer_reason_for_a_slot_stays_and_ends_with_it() {
        assert_eq!(TWIN_WHY.get(), WHY_USE);
        {
            let _outer = ForSlot::new(WHY_WAITED);
            {
                let _inner = ForSlot::new(WHY_WRITTEN);
                assert_eq!(TWIN_WHY.get(), WHY_WAITED);
            }
            assert_eq!(TWIN_WHY.get(), WHY_WAITED);
        }
        assert_eq!(TWIN_WHY.get(), WHY_USE);
    }

    #[test]
    fn the_line_names_the_places_that_asked_most_first() {
        let askers = Askers::default();
        assert_eq!(askers_text(&askers), "");
        let (a, b) = (std::panic::Location::caller(), std::panic::Location::caller());
        note_asker(&askers, a, WHY_USE);
        for _ in 0..3 {
            note_asker(&askers, b, WHY_WAITED);
        }
        // The same place for another reason is told apart.
        let text = askers_text(&askers);
        let place = format!("resource.rs:{}", b.line());
        assert!(text.starts_with(&format!("3 {place} (a view slot that had waited")), "{text}");
        assert!(text.ends_with(&format!(", 1 resource.rs:{}", a.line())), "{text}");
    }

    /// Must fail: a texture's part added twice, or left when it goes.
    #[test]
    fn what_is_left_out_is_counted_once_and_goes_with_the_texture() {
        // (Other tests leave twins out too: a size none of them has.)
        const PART: u64 = 1 << 50;
        let there = || TWINS_LEFT[1].load(Relaxed) / PART;
        let left = LeftOut::default();
        left.set(PART);
        left.set(PART);
        assert_eq!(there(), 1);
        left.set(0);
        assert_eq!(there(), 0);
        left.set(PART);
        drop(left);
        assert_eq!(there(), 0);
    }

    #[test]
    fn the_twins_size_follows_their_formats() {
        let desc = |format, width, height| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 6,
        };
        // D32, D16, D32S8 (R32 and twice R8), at 1024 x 1024.
        assert_eq!(twin_estimate(&desc(40, 1024, 1024)), 4 << 20);
        assert_eq!(twin_estimate(&desc(55, 1024, 1024)), 2 << 20);
        assert_eq!(twin_estimate(&desc(20, 1024, 1024)), 6 << 20);
        assert_eq!(twin_estimate(&desc(40, 8, 8)), 64 << 10);
    }

    /// Off and at 1 a slot asks for the twins as before; at 2 it waits, but not for a texture the
    /// title made in a layout shaders write, nor one whose twins were asked for.
    #[test]
    fn a_slot_waits_for_a_use_at_level_two_alone() {
        let (Some(texture), Some(written)) = (Twinless::new(LAYOUT_COMMON), Twinless::new(LAYOUT_UNORDERED_ACCESS)) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let level = TwinLevel::new(TWINS_WITH_COPY);
        assert!(!twin_left(texture.0));
        level.set(TWINS_AT_ASK);
        assert!(!twin_left(texture.0));
        level.set(TWINS_AT_USE);
        assert!(twin_left(texture.0) && twin_left_at(texture.0 as usize));
        assert!(!twin_left(written.0), "no barrier need stand before a write");
        assert!(!twin_left(std::ptr::null()) && !twin_left_at(8));
        texture.refused();
        assert!(!twin_left(texture.0));
        // At 3 one created in unordered access waits too: in r132 312 of 315 were such ones.
        level.set(TWINS_GIVEN_BACK);
        assert!(twin_left(written.0) && twin_left_at(written.0 as usize));
        level.set(TWINS_AT_ASK);
        assert!(!twin_left(written.0));
    }

    /// The sum of the barriers says whether shaders may write it, in whatever order they were
    /// recorded. Must fail: the last barrier recorded taken for the last that runs.
    #[test]
    fn a_texture_rests_once_it_is_out_of_the_layouts_shaders_write() {
        use crate::barriers::{LAYOUT_DEPTH_STENCIL_WRITE as DEPTH, LAYOUT_SHADER_RESOURCE as READ, LAYOUT_UNDEFINED};
        const UA: u32 = LAYOUT_UNORDERED_ACCESS;
        let rest = TWIN_REST_MS;
        let t = TwinTurn::created_in(UA);
        assert!(!t.rests(100 * rest), "created in it, no barrier yet");
        assert_eq!(t.barrier([UA, DEPTH], true, 1_000), Some((3, true)));
        assert!(!t.rests(1_000 + rest - 1) && t.rests(1_000 + rest));
        // Between two others, and from one of shaders' to another: nothing.
        assert_eq!(t.barrier([DEPTH, READ], true, 9_000), None);
        assert_eq!(t.barrier([UA, 20], true, 9_000), None);
        assert!(t.rests(1_000 + rest));
        // Out recorded ahead of in: still out after both; in alone: open.
        assert_eq!(t.barrier([UA, DEPTH], true, 2_000), Some((3, false)));
        assert_eq!(t.barrier([READ, UA], true, 2_001), Some((1, false)));
        assert!(t.rests(2_001 + rest));
        assert_eq!(t.barrier([DEPTH, UA], true, 3_000), Some((1, false)));
        assert!(!t.rests(3_000 + 100 * rest));
        // Undefined says it outright, whatever was missed before.
        assert_eq!(t.barrier([LAYOUT_UNDEFINED, UA], true, 4_000), Some((0, false)));
        assert_eq!(t.barrier([UA, LAYOUT_UNDEFINED], true, 4_001), Some((2, false)));
        assert!(t.rests(4_001 + rest));
        assert_eq!(t.barrier([DEPTH, UA], true, 5_000), Some((1, false)));
        assert_eq!(t.barrier([LAYOUT_UNDEFINED, DEPTH], true, 5_001), None);
        assert!(t.rests(5_001 + rest));
        // Made again each time: it rests twice as long.
        t.given.store(1, Relaxed);
        assert!(!t.rests(5_001 + rest) && t.rests(5_001 + 2 * rest));
        t.given.store(40, Relaxed);
        assert_eq!(t.rest_ms(rest), 64 * rest);
        // A part of it: not known any more.
        let t = TwinTurn::created_in(LAYOUT_COMMON);
        assert!(t.rests(rest));
        assert_eq!(t.barrier([UA, READ], false, 0), Some((TURN_READ, true)));
        assert!(!t.rests(100 * rest));
    }

    #[test]
    fn the_whole_of_a_texture_is_told_from_a_part() {
        let desc = |format, slices, mips| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: slices,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 6,
        };
        let (one, many, stencil) = (desc(40, 1, 1), desc(40, 4, 2), desc(20, 1, 1));
        for d in [&one, &many, &stencil] {
            assert!(takes_whole(d, crate::barriers::WHOLE));
        }
        let first = [0; 6];
        assert_eq!([&one, &many, &stencil].map(|d| takes_whole(d, first)), [true, false, false]);
        let range = |mips, slices, planes| [0, mips, 0, slices, 0, planes];
        assert!(takes_whole(&one, range(1, 1, 1)) && takes_whole(&many, range(2, 4, 1)) && takes_whole(&stencil, range(1, 1, 2)));
        assert!(!takes_whole(&many, range(2, 3, 1)) && !takes_whole(&many, range(1, 4, 1)) && !takes_whole(&stencil, range(1, 1, 1)));
    }

    /// A twin of no device, for a texture of [`Twinless`]: as if made late and used.
    fn give_twin(texture: &Twinless, bytes: u64) {
        let twin = std::sync::Arc::new(Twin {
            colour: host_texture_test_support::host_texture([1; 3], 4),
            through: None,
            through_rows: Box::default(),
            plane: None,
            #[cfg(feature = "diagnostics")]
            asked: Default::default(),
            bytes,
            used: false.into(),
            taken: false.into(),
        });
        TWINS[0].fetch_add(1, Relaxed);
        TWIN_BYTES[0].fetch_add(bytes, Relaxed);
        twin.asked_by(std::panic::Location::caller(), WHY_USE);
        let r = resource(texture.0);
        r.host.twin_left.set(0);
        r.host.made.lock().unwrap().as_mut().unwrap().1 = Some(twin);
        note_twinned(texture.0);
    }

    /// At 3 a used twin goes once its texture rests, and its slots wait for the next use; not while
    /// shaders may write the texture, nor while its lock is held. Must fail: the rest taken from the
    /// last barrier alone, which gave a twin back in the middle of its use.
    #[test]
    fn a_twin_at_rest_is_given_back_and_one_in_use_is_not() {
        use crate::barriers::{LAYOUT_DEPTH_STENCIL_WRITE as DEPTH, WHOLE};
        const UA: u32 = LAYOUT_UNORDERED_ACCESS;
        let (Some(rests), Some(used)) = (Twinless::new(UA), Twinless::new(UA)) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let _level = TwinLevel::new(TWINS_GIVEN_BACK);
        twin_barrier(rests.0, [UA, DEPTH], WHOLE);
        twin_barrier(used.0, [UA, DEPTH], WHOLE);
        twin_barrier(used.0, [DEPTH, UA], WHOLE);
        give_twin(&rests, 3 << 20);
        give_twin(&used, 5 << 20);
        let now = crate::host::now_ms();
        let has = |t: &Twinless| resource(t.0).host.made.lock().unwrap().as_ref().unwrap().1.is_some();
        assert_eq!(give_back_twins(now), (0, 0), "too soon");
        {
            let _asked_for_now = resource(rests.0).host.made.lock().unwrap();
            assert_eq!(give_back_twins(now + TWIN_REST_MS), (0, 0));
        }
        assert_eq!(give_back_twins(now + TWIN_REST_MS), (1, 3 << 20));
        assert!(!has(&rests) && has(&used));
        assert!(twin_left(rests.0), "its slots wait, and the next use makes it");
        assert_eq!(resource(rests.0).host.turn.given.load(Relaxed), 1);
        assert_eq!(give_back_twins(now + 10 * TWIN_REST_MS), (0, 0), "the other is in use");
        twin_barrier(used.0, [UA, DEPTH], WHOLE);
        assert_eq!(give_back_twins(crate::host::now_ms() + TWIN_REST_MS), (1, 5 << 20));
        let noted = TWINNED.lock().unwrap();
        assert!(!noted.contains(&(rests.0 as usize)) && !noted.contains(&(used.0 as usize)));
        drop(noted);
        // The last one taken goes at the next look.
        assert_eq!(TWINS_TAKEN.lock().unwrap().len(), 1);
        assert_eq!(give_back_twins(crate::host::now_ms()), (0, 0));
        assert!(TWINS_TAKEN.lock().unwrap().is_empty());
    }

    /// `LARP_VRAM_GOV` at level 2: the same twin goes, noted by the pass alone, and the texture waits for
    /// a use though the title created it in unordered access. Must fail: without the texture's mark its
    /// view slots do not wait at level 2, and make the twin again at once.
    #[test]
    fn the_governor_gives_twins_at_rest_back_at_level_2() {
        use crate::barriers::{LAYOUT_DEPTH_STENCIL_WRITE as DEPTH, WHOLE};
        const UA: u32 = LAYOUT_UNORDERED_ACCESS;
        let (Some(rests), Some(used)) = (Twinless::new(UA), Twinless::new(UA)) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let level = TwinLevel::new(TWINS_AT_USE);
        for t in [&rests, &used] {
            twin_barrier(t.0, [UA, DEPTH], WHOLE);
        }
        twin_barrier(used.0, [DEPTH, UA], WHOLE);
        give_twin(&rests, 3 << 20);
        give_twin(&used, 5 << 20);
        TWINNED.lock().unwrap().retain(|&at| at != rests.0 as usize && at != used.0 as usize);
        let now = crate::host::now_ms();
        assert!(take_twins(now + 10_000, 10_000).is_none(), "none is noted");
        level.set(TWINS_AT_ASK);
        assert!(twins_governed().is_err());
        note_twins_made();
        assert!(take_twins(now + 10_000, 10_000).is_none(), "no slot waits for a use at 1: they stay");
        level.set(TWINS_AT_USE);
        note_twins_made();
        assert!(!twin_left(rests.0));
        assert!(take_twins(now, 10_000).is_none(), "too soon");
        let mut taken = take_twins(now + 10_000, 10_000).expect("the one at rest");
        assert_eq!(taken.size(), (1, 3 << 20));
        assert!(twin_left(rests.0) && !twin_left(used.0));
        assert_eq!(resource(rests.0).host.turn.rest_ms(5_000), 10_000, "made again, it stays twice as long");
        taken.let_go();
        assert_eq!(taken.size(), (0, 0));
        assert!(take_twins(now + 60_000, 10_000).is_none(), "the other is in use");
    }

    /// The case 3 leaves open is told: created in unordered access, read next, no twin ever made.
    #[test]
    fn a_first_barrier_to_a_read_with_no_twin_is_counted() {
        use crate::barriers::{LAYOUT_DEPTH_STENCIL_WRITE as DEPTH, LAYOUT_SHADER_RESOURCE as READ, WHOLE};
        const UA: u32 = LAYOUT_UNORDERED_ACCESS;
        let (Some(read), Some(drawn), Some(common)) = (Twinless::new(UA), Twinless::new(UA), Twinless::new(LAYOUT_COMMON)) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let level = TwinLevel::new(TWINS_AT_USE);
        let before = TWIN_READ_LEFT.load(Relaxed);
        twin_barrier(common.0, [UA, READ], WHOLE);
        level.set(TWINS_GIVEN_BACK);
        twin_barrier(drawn.0, [UA, DEPTH], WHOLE);
        assert_eq!(TWIN_READ_LEFT.load(Relaxed), before);
        twin_barrier(read.0, [UA, READ], WHOLE);
        twin_barrier(read.0, [READ, DEPTH], WHOLE);
        assert_eq!(TWIN_READ_LEFT.load(Relaxed), before + 1);
    }

    /// A barrier out of unordered access makes no twin at level 2 (making one would ask for the
    /// host, which this texture is not of).
    #[test]
    fn a_barrier_out_of_unordered_access_leaves_an_unmade_twin_unmade() {
        let Some(texture) = Twinless::new(LAYOUT_COMMON) else {
            eprintln!("no WARP device: skipped");
            return;
        };
        let _level = TwinLevel::new(TWINS_AT_USE);
        let before = TWIN_BARRIERS_LEFT.load(Relaxed);
        let (copy, twin) = host_side_at_barrier(texture.0, false).expect("its copy");
        assert!(twin.is_none() && copy.bytes == 0);
        assert!(twin_left(texture.0));
        assert_eq!(TWIN_BARRIERS_LEFT.load(Relaxed), before + 1);
    }
}

/// The rules a depth texture's twin is made, kept and let go by.
#[cfg(test)]
mod twin_tests {
    use super::{asked_for, let_go_unused};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

    /// A twin as far as the rules of [`asked_for`] go: whether it was used.
    type T = AtomicBool;

    fn ask(slot: &mut Option<Arc<T>>, waits: &AtomicBool, made: &AtomicU32, refused: bool) {
        let make = || {
            made.fetch_add(1, Relaxed);
            (!refused).then(|| Arc::new(T::new(false)))
        };
        asked_for(slot, waits, make, |t| t.store(true, Relaxed));
    }

    #[test]
    fn a_twin_made_with_its_texture_is_never_made_again() {
        let (waits, made) = (AtomicBool::new(false), AtomicU32::new(0));
        let mut slot = Some(Arc::new(T::new(false)));
        ask(&mut slot, &waits, &made, false);
        assert!(slot.as_ref().unwrap().load(Relaxed));
        // One the host refused with the texture: none, and not asked again.
        let mut none = None;
        ask(&mut none, &waits, &made, false);
        assert!(none.is_none());
        assert_eq!(made.load(Relaxed), 0);
    }

    #[test]
    fn a_twin_left_out_is_made_once_and_found_by_who_looked_before() {
        let (waits, made) = (AtomicBool::new(true), AtomicU32::new(0));
        let mut slot = None;
        // A caller saw the empty slot just before another made the twin: it
        // must not take that for "there is none".
        let seen = slot.clone();
        ask(&mut slot, &waits, &made, false);
        assert!(seen.is_none() && waits.load(Relaxed));
        let first = slot.clone().unwrap();
        ask(&mut slot, &waits, &made, false);
        assert!(Arc::ptr_eq(&first, slot.as_ref().unwrap()));
        assert_eq!(made.load(Relaxed), 1);
    }

    #[test]
    fn a_refused_twin_is_not_asked_for_again() {
        let (waits, made) = (AtomicBool::new(true), AtomicU32::new(0));
        let mut slot = None;
        ask(&mut slot, &waits, &made, true);
        ask(&mut slot, &waits, &made, false);
        assert!(slot.is_none() && !waits.load(Relaxed));
        assert_eq!(made.load(Relaxed), 1);
    }

    #[test]
    fn only_a_twin_nothing_used_is_let_go_and_comes_back_at_the_next_ask() {
        let (waits, made) = (AtomicBool::new(false), AtomicU32::new(0));
        let mut slot = Some(Arc::new(T::new(false)));
        assert!(let_go_unused(&mut slot, &waits, |t| t.load(Relaxed)).is_some());
        assert!(slot.is_none() && waits.load(Relaxed));
        // An empty slot: nothing to let go, and no wait it did not have.
        let none = AtomicBool::new(false);
        assert!(let_go_unused(&mut slot, &none, |t| t.load(Relaxed)).is_none());
        assert!(!none.load(Relaxed));
        ask(&mut slot, &waits, &made, false);
        assert_eq!(made.load(Relaxed), 1);
        // Used: it stays.
        let used = slot.clone().unwrap();
        assert!(let_go_unused(&mut slot, &waits, |t| t.load(Relaxed)).is_none());
        assert!(Arc::ptr_eq(&used, slot.as_ref().unwrap()));
    }
}

/// Upstream #484: a placed texture is made with no lock over its table, once however many
/// ask, and an entry of [`textures_at`] holds the title's object.
#[cfg(test)]
mod placed_table_tests {
    use super::*;

    #[test]
    fn placed_maker_panic_releases_waiters_and_removes_reservation() {
        let key = (0x7e57_2000_0000, [0; 14]);
        let (send, receive) = std::sync::mpsc::channel();
        let panic = std::panic::catch_unwind(|| {
            placed_or_make(key, || {
                let entry = PLACED_TEXTURES.lock().unwrap()[&key].clone();
                assert!(matches!(entry, Placed::Making(_)));
                std::thread::spawn(move || {
                    let _ = send.send(entry.resolve());
                });
                panic!("placed creation failed");
            });
        });
        assert!(panic.is_err());
        assert_eq!(receive.recv_timeout(std::time::Duration::from_secs(5)), Ok(None));
        assert!(!PLACED_TEXTURES.lock().unwrap().contains_key(&key));
        assert!(placed_or_make(key, || None).is_none());
    }

    #[test]
    fn placed_misses_share_one_listed_texture_and_failure_leaves_no_entry() {
        let address = 0x7e57_1000_0000;
        let key = [3, 0, 0, 0, 16, 0, 16, 0x1_0001, 28, 1, 0, 0, 0, 0];
        let mut buffer = key;
        buffer[0] = BUFFER as u32;
        assert!(texture_at_table(address, &buffer).is_none());
        assert!(placed_at(address).is_empty());

        let start = std::sync::Barrier::new(4);
        let pointers = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4).map(|_| scope.spawn(|| {
                start.wait();
                texture_at_table(address, &key).unwrap() as usize
            })).collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect::<Vec<_>>()
        });
        let ptr = pointers[0];
        assert_eq!(pointers, [ptr; 4]);
        assert_eq!(placed_at(address), [ptr]);
        assert!(made_for_views(ptr as This));
        assert!(textures().contains(&ptr));
        // No cache or view was populated, and all test readers joined.
        PLACED_TEXTURES.lock().unwrap().remove(&(address, key));
        assert_eq!(resource_release(ptr as This), 0);
        assert!(!textures().contains(&ptr));
    }

    #[test]
    fn textures_at_holds_the_titles_object_until_the_entry_drops() {
        let memory = vec![0u8; 1 << 16];
        let address = memory.as_ptr() as u64;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        // A live object of ours as the caller: the creation is the title's, not a placed view's.
        let properties = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let heap_desc = HeapDesc { size: 1 << 20, properties, alignment: 0, flags: 0 };
        let mut caller = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), &heap_desc, &HEAP_IIDS[0], &mut caller), S_OK);
        let mut this = std::ptr::null();
        let desc = ResourceDesc1::from_desc(desc);
        assert_eq!(
            create_at_address(caller, address, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut this),
            S_OK
        );
        let key = this as usize;
        let listed = || ADDRESSED.lock().unwrap().get(&address).is_some_and(|o| o.contains(&key));
        let entry = textures_at(address).into_iter().find(|t| t.resource == this).expect("the title's texture");
        assert!(!entry.placed);
        assert_eq!(resource_release(this), 1, "the entry has the last reference");
        assert!(textures().contains(&key) && listed());
        drop(entry);
        assert!(!textures().contains(&key) && !listed());
        assert!(textures_at(address).is_empty());
        assert_eq!(heap_release(caller), 0);
    }

    /// A look at the slots of a replaced pool layout asks the shadow table
    /// whether a slot still shows a buffer's copy, and the release of the
    /// layout's last title object brings such a look on any thread: the
    /// buffer has left that table by the time the pool hears of its release.
    #[test]
    fn a_released_buffer_leaves_the_shadow_table_before_the_pool_hears_of_it() {
        const LEN: usize = 4096;
        let at = Box::leak(vec![0u8; LEN].into_boxed_slice()).as_mut_ptr();
        let mut desc = copyable_footprints_tests::tex2d_desc(28, 1, 1, 1, 1);
        desc.dimension = BUFFER;
        let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let buffer = new_resource(desc, heap, 0, Backing::Address(at), 0, std::ptr::null(), &[]);
        let object = std::ptr::from_ref(&*buffer) as usize;
        crate::shadow::register(object, at as u64, LEN as u64);
        // Control: while it lives the table answers for its range.
        assert!(crate::shadow::meets_registered(at as usize, LEN));
        let heard = std::rc::Rc::new(std::cell::Cell::new(0u32));
        let count = heard.clone();
        crate::poolheap::ON_GONE.set(Some(Box::new(move |gone, address| {
            if (gone, address) != (object, at as usize) {
                return;
            }
            assert!(
                !crate::shadow::meets_registered(at as usize, LEN),
                "the pool heard of the release while the shadow table still had the buffer"
            );
            count.set(count.get() + 1);
        })));
        drop(buffer);
        crate::poolheap::ON_GONE.set(None);
        assert_eq!(heard.get(), 1, "the pool hears of the release once");
    }
}

#[cfg(test)]
mod texture_at_cache_tests {
    use super::*;

    #[test]
    fn texture_at_cache_defaults_off_and_honors_enable_values() {
        assert!(!parse_texture_at_cache(None));
        assert!(!parse_texture_at_cache(Some("")));
        assert!(!parse_texture_at_cache(Some("0")));
        assert!(!parse_texture_at_cache(Some("off")));
        assert!(!parse_texture_at_cache(Some("FALSE")));
        assert!(!parse_texture_at_cache(Some(" no ")));
        assert!(!parse_texture_at_cache(Some("invalid")));

        assert!(parse_texture_at_cache(Some("1")));
        assert!(parse_texture_at_cache(Some("on")));
        assert!(parse_texture_at_cache(Some("TRUE")));
        assert!(parse_texture_at_cache(Some(" yes ")));
    }

    #[test]
    fn texture_at_tls_cache_hits_canonical_key_skips_none_and_bounds_size() {
        let mut cache = TextureAtCache::new(2);
        let mut raw_a = [0u32; 14];
        raw_a[0] = 3;
        raw_a[1] = 0xDEAD_BEEF; // filler word stripped by placed_desc_key
        raw_a[13] = 0xCAFE_BABE; // filler word stripped by placed_desc_key
        let mut raw_a_other_filler = raw_a;
        raw_a_other_filler[1] = 0x1111_2222;
        raw_a_other_filler[13] = 0x3333_4444;
        let key_a = placed_desc_key(&raw_a);
        assert_eq!(key_a, placed_desc_key(&raw_a_other_filler));

        let mut key_b = key_a;
        key_b[2] = 1024;
        let mut key_c = key_a;
        key_c[2] = 2048;

        let mut misses = 0u32;
        assert_eq!(
            cache.get_or_insert_with(0x1000, key_a, |_, _| {
                misses += 1;
                Some(0xA001)
            }),
            Some(0xA001)
        );
        assert_eq!(misses, 1);

        // Same canonical key hits without calling lookup.
        assert_eq!(
            cache.get_or_insert_with(0x1000, placed_desc_key(&raw_a_other_filler), |_, _| {
                misses += 1;
                Some(0xBAD0)
            }),
            Some(0xA001)
        );
        assert_eq!(misses, 1);

        // None is never cached.
        assert_eq!(
            cache.get_or_insert_with(0x2000, key_a, |_, _| {
                misses += 1;
                None
            }),
            None
        );
        assert_eq!(
            cache.get_or_insert_with(0x2000, key_a, |_, _| {
                misses += 1;
                None
            }),
            None
        );
        assert_eq!(misses, 3);

        // Second distinct entry fills up to max=2; third triggers bounded clear.
        assert_eq!(
            cache.get_or_insert_with(0x1000, key_b, |_, _| {
                misses += 1;
                Some(0xB002)
            }),
            Some(0xB002)
        );
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(
            cache.get_or_insert_with(0x1000, key_c, |_, _| {
                misses += 1;
                Some(0xC003)
            }),
            Some(0xC003)
        );
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(misses, 5);
    }
}

#[cfg(test)]
mod resource_desc1_tests {
    use core::mem::{align_of, offset_of, size_of};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_MIP_REGION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
        DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE, DXGI_SAMPLE_DESC,
    };

    use super::*;

    fn plain(d: &D3D12_RESOURCE_DESC1) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: d.Dimension,
            Alignment: d.Alignment,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: d.DepthOrArraySize,
            MipLevels: d.MipLevels,
            Format: d.Format,
            SampleDesc: d.SampleDesc,
            Layout: d.Layout,
            Flags: d.Flags,
        }
    }

    #[test]
    fn resource_desc1_matches_d3d12_abi_layout_and_allocation_info2_stride() {
        assert_eq!(size_of::<ResourceDesc>(), size_of::<D3D12_RESOURCE_DESC>());
        assert_eq!(size_of::<D3D12_RESOURCE_DESC>(), 56);
        assert_eq!(size_of::<D3D12_RESOURCE_DESC1>(), 64);
        assert_eq!(size_of::<ResourceDesc1>(), size_of::<D3D12_RESOURCE_DESC1>());
        assert_eq!(align_of::<ResourceDesc1>(), align_of::<D3D12_RESOURCE_DESC1>());
        assert_eq!(
            offset_of!(D3D12_RESOURCE_DESC1, Flags) + size_of::<u32>(),
            offset_of!(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion),
            "SamplerFeedbackMipRegion follows Flags in D3D12_RESOURCE_DESC's 4-byte tail padding"
        );

        let descs = [
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: Default::default(),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: Default::default(),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 1,
                    Height: 2,
                    Depth: 3,
                },
            },
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 512,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: Default::default(),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                },
            },
            D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: 192 * 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: Default::default(),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: Default::default(),
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 8,
                    Height: 8,
                    Depth: 1,
                },
            },
        ];
        assert_eq!(size_of_val(&descs), 3 * 64);

        let plain_descs = descs.each_ref().map(plain);
        let mut expected_total = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        allocation_info(
            &mut expected_total,
            std::ptr::null(),
            0,
            plain_descs.len() as u32,
            plain_descs.as_ptr().cast::<ResourceDesc>(),
        );

        let mut total = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let mut each = [
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
        ];
        allocation_info2(
            &mut total,
            std::ptr::null(),
            0,
            descs.len() as u32,
            descs.as_ptr().cast::<ResourceDesc1>(),
            each.as_mut_ptr(),
        );
        assert_eq!(each[0].offset, 0);
        assert_eq!(each[0].size, KIB_64);
        assert_eq!(each[0].alignment, KIB_64);
        assert!(each[1].size >= 512 * 256 * 4);
        assert_eq!(each[1].offset, KIB_64.next_multiple_of(each[1].alignment));
        assert_eq!(
            each[2].offset,
            (each[1].offset + each[1].size).next_multiple_of(KIB_64)
        );
        assert_eq!(each[2].size, 192 * 1024);
        assert_eq!(each[2].alignment, KIB_64);
        assert_eq!(total.size, expected_total.size);
        assert_eq!(total.alignment, expected_total.alignment);
        assert_eq!(total.size, each[2].offset + each[2].size);

        // Also verify `allocation_info2` handles a 4-byte-aligned (not 8-byte-aligned) pointer.
        #[repr(align(8))]
        struct MisalignedBuf([u8; 4 + 3 * 64]);
        let mut unaligned = MisalignedBuf([0u8; 4 + 3 * 64]);
        // SAFETY: `descs` is 192 initialized bytes copied into `unaligned.0[4..196]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                descs.as_ptr().cast::<u8>(),
                unaligned.0.as_mut_ptr().add(4),
                size_of_val(&descs),
            );
        }
        let unaligned_ptr = unsafe { unaligned.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
        assert_eq!(unaligned_ptr as usize % 8, 4);

        let mut unaligned_total = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let mut unaligned_each = [
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
            AllocationInfo1 {
                offset: 0,
                alignment: 0,
                size: 0,
            },
        ];
        allocation_info2(
            &mut unaligned_total,
            std::ptr::null(),
            0,
            descs.len() as u32,
            unaligned_ptr,
            unaligned_each.as_mut_ptr(),
        );
        assert_eq!(unaligned_total.size, total.size);
        assert_eq!(unaligned_total.alignment, total.alignment);
        for i in 0..3 {
            assert_eq!(unaligned_each[i].offset, each[i].offset);
            assert_eq!(unaligned_each[i].alignment, each[i].alignment);
            assert_eq!(unaligned_each[i].size, each[i].size);
        }
    }

    #[test]
    fn create_committed3_and_create_at_address_accept_desc1_without_reading_padding_or_requiring_align8() {
        use std::mem::MaybeUninit;

        // Build a raw 16-word `D3D12_RESOURCE_DESC1` image where word 1 (alignment
        // padding) stays `MaybeUninit::uninit()` and words 13..16 hold non-zero
        // `SamplerFeedbackMipRegion` values.
        let mut raw = [MaybeUninit::<u32>::uninit(); 16];
        raw[0].write(3); // TEXTURE2D
        // raw[1] intentionally stays uninitialized padding!
        raw[2].write(0x1_0000);
        raw[3].write(0);
        raw[4].write(512);
        raw[5].write(0);
        raw[6].write(256);
        raw[7].write(1 | (4 << 16)); // depth_or_array_size = 1, mip_levels = 4
        raw[8].write(28); // DXGI_FORMAT_R8G8B8A8_UNORM
        raw[9].write(1);
        raw[10].write(0);
        raw[11].write(0);
        raw[12].write(0x4); // ALLOW_UNORDERED_ACCESS
        raw[13].write(0xCAFE_BABE); // SamplerFeedbackMipRegion.Width
        raw[14].write(0xBAAD_F00D); // SamplerFeedbackMipRegion.Height
        raw[15].write(0x1234_5678); // SamplerFeedbackMipRegion.Depth

        // SAFETY: `raw` is a 64-byte `ResourceDesc1` with all non-padding fields initialized.
        let words = unsafe { desc1_words(raw.as_ptr().cast::<ResourceDesc1>()) };
        assert_eq!(words[0], 3);
        assert_eq!(
            words[1], 0,
            "struct alignment padding word 1 must be zeroed"
        );
        assert_eq!(words[2], 0x1_0000);
        assert_eq!(words[4], 512);
        assert_eq!(words[6], 256);
        assert_eq!(words[7], 1 | (4 << 16));
        assert_eq!(words[8], 28);
        assert_eq!(words[9], 1);
        assert_eq!(words[12], 0x4);
        assert_eq!(
            words[13], 0,
            "SamplerFeedbackMipRegion.Width at word 13 must not leak into 14-word desc"
        );
        assert_eq!(placed_desc_key(&words), words);

        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: Default::default(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                Width: 4,
                Height: 8,
                Depth: 1,
            },
        };
        // Place `desc1` at a 4-byte-aligned (not 8-byte-aligned) address to exercise
        // unaligned reads in both `create_committed3` and `create_at_address`.
        #[repr(align(8))]
        struct MisalignedDesc1([u8; 4 + 64]);
        let mut unaligned_desc1 = MisalignedDesc1([0u8; 4 + 64]);
        // SAFETY: `desc1` is 64 initialized bytes copied into `unaligned_desc1.0[4..68]`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const desc1).cast::<u8>(),
                unaligned_desc1.0.as_mut_ptr().add(4),
                size_of::<D3D12_RESOURCE_DESC1>(),
            );
        }
        let desc1_ptr = unsafe { unaligned_desc1.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
        assert_eq!(desc1_ptr as usize % 8, 4);

        let heap = HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let casts = [28u32, 29u32];

        let mut out = std::ptr::null();
        assert_eq!(
            create_committed3(
                std::ptr::null(),
                &heap,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create_committed3(
                std::ptr::null(),
                &heap,
                0,
                desc1_ptr,
                0,
                std::ptr::null(),
                std::ptr::null(),
                casts.len() as u32,
                casts.as_ptr(),
                &RESOURCE_IIDS[0],
                &mut out,
            ),
            S_OK
        );
        assert!(!out.is_null());
        assert_eq!(resource(out).desc.dimension, BUFFER);
        assert_eq!(resource(out).desc.width, 4096);
        assert_eq!(&*resource(out).host.casts, &casts);
        assert_eq!(resource_release(out), 0);

        let backing = [0u8; 4096];
        let addr = backing.as_ptr() as u64;
        let mut placed_out = std::ptr::null();
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                addr,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                0,
                desc1_ptr,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            create_at_address(
                std::ptr::null(),
                addr,
                desc1_ptr,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed_out,
            ),
            S_OK
        );
        assert!(!placed_out.is_null());
        assert_eq!(resource(placed_out).desc.dimension, BUFFER);
        assert_eq!(resource(placed_out).desc.width, 4096);
        assert_eq!(gpu_address(placed_out), addr);
        assert_eq!(resource_release(placed_out), 0);
    }

    #[test]
    fn desc1_entry_points_reject_sampler_feedback_formats() {
        let valid_buf = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: Default::default(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: Default::default(),
        };
        let valid_tex = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 512,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: Default::default(),
            SamplerFeedbackMipRegion: Default::default(),
        };
        let heap = HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let backing = [0u8; 4096];
        let addr = backing.as_ptr() as u64;
        let sentinel: This = (&raw const heap).cast::<Object>();

        for format in [
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE,
        ] {
            let feedback_tex = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 512,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 4,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION {
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                },
            };
            let descs = [valid_buf, feedback_tex, valid_tex];

            #[repr(align(8))]
            struct MisalignedBuf([u8; 4 + 3 * 64]);
            let mut unaligned = MisalignedBuf([0u8; 4 + 3 * 64]);
            // SAFETY: `descs` is 192 initialized bytes copied into `unaligned.0[4..196]`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    descs.as_ptr().cast::<u8>(),
                    unaligned.0.as_mut_ptr().add(4),
                    size_of_val(&descs),
                );
            }
            let unaligned_array_ptr =
                unsafe { unaligned.0.as_ptr().add(4) }.cast::<ResourceDesc1>();
            let unaligned_feedback_ptr = unsafe { unaligned_array_ptr.add(1) };
            assert_eq!(unaligned_array_ptr as usize % 8, 4);
            assert_eq!(unaligned_feedback_ptr as usize % 8, 4);
            assert!(!unsafe { unaligned_array_ptr.read_unaligned() }.is_sampler_feedback());
            assert!(unsafe { unaligned_feedback_ptr.read_unaligned() }.is_sampler_feedback());

            let mut single_total = AllocationInfo {
                size: 123,
                alignment: 456,
            };
            let mut single_each = AllocationInfo1 {
                offset: 1,
                alignment: 2,
                size: 3,
            };
            allocation_info2(
                &mut single_total,
                std::ptr::null(),
                0,
                1,
                unaligned_feedback_ptr,
                &mut single_each,
            );
            assert_eq!(
                single_total,
                AllocationInfo {
                    size: u64::MAX,
                    alignment: 0,
                }
            );
            assert_eq!(
                single_each,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                }
            );

            let mut multi_total = AllocationInfo {
                size: 123,
                alignment: 456,
            };
            let mut multi_each = [AllocationInfo1 {
                offset: 11,
                alignment: 22,
                size: 33,
            }; 3];
            allocation_info2(
                &mut multi_total,
                std::ptr::null(),
                0,
                descs.len() as u32,
                unaligned_array_ptr,
                multi_each.as_mut_ptr(),
            );
            assert_eq!(
                multi_total,
                AllocationInfo {
                    size: u64::MAX,
                    alignment: 0,
                }
            );
            assert_eq!(
                multi_each[0],
                AllocationInfo1 {
                    offset: 0,
                    alignment: KIB_64,
                    size: KIB_64,
                }
            );
            assert_eq!(
                multi_each[1],
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                }
            );

            let casts = [28u32];
            let mut committed_out: This = sentinel;
            assert_eq!(
                create_committed3(
                    std::ptr::null(),
                    &heap,
                    0,
                    unaligned_feedback_ptr,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    casts.len() as u32,
                    casts.as_ptr(),
                    &RESOURCE_IIDS[0],
                    &mut committed_out,
                ),
                E_NOTIMPL
            );
            assert!(committed_out.is_null());

            let mut placed_out: This = sentinel;
            assert_eq!(
                create_at_address(
                    std::ptr::null(),
                    addr,
                    unaligned_feedback_ptr,
                    0,
                    std::ptr::null(),
                    &RESOURCE_IIDS[0],
                    &mut placed_out,
                ),
                E_NOTIMPL
            );
            assert!(placed_out.is_null());
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::Layouts;

    #[test]
    fn stated_saturates_overflowing_subresource_ranges() {
        let shape = [4, 3, 2];
        let mut layouts = Layouts::new(10);

        // Non-zero first mip/slice/plane paired with u32::MAX count must saturate, not overflow/wrap.
        layouts.stated(shape, [1, u32::MAX, 0, 1, 0, 1], 20);
        let ranges = layouts.ranges();
        assert_eq!(ranges.len(), 24);
        assert_eq!(ranges[0].1, 10);
        assert_eq!(ranges[1].1, 20);
        assert_eq!(ranges[2].1, 20);
        assert_eq!(ranges[3].1, 20);
        assert!(ranges[4..].iter().all(|&(_, l)| l == 10));

        layouts.stated(shape, [0, 1, 1, u32::MAX, 0, 1], 30);
        let ranges = layouts.ranges();
        assert_eq!(ranges[0].1, 10);
        assert_eq!(ranges[4].1, 30);
        assert_eq!(ranges[8].1, 30);
        assert_eq!(ranges[12].1, 10);

        layouts.stated(shape, [0, 1, 0, 1, 1, u32::MAX], 40);
        let ranges = layouts.ranges();
        assert_eq!(ranges[12].1, 40);
        assert_eq!(ranges[16].1, 10);
    }

    #[test]
    fn stated_collapses_full_ranges_and_whole_barrier() {
        let shape = [3, 2, 2];
        let mut layouts = Layouts::new(1);

        layouts.stated(shape, [0, 3, 0, 2, 0, 2], 7);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 7)]);

        // Split one subresource, then collapse via saturating full-range and WHOLE.
        layouts.stated(shape, [2, 0, 0, 0, 0, 0], 8);
        assert_eq!(layouts.ranges().len(), 12);

        layouts.stated(shape, [0, u32::MAX, 0, u32::MAX, 0, u32::MAX], 5);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 5)]);

        layouts.stated(shape, [1, 0, 0, 0, 0, 0], 6);
        assert_eq!(layouts.ranges().len(), 12);
        layouts.stated(shape, crate::barriers::WHOLE, 9);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 9)]);
    }

    #[test]
    fn stated_ignores_empty_out_of_range_and_overflowing_shapes() {
        let shape = [4, 2, 1];
        let mut layouts = Layouts::new(1);

        layouts.stated(shape, [99, 0, 0, 0, 0, 0], 2);
        layouts.stated(shape, [4, 1, 0, 1, 0, 1], 2);
        layouts.stated(shape, [0, 1, 2, 1, 0, 1], 2);
        layouts.stated(shape, [0, 1, 0, 1, 1, 1], 2);
        assert_eq!(layouts.ranges(), vec![(crate::barriers::WHOLE, 1)]);

        let mut degenerate = Layouts::new(3);
        degenerate.stated([0, 1, 1], [0, 1, 0, 1, 0, 1], 4);
        assert_eq!(degenerate.ranges(), vec![(crate::barriers::WHOLE, 3)]);

        degenerate.stated([u32::MAX, u32::MAX, u32::MAX], [0, 1, 0, 1, 0, 1], 4);
        assert_eq!(degenerate.ranges(), vec![(crate::barriers::WHOLE, 3)]);
    }
}

#[cfg(test)]
mod copyable_footprints_tests {
    use super::*;

    pub(super) fn tex2d_desc(format: u32, width: u64, height: u32, mips: u16, array_size: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width,
            height,
            depth_or_array_size: array_size,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    #[test]
    fn copyable_footprints_handles_depth_stencil_planes_and_relative_base() {
        // D32_FLOAT_S8X24_UINT (DXGI 20), 16x8, 1 mip, 2 array slices -> 4 subresources (2 depth + 2 stencil).
        let desc = tex2d_desc(20, 16, 8, 1, 2);
        let mut layouts = [NO_FOOTPRINT; 4];
        let mut rows = [0u32; 4];
        let mut row_sizes = [0u64; 4];
        let mut total = 0u64;
        // Unaligned base (128) must be preserved as a relative offset, not rounded up to 512.
        copyable_footprints(
            std::ptr::null_mut(),
            &desc,
            0,
            4,
            128,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            row_sizes.as_mut_ptr(),
            &mut total,
        );
        // Plane 0 (depth): R32_TYPELESS (39), 512B pitch, row_size = 16*4 = 64.
        assert_eq!(layouts[0].format, 39);
        assert_eq!(layouts[0].row_pitch, 512);
        assert_eq!(layouts[0].offset, 128);
        assert_eq!(row_sizes[0], 64);
        assert_eq!(rows[0], 8);
        assert_eq!(layouts[1].offset, 4224);
        // Plane 1 (stencil): R8_TYPELESS (60), 512B pitch, row_size = 16*1 = 16.
        assert_eq!(layouts[2].format, 60);
        assert_eq!(layouts[2].row_pitch, 512);
        assert_eq!(layouts[2].offset, 8320);
        assert_eq!(row_sizes[2], 16);
        assert_eq!(rows[2], 8);
        assert_eq!(layouts[3].offset, 12416);
        assert_eq!(total, 15888);
        // Plane 2 is out of range.
        assert!(subresource(&desc, 4).is_none());

        // Base + 64 must align subresources relative to base (base + 0, base + 512), not round base up.
        let small = tex2d_desc(28, 1, 1, 1, 2);
        let mut small_layouts = [NO_FOOTPRINT; 2];
        let mut small_rows = [0u32; 2];
        let mut small_row_sizes = [0u64; 2];
        let mut small_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &small,
            0,
            2,
            64,
            small_layouts.as_mut_ptr(),
            small_rows.as_mut_ptr(),
            small_row_sizes.as_mut_ptr(),
            &mut small_total,
        );
        assert_eq!(small_layouts[0].offset, 64);
        assert_eq!(small_layouts[1].offset, 576);
        assert_eq!(small_total, 516);
    }

    #[test]
    fn texel_block_handles_packed_2x1_formats() {
        for fmt in [68u32, 69] {
            // Even width 6x3: 4 bytes per 2x1 block -> 12 bytes/row.
            let desc = tex2d_desc(fmt, 6, 3, 1, 1);
            let (fp, rows, row_size) = subresource(&desc, 0).expect("packed 2x1 even width");
            assert_eq!((fp.width, fp.height, rows, row_size), (6, 3, 3, 12));
            assert_eq!(fp.row_pitch, 256);

            // Odd width 5x3 rounds up to 2x1 storage block width (5 -> 6 -> 12 bytes/row).
            let odd = tex2d_desc(fmt, 5, 3, 1, 1);
            let (fp, rows, row_size) = subresource(&odd, 0).expect("packed 2x1 odd width");
            assert_eq!((fp.width, fp.height, rows, row_size), (6, 3, 3, 12));
            assert_eq!(fp.row_pitch, 256);

            // PlacedFootprint helpers must also round odd width up to 2x1 blocks.
            let odd_fp = PlacedFootprint {
                offset: 0,
                format: fmt,
                width: 5,
                height: 3,
                depth: 1,
                row_pitch: 256,
            };
            assert_eq!(odd_fp.bytes(), Some(256 * 2 + 12));
            let (host, info) = odd_fp.host_rows().expect("host_rows");
            assert_eq!(host.row_pitch, 256);
            assert_eq!(info, [256 * 3, 12, 3, 256]);
        }
    }

    #[test]
    fn copyable_footprints_rejects_overflow_near_u64_max() {
        // Subresource 0 fits within [u64::MAX - 255, u64::MAX]; subresource 1 at relative
        // offset 512 overflows and must fail closed instead of wrapping to 256, and the
        // failure must propagate to subresource 2.
        let small = tex2d_desc(28, 1, 1, 1, 3);
        let mut layouts = [NO_FOOTPRINT; 3];
        let mut rows = [0u32; 3];
        let mut row_sizes = [0u64; 3];
        let mut total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &small,
            0,
            3,
            u64::MAX - 255,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            row_sizes.as_mut_ptr(),
            &mut total,
        );
        assert_eq!(total, u64::MAX);
        assert_eq!(layouts[0].offset, u64::MAX - 255);
        assert_eq!(rows[0], 1);
        assert_eq!(row_sizes[0], 4);
        for i in 1..3 {
            assert_eq!(layouts[i], NO_FOOTPRINT);
            assert_eq!(rows[i], u32::MAX);
            assert_eq!(row_sizes[i], u64::MAX);
        }

        // Larger subresource 0 whose own span crosses u64::MAX fails immediately.
        let ds = tex2d_desc(20, 16, 8, 1, 2);
        let mut ds_layouts = [NO_FOOTPRINT; 4];
        let mut ds_rows = [0u32; 4];
        let mut ds_row_sizes = [0u64; 4];
        let mut ds_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &ds,
            0,
            4,
            u64::MAX - 255,
            ds_layouts.as_mut_ptr(),
            ds_rows.as_mut_ptr(),
            ds_row_sizes.as_mut_ptr(),
            &mut ds_total,
        );
        assert_eq!(ds_total, u64::MAX);
        assert_eq!(ds_layouts, [NO_FOOTPRINT; 4]);
        assert_eq!(ds_rows, [u32::MAX; 4]);
        assert_eq!(ds_row_sizes, [u64::MAX; 4]);

        // base = u64::MAX cannot fit a 4-byte footprint or collide with NO_FOOTPRINT.offset.
        let one = tex2d_desc(28, 1, 1, 1, 1);
        let mut one_layout = [NO_FOOTPRINT; 1];
        let mut one_rows = [0u32; 1];
        let mut one_row_sizes = [0u64; 1];
        let mut one_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &one,
            0,
            1,
            u64::MAX,
            one_layout.as_mut_ptr(),
            one_rows.as_mut_ptr(),
            one_row_sizes.as_mut_ptr(),
            &mut one_total,
        );
        assert_eq!(one_total, u64::MAX);
        assert_eq!(one_layout[0], NO_FOOTPRINT);
        assert_eq!(one_rows[0], u32::MAX);
        assert_eq!(one_row_sizes[0], u64::MAX);

        // Multi-subresource u64 byte-span overflow from base = 0: mip 0 overflows
        // pitch * (lines - 1), and mip 1 (which alone fits in u64) must also fail closed.
        let vol = ResourceDesc {
            dimension: TEXTURE_3D,
            alignment: 0,
            width: 1 << 27,
            height: 1 << 31,
            depth_or_array_size: 32,
            mip_levels: 2,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let mut vol_layouts = [NO_FOOTPRINT; 2];
        let mut vol_rows = [0u32; 2];
        let mut vol_row_sizes = [0u64; 2];
        let mut vol_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &vol,
            0,
            2,
            0,
            vol_layouts.as_mut_ptr(),
            vol_rows.as_mut_ptr(),
            vol_row_sizes.as_mut_ptr(),
            &mut vol_total,
        );
        assert_eq!(vol_total, u64::MAX);
        assert_eq!(vol_layouts, [NO_FOOTPRINT; 2]);
        assert_eq!(vol_rows, [u32::MAX; 2]);
        assert_eq!(vol_row_sizes, [u64::MAX; 2]);

        // Wrapping first + i must fail closed rather than wrapping subresource index to 0.
        let mut wrap_layouts = [NO_FOOTPRINT; 2];
        let mut wrap_rows = [0u32; 2];
        let mut wrap_row_sizes = [0u64; 2];
        let mut wrap_total = 0u64;
        copyable_footprints(
            std::ptr::null_mut(),
            &one,
            u32::MAX,
            2,
            0,
            wrap_layouts.as_mut_ptr(),
            wrap_rows.as_mut_ptr(),
            wrap_row_sizes.as_mut_ptr(),
            &mut wrap_total,
        );
        assert_eq!(wrap_total, u64::MAX);
        assert_eq!(wrap_layouts, [NO_FOOTPRINT; 2]);
        assert_eq!(wrap_rows, [u32::MAX; 2]);
        assert_eq!(wrap_row_sizes, [u64::MAX; 2]);
    }

    #[test]
    #[ignore = "requires a D3D12 device"]
    fn copyable_footprints_matches_live_d3d12_runtime() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;

        let device: ID3D12Device = {
            let mut hw: Option<ID3D12Device> = None;
            // SAFETY: plain device creation on the default adapter.
            if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut hw) }.is_ok()
                && let Some(dev) = hw
            {
                dev
            } else {
                // SAFETY: plain DXGI query for the WARP software adapter.
                let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory4>() }) else {
                    eprintln!("skipped: no DXGI factory");
                    return;
                };
                // SAFETY: plain DXGI adapter query.
                let Ok(warp): Result<IDXGIAdapter, _> = (unsafe { factory.EnumWarpAdapter() }) else {
                    eprintln!("skipped: no D3D12 hardware or WARP adapter");
                    return;
                };
                let Ok(warp_unk) = warp.cast::<windows::core::IUnknown>() else {
                    eprintln!("skipped: WARP adapter cast failed");
                    return;
                };
                let mut warp_dev: Option<ID3D12Device> = None;
                // SAFETY: plain device creation on the WARP adapter.
                if unsafe { D3D12CreateDevice(&warp_unk, D3D_FEATURE_LEVEL_11_0, &mut warp_dev) }.is_err() {
                    eprintln!("skipped: no D3D12 hardware or WARP device available");
                    return;
                }
                let Some(dev) = warp_dev else {
                    eprintln!("skipped: no D3D12 hardware or WARP device available");
                    return;
                };
                dev
            }
        };

        let cases = [
            // (dxgi_format, width, height, mips, array_size, planes, allow_ds)
            (19u32, 16u64, 8u32, 2u16, 2u16, 2u32, true),
            (20, 16, 8, 2, 2, 2, true),
            (21, 16, 8, 2, 2, 2, false),
            (22, 16, 8, 2, 2, 2, false),
            (44, 16, 8, 2, 2, 2, true),
            (45, 16, 8, 2, 2, 2, true),
            (46, 16, 8, 2, 2, 2, false),
            (47, 16, 8, 2, 2, 2, false),
            (40, 16, 8, 2, 2, 1, true),
            (55, 16, 8, 2, 2, 1, true),
            // 10x6 with 3 mips exercises an odd-width mip (mip 1 = 5x3) on packed 2x1 formats.
            (68, 10, 6, 3, 2, 1, false),
            (69, 10, 6, 3, 2, 1, false),
        ];

        for (fmt, width, height, mips, array_size, planes, allow_ds) in cases {
            let count = u32::from(mips) * u32::from(array_size) * planes;
            let base = 128u64;

            let host_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: width,
                Height: height,
                DepthOrArraySize: array_size,
                MipLevels: mips,
                Format: DXGI_FORMAT(fmt as i32),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: if allow_ds {
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
            };
            let mut d3d_layouts =
                vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
            let mut d3d_rows = vec![0u32; count as usize];
            let mut d3d_row_sizes = vec![0u64; count as usize];
            let mut d3d_total = 0u64;
            // SAFETY: live device and sized output buffers.
            unsafe {
                device.GetCopyableFootprints(
                    &host_desc,
                    0,
                    count,
                    base,
                    Some(d3d_layouts.as_mut_ptr()),
                    Some(d3d_rows.as_mut_ptr()),
                    Some(d3d_row_sizes.as_mut_ptr()),
                    Some(&mut d3d_total),
                );
            }

            let guest_desc = tex2d_desc(fmt, width, height, mips, array_size);
            let mut our_layouts = vec![NO_FOOTPRINT; count as usize];
            let mut our_rows = vec![0u32; count as usize];
            let mut our_row_sizes = vec![0u64; count as usize];
            let mut our_total = 0u64;
            copyable_footprints(
                std::ptr::null_mut(),
                &guest_desc,
                0,
                count,
                base,
                our_layouts.as_mut_ptr(),
                our_rows.as_mut_ptr(),
                our_row_sizes.as_mut_ptr(),
                &mut our_total,
            );

            assert_eq!(our_total, d3d_total, "total bytes mismatch for fmt={fmt}");
            for i in 0..count as usize {
                let d3d = d3d_layouts[i];
                let ours = our_layouts[i];
                assert_eq!(ours.offset, d3d.Offset, "fmt={fmt} sub={i} offset");
                assert_eq!(
                    ours.format, d3d.Footprint.Format.0 as u32,
                    "fmt={fmt} sub={i} format"
                );
                assert_eq!(ours.width, d3d.Footprint.Width, "fmt={fmt} sub={i} width");
                assert_eq!(ours.height, d3d.Footprint.Height, "fmt={fmt} sub={i} height");
                assert_eq!(ours.depth, d3d.Footprint.Depth, "fmt={fmt} sub={i} depth");
                assert_eq!(
                    ours.row_pitch, d3d.Footprint.RowPitch,
                    "fmt={fmt} sub={i} row_pitch"
                );
                assert_eq!(our_rows[i], d3d_rows[i], "fmt={fmt} sub={i} rows");
                assert_eq!(
                    our_row_sizes[i], d3d_row_sizes[i],
                    "fmt={fmt} sub={i} row_size"
                );
            }
        }
    }
}

#[cfg(test)]
mod clearable_desc_tests {
    use super::*;

    fn desc(flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 160,
            height: 90,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 26,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        }
    }

    /// Where the rule takes a texture the render target flag is added and
    /// nothing else changes; where it does not, the description is as it was.
    #[test]
    fn the_flag_is_added_only_where_the_rule_takes_the_texture() {
        const TARGET: u32 = 1;
        const UNORDERED: u32 = 4;
        let taken = clearable_desc_with(desc(UNORDERED), |_, _, _| true);
        assert_eq!(taken.flags, TARGET | UNORDERED);
        let expected = ResourceDesc { flags: TARGET | UNORDERED, ..desc(UNORDERED) };
        assert_eq!(format!("{taken:?}"), format!("{expected:?}"));
        let left = clearable_desc_with(desc(UNORDERED), |_, _, _| false);
        assert_eq!(format!("{left:?}"), format!("{:?}", desc(UNORDERED)));
        // The rule is given the description's flags, format and samples.
        let seen = std::cell::Cell::new(None);
        clearable_desc_with(desc(UNORDERED), |flags, format, samples| {
            seen.set(Some((flags, format, samples)));
            false
        });
        assert_eq!(seen.get(), Some((UNORDERED, 26, 1)));
    }
}
