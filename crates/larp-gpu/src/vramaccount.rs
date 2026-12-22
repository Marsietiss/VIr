//! What the memory account (`crate::hostmem`, its line every 30 s) says more of when asked.
//! Measuring only: nothing here changes what is made or when. Off by default; with either
//! switch on the account is written at INFO.
//!
//! - `LARP_COPY_LEN_HIST=1`: the real lengths of the host copies made on the card alone (buffer
//!   objects' copies and copies of memory the GPU owns, `crate::shadow`) against the 64 KiB steps
//!   their buffers take: what the rounding costs, and what of it copies cut from shared buffers
//!   on 256 bytes would save.
//! - `LARP_RT_ACCOUNT=1`: the textures the layer makes one by one (the title's render targets,
//!   depth and shader-written textures, their depth twins, frame generation's, the sharpening
//!   copy, the upscaler's guides, the present's picture), how many and their MB by format, by use
//!   and by size against the render size and the output size of now. Not in it: the title's
//!   streamed textures (pieces of shared heaps), textures placed in the alias pool's heap, and
//!   what the runtime, the driver and the upscalers make for themselves.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER};

use crate::hostmem::{Pool, Sub};

/// `1`: on.
fn one(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

/// `LARP_COPY_LEN_HIST`, read once.
fn copy_lens() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = one(std::env::var("LARP_COPY_LEN_HIST").ok().as_deref());
        if on {
            tracing::info!("LARP_COPY_LEN_HIST on: the card-only host copies' real lengths against their 64 KiB steps, with the memory account every 30 s");
        }
        on
    })
}

/// `LARP_RT_ACCOUNT`, read once.
fn targets() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = one(std::env::var("LARP_RT_ACCOUNT").ok().as_deref());
        if on {
            tracing::info!("LARP_RT_ACCOUNT on: the render targets and other textures made one by one, by format, use and size, with the memory account every 30 s");
        }
        on
    })
}

/// Whether a switch here is on, so the memory account is written at INFO.
pub(crate) fn on() -> bool {
    copy_lens() | targets()
}

/// What the account's line ends with: each switch's own part, each behind a `; `.
pub(crate) fn text() -> String {
    let mut s = String::new();
    if copy_lens() {
        for (lens, what) in LENS.iter().zip(COPIES) {
            s.push_str("; ");
            s.push_str(&lens.text(what));
        }
    }
    if targets() {
        let all = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).clone();
        s.push_str("; ");
        let (render, output) = sizes();
        s.push_str(&all.text(render, output));
    }
    s
}

/// A host copy that is on the card alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CopyKind {
    /// Of a buffer object, uploaded (`Shadow::uploaded_copy`).
    Uploaded = 0,
    /// Of memory the GPU owns (`Shadow::owned_copy`), not placed in the alias pool's heap.
    Owned,
}

const COPIES: [&str; 2] = ["buffer objects' copies", "copies of memory the GPU owns"];

/// What a copy's buffer is made on.
const STEP: u64 = 64 << 10;
/// What copies cut from a shared buffer would lie on (a constant view's alignment); views read
/// up to as much past a copy's end, which must stay zeros.
const TIGHT: u64 = 256;

/// The lengths counted together: up to so many bytes, with their names.
const BINS: [(u64, &str); 9] = [
    (256, "to 256 B"),
    (1 << 10, "to 1 KB"),
    (4 << 10, "to 4 KB"),
    (16 << 10, "to 16 KB"),
    (32 << 10, "to 32 KB"),
    (48 << 10, "to 48 KB"),
    (64 << 10, "to 64 KB"),
    (256 << 10, "to 256 KB"),
    (u64::MAX, "longer"),
];

fn bin(len: u64) -> usize {
    BINS.iter().position(|&(most, _)| len <= most).unwrap_or(BINS.len() - 1)
}

/// The copies of a kind that are alive: by length how many, their bytes and the bytes their
/// buffers take; the bytes they would take on [`TIGHT`]; and how many were ever made.
struct Lens {
    count: [AtomicU64; BINS.len()],
    real: [AtomicU64; BINS.len()],
    taken: [AtomicU64; BINS.len()],
    tight: AtomicU64,
    made: AtomicU64,
}

static LENS: [Lens; COPIES.len()] = [const { Lens::new() }; COPIES.len()];

impl Lens {
    const fn new() -> Self {
        Self {
            count: [const { AtomicU64::new(0) }; BINS.len()],
            real: [const { AtomicU64::new(0) }; BINS.len()],
            taken: [const { AtomicU64::new(0) }; BINS.len()],
            tight: AtomicU64::new(0),
            made: AtomicU64::new(0),
        }
    }

    /// What a copy of `len` bytes in a buffer of `taken` adds: one copy, its bytes, its buffer's, and on [`TIGHT`].
    fn each(len: u64, taken: u64) -> [u64; 4] {
        [1, len, taken, len.next_multiple_of(TIGHT) + TIGHT]
    }

    fn born(&self, len: u64, taken: u64) {
        let (i, [n, real, taken, tight]) = (bin(len), Self::each(len, taken));
        self.count[i].fetch_add(n, Relaxed);
        self.real[i].fetch_add(real, Relaxed);
        self.taken[i].fetch_add(taken, Relaxed);
        self.tight.fetch_add(tight, Relaxed);
        self.made.fetch_add(1, Relaxed);
    }

    fn gone(&self, len: u64, taken: u64) {
        let (i, [n, real, taken, tight]) = (bin(len), Self::each(len, taken));
        self.count[i].fetch_sub(n, Relaxed);
        self.real[i].fetch_sub(real, Relaxed);
        self.taken[i].fetch_sub(taken, Relaxed);
        self.tight.fetch_sub(tight, Relaxed);
    }

    fn text(&self, what: &str) -> String {
        let read = |a: &[AtomicU64; BINS.len()]| a.each_ref().map(|v| v.load(Relaxed));
        let (count, real, taken) = (read(&self.count), read(&self.real), read(&self.taken));
        let sum = |a: &[u64]| a.iter().sum::<u64>();
        let mb = |b: u64| b as f64 / f64::from(1u32 << 20);
        let mut s = format!(
            "{what} (LARP_COPY_LEN_HIST) {} alive ({} made): {:.1} MB in buffers of {:.1} MB on 64 KiB steps (small ones as LARP_COPY_SLAB lays them), \
             so the rounding costs {:.1} MB, of it {:.1} MB saved if cut from shared buffers on 256 B",
            sum(&count),
            self.made.load(Relaxed),
            mb(sum(&real)),
            mb(sum(&taken)),
            mb(sum(&taken).saturating_sub(sum(&real))),
            mb(sum(&taken).saturating_sub(self.tight.load(Relaxed))),
        );
        for (i, (_, name)) in BINS.iter().enumerate() {
            if count[i] > 0 {
                s.push_str(&format!(", {name} {} ({:.1} in {:.1} MB)", count[i], mb(real[i]), mb(taken[i])));
            }
        }
        s
    }
}

/// A copy of `len` bytes was made in a buffer of `taken` (nothing with `LARP_COPY_LEN_HIST` off).
pub(crate) fn copy_born(copy: CopyKind, len: u64, taken: u64) {
    if copy_lens() {
        LENS[copy as usize].born(len, taken);
    }
}

/// A copy [`copy_born`] counted is let go.
pub(crate) fn copy_gone(copy: CopyKind, len: u64, taken: u64) {
    if copy_lens() {
        LENS[copy as usize].gone(len, taken);
    }
}

/// What a texture of the account is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Use {
    Target,
    Depth,
    Written,
    Read,
    DepthTwin,
    FrameGen,
    Sharpen,
    Display,
    Other,
}

impl Use {
    fn name(self) -> &'static str {
        match self {
            Use::Target => "render target",
            Use::Depth => "depth",
            Use::Written => "shader-written",
            Use::Read => "read only",
            Use::DepthTwin => "depth twin",
            Use::FrameGen => "frame generation",
            Use::Sharpen => "sharpening",
            Use::Display => "upscaler or present",
            Use::Other => "other of the layer's",
        }
    }
}

/// One kind of texture, as the account tells them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Shape {
    size: (u32, u32),
    /// Layers, or a 3D texture's depth.
    layers: u16,
    mips: u16,
    samples: u32,
    format: u32,
    what: Use,
}

impl Shape {
    pub(crate) fn of(desc: &D3D12_RESOURCE_DESC, pool: Pool, sub: u8) -> Shape {
        let flags = desc.Flags.0 as u32;
        let what = match pool {
            Pool::Textures if sub == Sub::DepthTwin as u8 => Use::DepthTwin,
            Pool::Textures if flags & 2 != 0 => Use::Depth,
            Pool::Textures if flags & 1 != 0 => Use::Target,
            Pool::Textures if flags & 4 != 0 => Use::Written,
            Pool::Textures => Use::Read,
            Pool::FrameGen => Use::FrameGen,
            Pool::Sharpen => Use::Sharpen,
            Pool::Display => Use::Display,
            _ => Use::Other,
        };
        Shape {
            size: (desc.Width as u32, desc.Height),
            layers: desc.DepthOrArraySize,
            mips: desc.MipLevels,
            samples: desc.SampleDesc.Count,
            format: desc.Format.0 as u32,
            what,
        }
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Its size and [`Shape::words`].
    pub(crate) fn whole(&self) -> String {
        format!("{}x{} {}", self.size.0, self.size.1, self.words())
    }

    /// Format, use, and what is not one of it.
    pub(crate) fn words(&self) -> String {
        let mut s = format!("{} {}", crate::logviews::format_name(self.format), self.what.name());
        for (n, what) in [(u32::from(self.layers), "layers"), (u32::from(self.mips), "mips"), (self.samples, "samples")] {
            if n > 1 {
                s.push_str(&format!(" {n} {what}"));
            }
        }
        s
    }
}

/// The kind of a texture about to be counted into `pool`, part `sub`; `None` for a buffer and
/// with `LARP_RT_ACCOUNT` off.
pub(crate) fn shape_of(desc: &D3D12_RESOURCE_DESC, pool: Pool, sub: u8) -> Option<Shape> {
    (targets() && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER).then(|| Shape::of(desc, pool, sub))
}

/// The textures alive by kind: how many, and their bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Shapes(BTreeMap<Shape, [u64; 2]>);

/// Nothing is called with it held: a texture's release ([`shape_gone`]) may come from any call
/// into the host.
static SHAPES: Mutex<Shapes> = Mutex::new(Shapes(BTreeMap::new()));

/// A texture of kind `shape` and `bytes` was made.
pub(crate) fn shape_born(shape: Shape, bytes: u64) {
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).born(shape, bytes);
}

/// The host destroyed a texture [`shape_born`] counted.
pub(crate) fn shape_gone(shape: Shape, bytes: u64) {
    SHAPES.lock().unwrap_or_else(|e| e.into_inner()).gone(shape, bytes);
}

/// The render size the upscaler path last settled on, `w << 32 | h`; 0: none since the title's
/// last frame reset.
static RENDER: AtomicU64 = AtomicU64::new(0);

/// The render size is `size` (`crate::dlss::render_size`): the largest since the title's frame
/// reset stands.
pub(crate) fn note_render_size(size: (i32, i32)) {
    if !(targets() || crate::vramcut::census::on()) || size.0 <= 0 || size.1 <= 0 {
        return;
    }
    let area = |bits: u64| (bits >> 32) * (bits & u64::from(u32::MAX));
    let bits = (size.0 as u64) << 32 | size.1 as u64;
    if area(bits) > area(RENDER.load(Relaxed)) {
        RENDER.store(bits, Relaxed);
    }
}

/// The title resets its frame, for a new output or render size.
pub(crate) fn forget_render_size() {
    RENDER.store(0, Relaxed);
}

/// The render size and the output size of now, each `None` while not known (the render size also with
/// neither `LARP_RT_ACCOUNT` nor `LARP_TEX_CENSUS` on).
pub(crate) fn sizes() -> (Option<(u32, u32)>, Option<(u32, u32)>) {
    (size_of_bits(RENDER.load(Relaxed)), size_of_bits(crate::host::output_size_bits()))
}

/// `w << 32 | h` as a size; `None` for one not known.
fn size_of_bits(bits: u64) -> Option<(u32, u32)> {
    (bits != 0).then_some(((bits >> 32) as u32, bits as u32))
}

/// What a texture's size is of the picture: the whole or an even part of the render size, else
/// of the output size (the same where nothing is scaled), else its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    Render(u32),
    Output(u32),
    Else,
}

/// The parts looked for.
const PARTS: [u32; 8] = [1, 2, 3, 4, 8, 16, 32, 64];

/// Whether `size` is a `part`th of `full` along each axis, rounded down, up, or up to whole
/// tiles of 8 or 16 pixels.
fn is_part(size: (u32, u32), full: (u32, u32), part: u32) -> bool {
    let fits = |size: u32, full: u32| {
        let up = full.div_ceil(part);
        size == full / part || [1, 8, 16].iter().any(|&tile| size == up.next_multiple_of(tile))
    };
    fits(size.0, full.0) && fits(size.1, full.1)
}

pub(crate) fn class_of(size: (u32, u32), render: Option<(u32, u32)>, output: Option<(u32, u32)>) -> Class {
    let part = |full: Option<(u32, u32)>| full.and_then(|full| PARTS.into_iter().find(|&p| is_part(size, full, p)));
    match (part(render), part(output)) {
        (Some(p), _) => Class::Render(p),
        (None, Some(p)) => Class::Output(p),
        (None, None) => Class::Else,
    }
}

impl Class {
    fn name(self) -> String {
        match self {
            Class::Render(1) => "render size".to_owned(),
            Class::Render(p) => format!("1/{p} of the render size"),
            Class::Output(1) => "output size".to_owned(),
            Class::Output(p) => format!("1/{p} of the output size"),
            Class::Else => "other sizes".to_owned(),
        }
    }
}

/// The most rows of a size written out, the largest first; those under a MB are summed up.
const ROWS: usize = 24;
/// Those of the other sizes: each size there is a row of its own, and 24 left 1,001 textures of 1,123 MB
/// unnamed (r111).
const ROWS_ELSE: usize = 96;

impl Shapes {
    fn born(&mut self, shape: Shape, bytes: u64) {
        let row = self.0.entry(shape).or_default();
        row[0] += 1;
        row[1] += bytes;
    }

    fn gone(&mut self, shape: Shape, bytes: u64) {
        let Some(row) = self.0.get_mut(&shape) else { return };
        row[0] = row[0].saturating_sub(1);
        row[1] = row[1].saturating_sub(bytes);
        if row[0] == 0 {
            self.0.remove(&shape);
        }
    }

    /// The account's part: totals, by size, by use, then each size's rows, every part behind a
    /// `; ` (`crate::hostmem` `continued` lays them out).
    fn text(&self, render: Option<(u32, u32)>, output: Option<(u32, u32)>) -> String {
        let size = |s: Option<(u32, u32)>| s.map_or_else(|| "not known".to_owned(), |(w, h)| format!("{w}x{h}"));
        let mb = |b: u64| format!("{:.1} MB", b as f64 / f64::from(1u32 << 20));
        let mut total = [0u64; 2];
        let mut classes: BTreeMap<Class, [u64; 2]> = BTreeMap::new();
        let mut uses: BTreeMap<Use, [u64; 2]> = BTreeMap::new();
        // (Of the picture's sizes all of a kind in one row; of the others each size its own.)
        let mut rows: BTreeMap<Class, BTreeMap<String, [u64; 2]>> = BTreeMap::new();
        for (shape, n) in &self.0 {
            let class = class_of(shape.size, render, output);
            let words = match class {
                Class::Else => shape.whole(),
                _ => shape.words(),
            };
            for sum in [
                &mut total,
                classes.entry(class).or_default(),
                uses.entry(shape.what).or_default(),
                rows.entry(class).or_default().entry(words).or_default(),
            ] {
                sum[0] += n[0];
                sum[1] += n[1];
            }
        }
        let mut s = format!(
            "render targets and other textures made one by one (LARP_RT_ACCOUNT), render size {}, output size {}: {} of {}",
            size(render),
            size(output),
            total[0],
            mb(total[1])
        );
        let list = |sums: Vec<(String, [u64; 2])>| sums.iter().map(|(name, n)| format!("{name} {} of {}", n[0], mb(n[1]))).collect::<Vec<_>>().join(", ");
        s.push_str("; of them by size: ");
        s.push_str(&list(classes.iter().map(|(c, n)| (c.name(), *n)).collect()));
        s.push_str("; by use: ");
        s.push_str(&list(uses.iter().map(|(u, n)| (u.name().to_owned(), *n)).collect()));
        for (class, rows) in rows {
            let mut rows: Vec<_> = rows.into_iter().collect();
            rows.sort_by_key(|(_, n)| std::cmp::Reverse(n[1]));
            let shown = rows.iter().take(if class == Class::Else { ROWS_ELSE } else { ROWS }).take_while(|(_, n)| n[1] >= 1 << 20).count();
            let rest = rows.split_off(shown);
            s.push_str(&format!("; {}: ", class.name()));
            s.push_str(&list(rows));
            if !rest.is_empty() {
                let [n, bytes] = rest.iter().fold([0; 2], |a, (_, n)| [a[0] + n[0], a[1] + n[1]]);
                s.push_str(&format!("{}smaller ones {n} of {}", if shown > 0 { ", " } else { "" }, mb(bytes)));
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(size: (u32, u32), format: u32, what: Use) -> Shape {
        Shape { size, layers: 1, mips: 1, samples: 1, format, what }
    }

    #[test]
    fn a_textures_size_is_named_against_the_render_size_then_the_output_size() {
        let (render, output) = (Some((2288, 960)), Some((3440, 1440)));
        for (size, class) in [
            ((2288, 960), Class::Render(1)),
            ((1144, 480), Class::Render(2)),
            // 2288 / 3 = 762.67: down, up, and up to tiles of 8.
            ((762, 320), Class::Render(3)),
            ((763, 320), Class::Render(3)),
            ((768, 320), Class::Render(3)),
            ((286, 120), Class::Render(8)),
            ((288, 128), Class::Render(8)),
            ((3440, 1440), Class::Output(1)),
            ((1720, 720), Class::Output(2)),
            ((2048, 2048), Class::Else),
            ((2288, 1440), Class::Else),
            ((0, 0), Class::Else),
        ] {
            assert_eq!(class_of(size, render, output), class, "{size:?}");
        }
        // Native: one picture size. Neither known: nothing is of it.
        assert_eq!(class_of((3440, 1440), output, output), Class::Render(1));
        assert_eq!(class_of((3440, 1440), None, output), Class::Output(1));
        assert_eq!(class_of((3440, 1440), None, None), Class::Else);
        assert_eq!(size_of_bits(0), None);
        assert_eq!(size_of_bits(3440 << 32 | 1440), output);
    }

    #[test]
    fn a_textures_use_is_told_by_its_pool_its_part_and_its_flags() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS;
        let of = |flags: i32, pool, sub: Sub| {
            Shape::of(&D3D12_RESOURCE_DESC { Width: 64, Height: 32, Flags: D3D12_RESOURCE_FLAGS(flags), ..Default::default() }, pool, sub as u8).what
        };
        assert_eq!(of(1, Pool::Textures, Sub::None), Use::Target);
        assert_eq!(of(5, Pool::Textures, Sub::None), Use::Target);
        assert_eq!(of(6, Pool::Textures, Sub::None), Use::Depth);
        assert_eq!(of(4, Pool::Textures, Sub::None), Use::Written);
        assert_eq!(of(4, Pool::Textures, Sub::DepthTwin), Use::DepthTwin);
        assert_eq!(of(0, Pool::Textures, Sub::None), Use::Read);
        assert_eq!(of(4, Pool::FrameGen, Sub::None), Use::FrameGen);
        assert_eq!(of(1, Pool::Display, Sub::None), Use::Display);
        assert_eq!(of(1, Pool::Diagnostics, Sub::None), Use::Other);
    }

    #[test]
    fn the_texture_account_adds_up_and_comes_back_to_nothing() {
        const MB: u64 = 1 << 20;
        let mut all = Shapes::default();
        let target = shape((3440, 1440), 10, Use::Target);
        let depth = shape((3440, 1440), 40, Use::Depth);
        let half = Shape { mips: 5, ..shape((1720, 720), 10, Use::Written) };
        let shadow = Shape { layers: 4, ..shape((2048, 2048), 40, Use::Depth) };
        let small = shape((64, 64), 10, Use::Read);
        let every = [(target, 38 * MB), (target, 38 * MB), (depth, 19 * MB), (half, 12 * MB), (shadow, 64 * MB), (small, 64 << 10)];
        for (shape, bytes) in every {
            all.born(shape, bytes);
        }
        let native = Some((3440, 1440));
        let text = all.text(native, native);
        assert!(text.contains("render size 3440x1440, output size 3440x1440: 6 of 171.1 MB"), "{text}");
        assert!(text.contains("by size: render size 3 of 95.0 MB, 1/2 of the render size 1 of 12.0 MB, other sizes 2 of 64.1 MB"), "{text}");
        assert!(text.contains("render target 2 of 76.0 MB, depth 2 of 83.0 MB, shader-written 1 of 12.0 MB, read only 1 of 0.1 MB"), "{text}");
        assert!(text.contains("; render size: R16G16B16A16_FLOAT render target 2 of 76.0 MB, D32_FLOAT depth 1 of 19.0 MB"), "{text}");
        assert!(text.contains("R16G16B16A16_FLOAT shader-written 5 mips 1 of 12.0 MB"), "{text}");
        assert!(text.contains("; other sizes: 2048x2048 D32_FLOAT depth 4 layers 1 of 64.0 MB, smaller ones 1 of 0.1 MB"), "{text}");
        assert!(all.text(None, None).contains("render size not known"));
        for (shape, bytes) in every {
            all.gone(shape, bytes);
        }
        assert_eq!(all, Shapes::default());
        // One never counted takes nothing out.
        all.gone(target, 1);
        assert_eq!(all, Shapes::default());
        assert!(all.text(native, native).contains("0 of 0.0 MB"));
    }

    #[test]
    fn vram_account_switches_are_off_unless_one() {
        assert!(!one(None));
        assert!(!one(Some("0")));
        assert!(!one(Some("")));
        assert!(!one(Some("on")));
        assert!(one(Some(" 1 ")));
    }

    #[test]
    fn copy_lengths_count_what_the_rounding_costs_and_come_back_to_nothing() {
        let lens = Lens::new();
        for len in [1, 256, 300, 65_536, 65_537, 3 << 20] {
            lens.born(len, len.next_multiple_of(STEP));
        }
        let of = |a: &[AtomicU64; BINS.len()]| a.iter().map(|v| v.load(Relaxed)).sum::<u64>();
        assert_eq!(of(&lens.count), 6);
        assert_eq!(of(&lens.real), 1 + 256 + 300 + 65_536 + 65_537 + (3 << 20));
        assert_eq!(of(&lens.taken), 4 * 65_536 + 131_072 + (3 << 20));
        // Each on 256 bytes with as many zeros behind it.
        assert_eq!(lens.tight.load(Relaxed), 512 + 512 + 768 + 65_792 + 66_048 + (3 << 20) + 256);
        assert_eq!([bin(0), bin(256), bin(257), bin(65_536), bin(65_537), bin(u64::MAX)], [0, 0, 1, 6, 7, 8]);
        let text = lens.text("copies");
        assert!(text.contains("6 alive (6 made)"), "{text}");
        assert!(text.contains(", to 256 B 2 ("), "{text}");
        assert!(!text.contains("to 4 KB"), "{text}");
        // No `; `: the account's lines are cut there (`crate::hostmem` `continued`).
        assert!(!text.contains("; "), "{text}");
        for len in [1, 256, 300, 65_536, 65_537, 3 << 20] {
            lens.gone(len, len.next_multiple_of(STEP));
        }
        assert_eq!([of(&lens.count), of(&lens.real), of(&lens.taken), lens.tight.load(Relaxed)], [0; 4]);
        assert_eq!(lens.made.load(Relaxed), 6);
    }
}
