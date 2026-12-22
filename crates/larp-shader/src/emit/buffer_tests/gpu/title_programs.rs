//! TRANSLATOR-2, piece 2c, the title's own programs: whole compute programs, translated by the production path ([`translate`]) and dispatched on the card,
//! against the reference ([`crate::reference`]) running the console's machine code.
//!
//! Nothing is captured from a title: every view the program's own record names is made up here,
//! its values from a seed ([`made`]), once as console memory with the console's descriptors
//! and once as host resources with the host's views. What the record does not say (the records of
//! a view, the format of a typed one, its bounds rule) is chosen so that both sides mean the same
//! ([`Shape`]); a difference outside a view's bounds is therefore this test's choice, not proof.
//!
//! An image is four floats a texel (one 32-bit whole number for an atomic's) with one mip level; its dimension is that of the first
//! instruction that reaches it ([`crate::reference::unmade`]). How a filter rounds the guide does
//! not say, so with an odd seed every image has one value in all its texels, where each rounding
//! gives the same (unless the sum of the weights itself rounds), and only those seeds' differences
//! count as such. With an even seed the texels vary, and a number that is off by no more than
//! [`CLOSE`] is counted apart.
//!
//! A mesh program starts as [`crate::io`] describes (`s3`, `v5`, user data from `s8`), and what
//! its lanes export is compared with what the card's threads store ([`super::super::xcost::TAP`]):
//! position, parameters and the corners of each primitive that is not culled.
//!
//! A pixel program draws one triangle over a target of [`SIDE`] by [`SIDE`] pixels. Its float inputs
//! are the place on the target, -1 to 1 across or down ([`super::super::super::host::stub_vs_varying`]),
//! so that the weights, and what is interpolated with them, are exact on both sides; its integer
//! inputs are 0. Each 8 by 8 pixels are a group of the reference. Compared are the pixels that
//! live and the channels they export.
//!
//! A vertex program draws 64 points an instance, a group's number being the instance's, and streams
//! its outputs to the tap. (Programs that take vertex attributes from a buffer are not run.)
//!
//! The reference runs the groups in four orders. A dword that depends on the order is the
//! program's own race and is left out, counted; where every order gives a view the same dwords in
//! other places (a list), the card's must be those too, which is said apart ([`in_order`]). A program the reference does not end, refuses or
//! that reaches memory no view names never goes to the card: a loop without an end there resets it.
//!
//! - `LARP_TITLE_PROGRAMS`: a folder of containers (`<hash>.<name>.cdxil`); `LARP_TITLE_ONLY`:
//!   the beginnings of their names, with commas;
//! - `LARP_TITLE_SEEDS` (4) from `LARP_TITLE_SEED` (1), `LARP_TITLE_GROUPS` (4) in a row;
//! - `LARP_TITLE_WARP=1`: Microsoft's software device; `LARP_TITLE_OUT`: the table, a line a program;
//! - `LARP_TITLE_SET`: a file of values that stand in place of the made-up ones ([`Set`]);
//! - `LARP_TITLE_SHOW=1`: the reference's exports of the first thread that has a position, or what
//!   it stores (dword and value, 512 a view), and the offsets of the instructions reached;
//! - `LARP_TITLE_CARD=0`: the reference alone, without a device;
//! - `LARP_TITLE_KEEP`: a folder for the translated programs, a `.dxil` each;
//! - `LARP_TITLE_PLANT=1`: the card gets one bit of every read view changed. Programs that
//!   still come out the same do not show their inputs: the count says how much the test sees.
//!   Counts and indices change too, and with them a mesh program or a loop can hang the card;
//!   2 changes only floats, by a part in 128 or less;
//! - `LARP_TITLE_CARD_SET`: a set file (as `LARP_TITLE_SET`) for the card alone: a planted input of
//!   which the reference has shown that the program ends and stores something else, for programs a
//!   changed count could hang (the planted run has to differ);
//! - `LARP_TITLE_CORNER`: 1 or 2, other values in a pixel program's flat inputs ([`first_corner`]);
//! - `LARP_TITLE_ROUND`: a pixel program's colours against the reference's halves as they leave it
//!   (`LARP_EXPORT_HALF`): `half`, rounded by the translation for float targets, every bit; `cut`,
//!   for fixed-point ones, as 10 bits and as 8 of sRGB keep them; `none`, not rounded: the control,
//!   which has to differ.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::super::super::shader::{USER_GROUP_BASE, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO};
use super::super::super::ports::{ExportRounding, with_export_rounding};
use super::super::super::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, is_direct_constant_slot, translate, translated_program};
use super::*;
use crate::dxbc::Container;
use crate::native::Usage;
#[path = "title_vertex.rs"]
mod vertex;
use crate::reference::{CODE, Dispatch, Memory, Order, Param, Start, Wanted, asked, mistaken, run_from as reference, unmade};

/// RECOMP-1: a mesh program's 16-bit rows, read as the translation stores them.
#[path = "same_half.rs"]
mod same_half;
#[path = "same_inputs.rs"]
mod same_inputs;
#[path = "same_sizes.rs"]
mod same_sizes;
#[path = "same_counts.rs"]
mod same_counts;

/// The bytes of every made-up view, unless [`with_view_bytes`] says more (a captured draw's
/// views, AUTOREWRITE-1).
const MADE_BYTES: usize = 0x4000;

thread_local! {
    /// [`bytes`] on this thread.
    static VIEW_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(MADE_BYTES) };
    /// A compute dispatch's groups in x, y, z, in place of `groups` along x (`same`'s run of the
    /// dispatch's own groups, a capture's `groups` record).
    static GRID: std::cell::Cell<Option<[u32; 3]>> = const { std::cell::Cell::new(None) };
}

/// The most groups the host runs in one dimension (larp-gpu `indirect::PART`).
const PART: u32 = 65_535;

/// The user-data dword a program takes a part's first group from ([`USER_GROUP_BASE`]).
fn group_base(shader: &HostShader) -> Option<u32> {
    shader.user_data.iter().find(|u| u.root == RootType::Other(USER_GROUP_BASE)).map(|u| u.index as u32)
}

/// The bytes of every view of this run: [`MADE_BYTES`], or what [`with_view_bytes`] gives.
fn bytes() -> usize {
    VIEW_BYTES.get()
}

/// `f` with views of `n` bytes (a multiple of 64 KiB or [`MADE_BYTES`]), on this thread.
fn with_view_bytes<T>(n: usize, f: impl FnOnce() -> T) -> T {
    let was = VIEW_BYTES.replace(n.max(MADE_BYTES));
    let out = f();
    VIEW_BYTES.set(was);
    out
}

/// How far apart the views lie in console memory: 64 KiB, or the next power of two of a larger view.
fn area_step() -> u64 {
    (same_sizes::largest() as u64).next_power_of_two().max(1 << 16)
}
/// Where console memory has the tables, one each, and the views, one each. (Below 4 GiB: a
/// table's address is one user-data dword.)
const TABLES: u64 = 0x0010_0000;
const TABLE_BYTES: usize = 0x1_0000;
/// The console's view heap, of which a program picks a descriptor by a number it computes. Entry
/// `n` is the host heap's slot `n`, as the host keeps them ([`super::super::super`]).
const HEAP: u64 = 0x0090_0000;
const HEAP_ENTRIES: usize = 1024;
/// The entries a program picks from; the host's slots behind them are the tap and the tables' views.
const OWN: usize = 512;
/// An own entry nothing is made for yet names itself so, above every view's number
/// ([`crate::reference::unmade`]).
const MARK: usize = 0x1_0000;
/// How many entries of the heap the test makes views for by itself.
const FOUND: usize = 200;
/// The console's sampler heap: every entry a linear filter that wraps.
const SAMPLERS: u64 = 0x00A0_0000;
const SAMPLER: [u32; 4] = [0, 0xFFF << 12, 1 << 20 | 1 << 22 | 1 << 26, 0];
const AREAS: u64 = 0x0100_0000;
/// The view heap: the first view's slot, and the entries of a table's list in `t252`.
const FIRST: usize = OWN + 16;
const ENTRIES: usize = TABLE_BYTES / 32;
/// With images that vary: a difference of this part of the number, or of this much near zero.
const CLOSE: f64 = 1e-3;
/// What the tap holds where no thread wrote.
const NOTHING: u32 = 0xDEAD_F00D;
/// Instructions after which a group is given up.
const LIMIT: u64 = 1 << 21;

/// `LARP_TITLE_PLANT`: what is changed in the inputs of the card alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plant {
    None,
    Bits,
    Floats,
}

/// How a view is read, by the program's record: the stride it gives, 0 for a typed view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Rows of 16 bytes (the translation takes an indexed read so).
    Constants,
    Raw,
    Structured(u32),
    /// Four floats an element; with `true` four 16-bit integers ([`HostShader::half_views`]).
    Typed(bool),
    /// An image no instruction has reached yet.
    Unmade,
    /// An image of the console's instruction dimension: 0 to 2 for 1D to 3D, 3 for a cube, 5 for a 2D array;
    /// with [`WHOLE`] one 32-bit whole number a texel (for atomics) in place of four floats.
    Image(u8),
    /// A captured image as the game had it, entry `n` of [`REAL`]: its size, format and texels, in
    /// the translation's and the native form's runs (`same`, `real_bindings`).
    Real(u16),
    /// A typed buffer view of the host format (DXGI) the game's view has (a capture's ` f<format>`),
    /// in the translation's and the native form's runs ([`typed_bytes`]).
    TypedAs(u8),
}

/// The bytes of an element of a typed buffer view of DXGI `format`, and what the host's table of
/// strides says of it besides (`descriptor::host::view_kind`: an integer format, a signed one).
fn typed_bytes(format: u32) -> Option<(u32, u32)> {
    let bytes = match format {
        2..=4 => 16,
        6..=8 => 12,
        10..=14 | 16..=18 => 8,
        24..=26 | 28..=32 | 34..=38 | 41..=43 | 87 => 4,
        49..=52 | 54 | 56..=59 => 2,
        61..=64 => 1,
        _ => return None,
    };
    let kind = match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => crate::emit::VIEW_INTEGER,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => crate::emit::VIEW_INTEGER | crate::emit::VIEW_SIGNED,
        _ => 0,
    };
    Some((bytes, kind))
}

/// A captured image ([`Shape::Real`]): one level of it (`level` of the game's), from `slice` on, its
/// texels before the dispatch as rows packed (`size[0] * texel` bytes each; of a block-compressed
/// format, `block` 4, its blocks', `texel` bytes each), and after it where the program writes it (the
/// game's own output); `below`: the view's further levels.
#[derive(Debug, Clone)]
struct RealImage {
    dim: u8,
    size: [u32; 3],
    format: DXGI_FORMAT,
    texel: u32,
    block: u32,
    rows: Vec<u8>,
    below: Vec<Vec<u8>>,
    after: Option<Vec<u8>>,
    level: u32,
    /// The game's image (a capture's texture id): views of one image have the same.
    id: u64,
}

thread_local! {
    /// The captured images of the program under the check ([`Shape::Real`]).
    static REAL: std::cell::RefCell<Vec<RealImage>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Entry `n` of [`REAL`], through `f`.
fn real<T>(n: u16, f: impl FnOnce(&RealImage) -> T) -> T {
    REAL.with_borrow(|r| f(&r[usize::from(n)]))
}

/// A view's format for an image whose texture has the `typeless` one (a depth image's plane, a texture of
/// several formats): the view's, a depth and stencil image's depth as the float it is.
fn typed_as(typeless: u32, seen: u32) -> u32 {
    match (typeless, seen) {
        (1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97, 21) => 41,
        (1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97, 1..) => seen,
        _ => typeless,
    }
}

/// The bytes of a block of 4 x 4 texels of a block-compressed format.
fn block_bytes(format: u32) -> Option<u32> {
    match format {
        70..=72 | 79..=81 => Some(8),
        73..=78 | 82..=84 | 94..=99 => Some(16),
        _ => None,
    }
}

/// Packed rows of a captured image's first level as the host's: each row's bytes padded to the
/// view's pitch.
fn laid(shape: Shape, packed: &[u8]) -> Vec<u32> {
    let mut out = vec![0u8; shape.level_bytes(0)];
    pad(shape, 0, packed, &mut out);
    dwords(&out)
}

/// Packed rows of level `level` into `out`, padded to the pitch.
fn pad(shape: Shape, level: u32, packed: &[u8], out: &mut [u8]) {
    let (pitch, row) = (shape.level_pitch(level) as usize, shape.level_row(level) as usize);
    for (to, bytes) in out.chunks_mut(pitch).zip(packed.chunks_exact(row)) {
        to[..row].copy_from_slice(bytes);
    }
}

/// Captured image `n`, every level the capture has, each from [`Shape::level_at`] on.
fn laid_whole(n: u16) -> Vec<u32> {
    let shape = Shape::Real(n);
    let mut out = vec![0u8; shape.kept()];
    real(n, |r| {
        for (level, packed) in std::iter::once(&r.rows).chain(&r.below).enumerate() {
            let at = shape.level_at(level as u32);
            pad(shape, level as u32, packed, &mut out[at..at + shape.level_bytes(level as u32)]);
        }
    });
    dwords(&out)
}

/// The mark of an [`Shape::Image`] of one 32-bit whole number a texel (R32 uint), which atomics want.
const WHOLE: u8 = 0x80;

impl Shape {
    /// The view's stride, records, bounds rule and format on the console.
    fn console(self) -> (u32, u32, u32, u32) {
        let n = bytes() as u32;
        match self {
            Shape::Constants => (16, n / 16, 2, 77),
            Shape::Raw => (0, n, 3, 20),
            Shape::Structured(s) => {
                let format = match s {
                    8 => 62,
                    12 => 72,
                    16 => 75,
                    _ => 20,
                };
                (s, n / s, 0, format)
            }
            Shape::Typed(false) => (16, n / 16, 0, 77),
            Shape::Typed(true) => (8, n / 8, 0, 69),
            Shape::TypedAs(f) => {
                let e = typed_bytes(u32::from(f)).map_or(16, |t| t.0);
                (e, n / e, 0, 77)
            }
            Shape::Unmade | Shape::Image(_) | Shape::Real(_) => unreachable!("an image is no buffer"),
        }
    }
    fn image(self) -> bool {
        matches!(self, Shape::Unmade | Shape::Image(_) | Shape::Real(_))
    }
    /// An image's dimension (1, 2D, for one not yet made).
    fn dim(self) -> u8 {
        match self {
            Shape::Image(d) => d & !WHOLE,
            Shape::Real(n) => real(n, |r| r.dim),
            _ => 1,
        }
    }
    fn whole(self) -> bool {
        matches!(self, Shape::Image(d) if d & WHOLE != 0)
    }
    /// Width, height, and depth or layers. A written image's rows fill their 256 bytes (the bytes
    /// compared are all its rows'); a cube's are padded, to keep square faces in a view's bytes.
    fn size(self) -> [u32; 3] {
        if let Shape::Real(n) = self {
            return real(n, |r| r.size);
        }
        let [w, h, d] = match self.dim() {
            0 => [64, 1, 1],
            2 | 5 => [16, 16, 4],
            3 => [8, 8, 6],
            _ => [32, 32, 1],
        };
        [if self.whole() { 64 } else { w }, h, d]
    }
    fn texel_bytes(self) -> u32 {
        match self {
            Shape::Real(n) => real(n, |r| r.texel),
            _ if self.whole() => 4,
            _ => 16,
        }
    }
    /// A row's bytes: a multiple of 256, as both sides have it (the console's pitch, the host's copies).
    fn pitch(self) -> u32 {
        self.level_pitch(0)
    }
    /// The texels of a block's side: 4 of a block-compressed format's, else 1.
    fn block(self) -> u32 {
        if let Shape::Real(n) = self { real(n, |r| r.block) } else { 1 }
    }
    /// The levels it has (1 but of a captured image).
    fn levels(self) -> u32 {
        if let Shape::Real(n) = self { real(n, |r| 1 + r.below.len() as u32) } else { 1 }
    }
    /// The size of its level `level`: a volume's depth halves too, an array's layers do not.
    fn level_size(self, level: u32) -> [u32; 3] {
        let [w, h, d] = self.size();
        let half = |n: u32| (n >> level).max(1);
        [half(w), half(h), if self.dim() == 2 { half(d) } else { d }]
    }
    fn level_row(self, level: u32) -> u32 {
        self.level_size(level)[0].div_ceil(self.block()) * self.texel_bytes()
    }
    fn level_pitch(self, level: u32) -> u32 {
        self.level_row(level).next_multiple_of(256)
    }
    /// The rows (of blocks) of a depth or layer of it.
    fn level_rows(self, level: u32) -> u32 {
        self.level_size(level)[1].div_ceil(self.block())
    }
    fn level_bytes(self, level: u32) -> usize {
        self.level_pitch(level) as usize * self.level_rows(level) as usize * self.level_size(level)[2] as usize
    }
    /// Where level `level` starts in the view's bytes: on the 512 a copy wants.
    fn level_at(self, level: u32) -> usize {
        (0..level).fold(0, |at, l| (at + self.level_bytes(l)).next_multiple_of(512))
    }
    fn dxgi(self) -> DXGI_FORMAT {
        match self {
            Shape::Real(n) => real(n, |r| r.format),
            _ if self.whole() => DXGI_FORMAT_R32_UINT,
            _ => DXGI_FORMAT_R32G32B32A32_FLOAT,
        }
    }
    /// The textures copied one by one: an array's layers.
    fn layers(self) -> u32 {
        if matches!(self.dim(), 3 | 5) { self.size()[2] } else { 1 }
    }
    /// What the table holds of view `k` at `at`.
    fn words(self, k: usize, at: u64) -> Vec<u32> {
        let kind = match self {
            Shape::Unmade => return unmade(k as u32).to_vec(),
            Shape::Image(_) | Shape::Real(_) => [8, 9, 10, 11, 13, 13][usize::from(self.dim()).min(5)],
            _ => return self.descriptor(at).to_vec(),
        };
        let [w, h, d] = self.size().map(|n| n - 1);
        let select = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        let format = if self.whole() { 20 } else { 77 };
        vec![(at >> 8) as u32, (at >> 40) as u32 | format << 20 | (w & 3) << 30, w >> 2 | h << 14, select | kind << 28, d, 0, 0, 0]
    }
    /// Dword `i` of view `k`.
    fn held(self, seed: u32, k: usize, i: usize) -> u32 {
        if !self.image() {
            return made(seed, k, i, self.columns());
        }
        if self.whole() {
            return mix(mix(seed.wrapping_mul(0x9E37_79B9) ^ (k as u32) << 16) ^ if seed & 1 == 1 { 0 } else { i as u32 });
        }
        // (numbers alone: a small count is a denormal, and which of those a filter keeps is open)
        let texel = if seed & 1 == 1 { 0 } else { i / 4 };
        let x = mix(mix(seed.wrapping_mul(0x9E37_79B9) ^ (k as u32) << 16 ^ (i % 4) as u32) ^ texel as u32 ^ 0x1357_9BDF);
        match (k + i % 4) % 3 {
            0 => ((x >> 24) as f32 / 256.0).to_bits(),
            1 => ((x >> 22) as f32 / 256.0 - 2.0).to_bits(),
            _ => ((x >> 26) as f32).to_bits(),
        }
    }
    fn descriptor(self, at: u64) -> [u32; 4] {
        let (stride, records, bounds, format) = self.console();
        // (X, Y, Z and W as they are)
        let select = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        [at as u32, (at >> 32) as u32 | stride << 16, records, select | format << 12 | bounds << 28]
    }
    /// What an instruction of a program that picks this view from the heap shows of it. The stride
    /// is in the descriptor alone: one that holds more than the first instruction reaches.
    fn found(wanted: Wanted) -> Result<Shape, String> {
        Ok(match wanted {
            Wanted::Image(dim @ (0..=3 | 5)) => Shape::Image(dim),
            Wanted::Image(dim) => return Err(format!("an image of dimension {dim}")),
            Wanted::Counts(dim @ (0..=2 | 5)) => Shape::Image(dim | WHOLE),
            Wanted::Counts(dim) => return Err(format!("an image of whole numbers of dimension {dim}")),
            Wanted::Records(bytes) => Shape::Structured(bytes.max(256).next_multiple_of(16)),
            Wanted::Raw => Shape::Raw,
            Wanted::Typed => Shape::Typed(false),
            // (the heap holds a buffer view there, and the host keeps its stride)
            Wanted::Constants => Shape::Structured(16),
        })
    }
    /// What the host's table of strides says of it ([`SLOT_STRIDES`]).
    fn stride(self) -> u32 {
        match self {
            Shape::Structured(n) => n,
            Shape::Raw => 1,
            Shape::Typed(false) => 16,
            Shape::TypedAs(f) => typed_bytes(u32::from(f)).map_or(16, |(e, kind)| e | kind),
            _ => 0,
        }
    }
    /// The bytes of its memory that the card's resource has: all of a buffer's, an image's texels.
    fn kept(self) -> usize {
        if self.image() { self.level_at(self.levels() - 1) + self.level_bytes(self.levels() - 1) } else { bytes() }
    }
    /// The bytes its records cover.
    fn bytes(self) -> u32 {
        let (stride, records, ..) = self.console();
        stride.max(1) * records
    }
    /// After how many dwords a column of values comes again.
    fn columns(self) -> usize {
        match self {
            Shape::Structured(s) => s as usize / 4,
            Shape::Constants => bytes() / 4,
            _ => 4,
        }
    }
}

/// Where the program finds a view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    /// Root parameter, dword in its table.
    Table(u8, u32),
    /// The root parameter that is the view's address.
    Root(u8),
    /// An entry of the view heap.
    Heap(usize),
}

#[derive(Debug, Clone)]
struct View {
    place: Place,
    shape: Shape,
    written: bool,
}

/// What a program is bound to, from its record.
#[derive(Clone)]
struct Bindings {
    views: Vec<View>,
    /// The root parameters that are tables, in order.
    tables: Vec<u8>,
}

/// The views of `native`, or what of it this test does not make.
fn bindings(native: &NativeProgram, cs: &Stage, halves: &[(u8, u32)], sets: &[Set]) -> Result<Bindings, String> {
    let mut tables = BTreeSet::new();
    let mut heap = false;
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::ImmediateSampler => {}
            RootType::ResourceHeap => heap = true,
            RootType::SamplerHeap => {}
            RootType::Table => {
                tables.insert(p.slot);
            }
            RootType::Descriptor => {}
            other => return Err(format!("a root parameter {other:?}")),
        }
        if p.root != RootType::ImmediateSampler && u32::from(p.user_data) + p.sgprs > cs.user_sgprs {
            return Err("user data the registers do not hold".to_owned());
        }
    }
    let mut views: BTreeMap<Place, View> = BTreeMap::new();
    for u in &native.used {
        let place = match (u.root, u.kind) {
            (RootType::Constants | RootType::ImmediateSampler, _) | (_, ResourceType::Sampler) => continue,
            (RootType::Table, _) => Place::Table(u.slot, u.table_offset_dwords),
            (RootType::Descriptor, _) => Place::Root(u.slot),
            (other, _) => return Err(format!("a view from {other:?}")),
        };
        if u.dwords != 4 && (u.dwords != 8 || !matches!(place, Place::Table(..)) || u.kind == ResourceType::Cbv) {
            return Err(format!("a view of {} dwords at {place:?}", u.dwords));
        }
        if let Place::Table(_, dword) = place
            && (dword % 8 != 0 || (dword + u32::from(u.dwords)) as usize * 4 > TABLE_BYTES)
        {
            return Err(format!("a view at dword {dword} of its table"));
        }
        let shape = match (u.kind, u.stride) {
            _ if u.dwords == 8 => Shape::Unmade,
            (ResourceType::Cbv, _) => Shape::Constants,
            (ResourceType::Srv | ResourceType::Uav, 0) => {
                Shape::Typed(matches!(place, Place::Table(s, d) if halves.contains(&(s, d))))
            }
            (ResourceType::Srv | ResourceType::Uav, 1) => Shape::Raw,
            (ResourceType::Srv | ResourceType::Uav, s) if s % 4 == 0 && s as usize <= bytes() => Shape::Structured(s),
            (kind, s) => return Err(format!("a {kind:?} of stride {s}")),
        };
        let view = View { place, shape, written: u.kind == ResourceType::Uav };
        if let Some(old) = views.insert(place, view.clone())
            && (old.shape != view.shape || old.written != view.written)
        {
            return Err(format!("two kinds of view at {place:?}"));
        }
    }
    // (a set may say what a table or root view is where the record's stride says otherwise: a typed
    // view of four channels where the record names a stride of 4, say)
    for s in sets {
        if let (place @ (Place::Table(..) | Place::Root(_)), What::View(shape, _)) = (s.place, &s.what)
            && let Some(v) = views.get_mut(&place)
        {
            v.shape = *shape;
        }
    }
    // (a root view the record does not describe: the program has the parameter and does not read it,
    // or the reference reaches memory no view names)
    if heap {
        for s in sets {
            if let (place @ Place::Heap(_), What::View(shape, written)) = (s.place, &s.what) {
                views.insert(place, View { place, shape: *shape, written: *written });
            }
        }
    }
    if views.len() > HEAP_ENTRIES - FIRST - FOUND {
        return Err("more views than slots".to_owned());
    }
    Ok(Bindings { views: views.into_values().collect(), tables: tables.into_iter().collect() })
}

impl Bindings {
    fn images(&self) -> bool {
        self.views.iter().any(|v| v.shape.image())
    }
}

/// Whether an error of the reference is one of the made-up values: a number where the program wants
/// an index or a count. Such a seed is tried again with other values, [`TRIES`] times in all.
fn tried(error: &str) -> bool {
    ["is in no area", "not ended after", "off a dword's edge"].iter().any(|e| error.contains(e))
}
const TRIES: u32 = 7;

fn mix(mut x: u32) -> u32 {
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39);
    x ^ x >> 15
}

/// Dword `i` of view `k`: a whole column is of one kind, as a structure's member is.
/// Counts and indices are small, so that loops end and most reads land inside a view. The seed's
/// upper half is the try ([`tried`]): the later ones have more columns of small whole numbers.
fn made(seed: u32, k: usize, i: usize, columns: usize) -> u32 {
    let column = mix(seed.wrapping_mul(0x9E37_79B9) ^ (k as u32) << 16 ^ (i % columns) as u32);
    let x = mix(column ^ (i / columns) as u32 ^ 0x2545_F491);
    let unit = f32::from_bits(0x3F80_0000 | x >> 9) - 1.0;
    let whole = mix(column ^ 0x6C07_8965) & 7 < [0, 0, 4, 6, 8, 8, 8][(seed >> 16).min(6) as usize];
    match if whole { column >> 30 } else { column >> 29 } {
        // (an address some programs do not round to a dword themselves)
        _ if seed >> 16 == 6 => (x & 7) * 4,
        0 | 1 => x & 7,
        2 => x & 1,
        3 => x & 63,
        4 => unit.to_bits(),
        5 => (unit * 8.0 - 4.0).to_bits(),
        6 => (unit * 1000.0).floor().to_bits(),
        // (two halves, or bits)
        _ => x & 0x3BFF_3BFF,
    }
}

/// Values in place of the made-up ones, a line each (`#`: a remark). A view is `t<root
/// parameter>.<dword in its table>` or `r<root parameter>`, a root constant `c<root parameter>`.
/// Numbers are decimal, `0x` or, with a point, a float.
/// - `<view> <byte> <value>...`: dwords from that byte on;
/// - `<view> <byte> x<times> <bytes apart> <value>...`: the same again and again;
/// - `<view> <byte> from <view> <byte> <bytes>`: a copy of what is there by then;
/// - `<view> <byte> x<times> <bytes apart> random <low> <high> <dwords>`: floats between two;
/// - `h<entry> 0 is raw|typed|image|records<bytes> [written]`: what a heap entry is, for programs
///   that pick descriptors from the heap. It is then a view like the others.
/// - `t<root parameter>.<dword> 0 is ...` or `r<root parameter> 0 is ...`: the same of a view the record
///   names, in place of the shape its stride gives.
#[derive(Debug, Clone)]
struct Set {
    place: Place,
    constant: bool,
    byte: usize,
    times: usize,
    apart: usize,
    what: What,
}

#[derive(Debug, Clone)]
enum What {
    Values(Vec<u32>),
    From(Place, usize, usize),
    Random(f32, f32, usize),
    View(Shape, bool),
}

fn word(text: &str) -> u32 {
    let word = if let Some(hex) = text.strip_prefix("0x") {
        u32::from_str_radix(hex, 16).ok()
    } else if text.contains('.') {
        text.parse::<f32>().ok().map(f32::to_bits)
    } else {
        text.parse::<i64>().ok().map(|x| x as u32)
    };
    word.unwrap_or_else(|| panic!("LARP_TITLE_SET: {text}"))
}

fn set(text: &str) -> Vec<Set> {
    let place = |t: &str| -> (Place, bool) {
        let rest = t.get(1..).unwrap_or_default();
        match t.as_bytes().first() {
            Some(b't') => {
                let (slot, dword) = rest.split_once('.').expect("t<root parameter>.<dword>");
                (Place::Table(slot.parse().expect("a slot"), dword.parse().expect("a dword")), false)
            }
            Some(b'h') => {
                let entry = rest.parse().expect("an entry");
                assert!(entry < OWN, "LARP_TITLE_SET: {t}: below {OWN}");
                (Place::Heap(entry), false)
            }
            Some(b'r') => (Place::Root(rest.parse().expect("a slot")), false),
            Some(b'c') => (Place::Root(rest.parse().expect("a slot")), true),
            _ => panic!("LARP_TITLE_SET: {t}"),
        }
    };
    let lines = text.lines().map(|l| l.split('#').next().unwrap_or_default().trim()).filter(|l| !l.is_empty());
    lines
        .map(|line| {
            let mut f: Vec<&str> = line.split_whitespace().collect();
            let (at, constant) = place(f[0]);
            let byte = word(f[1]) as usize;
            let (mut times, mut apart) = (1, 0);
            if let Some(n) = f[2].strip_prefix('x').filter(|_| f.len() > 3) {
                (times, apart) = (word(n) as usize, word(f[3]) as usize);
                f.drain(2..4);
            }
            let what = match f[2] {
                "is" => {
                    let shape = match f[3] {
                        "raw" => Shape::Raw,
                        "typed" => Shape::Typed(false),
                        "image" => Shape::Unmade,
                        other => match other.strip_prefix("records").map(word) {
                            Some(n) if n >= 4 && n % 4 == 0 => Shape::Structured(n),
                            _ => panic!("LARP_TITLE_SET: {line}"),
                        },
                    };
                    What::View(shape, f.get(4) == Some(&"written"))
                }
                "from" => What::From(place(f[3]).0, word(f[4]) as usize, word(f[5]) as usize),
                "random" => What::Random(f[3].parse().expect("a number"), f[4].parse().expect("a number"), word(f[5]) as usize),
                _ => What::Values(f[2..].iter().map(|t| word(t)).collect()),
            };
            assert!(byte % 4 == 0 && apart % 4 == 0, "LARP_TITLE_SET: {line}");
            Set { place: at, constant, byte, times, apart, what }
        })
        .collect()
}

/// What each view holds before the run.
fn contents(b: &Bindings, seed: u32, sets: &[Set]) -> Vec<Vec<u32>> {
    let mut all: Vec<Vec<u32>> = (0..b.views.len()).map(|k| (0..same_sizes::of(b.views[k].place) / 4).map(|i| b.views[k].shape.held(seed, k, i)).collect()).collect();
    let view = |p: Place| b.views.iter().position(|v| v.place == p);
    for (n, s) in sets.iter().enumerate().filter(|(_, s)| !s.constant) {
        let Some(k) = view(s.place) else { continue };
        for t in 0..s.times {
            let at = (s.byte + t * s.apart) / 4;
            let words = match &s.what {
                What::Values(v) => v.clone(),
                What::Random(low, high, dwords) => (0..*dwords)
                    .map(|d| {
                        let x = mix(seed ^ mix((n << 20 | t << 8 | d) as u32 ^ 0x7F4A_7C15));
                        (low + (high - low) * ((x >> 9) as f32 / (1 << 23) as f32)).to_bits()
                    })
                    .collect(),
                What::View(..) => continue,
                What::From(from, byte, bytes) => {
                    let Some(f) = view(*from) else { continue };
                    all[f][byte / 4..(byte + bytes) / 4].to_vec()
                }
            };
            for (i, w) in words.into_iter().enumerate() {
                if let Some(to) = all[k].get_mut(at + i) {
                    *to = w;
                }
            }
        }
    }
    // (RECOMP-1: a view captured whole gives 0 past its end, as the game's bounds do)
    same_sizes::ended(&b.views, &mut all);
    if same::EDGE.get() {
        same::edged(&mut all, b, sets);
    }
    all
}

/// Root constant `dword` of root parameter `slot`.
fn constant(sets: &[Set], seed: u32, slot: u8, dword: u32) -> u32 {
    let given = sets.iter().rev().filter(|s| s.constant && s.place == Place::Root(slot)).find_map(|s| match &s.what {
        What::Values(v) => (dword as usize).checked_sub(s.byte / 4).and_then(|i| v.get(i)).copied(),
        _ => None,
    });
    given.unwrap_or_else(|| made(seed, 0x1000 + usize::from(slot), dword as usize, 64))
}

/// How a program starts, and for a mesh program where the card's tap has each export.
struct Stage {
    threads: [u32; 3],
    lds_bytes: u32,
    /// The register of user-data dword 0, how many there are, and registers given at the start.
    user: usize,
    user_sgprs: u32,
    sgprs: usize,
    /// Compute: thread ids given in registers, and the registers of the group's id.
    ids: u8,
    groups: [Option<u8>; 3],
    mesh: Option<Mesh>,
    pixel: Option<Pixel>,
}

/// The target's side in pixels, and the groups of 8 by 8 of it.
const SIDE: usize = 32;
const TILES: u32 = (SIDE * SIDE / 64) as u32;
/// A pixel's record in the tap: four channels a colour target, the depth, and whether it lives.
const DEPTH: usize = 32;
const LIVES: usize = 33;
/// The bytes of a target of four dwords a pixel.
const PICTURE: usize = SIDE * SIDE * 16;
/// What the targets hold where no pixel is written.
const CLEAR: f32 = 1234.0;
const CLEAR_DEPTH: f32 = 0.984_375;
/// The depth of the triangle drawn.
const TRIANGLE_DEPTH: f32 = 0.5;

struct Pixel {
    /// `SPI_PS_INPUT_ADDR`.
    addr: u32,
    params: Vec<Param>,
    /// Colour targets: row, first channel, channels, component type.
    colours: Vec<(u32, u8, u8, u8)>,
    /// The depth output's kind: 17 any, 18 never over the triangle's, 19 never under.
    depth: u8,
}

/// A lane's pixel in group `g`: four quads of two by two across and four down.
fn pixel_of(g: usize, lane: usize) -> (usize, usize) {
    let (tiles, quad) = (SIDE / 8, lane / 4);
    (g % tiles * 8 + quad % 4 * 2 + lane % 2, g / tiles * 8 + quad / 4 * 2 + lane / 2 % 2)
}

fn half(h: u32) -> u32 {
    let (sign, e, m) = ((h & 0x8000) << 16, h >> 10 & 31, h & 0x3FF);
    match (e, m) {
        (0, _) => sign | (m as f32 / (1 << 24) as f32).to_bits(),
        (31, _) => sign | 0x7F80_0000 | m << 13,
        _ => sign | (e + 112) << 23 | m << 13,
    }
}

/// The half float nearest `f` (the bits of a 32-bit one) toward zero, as `v_cvt_pkrtz_f16_f32`
/// gives it in the title's mode: one too large is the largest half, a NaN is a NaN.
fn toward_zero(f: u32) -> u32 {
    let (sign, e, m) = (f >> 16 & 0x8000, (f >> 23 & 0xFF) as i32 - 112, f & 0x7F_FFFF);
    sign | match e {
        143 if m == 0 => 0x7C00,
        143 => 0x7C00 | 0x200 | m >> 13,
        31.. => 0x7BFF,
        1.. => (e as u32) << 10 | m >> 13,
        -10..=0 => (m | 0x80_0000) >> (14 - e),
        _ => 0,
    }
}

/// `LARP_TITLE_ROUND`: who rounds a colour the console's program gives as a half, and how it is
/// compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Round {
    /// The test, for a translation that gives 32 bits.
    Here,
    Half,
    Cut,
    Nobody,
}

impl Round {
    fn of(word: &str) -> Round {
        match word {
            "" => Round::Here,
            "half" => Round::Half,
            "cut" => Round::Cut,
            "none" => Round::Nobody,
            _ => panic!("LARP_TITLE_ROUND={word}"),
        }
    }

    /// The rounding the program is translated with.
    fn asked(self) -> ExportRounding {
        ExportRounding { cut: if self == Round::Cut { 0xFF } else { 0 }, half: if self == Round::Half { 0xFF } else { 0 } }
    }

    /// The card's `y` as it is compared with the reference's half `x`.
    fn left(self, x: u32, y: u32) -> u32 {
        match self {
            Round::Here => half(toward_zero(y)),
            Round::Half | Round::Nobody => y,
            // (a cut colour has no low bits, and a target of up to 10 bits keeps the same of both)
            Round::Cut if y & 0x1FFF == 0 && kept_fixed(x) == kept_fixed(y) => x,
            Round::Cut => y,
        }
    }
}

/// What a 10-bit and an 8-bit sRGB target keep of `v` (and a signed 8-bit one), to the nearest.
fn kept_fixed(v: u32) -> [i32; 3] {
    let v = f32::from_bits(v);
    let v = if v.is_nan() { 0.0 } else { f64::from(v) };
    let u = v.clamp(0.0, 1.0);
    let s = if u <= 0.003_130_8 { 12.92 * u } else { 1.055 * u.powf(1.0 / 2.4) - 0.055 };
    [(u * 1023.0).round() as i32, (s * 255.0).round() as i32, (v.clamp(-1.0, 1.0) * 127.0).round() as i32]
}

#[test]
fn a_cut_colour_is_kept_as_its_half_by_targets_of_few_bits() {
    let mut cut_differs = 0;
    for i in 0..1u32 << 20 {
        let v = i << 12 | i >> 8;
        let (h, c) = (half(toward_zero(v)), v & 0xFFFF_E000);
        // (a NaN whose payload lies in the low bits alone has none of them after the cut)
        if f32::from_bits(v).is_nan() && !f32::from_bits(c).is_nan() {
            continue;
        }
        assert_eq!(kept_fixed(h), kept_fixed(c), "{v:08x}");
        assert_eq!(Round::Cut.left(h, c), h, "{v:08x}");
        cut_differs += usize::from(kept_fixed(h) != kept_fixed(v));
    }
    assert!(cut_differs > 100, "must fail: {cut_differs} colours not cut are kept otherwise");
}

/// `LARP_TITLE_CORNER` (0): the corner the triangle over the targets begins with. Its place is what a
/// pixel program's flat inputs hold: 0, -1 across and 1 down; 1, 3 and 1; 2, -1 and -3.
fn first_corner() -> usize {
    std::env::var("LARP_TITLE_CORNER").map_or(0, |n| n.parse().expect("LARP_TITLE_CORNER"))
}

/// The places of the triangle's corners, in the order they are drawn.
fn corners() -> [[f32; 2]; 3] {
    let mut all = [[-1.0, 1.0], [3.0, 1.0], [-1.0, -3.0]];
    all.rotate_left(first_corner());
    all
}

impl Pixel {
    /// The registers of group `g`, by lane.
    fn registers(&self, g: usize) -> Vec<Vec<u32>> {
        let all = |f: &dyn Fn(usize, usize) -> u32| -> Vec<u32> {
            (0..64).map(|l| pixel_of(g, l)).map(|(x, y)| f(x, y)).collect()
        };
        let weight = |corner: usize, x: usize, y: usize| {
            let [i, j] = [x, y].map(|p| (p as f32 + 0.5) / (2 * SIDE) as f32);
            [1.0 - i - j, i, j][(corner + first_corner()) % 3].to_bits()
        };
        let mut out = Vec::new();
        for bit in (0..16).filter(|b| self.addr >> b & 1 == 1) {
            match bit {
                0..=6 => out.extend([all(&|x, y| weight(1, x, y)), all(&|x, y| weight(2, x, y))]),
                8 => out.push(all(&|x, _| (x as f32 + 0.5).to_bits())),
                9 => out.push(all(&|_, y| (y as f32 + 0.5).to_bits())),
                10 => out.push(all(&|_, _| 0.5f32.to_bits())),
                11 => out.push(all(&|_, _| 1.0f32.to_bits())),
                12 => out.push(all(&|_, _| u32::MAX)),
                14 => out.push(all(&|_, _| 1)),
                15 => out.push(all(&|x, y| (x | y << 16) as u32)),
                _ => out.push(all(&|_, _| 0)),
            }
        }
        out
    }
}

struct Mesh {
    /// What the group's number comes multiplied by.
    stride: u32,
    /// A vertex program: its threads are vertices, its groups instances.
    vertex: bool,
    /// By export target: the first dword of a record an output's channels go to, the first of them
    /// in the target, how many.
    exports: BTreeMap<u8, Vec<(u32, u8, u8)>>,
    /// RECOMP-VS: a vertex program's interface.
    fed: vertex::Vertex,
    /// AUTOREWRITE-1 (`same`): the dwords of a tap the program's DXIL writes itself (its outputs as
    /// stored, [`same::tapped`]), in place of the translation's tap of the console's lanes.
    tap_dwords: Option<usize>,
    /// RECOMP-1 (`same_half.rs`): by export target of a mesh program's 16-bit row, each half:
    /// (channel, high half, dword of the thread's record), widened to f32 as the translation stores it.
    halves: BTreeMap<u8, Vec<(u8, bool, usize)>>,
}

/// The dwords of a thread's record in the tap. A mesh thread's: its outputs 0 to 14, from dword 60
/// the primitive's number and three corners, from 64 on its outputs 15 to 30 ([`placed`]).
const RECORD: usize = 128;
/// The outputs of a mesh program a record has room for.
const MESH_OUTPUTS: usize = 31;

/// Where dword `d` of a mesh program's outputs (four an element) is in a record
/// (`xcost::tap_dword`).
const fn placed(d: usize) -> usize {
    if d < 60 { d } else { d + 4 }
}
/// The bytes of a compute program's tap: a bit a block for 8192 blocks.
const COVER: usize = 1024;
/// The tap's slot in the view heap (below [`FIRST`]).
const TAP: usize = FIRST - 1;

impl Stage {
    fn of(native: &NativeProgram, bytes: &[u8]) -> Result<Stage, String> {
        match &native.io {
            StageIo::Cs(cs) => {
                let (groups, info) = cs.system_sgprs();
                if info.is_some() {
                    return Err("the register of the group's waves".to_owned());
                }
                Ok(Stage {
                    threads: cs.threads,
                    lds_bytes: cs.lds_bytes(),
                    user: 0,
                    user_sgprs: cs.user_sgprs().into(),
                    sgprs: cs.initialized_sgprs().into(),
                    ids: cs.thread_id_vgprs(),
                    groups,
                    mesh: None,
                    pixel: None,
                })
            }
            StageIo::Ms(ms) => {
                use crate::dxbc::FourCC;
                let c = Container::parse(bytes).map_err(|e| format!("{e:?}"))?;
                let psv = c.part(FourCC::PSV0).ok_or("no PSV0")?.data;
                let word = |at: usize| crate::dxbc::u32_at(psv, at).map_err(|e| format!("{e:?}"));
                let threads = if word(0)? >= 48 { word(40)? } else { ms.threads };
                Ok(Stage {
                    threads: [ms.threads, 1, 1],
                    lds_bytes: ms.lds_bytes,
                    user: 8,
                    user_sgprs: 32,
                    sgprs: 40,
                    ids: 0,
                    groups: [None; 3],
                    mesh: Some(Mesh {
                        stride: threads.max(ms.max_vertices).max(ms.max_primitives),
                        vertex: false,
                        exports: BTreeMap::new(),
                        fed: vertex::Vertex::default(),
                        tap_dwords: None,
                        halves: BTreeMap::new(),
                    }),
                    pixel: None,
                })
            }
            StageIo::Ps { input_addr, .. } => {
                if input_addr >> 3 & 1 == 1 {
                    return Err("the pull model's weights".to_owned());
                }
                Ok(Stage {
                    threads: [64, 1, 1],
                    lds_bytes: 0,
                    user: 0,
                    user_sgprs: 32,
                    sgprs: 40,
                    ids: 0,
                    groups: [None; 3],
                    mesh: None,
                    pixel: Some(Pixel { addr: *input_addr, params: Vec::new(), colours: Vec::new(), depth: 17 }),
                })
            }
            StageIo::Vs { .. } => Ok(Stage {
                threads: [64, 1, 1],
                lds_bytes: 0,
                user: 0,
                user_sgprs: 32,
                sgprs: 40,
                ids: 0,
                groups: [None; 3],
                mesh: Some(Mesh { stride: 0, vertex: true, exports: BTreeMap::new(), fed: vertex::Vertex::default(), tap_dwords: None, halves: BTreeMap::new() }),
                pixel: None,
            }),
            _ => Err("no compute, mesh, vertex or pixel program".to_owned()),
        }
    }

    /// Where the exports land among the translation's output elements.
    fn outputs(&mut self, native: &NativeProgram, console: &[u8], dxil: &[u8]) -> Result<(), String> {
        if let Some(pixel) = &mut self.pixel {
            return pixel.signatures(native, dxil);
        }
        if let (Some(mesh), StageIo::Vs { .. }) = (&mut self.mesh, &native.io) {
            mesh.fed = vertex::Vertex::of(native, console, dxil)?;
            mesh.exports = mesh.fed.exports(native);
            return Ok(());
        }
        let (Some(mesh), StageIo::Ms(crate::native::MeshIo { outputs, .. })) = (&mut self.mesh, &native.io) else {
            return Ok(());
        };
        let c = Container::parse(dxil).map_err(|e| format!("{e:?}"))?;
        let part = c.part(crate::dxbc::FourCC::OSG1).ok_or("no output signature")?;
        let elements = super::super::super::signature(part.data).map_err(|e| format!("{e:?}"))?;
        let at = |id: usize| (id as u32 * 4, elements[id].col, elements[id].cols);
        if let Some(id) = elements.iter().position(|e| e.kind == 3) {
            mesh.exports.insert(12, vec![(id as u32 * 4, 0, 4)]);
        }
        // (RECOMP-VS: the clip and cull distances of `pos1` and `pos2`)
        for (target, part) in vertex::distances(&elements) {
            mesh.exports.entry(target).or_default().push(part);
        }
        let named = |r: u32| outputs.iter().any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r);
        for o in outputs.iter().filter(|o| o.param & 0x80 == 0) {
            if o.fp16 {
                // RECOMP-1: each half at the float element the translation widens it into
                if o.usage == Usage::Other(0) || mesh.vertex {
                    return Err("16-bit outputs".to_owned());
                }
                let taps = same_half::half_taps(&native.io, &same_half::console_outputs(console), &elements, o.row)?;
                if taps.iter().any(|t| t.2 >= MESH_OUTPUTS * 4) {
                    return Err(format!("16-bit output row {}: past the tap's {MESH_OUTPUTS} outputs", o.row));
                }
                mesh.halves.insert(32 + (o.param & 0x7F), taps.into_iter().map(|(ch, high, d)| (ch, high, placed(d))).collect());
                continue;
            }
            let row = if o.usage == Usage::Other(0) {
                let free: BTreeSet<u32> = elements.iter().filter(|e| e.kind == 0).filter_map(|e| e.row).filter(|&r| !named(r)).collect();
                match free.into_iter().collect::<Vec<_>>()[..] {
                    [r] => r,
                    _ => continue,
                }
            } else {
                o.row.into()
            };
            let ids = (0..elements.len()).filter(|&id| elements[id].row == Some(row));
            mesh.exports.insert(32 + (o.param & 0x7F), ids.map(at).collect());
        }
        for part in mesh.exports.values_mut().flatten() {
            part.0 = placed(part.0 as usize) as u32;
        }
        Ok(())
    }
}

impl Pixel {
    /// What each attribute holds, from the translation's inputs as the stub vertex program feeds
    /// them, and the colour targets.
    fn signatures(&mut self, native: &NativeProgram, dxil: &[u8]) -> Result<(), String> {
        use crate::dxbc::FourCC;
        let StageIo::Ps { inputs, .. } = &native.io else { return Err("no pixel program".to_owned()) };
        let c = Container::parse(dxil).map_err(|e| format!("{e:?}"))?;
        let elements = |name: FourCC| match c.part(name) {
            Some(p) => super::super::super::signature(p.data).map_err(|e| format!("{e:?}")),
            None => Ok(Vec::new()),
        };
        let mut fed = elements(FourCC::ISG1)?;
        fed.retain(|e| matches!(e.kind, 0 | 3 | 6 | 7));
        for i in inputs {
            if i.pack2 && i.row2 != i.row && i.row2 != 0 && i.row2 != u8::MAX {
                return Err("two rows of halves in one attribute".to_owned());
            }
            let at = usize::from(i.attr);
            if self.params.len() <= at {
                self.params.resize(at + 1, Param::default());
            }
            for c in (0..4u8).filter(|c| i.mask >> c & 1 == 1) {
                let of = fed.iter().position(|e| e.kind == 0 && e.row == Some(i.row.into()) && (e.col..e.col + e.cols).contains(&c));
                let Some(id) = of.filter(|&id| fed[id].comp == 9) else { continue };
                // P0, P1 - P0, P2 - P0 of the place across and down
                let down = (usize::from(c - fed[id].col) + id) % 2 == 1;
                let [p0, p1, p2] = corners().map(|at| at[usize::from(down)]);
                let values = [p0, p1 - p0, p2 - p0].map(f32::to_bits).map(|v| if i.fp16 { toward_zero(v) } else { v });
                let (dword, shift) = if i.fp16 && i.pack2 { (c / 2, 16 * (c % 2)) } else { (c, 0) };
                for (p, v) in self.params[at].iter_mut().zip(values) {
                    p[usize::from(dword)] |= v << shift;
                }
            }
        }
        for e in elements(FourCC::OSG1)? {
            match e.kind {
                16 => self.colours.push((e.row.ok_or("a target without a row")?, e.col, e.cols, e.comp)),
                17..=19 => self.depth = e.kind,
                k => return Err(format!("an output of kind {k}")),
            }
        }
        Ok(())
    }

    /// The pixels of `r` that live and what they export, into the tap; into `halves` the dwords
    /// the console's program rounds to half floats itself (its export form for such targets).
    fn exported(&self, r: &crate::reference::Run, g: usize, lanes: usize, tap: &mut BTreeMap<usize, u32>, halves: &mut BTreeSet<usize>) {
        // EXEC of a wave's last export is the mask of its living pixels.
        let live: BTreeMap<usize, u64> = r.exports.iter().filter(|e| e.done && e.valid_mask).map(|e| (e.wave, e.lanes)).collect();
        for e in &r.exports {
            let on = e.lanes & live.get(&e.wave).copied().unwrap_or(0);
            for lane in (0..lanes).filter(|&l| on >> l & 1 == 1) {
                let (x, y) = pixel_of(g, e.wave * lanes + lane);
                let record = (y * SIDE + x) * RECORD;
                tap.insert(record + LIVES, 1);
                let (first, from, count, float) = match e.target {
                    8 => (DEPTH, 0, 1, true),
                    t => match self.colours.iter().find(|c| c.0 == u32::from(t)) {
                        Some(&(row, col, cols, comp)) => (4 * row as usize, col, cols, comp == 9),
                        None => continue,
                    },
                };
                for (ch, c) in e.channels.iter().enumerate().skip(from.into()).take(count.into()) {
                    if let Some(c) = c {
                        let v = if e.halves && float { half(c[lane]) } else { c[lane] };
                        if e.halves && float {
                            halves.insert(record + first + ch);
                        }
                        tap.insert(record + first + ch, if e.target == 8 { kept_depth(v, self.depth) } else { v });
                    }
                }
            }
        }
    }
}

/// The depth a target keeps of the output `v`: within the viewport's 0 to 1, and for an output that
/// is never over (`SV_DepthLessEqual`, kind 18) or never under the triangle's own depth (19), no
/// farther than that (D3D limits it so; what the console keeps of one that breaks its word is open).
fn kept_depth(v: u32, kind: u8) -> u32 {
    let z = f32::from_bits(v);
    if z.is_nan() {
        return v;
    }
    match kind {
        18 => z.clamp(0.0, TRIANGLE_DEPTH),
        19 => z.clamp(TRIANGLE_DEPTH, 1.0),
        _ => z.clamp(0.0, 1.0),
    }
    .to_bits()
}

#[test]
fn a_one_sided_depth_stays_on_its_side_of_the_triangle() {
    let kept = |z: f32, kind| f32::from_bits(kept_depth(z.to_bits(), kind));
    assert_eq!([0.25, 0.75, -1.0].map(|z| kept(z, 18)), [0.25, TRIANGLE_DEPTH, 0.0]);
    assert_eq!([0.25, 0.75, 2.0].map(|z| kept(z, 19)), [TRIANGLE_DEPTH, 0.75, 1.0]);
    assert_eq!([0.25, 0.75, 2.0].map(|z| kept(z, 17)), [0.25, 0.75, 1.0]);
}

fn dwords(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// What the reference says the views hold afterwards.
struct Want {
    /// By view, in each order of the run (one the program does not write: empty, it holds what it held).
    after: Vec<Vec<Vec<u32>>>,
    open: BTreeSet<&'static str>,
    /// Instructions reached with a lane in EXEC.
    reached: BTreeSet<usize>,
    /// A mesh program's exports by dword of the tap, in each order of the run.
    tap: Vec<BTreeMap<usize, u32>>,
    /// A pixel program's dwords of the tap that its export rounds toward zero to half floats. The
    /// translation's export gives 32 bits, so the card's value is rounded so before it is compared.
    halves: BTreeSet<usize>,
    /// A mesh program's threads that export the place of no vertex: the one of a group without any.
    empty: BTreeSet<usize>,
    /// Where a rule is open: the views and the tap of [`SPREAD`] more runs in the first order, each
    /// with the open last places moved another way ([`crate::reference::num::nudged`]).
    spread: Vec<(Vec<Vec<u32>>, BTreeMap<usize, u32>)>,
    /// Whether a group leaves other things when it runs behind the ones before it than alone: the
    /// card runs them at once, so their order is no answer.
    leans: bool,
    /// A mesh program's vertices and primitives by group, as its `s_sendmsg` GS_ALLOC_REQ asks
    /// (M0: primitives from bit 12, vertices below), in the first order (AUTOREWRITE-1, `same`).
    counts: BTreeMap<u32, (u32, u32)>,
}

/// The dwords of the views, areas `from..to`, that `new` has otherwise than `old`.
fn changed(old: &Memory, new: &Memory, views: std::ops::Range<usize>) -> Vec<(usize, usize, u32)> {
    let mut out = Vec::new();
    for k in views {
        let (a, b) = (&old.0[k].1, &new.0[k].1);
        if a != b {
            let both = dwords(a).into_iter().zip(dwords(b)).enumerate();
            out.extend(both.filter(|(_, (a, b))| a != b).map(|(i, (_, b))| (k, i, b)));
        }
    }
    out
}

/// How many differences of a program the log shows.
const SHOWN: usize = 12;
/// How many runs show what the open rules move.
const SPREAD: u32 = 12;

/// Whether the card's `y` lies where the open rules can put the reference's `x`: among the values
/// `others` of the moved runs and `x`, or past them by no more than they lie apart. `Some` of how
/// far apart they lie, of the greater value or 1.
fn within(x: u32, y: u32, others: impl Iterator<Item = u32>) -> Option<f64> {
    let (mut lo, mut hi) = (f64::from(f32::from_bits(x)), f64::from(f32::from_bits(x)));
    let q = f64::from(f32::from_bits(y));
    let mut met = false;
    for o in others {
        met |= o == y;
        let o = f64::from(f32::from_bits(o));
        if o.is_finite() {
            (lo, hi) = (lo.min(o), hi.max(o));
        }
    }
    let wide = hi - lo;
    let inside = lo.is_finite() && hi.is_finite() && wide > 0.0 && (lo - wide..=hi + wide).contains(&q);
    (met || inside).then(|| if wide.is_finite() { wide / hi.abs().max(lo.abs()).max(1.0) } else { 0.0 })
}

/// The error of a store to a view that is only read, before the view's number.
const STORED: &str = "a store to a view that is only read: ";

/// [`expected`], with the views the program turns out to want: a blank image gets the dimension of
/// the first instruction that reaches it, an entry of the heap a view of the kind that one reads.
/// Gives what the views held and the seed with its try. `assumed`: images of no such
/// instruction yet, 2D until one says otherwise.
#[allow(clippy::too_many_arguments)]
fn found(
    native: &NativeProgram,
    cs: &Stage,
    b: &mut Bindings,
    sets: &[Set],
    seed: u32,
    groups: u32,
    assumed: &mut BTreeSet<Place>,
) -> Result<(Want, Vec<Vec<u32>>, u32), String> {
    let mut tries = 0;
    loop {
        if same::late() {
            return Err(same::LATE.to_owned());
        }
        same::traced(|| format!("the reference: try {tries}, {} views", b.views.len()));
        let seed = seed | tries << 16;
        let held = contents(b, seed, sets);
        let e = match expected(native, cs, b, &held, sets, seed, groups) {
            Ok(want) => {
                // (the program may have read such a one's size: as the card has it)
                let blank: Vec<usize> = (0..b.views.len()).filter(|&k| b.views[k].shape == Shape::Unmade).collect();
                if blank.is_empty() {
                    return Ok((want, held, seed));
                }
                for k in blank {
                    b.views[k].shape = Shape::Image(1);
                    assumed.insert(b.views[k].place);
                }
                continue;
            }
            Err(e) => e,
        };
        if let Some((n, wanted, written)) = asked(&e) {
            let shape = Shape::found(wanted)?;
            if let Some(entry) = n.checked_sub(MARK) {
                if b.views.iter().filter(|v| matches!(v.place, Place::Heap(_))).count() >= FOUND {
                    return Err("more entries of the heap than the test makes".to_owned());
                }
                b.views.push(View { place: Place::Heap(entry), shape, written });
                continue;
            }
            if b.views.get(n).is_some_and(|v| v.shape == Shape::Unmade) && shape.image() {
                b.views[n].shape = shape;
                continue;
            }
        } else if let Some((at, dim)) = mistaken(&e) {
            let k = (at.wrapping_sub(AREAS) / area_step()) as usize;
            if b.views.get(k).is_some_and(|v| assumed.remove(&v.place)) {
                b.views[k].shape = Shape::found(Wanted::Image(dim))?;
                continue;
            }
        } else if let Some(k) = e.strip_prefix(STORED).and_then(|k| k.parse::<usize>().ok())
            && matches!(b.views[k].place, Place::Heap(_))
        {
            b.views[k].written = true;
            continue;
        }
        tries += 1;
        same::traced(|| format!("the reference refused try {tries}: {}", e.chars().take(120).collect::<String>()));
        if !tried(&e) || tries == TRIES {
            return Err(e);
        }
    }
}

fn expected(native: &NativeProgram, cs: &Stage, b: &Bindings, held: &[Vec<u32>], sets: &[Set], seed: u32, groups: u32) -> Result<Want, String> {
    let table_at = |slot: u8| b.tables.iter().position(|&t| t == slot).map(|t| TABLES + (t * TABLE_BYTES) as u64);
    let area_at = |k: usize| AREAS + k as u64 * area_step();
    let mut first = Memory::default();
    for t in 0..b.tables.len() {
        first.0.push((TABLES + (t * TABLE_BYTES) as u64, vec![0; TABLE_BYTES]));
    }
    // (behind the own entries the card has the tables' views: a program that picks one of those by a
    // made-up index would read another thing there, so the reference has no memory for them)
    first.0.push((HEAP, (0..OWN).flat_map(|n| unmade((MARK + n) as u32)).flat_map(u32::to_le_bytes).collect()));
    let sampler = SAMPLER.iter().flat_map(|w| w.to_le_bytes());
    first.0.push((SAMPLERS, sampler.collect::<Vec<u8>>().repeat(HEAP_ENTRIES)));
    let views_at = first.0.len();
    for (k, v) in b.views.iter().enumerate() {
        let bytes: Vec<u8> = held[k].iter().flat_map(|w| w.to_le_bytes()).collect();
        first.0.push((area_at(k), bytes));
        if let Place::Table(slot, dword) = v.place {
            let t = table_at(slot).ok_or("a table without a root parameter")?;
            for (w, x) in same_sizes::words(v, k, area_at(k)).into_iter().enumerate() {
                first.write(t + 4 * (u64::from(dword) + w as u64), 4, x)?;
            }
        } else if let Place::Heap(entry) = v.place {
            for (w, x) in same_sizes::words(v, k, area_at(k)).into_iter().enumerate() {
                first.write(HEAP + (32 * entry + 4 * w) as u64, 4, x)?;
            }
        }
    }
    // Behind the views: the program itself, whose tables of constants it reads where they lie.
    first.0.push((CODE, native.code.clone()));
    // The registers a wave starts with.
    let mut start = vec![0; cs.sgprs];
    for p in &native.layout {
        let at = cs.user + usize::from(p.user_data);
        match p.root {
            RootType::Constants => {
                for d in 0..p.sgprs {
                    start[at + d as usize] = constant(sets, seed, p.slot, d);
                }
            }
            RootType::Table => start[at] = table_at(p.slot).ok_or("a table")? as u32,
            RootType::ResourceHeap => start[at] = HEAP as u32,
            RootType::SamplerHeap => start[at] = SAMPLERS as u32,
            RootType::Descriptor => {
                if let Some(k) = b.views.iter().position(|v| v.place == Place::Root(p.slot)) {
                    start[at] = area_at(k) as u32;
                }
            }
            _ => {}
        }
    }
    let mut want = Want {
        after: vec![Vec::new(); b.views.len()],
        open: BTreeSet::new(),
        reached: BTreeSet::new(),
        tap: Vec::new(),
        halves: BTreeSet::new(),
        empty: BTreeSet::new(),
        spread: Vec::new(),
        leans: false,
        counts: BTreeMap::new(),
    };
    let lanes = if native.wave64 { 64 } else { 32 };
    let threads = cs.threads.iter().product::<u32>() as usize;
    let orders = [(Order::Forward, false), (Order::Backward, true), (Order::Mixed(1), false), (Order::Mixed(2), true)];
    let moved = (1..=SPREAD).map(|n| (Order::Forward, false, n));
    'runs: for (order, back, nudge) in orders.into_iter().map(|(o, b)| (o, b, 0)).chain(moved) {
        if nudge > 0 && want.open.is_empty() {
            break;
        }
        if same::late() {
            return Err(same::LATE.to_owned());
        }
        let mut mem = first.clone();
        let mut tap = BTreeMap::new();
        let views = views_at..views_at + b.views.len();
        for g in 0..groups {
            if same::late() {
                return Err(same::LATE.to_owned());
            }
            let g = if back { groups - 1 - g } else { g };
            let mut sgprs = start.clone();
            for (at, id) in cs.groups.into_iter().zip([g, 0, 0]) {
                if let Some(at) = at {
                    sgprs[usize::from(at)] = id;
                }
            }
            let d = Dispatch {
                wave64: native.wave64,
                vgprs: native.vgprs,
                threads: cs.threads,
                sgprs,
                ids: cs.ids,
                lds_bytes: cs.lds_bytes,
                float_mode: 0xC0,
                order,
                limit: LIMIT,
            };
            let mut from = Start::default();
            if let Some(Mesh { vertex: true, fed, .. }) = &cs.mesh {
                from.vgprs = fed.registers(native, seed, g, threads);
            } else if let Some(mesh) = &cs.mesh {
                from.wave_info = Some((3, 24));
                from.vgprs = vec![Vec::new(); 5];
                from.vgprs.push(vec![g * mesh.stride; threads]);
            }
            if let Some(pixel) = &cs.pixel {
                from.vgprs = pixel.registers(g as usize);
                from.params.clone_from(&pixel.params);
            }
            let before = (want.tap.is_empty() && nudge == 0 && g > 0 && cs.pixel.is_none()).then(|| mem.clone());
            let r = crate::reference::num::nudged(nudge << 8 | u32::from(nudge > 0) * (g + 1), || reference(&native.code, &d, &from, &mut mem));
            same::traced(|| match &r {
                Ok(r) => format!(
                    "reference {order:?} nudge {nudge} group {g}: {} steps, exports {:?}, messages {:x?}",
                    r.steps,
                    r.exports.iter().map(|e| (e.target, e.wave, e.lanes.count_ones())).collect::<Vec<_>>(),
                    r.messages
                ),
                Err(e) => format!("reference {order:?} nudge {nudge} group {g}: {}", e.chars().take(120).collect::<String>()),
            });
            let r = match r {
                Ok(r) => r,
                // (moved, it reads where no memory is: the plain run stands)
                Err(_) if nudge > 0 => continue 'runs,
                Err(e) => return Err(e),
            };
            if nudge == 0 && want.tap.is_empty() {
                for &(_, m0) in r.messages.iter().filter(|m| m.0 & 0xF == same::GS_ALLOC_REQ) {
                    want.counts.insert(g, (m0 & 0xFFF, m0 >> 12 & 0xFFF));
                }
            }
            if let Some(before) = before {
                let mut alone = first.clone();
                let ran = reference(&native.code, &d, &from, &mut alone).is_ok();
                want.leans |= !ran || changed(&first, &alone, views.clone()) != changed(&before, &mem, views.clone());
            }
            if let Some(pixel) = &cs.pixel {
                pixel.exported(&r, g as usize, lanes, &mut tap, &mut want.halves);
            }
            for e in &r.exports {
                let Some(mesh) = &cs.mesh else { break };
                for lane in (0..lanes).filter(|&l| e.lanes >> l & 1 == 1) {
                    let record = (g as usize * threads + e.wave * lanes + lane) * RECORD;
                    if e.target == 12 && e.channels.iter().all(Option::is_none) {
                        want.empty.insert(record / RECORD);
                    }
                    if let (20, Some(c)) = (e.target, &e.channels[0]) {
                        if c[lane] >> 31 == 0 {
                            tap.extend((0..3).map(|k| (record + 61 + k, c[lane] >> (10 * k) & 0x3FF)));
                        }
                        continue;
                    }
                    for (ch, c) in e.channels.iter().enumerate() {
                        if let Some(c) = c {
                            tap.extend(mesh.fed.half(e.target, ch as u8, c[lane]).into_iter().map(|(d, x)| (record + d, x)));
                        }
                    }
                    // (RECOMP-1: a mesh program's 16-bit row's halves, widened as the translation stores them)
                    for &(ch, high, at) in mesh.halves.get(&e.target).into_iter().flatten() {
                        if let Some(c) = &e.channels[usize::from(ch)] {
                            tap.insert(record + at, same_half::widen(if high { c[lane] >> 16 } else { c[lane] }));
                        }
                    }
                    for &(id, col, cols) in mesh.exports.get(&e.target).into_iter().flatten().filter(|o| o.0 as usize + usize::from(o.2) <= RECORD) {
                        for (ch, c) in e.channels.iter().enumerate().skip(col.into()).take(cols.into()) {
                            if let Some(c) = c {
                                tap.insert(record + id as usize + ch - usize::from(col), c[lane]);
                            }
                        }
                    }
                }
            }
            if nudge == 0 {
                want.open.extend(r.open);
                want.reached.extend(r.reached);
            }
        }
        if nudge > 0 {
            // (a view the program does not write is `held` still: kept 16 times over, a 182 MiB one took 4 GB)
            let views = mem.0.iter().skip(views_at).zip(&b.views).map(|((_, bytes), v)| if v.written { dwords(bytes) } else { Vec::new() }).collect();
            want.spread.push((views, tap));
            continue;
        }
        want.tap.push(tap);
        for (k, (_, bytes)) in mem.0.iter().skip(views_at).take(b.views.len()).enumerate() {
            if !b.views[k].written && *bytes != first.0[views_at + k].1 {
                return Err(format!("{STORED}{k}"));
            }
            want.after[k].push(if b.views[k].written { dwords(bytes) } else { Vec::new() });
        }
    }
    Ok(want)
}

/// A texture of `shape`, to be copied to first.
fn texture(device: &ID3D12Device, shape: Shape, written: bool) -> Result<ID3D12Resource, String> {
    let [w, h, d] = shape.size();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: match shape.dim() {
            0 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            2 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            _ => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        },
        Width: w.into(),
        Height: h,
        DepthOrArraySize: d as u16,
        MipLevels: shape.levels() as u16,
        Format: shape.dxgi(),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: if written { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r) }
        .map_err(|e| format!("a texture: {e}"))?;
    r.ok_or_else(|| "a texture".to_owned())
}

/// The first view before `k` that writes the image view `k` writes (a captured one, the same level
/// of it, held alike): the game has one image there, and what one view writes the other shows.
fn one_image(b: &Bindings, k: usize) -> Option<usize> {
    let of = |v: &View| match v.shape {
        Shape::Real(n) if v.written => real(n, |r| r.after.is_some().then_some((r.id, r.level, r.size, r.format.0, r.dim))),
        _ => None,
    };
    let image = of(&b.views[k])?;
    b.views[..k].iter().position(|v| of(v) == Some(image))
}

/// The shader's view of it, of the dimension its instructions name.
fn shown(shape: Shape) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: shape.dxgi(),
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    (desc.ViewDimension, desc.Anonymous) = match Shape::Image(shape.dim()) {
        Shape::Image(0) => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_SRV { MipLevels: u32::MAX, ..Default::default() } },
        ),
        Shape::Image(2) => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: u32::MAX, ..Default::default() } },
        ),
        Shape::Image(3) => (
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCube: D3D12_TEXCUBE_SRV { MipLevels: u32::MAX, ..Default::default() } },
        ),
        Shape::Image(5) => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: shape.size()[2], ..Default::default() },
            },
        ),
        _ => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: u32::MAX, ..Default::default() } },
        ),
    };
    desc
}

/// A texture's layer as a copy's end.
fn texel(r: &ID3D12Resource, layer: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: layer },
    }
}

/// The rows of level `level` of a layer of a texture of `shape` in a buffer that has the texture from byte `at`.
fn rows(r: &ID3D12Resource, shape: Shape, at: u64, level: u32, layer: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    let ([w, h, d], block) = (shape.level_size(level), shape.block());
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as in [`texel`].
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: at + (shape.level_at(level) + layer as usize * (shape.level_pitch(level) * shape.level_rows(level)) as usize) as u64,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: shape.dxgi(),
                    Width: w.next_multiple_of(block),
                    Height: h.next_multiple_of(block),
                    Depth: d / shape.layers(),
                    RowPitch: shape.level_pitch(level),
                },
            },
        },
    }
}

/// The targets of a pixel program's draw.
struct Pictures {
    colours: Vec<(u32, ID3D12Resource)>,
    depth: Option<ID3D12Resource>,
    _heaps: [ID3D12DescriptorHeap; 2],
    /// The draw's pipeline statistics.
    counted: ID3D12QueryHeap,
}

impl Pictures {
    /// Makes and clears the targets and draws the triangle over them.
    ///
    /// # Safety
    /// The list records, with the pipeline and the root arguments set; `keep` outlives its execution.
    unsafe fn drawn(
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        shader: &HostShader,
        keep: &mut Vec<ID3D12Resource>,
    ) -> Result<Pictures, String> {
        let (targets, dsv) = super::super::super::host::targets(&shader.dxil)?;
        let target = |format: DXGI_FORMAT, depth: bool| -> Result<ID3D12Resource, String> {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: SIDE as u64,
                Height: SIDE as u32,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: if depth { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL } else { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET },
                ..Default::default()
            };
            let state = if depth { D3D12_RESOURCE_STATE_DEPTH_WRITE } else { D3D12_RESOURCE_STATE_RENDER_TARGET };
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: valid descriptions and out pointer.
            unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
                .map_err(|e| format!("a target: {e}"))?;
            r.ok_or_else(|| "a target".to_owned())
        };
        let heap = |kind: D3D12_DESCRIPTOR_HEAP_TYPE, n: u32| -> Result<ID3D12DescriptorHeap, String> {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: n, ..Default::default() };
            // SAFETY: a valid description.
            unsafe { device.CreateDescriptorHeap(&desc) }.map_err(|e| format!("a heap: {e}"))
        };
        let heaps = [heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 8)?, heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1)?];
        let corners: [[f32; 4]; 3] = corners().map(|[x, y]| [x, y, TRIANGLE_DEPTH, 1.0]);
        let bytes: Vec<u8> = corners.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let corners = uploaded(device, &bytes)?;
        // SAFETY: as the caller promises; the handles are of heaps the result keeps.
        unsafe {
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let first = heaps[0].GetCPUDescriptorHandleForHeapStart().ptr;
            let rows = targets.iter().map(|t| t.0 + 1).max().unwrap_or(0);
            let mut colours = Vec::new();
            let mut handles = Vec::new();
            for row in 0..rows {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first + row as usize * step };
                handles.push(at);
                if let Some(&(_, format)) = targets.iter().find(|t| t.0 == row) {
                    let r = target(format, false)?;
                    device.CreateRenderTargetView(&r, None, at);
                    list.ClearRenderTargetView(at, &[CLEAR; 4], None);
                    colours.push((row, r));
                } else {
                    let desc = D3D12_RENDER_TARGET_VIEW_DESC {
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                        ..Default::default()
                    };
                    device.CreateRenderTargetView(None, Some(&desc), at);
                }
            }
            let depth = if dsv == DXGI_FORMAT_UNKNOWN { None } else { Some(target(dsv, true)?) };
            let below = heaps[1].GetCPUDescriptorHandleForHeapStart();
            if let Some(d) = &depth {
                device.CreateDepthStencilView(d, None, below);
                list.ClearDepthStencilView(below, D3D12_CLEAR_FLAG_DEPTH, CLEAR_DEPTH, 0, None);
            }
            list.OMSetRenderTargets(rows, Some(handles.as_ptr()), false, depth.is_some().then_some(std::ptr::from_ref(&below)));
            list.RSSetViewports(&[D3D12_VIEWPORT { Width: SIDE as f32, Height: SIDE as f32, MaxDepth: 1.0, ..Default::default() }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
            let view = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: corners.GetGPUVirtualAddress(), SizeInBytes: 48, StrideInBytes: 16 };
            list.IASetVertexBuffers(0, Some(&[view]));
            let mut counted: Option<ID3D12QueryHeap> = None;
            let one = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, Count: 1, NodeMask: 0 };
            device.CreateQueryHeap(&one, &mut counted).map_err(|e| format!("the statistics: {e}"))?;
            let counted = counted.ok_or("the statistics")?;
            list.BeginQuery(&counted, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
            list.DrawInstanced(3, 1, 0, 0);
            list.EndQuery(&counted, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
            keep.push(corners);
            Ok(Pictures { colours, depth, _heaps: heaps, counted })
        }
    }

    /// Copies the targets to `back` from byte `at`: colour row n at n pictures, the depth behind eight.
    ///
    /// # Safety
    /// The list records behind the draw; `back` has the room and outlives its execution.
    unsafe fn copied(&self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, at: u64) {
        let colours = self.colours.iter().map(|(row, r)| (*row as usize, r, D3D12_RESOURCE_STATE_RENDER_TARGET));
        for (n, r, state) in colours.chain(self.depth.iter().map(|d| (8, d, D3D12_RESOURCE_STATE_DEPTH_WRITE))) {
            // SAFETY: as the caller promises.
            unsafe {
                list.ResourceBarrier(&[transition(r, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let mut print = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                device.GetCopyableFootprints(&r.GetDesc(), 0, 1, at + (n * PICTURE) as u64, Some(&mut print), None, None, None);
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: print },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &texel(r, 0), None);
            }
        }
    }
}

impl Pixel {
    /// The pictures read back as the tap's records: only pixels that were written have one.
    fn tapped(&self, all: &[u8], depth: bool) -> Vec<u32> {
        let mut tap = vec![NOTHING; SIDE * SIDE * RECORD];
        let word = |at: usize| u32::from_le_bytes([all[at], all[at + 1], all[at + 2], all[at + 3]]);
        for p in 0..SIDE * SIDE {
            let record = p * RECORD;
            for &(row, col, cols, comp) in &self.colours {
                let texel: [u32; 4] = std::array::from_fn(|ch| word(row as usize * PICTURE + 16 * p + 4 * ch));
                let clear = if comp == 9 { CLEAR.to_bits() } else { CLEAR as u32 };
                if texel.iter().all(|&x| x == clear) {
                    continue;
                }
                tap[record + LIVES] = 1;
                for ch in usize::from(col)..usize::from(col + cols) {
                    tap[record + 4 * row as usize + ch] = texel[ch];
                }
            }
            if depth {
                // (rows of 256 bytes)
                let z = word(8 * PICTURE + p / SIDE * 256 + p % SIDE * 4);
                if z != CLEAR_DEPTH.to_bits() {
                    tap[record + LIVES] = 1;
                    tap[record + DEPTH] = z;
                }
            }
        }
        tap
    }
}

/// The written views after the dispatch on `host`, by view (`None` for one that is only read),
/// and a mesh program's tap.
#[allow(clippy::too_many_arguments)]
fn dispatched(
    host: &Host,
    shader: &HostShader,
    cs: &Stage,
    b: &Bindings,
    contents: &[Vec<u32>],
    sets: &[Set],
    seed: u32,
    groups: u32,
    plant: Plant,
) -> Result<(Vec<Option<Vec<u32>>>, Vec<u32>), String> {
    let mesh = cs.mesh.is_some();
    let graphics = mesh || cs.pixel.is_some();
    let vertex = cs.mesh.as_ref().is_some_and(|m| m.vertex);
    let (root, pso) = if vertex {
        let fed = cs.mesh.as_ref().map(|m| &m.fed).ok_or("no vertex program")?;
        host.streamed_pipeline(shader, &fed.outputs, vertex::ROW, RECORD as u32 * 4)?
    } else if mesh {
        host.mesh_pipeline(shader, &super::super::super::host::stub_ps())?
    } else if graphics {
        host.pipeline(&super::super::super::host::stub_vs_varying(shader)?, shader)?
    } else {
        host.compute_pipeline(shader).map_err(|e| format!("the pipeline: {e}"))?
    };
    // (a pixel program's: its eight colour targets and the depth, read back)
    let tap_bytes = match (&cs.pixel, mesh) {
        (Some(_), _) => 9 * PICTURE,
        (None, true) => match cs.mesh.as_ref().and_then(|m| m.tap_dwords) {
            Some(n) => n * 4,
            None => groups as usize * cs.threads[0] as usize * RECORD * 4,
        },
        _ => COVER,
    };
    let device = &host.device;
    let e = |e: windows::core::Error| e.to_string();
    let table = |slot: u8| b.tables.iter().position(|&t| t == slot).ok_or("a table the record does not name");
    // SAFETY: D3D12 calls on live objects with valid descriptions; the list's resources
    // outlive its execution (waited for below).
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .map_err(e)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP_ENTRIES as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        let samplers: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: HEAP_ENTRIES as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let sampler_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        for slot in 0..HEAP_ENTRIES {
            // [`SAMPLER`]
            let desc = D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MaxAnisotropy: 1,
                MaxLOD: 15.0,
                ..Default::default()
            };
            let to = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: samplers.GetCPUDescriptorHandleForHeapStart().ptr + slot * sampler_step };
            device.CreateSampler(&desc, to);
        }
        let zeros = buffer(device, 1 << 23, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let strides = buffer(device, 1 << 23, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let srv = |format: DXGI_FORMAT, n: u32, raw: bool| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: n,
                    Flags: if raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                    ..Default::default()
                },
            },
        };
        for slot in 0..HEAP_ENTRIES {
            device.CreateShaderResourceView(&zeros, Some(&srv(DXGI_FORMAT_R32_TYPELESS, 1 << 14, true)), at(slot));
        }
        let tap = buffer(device, tap_bytes as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        if mesh {
            let none: Vec<u8> = std::iter::repeat_n(NOTHING.to_le_bytes(), tap_bytes / 4).flatten().collect();
            let up = uploaded(device, &none)?;
            list.CopyResource(&tap, &up);
            let to = if vertex { D3D12_RESOURCE_STATE_STREAM_OUT } else { D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
            list.ResourceBarrier(&[transition(&tap, D3D12_RESOURCE_STATE_COPY_DEST, to)]);
            keep.push(up);
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: tap_bytes as u32 / 4,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            device.CreateUnorderedAccessView(&tap, None, Some(&desc), at(TAP));
        } else if !graphics {
            // (a compute program's, zeros: a bit a block a native form marked by cover.py reached)
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { NumElements: COVER as u32 / 4, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            list.ResourceBarrier(&[transition(&tap, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            device.CreateUnorderedAccessView(&tap, None, Some(&desc), at(TAP));
        }
        let slot_of = |k: usize| match b.views[k].place {
            Place::Heap(entry) => entry,
            _ => FIRST + k,
        };
        // The bytes of a record by heap entry, as the host keeps them; the rest of the buffer is 0.
        let mut by_entry = vec![0u8; HEAP_ENTRIES * 4];
        for v in &b.views {
            if let Place::Heap(entry) = v.place {
                by_entry[4 * entry..4 * entry + 4].copy_from_slice(&v.shape.stride().to_le_bytes());
            }
        }
        let up = uploaded(device, &by_entry)?;
        list.CopyBufferRegion(&strides, 0, &up, 0, by_entry.len() as u64);
        list.ResourceBarrier(&[transition(&strides, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE)]);
        keep.push(up);
        let mut lists = vec![0u32; ENTRIES * b.tables.len().max(1)];
        let mut held: Vec<ID3D12Resource> = Vec::new();
        for (k, v) in b.views.iter().enumerate() {
            let mut words = contents[k].clone();
            match plant {
                Plant::None => {}
                _ if v.written => {}
                Plant::Bits => words.iter_mut().for_each(|w| *w ^= 1),
                Plant::Floats => {
                    let float = |w: &&mut u32| (0.004..4096.0).contains(&f32::from_bits(**w).abs());
                    words.iter_mut().filter(float).for_each(|w| *w ^= 1 << 16);
                }
            }
            let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let up = uploaded(device, &data)?;
            if v.shape.image() {
                let r = if let Some(first) = one_image(b, k) {
                    held[first].clone()
                } else {
                    let r = texture(device, v.shape, v.written)?;
                    for (level, layer) in (0..v.shape.levels()).flat_map(|l| (0..v.shape.layers()).map(move |s| (l, s))) {
                        list.CopyTextureRegion(&texel(&r, level + layer * v.shape.levels()), 0, 0, 0, &rows(&up, v.shape, 0, level, layer), None);
                    }
                    let state = if v.written { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE };
                    list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, state)]);
                    r
                };
                keep.push(up);
                if v.written {
                    device.CreateUnorderedAccessView(&r, None, None, at(slot_of(k)));
                } else {
                    device.CreateShaderResourceView(&r, Some(&shown(v.shape)), at(slot_of(k)));
                }
                if let Place::Table(param, dword) = v.place {
                    lists[table(param)? * ENTRIES + dword as usize / 8] = (FIRST + k) as u32;
                }
                held.push(r);
                continue;
            }
            let r = if v.written {
                let r = buffer(device, same_sizes::of(v.place) as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                list.CopyResource(&r, &up);
                list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                keep.push(up);
                r
            } else {
                up
            };
            let (format, n, raw) = match v.shape {
                Shape::Typed(true) => (DXGI_FORMAT_R16G16B16A16_UINT, same_sizes::records(v) / 8, false),
                Shape::Typed(false) => (DXGI_FORMAT_R32G32B32A32_FLOAT, same_sizes::records(v) / 16, false),
                Shape::TypedAs(f) => (DXGI_FORMAT(i32::from(f)), same_sizes::records(v) / typed_bytes(u32::from(f)).map_or(16, |t| t.0), false),
                _ => (DXGI_FORMAT_R32_TYPELESS, same_sizes::records(v) / 4, true),
            };
            let slot = slot_of(k);
            // (a table's constants too are read through a raw view, as the host makes them:
            // `Lower::table_constants`)
            if v.written {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            NumElements: n,
                            Flags: if raw { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                            ..Default::default()
                        },
                    },
                };
                device.CreateUnorderedAccessView(&r, None, Some(&desc), at(slot));
            } else {
                device.CreateShaderResourceView(&r, Some(&srv(format, n, raw)), at(slot));
            }
            if let Place::Table(param, dword) = v.place {
                lists[table(param)? * ENTRIES + dword as usize / 8] = slot as u32;
            }
            held.push(r);
        }
        // Title memory by address (`SLOT_MEMORY`): each buffer view lies on a page of its own
        // ([`area_step`]), so page and copy go by its number. Copy 0 reads zeros and drops writes; so
        // does, through it, a page the directory does not name (an image's, a table's).
        let by_address = shader.root_uavs.contains(&SLOT_FAULTS);
        let copies = FIRST + b.views.len();
        let mut memory = None;
        if by_address {
            if area_step() != 1 << 16 {
                return Err("title memory by its address, with views of more than 64 KiB".to_owned());
            }
            if copies + b.views.len() >= HEAP_ENTRIES {
                return Err("more copies of title memory than slots".to_owned());
            }
            let raw = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { NumElements: bytes() as u32 / 4, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            device.CreateUnorderedAccessView(None, None, Some(&raw), at(copies));
            let mut pages = vec![0u8; MEMORY_PAGES as usize * 8];
            for (k, v) in b.views.iter().enumerate().filter(|(_, v)| !v.shape.image()) {
                // (a view that is only read lies in the PC's memory, where no such view can be: copied)
                let r = if v.written {
                    held[k].clone()
                } else {
                    let r = buffer(device, bytes() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                    list.CopyBufferRegion(&r, 0, &held[k], 0, v.shape.bytes().into());
                    list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    keep.push(r.clone());
                    r
                };
                device.CreateUnorderedAccessView(&r, None, Some(&raw), at(copies + 1 + k));
                let page = ((AREAS + k as u64 * area_step()) >> 16) as usize;
                pages[8 * page..8 * page + 4].copy_from_slice(&(k as u32 + 1).to_le_bytes());
            }
            let faults = buffer(device, u64::from(MEMORY_FAULTS) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            memory = Some((uploaded(device, &pages)?, faults));
        }
        let list_bytes: Vec<u8> = lists.iter().flat_map(|w| w.to_le_bytes()).collect();
        let table_words = lists;
        let lists = uploaded(device, &list_bytes)?;
        list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
        if graphics {
            list.SetGraphicsRootSignature(&root);
            // (a mesh program has no viewport: nothing reaches a pixel)
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        } else {
            list.SetComputeRootSignature(&root);
        }
        list.SetPipelineState(&pso);
        // Root views after the user data, by slot then kind, as `Host::root_signature_for` has them.
        let mut views: Vec<(u8, u8)> = shader
            .root_cbvs
            .iter()
            .map(|&r| (r, 0))
            .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
            .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
            .collect();
        views.sort_unstable();
        views.dedup();
        let of = |place: Place| b.views.iter().position(|v| v.place == place).map(|k| held[k].GetGPUVirtualAddress());
        for (k, &(slot, kind)) in views.iter().enumerate() {
            // (two stages have user data of their own before the views)
            let param = 1 + u32::from(graphics && !vertex) + k as u32;
            let va = if kind == 1 && slot == SLOT_TABLES {
                lists.GetGPUVirtualAddress()
            } else if kind == 1 && slot == SLOT_STRIDES {
                strides.GetGPUVirtualAddress()
            } else if kind == 1 && slot == SLOT_SHIFTS {
                // (every view begins at its resource's first byte)
                zeros.GetGPUVirtualAddress()
            } else if let (Some((pages, _)), 1, SLOT_MEMORY) = (&memory, kind, slot) {
                pages.GetGPUVirtualAddress()
            } else if let (Some((_, faults)), 2, SLOT_FAULTS) = (&memory, kind, slot) {
                faults.GetGPUVirtualAddress()
            } else if is_direct_constant_slot(slot) && kind != 2 {
                let d = shader.direct_constants.iter().find(|d| d.root_slot == slot).ok_or("a direct view")?;
                of(Place::Table(d.table_param, d.entry * 8)).ok_or("a direct view the record does not name")?
            } else {
                of(Place::Root(slot)).ok_or_else(|| format!("root view {slot} of kind {kind}: not made here"))?
            };
            match (graphics, kind) {
                (false, 0) => list.SetComputeRootConstantBufferView(param, va),
                (false, 1) => list.SetComputeRootShaderResourceView(param, va),
                (false, _) => list.SetComputeRootUnorderedAccessView(param, va),
                (true, 0) => list.SetGraphicsRootConstantBufferView(param, va),
                (true, 1) => list.SetGraphicsRootShaderResourceView(param, va),
                (true, _) => list.SetGraphicsRootUnorderedAccessView(param, va),
            }
        }
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match u.root {
                RootType::Constants => constant(sets, seed, u.slot, u.dword),
                RootType::Table => (table(u.slot)? * TABLE_BYTES) as u32,
                RootType::Other(crate::emit::USER_TABLE_WORD) => {
                    let k = table(u.slot)? * ENTRIES + (u.dword / 8) as usize;
                    *table_words.get(k).ok_or("promoted entry outside the test table")?
                }
                // The test views all begin at byte zero, just like SLOT_SHIFTS above.
                RootType::Other(crate::emit::USER_TABLE_SHIFT) => 0,
                RootType::Other(USER_GROUP_BASE | USER_VIEW_BIAS | USER_ZERO) => 0,
                RootType::Other(USER_MEMORY_BASE) => copies as u32,
                // The address of a table's view as the console's descriptor has it.
                RootType::Other(o) if o == USER_VIEW_ADDRESS || o == USER_VIEW_ADDRESS + 1 => {
                    let place = Place::Table(u.slot, u.dword);
                    let k = b.views.iter().position(|v| v.place == place).ok_or("an address of no view")?;
                    if o == USER_VIEW_ADDRESS { (AREAS + k as u64 * area_step()) as u32 } else { 0 }
                }
                other => return Err(format!("user data {other:?}: not made here")),
            };
        }
        if vertex {
            list.SetGraphicsRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            let filled = buffer(device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let none = uploaded(device, &[0; 256])?;
            list.CopyResource(&filled, &none);
            list.ResourceBarrier(&[transition(&filled, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT)]);
            let view = D3D12_STREAM_OUTPUT_BUFFER_VIEW {
                BufferLocation: tap.GetGPUVirtualAddress(),
                SizeInBytes: tap_bytes as u64,
                BufferFilledSizeLocation: filled.GetGPUVirtualAddress(),
            };
            list.SOSetTargets(0, Some(&[view]));
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
            if let Some(fed) = cs.mesh.as_ref().map(|m| &m.fed).filter(|f| f.stride() > 0) {
                let bytes = fed.buffer(seed, cs.threads[0]);
                let vertices = uploaded(device, &bytes)?;
                let view = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: vertices.GetGPUVirtualAddress(), SizeInBytes: bytes.len() as u32, StrideInBytes: fed.stride() };
                list.IASetVertexBuffers(0, Some(&[view]));
                keep.push(vertices);
            }
            list.DrawInstanced(cs.threads[0], groups, 0, 0);
            keep.extend([filled, none]);
        } else if mesh {
            list.SetGraphicsRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            let list: ID3D12GraphicsCommandList6 = list.cast().map_err(e)?;
            list.DispatchMesh(groups, 1, 1);
        } else if graphics {
            list.SetGraphicsRoot32BitConstants(1, ud.len() as u32, ud.as_ptr().cast(), 0);
        } else {
            list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            let [x, y, z] = GRID.get().unwrap_or([groups, 1, 1]);
            match group_base(shader) {
                // (more groups in x than the host runs at once: in parts, each told its first, as
                // larp-gpu's draw.rs sends them)
                Some(at) if x > PART => {
                    let mut first = 0u32;
                    while first < x {
                        list.SetComputeRoot32BitConstants(0, 1, std::ptr::from_ref(&first).cast(), at);
                        list.Dispatch((x - first).min(PART), y, z);
                        first += PART;
                    }
                }
                _ => list.Dispatch(x, y, z),
            }
        }
        let pictures = if cs.pixel.is_some() { Some(Pictures::drawn(device, &list, shader, &mut keep)?) } else { None };
        // (each view's room in the read-back: a view's bytes, or a captured image's texels where
        // more, at 512 as a texture's copy wants)
        let room = |v: &View| v.shape.kept().max(same_sizes::of(v.place)).next_multiple_of(512);
        let starts: Vec<usize> = b.views.iter().scan(0usize, |at, v| Some(std::mem::replace(at, *at + room(v)))).collect();
        let size = b.views.iter().map(room).sum::<usize>().max(bytes());
        // (behind them the draw's statistics)
        let back = buffer(device, (size + tap_bytes + 256) as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        if mesh || !graphics {
            let was = if vertex { D3D12_RESOURCE_STATE_STREAM_OUT } else { D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
            list.ResourceBarrier(&[transition(&tap, was, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, size as u64, &tap, 0, tap_bytes as u64);
        }
        if let Some(p) = &pictures {
            p.copied(device, &list, &back, size as u64);
            list.ResolveQueryData(&p.counted, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, &back, (size + tap_bytes) as u64);
        }
        for (k, (v, r)) in b.views.iter().zip(&held).enumerate() {
            if v.written {
                if one_image(b, k).is_none() {
                    list.ResourceBarrier(&[transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                }
                if v.shape.image() {
                    for layer in 0..v.shape.layers() {
                        list.CopyTextureRegion(&rows(&back, v.shape, starts[k] as u64, 0, layer), 0, 0, 0, &texel(r, layer * v.shape.levels()), None);
                    }
                } else {
                    list.CopyBufferRegion(&back, starts[k] as u64, r, 0, same_sizes::of(v.place) as u64);
                }
            }
        }
        // (with `LARP_TEST_GBV` the debug layer says why)
        list.Close().map_err(|e| {
            let said = super::debug_messages(host).unwrap_or_default().into_iter().filter(|m| m.0 <= 1).map(|m| m.1).take(3).collect::<Vec<_>>().join(" | ");
            format!("the list: {e} {said}")
        })?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        queue.Signal(&fence, 1).map_err(e)?;
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().map_err(|e| format!("DEVICE REMOVED: {e}"))?;
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        device.GetDeviceRemovedReason().map_err(|e| format!("DEVICE REMOVED: {e}"))?;
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).map_err(e)?;
        let all = std::slice::from_raw_parts(p.cast::<u8>(), size + tap_bytes + 256);
        let out = b.views.iter().enumerate().map(|(k, v)| v.written.then(|| dwords(&all[starts[k]..][..v.shape.kept().max(same_sizes::of(v.place))]))).collect();
        let tapped = match &cs.pixel {
            Some(pixel) => {
                let tap = pixel.tapped(&all[size..], pictures.as_ref().is_some_and(|p| p.depth.is_some()));
                if tap.iter().all(|&x| x == NOTHING) {
                    // D3D12_QUERY_DATA_PIPELINE_STATISTICS: vertices read, .., triangles clipped (5)
                    // and left (6), pixels run (7)
                    let n = |k: usize| u64::from_le_bytes(std::array::from_fn(|b| all[size + tap_bytes + 8 * k + b]));
                    println!("seed {seed}: no pixel written: {} vertices read, {} run, {} triangles to clip, {} left, {} pixels run", n(0), n(2), n(5), n(6), n(7));
                }
                tap
            }
            // (behind the tap: the statistics)
            None if mesh || !graphics => dwords(&all[size..size + tap_bytes]),
            None => Vec::new(),
        };
        back.Unmap(0, None);
        drop((keep, held, zeros, strides, lists, tap, samplers, pictures, memory));
        Ok((out, tapped))
    }
}

/// One program over the seeds.
#[derive(Debug, Default, Clone)]
struct Tally {
    /// Dwords the reference changed; those that depend on the order of lanes and groups; those
    /// that differ on the card, and of them floats one last place off; NaNs on both sides with
    /// other bits, not in `differ`.
    touched: usize,
    racing: usize,
    differ: usize,
    near: usize,
    nans: usize,
    /// With images that vary: those within [`CLOSE`], not in `differ`, and the largest.
    close: usize,
    worst: f64,
    /// The largest of `differ`, against the greater of the two values and 1.
    far: f64,
    /// Those that the open rules explain ([`within`]), not in `differ`, and the widest such spread.
    within: usize,
    widest: f64,
    first: String,
    /// The first [`SHOWN`] of `differ`, with the values of the moved runs.
    more: Vec<String>,
    open: BTreeSet<&'static str>,
    reached: BTreeSet<usize>,
    /// Of the views with dwords that depend on the order: how the card's dwords as a set are the
    /// reference's ([`in_order`]), by seed and place; and the dwords out of their place in those
    /// that hold the same ones, not in `differ`.
    lists: Vec<String>,
    moved: usize,
    /// Seeds the reference gave an answer for; why not, for the others.
    ran: u32,
    refused: BTreeSet<String>,
}

fn nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

/// Whether `x` and `y` differ only in halves that are no number on both sides.
fn nan_halves(x: u32, y: u32) -> bool {
    [0, 16].iter().all(|s| {
        let (x, y) = (x >> s & 0xFFFF, y >> s & 0xFFFF);
        x == y || x & 0x7FFF > 0x7C00 && y & 0x7FFF > 0x7C00
    })
}

impl Tally {
    /// `x` by the reference and `y` by the card differ, at a place `place` names.
    /// `others`: what the moved runs have there.
    fn differs(&mut self, loose: bool, x: u32, y: u32, others: impl Iterator<Item = u32>, place: impl Fn() -> String) {
        // (no number on both sides: which bits it has, no source says)
        if nan(x) && nan(y) || nan_halves(x, y) {
            self.nans += 1;
            return;
        }
        let (p, q) = (f64::from(f32::from_bits(x)), f64::from(f32::from_bits(y)));
        let off = (p - q).abs() / p.abs().max(q.abs()).max(1.0);
        if loose && off <= CLOSE {
            self.close += 1;
            self.worst = self.worst.max(off);
            return;
        }
        let others: Vec<u32> = others.collect();
        if let Some(wide) = within(x, y, others.iter().copied()) {
            self.within += 1;
            self.widest = self.widest.max(wide);
            return;
        }
        self.differ += 1;
        if off.is_finite() {
            self.far = self.far.max(off);
        }
        if x.abs_diff(y) == 1 && x & 0x7F80_0000 != 0 {
            self.near += 1;
        }
        if self.first.is_empty() {
            self.first = format!("{}: reference {x:08x}, card {y:08x}", place());
        }
        if self.more.len() < SHOWN {
            let runs = others.iter().map(|o| format!("{o:08x}")).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(" ");
            self.more.push(format!("{}: reference {x:08x} = {p}, card {y:08x} = {q}; moved runs {runs}", place()));
        }
    }
}

/// A mesh program's exports against the card's tap; by output dword of a thread, what differs.
#[allow(clippy::too_many_arguments)]
fn compare_tap(t: &mut Tally, own: fn(usize) -> bool, loose: bool, seed: u32, want: &Want, got: &[u32], by: &mut BTreeMap<usize, [usize; 2]>, round: Round) {
    let keys: BTreeSet<usize> = want.tap.iter().flat_map(|r| r.keys().copied()).collect();
    for &k in &keys {
        t.touched += 1;
        let x = want.tap[0].get(&k).copied();
        if want.tap.iter().any(|r| r.get(&k).copied() != x) {
            t.racing += 1;
            continue;
        }
        let (x, mut y, raw) = (x.unwrap_or(NOTHING), got[k], got[k]);
        if want.halves.contains(&k) && y != NOTHING {
            y = round.left(x, y);
        }
        let of = by.entry(k % RECORD).or_default();
        of[0] += 1;
        if x != y {
            let before = t.differ;
            let others = want.spread.iter().filter_map(|s| s.1.get(&k).copied());
            t.differs(loose, x, y, others, || {
                let raw = if raw == y { String::new() } else { format!(" (before its rounding to a half {raw:08x})") };
                format!("seed {seed} thread {} output dword {}{raw}", k / RECORD, k % RECORD)
            });
            of[1] += t.differ - before;
        }
    }
    // A thread that exports nothing on the console and something on the card. (Dword 60 is the
    // primitive's number, and a culled primitive's corners are zeros there.)
    // (`own`: of a pixel only whether it lives: a channel the console leaves out has no value on
    // the card.)
    for (k, &y) in got.iter().enumerate() {
        if y != NOTHING && own(k % RECORD) && !keys.contains(&k) && !want.empty.contains(&(k / RECORD)) {
            t.differs(false, NOTHING, y, std::iter::empty(), || format!("seed {seed} thread {} output dword {}, not exported", k / RECORD, k % RECORD));
        }
    }
}

/// What a view that depends on the order of lanes holds whatever the order is: its dwords sorted,
/// the same in each of `runs` (a list whose slots the lanes take in turn). None where no dword
/// depends on it, or where the orders give other dwords too.
fn in_order(runs: &[Vec<u32>], dwords: usize) -> Option<Vec<u32>> {
    let sorted = |r: &Vec<u32>| {
        let mut r = r[..dwords].to_vec();
        r.sort_unstable();
        r
    };
    let first = sorted(&runs[0]);
    (runs.iter().any(|r| r[..dwords] != runs[0][..dwords]) && runs.iter().all(|r| sorted(r) == first)).then_some(first)
}

#[test]
fn a_list_in_another_order_is_the_same_set_and_another_entry_is_not() {
    let runs = [vec![7, 1, 0, 5], vec![1, 7, 0, 5]];
    assert_eq!(in_order(&runs, 4), Some(vec![0, 1, 5, 7]));
    assert_eq!(in_order(&runs[..1], 4), None, "no order to depend on");
    assert_eq!(in_order(&[vec![7, 1], vec![1, 8]], 2), None, "the orders give other entries");
    assert_eq!(in_order(&[vec![7, 1, 2], vec![7, 1, 3]], 2), None, "behind what the card keeps");
}

fn compare(t: &mut Tally, b: &Bindings, contents: &[Vec<u32>], seed: u32, want: &Want, got: &[Option<Vec<u32>>]) {
    for (k, v) in b.views.iter().enumerate() {
        let Some(got) = &got[k] else { continue };
        let runs = &want.after[k];
        let listed = in_order(runs, v.shape.kept() / 4).map(|set| {
            let mut card = got[..set.len()].to_vec();
            card.sort_unstable();
            card == set
        });
        if let Some(same) = listed {
            t.lists.push(format!("seed {seed} {:?} {}", v.place, if same { "the same dwords in another order" } else { "OTHER DWORDS than any order gives" }));
        }
        for i in 0..v.shape.kept() / 4 {
            let (x, y) = (runs[0][i], got[i]);
            let held = contents[k][i];
            t.touched += usize::from(runs.iter().any(|r| r[i] != held));
            if runs.iter().any(|r| r[i] != x) {
                t.racing += 1;
            } else if x != y && listed == Some(true) {
                t.moved += 1;
            } else if x != y {
                let loose = seed & 1 == 0 && b.images();
                let place = v.place;
                let others = want.spread.iter().map(|s| s.0[k][i]);
                t.differs(loose, x, y, others, || format!("seed {seed} {place:?} byte {:#x} (held {held:08x})", 4 * i));
            }
        }
    }
}

fn number(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().map_or(default, |v| v.trim().parse().unwrap_or_else(|_| panic!("{name}={v}")))
}

#[test]
#[ignore = "a title's programs, in the folder LARP_TITLE_PROGRAMS names: run by hand, alone"]
fn title_programs_give_what_the_reference_gives() {
    let folder = std::env::var("LARP_TITLE_PROGRAMS").expect("LARP_TITLE_PROGRAMS: a folder of containers");
    let only = std::env::var("LARP_TITLE_ONLY").unwrap_or_default();
    let only: Vec<&str> = only.split(',').filter(|s| !s.is_empty()).collect();
    let (seeds, from, groups) = (number("LARP_TITLE_SEEDS", 4), number("LARP_TITLE_SEED", 1), number("LARP_TITLE_GROUPS", 4));
    let warp = number("LARP_TITLE_WARP", 0) == 1;
    let plant = match number("LARP_TITLE_PLANT", 0) {
        0 => Plant::None,
        1 => Plant::Bits,
        2 => Plant::Floats,
        n => panic!("LARP_TITLE_PLANT={n}"),
    };
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // As a game starts on the card of this PC: 32-lane waves, NVIDIA, 16-bit operations.
    super::super::super::set_host_max_wave(32);
    super::super::super::set_host_nvidia(!warp);
    super::super::super::set_host_native_fp16(true);
    let card = number("LARP_TITLE_CARD", 1) == 1;
    let mut host = card.then(|| checked_device(warp).expect("a device"));
    let show = number("LARP_TITLE_SHOW", 0) == 1;
    let round = Round::of(&std::env::var("LARP_TITLE_ROUND").unwrap_or_default());
    let sets = std::env::var("LARP_TITLE_SET").map(|f| set(&std::fs::read_to_string(f).expect("LARP_TITLE_SET"))).unwrap_or_default();
    let planted = std::env::var("LARP_TITLE_CARD_SET").ok().map(|f| set(&std::fs::read_to_string(f).expect("LARP_TITLE_CARD_SET")));
    // (what a mesh program writes also goes to the tap; compute programs have none)
    super::super::super::xcost::TAP.set(Some(TAP as u32));
    super::super::super::xcost::TAP_RECORD.set(RECORD as u32);
    let mut files: Vec<_> = std::fs::read_dir(&folder)
        .expect("the folder")
        .filter_map(|f| f.ok().map(|f| f.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cdxil"))
        .filter(|p| {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            only.is_empty() || only.iter().any(|o| name.starts_with(o))
        })
        .collect();
    files.sort();
    let mut table =
        String::from("program\twave\tthreads\tverdict\tseeds\ttouched\tracing\tdiffer\tnear\tnans\tclose\tworst\treached\tinstructions\topen\twhy\n");
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for path in &files {
        let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let bytes = std::fs::read(path).expect("a container");
        let mut t = Tally::default();
        let mut shape = ("\t".to_owned(), 0);
        let mut by: BTreeMap<usize, [usize; 2]> = BTreeMap::new();
        let mut one = || -> Result<(), String> {
            let c = Container::parse(&bytes).map_err(|e| format!("{e:?}"))?;
            let native = translated_program(&c).map_err(|e| format!("{e:?}"))?;
            let mut cs = Stage::of(&native, &bytes)?;
            let code = crate::gfx10::decode(&native.code).map_err(|e| e.to_string())?;
            shape = (format!("{}\t{:?}", if native.wave64 { 64 } else { 32 }, cs.threads), code.len());
            // (before the translation, which says where halves go: most programs stop here)
            bindings(&native, &cs, &[], &sets)?;
            let shader = with_export_rounding(round.asked(), || translate(&bytes)).map_err(|e| format!("not translated: {e:?}"))?;
            let mut b = bindings(&native, &cs, &shader.half_views, &sets)?;
            if let Ok(to) = std::env::var("LARP_TITLE_KEEP") {
                std::fs::write(std::path::Path::new(&to).join(format!("{name}.dxil")), &shader.dxil).map_err(|e| format!("LARP_TITLE_KEEP: {e}"))?;
            }
            cs.outputs(&native, &bytes, &shader.dxil)?;
            let groups = if cs.pixel.is_some() { TILES } else { groups };
            let mut assumed = BTreeSet::new();
            'seeds: for seed in from..from + seeds {
                let counted = (t.clone(), by.clone());
                for n in [groups, 1] {
                    let (want, held, made_by) = match found(&native, &cs, &mut b, &sets, seed, n, &mut assumed) {
                        Ok(all) => all,
                        Err(e) => {
                            t.refused.insert(e);
                            continue 'seeds;
                        }
                    };
                    if show {
                        println!("{name} seed {seed} try {}: {:?}", made_by >> 16, b.views);
                    }
                    if show && let Some((&first, _)) = want.tap.first().and_then(|r| r.first_key_value()) {
                        let record = first / RECORD;
                        println!("{name} seed {seed} thread {record}, its exports by output element (the tap's numbers):");
                        for (k, x) in want.tap[0].range(record * RECORD..(record + 1) * RECORD) {
                            println!("  {:2} {x:08x} {}", k % RECORD, f32::from_bits(*x));
                        }
                    }
                    if show && cs.mesh.is_none() {
                        for (k, v) in b.views.iter().enumerate().filter(|(_, v)| v.written) {
                            let new = want.after[k][0].iter().enumerate().filter(|&(i, x)| *x != held[k][i]);
                            let new: Vec<String> = new.take(512).map(|(i, x)| format!("{i}:{x:08x}")).collect();
                            println!("SHOW {name} seed {seed} {:?} {}", v.place, new.join(" "));
                        }
                    }
                    let Some(on) = &host else {
                        t.open.extend(&want.open);
                        t.reached.extend(&want.reached);
                        t.touched += want.tap.first().map_or(0, BTreeMap::len);
                        t.ran += 1;
                        continue 'seeds;
                    };
                    let (got, tap) = match {
                        let other = planted.as_ref().map(|p| contents(&b, made_by, p));
                        dispatched(on, &shader, &cs, &b, other.as_ref().unwrap_or(&held), planted.as_ref().unwrap_or(&sets), made_by, n, plant)
                    } {
                        Ok(got) => got,
                        Err(e) => {
                            println!("{name} seed {seed}: {e}{}", on.said());
                            if e.starts_with("DEVICE REMOVED") {
                                host = Some(checked_device(warp).expect("a device after a reset"));
                            }
                            return Err(e);
                        }
                    };
                    if let said = on.said()
                        && !said.is_empty()
                    {
                        println!("{name} seed {seed}:{said}");
                    }
                    compare(&mut t, &b, &held, seed, &want, &got);
                    if cs.mesh.is_some() || cs.pixel.is_some() {
                        let own: fn(usize) -> bool = match &cs.mesh {
                            None => |d| d == LIVES,
                            Some(m) if m.vertex => |_| true,
                            Some(_) => |d| !(60..64).contains(&d),
                        };
                        compare_tap(&mut t, own, seed & 1 == 0 && b.images(), seed, &want, &tap, &mut by, round);
                    }
                    // (groups at once, where each one's result hangs on the others': one alone tells)
                    if n == 1 || !want.leans || t.differ == counted.0.differ {
                        t.open.extend(&want.open);
                        t.reached.extend(&want.reached);
                        t.ran += 1;
                        break;
                    }
                    println!("{name} seed {seed}: its groups lean on each other, so again with one");
                    (t, by) = counted.clone();
                }
            }
            Ok(())
        };
        let result = one();
        if by.values().any(|n| n[1] > 0) {
            let row = by.iter().map(|(k, n)| format!("{k}:{}/{}", n[1], n[0])).collect::<Vec<_>>().join(" ");
            println!("{name}: wrong of compared by output dword (element times 4 and channel): {row}");
        }
        let verdict = match &result {
            Err(_) => "NOT RUN",
            Ok(()) if t.ran == 0 => "REFERENCE REFUSES",
            Ok(()) if !card => "REFERENCE ALONE",
            Ok(()) if t.differ > 0 && t.open.is_empty() => "DIFFERS",
            Ok(()) if t.differ > 0 => "DIFFERS, RULES OPEN",
            Ok(()) if t.lists.iter().any(|l| l.contains("OTHER DWORDS")) => "A LIST OF OTHER ENTRIES",
            Ok(()) if t.touched == t.racing && !t.lists.is_empty() => "SAME ENTRIES, ORDER FREE",
            Ok(()) if t.touched == t.racing => "NOTHING TO COMPARE",
            Ok(()) if t.within > 0 => "SAME WITHIN THE OPEN RULES",
            Ok(()) => "SAME",
        };
        *counts.entry(verdict).or_default() += 1;
        let mut why: Vec<String> = result.err().into_iter().collect();
        why.extend((!t.first.is_empty()).then(|| t.first.clone()));
        why.extend(t.refused.iter().cloned());
        let open = t.open.iter().copied().collect::<Vec<_>>().join("; ");
        let line = format!(
            "{name}\t{}\t{verdict}\t{}/{seeds}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1e}\t{}\t{}\t{open}\t{}",
            shape.0,
            t.ran,
            t.touched,
            t.racing,
            t.differ,
            t.near,
            t.nans,
            t.close,
            t.worst,
            t.reached.len(),
            shape.1,
            why.join(" | ").replace(['\n', '\t'], " "),
        );
        if verdict.starts_with("DIFFERS") || verdict == "NOT RUN" {
            println!("{line}");
            println!("{name}: the largest difference counted, of the greater value or 1: {:.2e}", t.far);
            t.more.iter().for_each(|l| println!("  {l}"));
        }
        if !t.lists.is_empty() {
            println!("{name}: views that depend on the order ({} dwords moved): {}", t.moved, t.lists.join("; "));
        }
        if t.within > 0 {
            println!("{name}: {} more within what the open rules move, at most {:.2e} apart", t.within, t.widest);
        }
        let _ = writeln!(table, "{line}");
        if show {
            println!("{name}: reached {}", stretches(&t.reached));
        }
    }
    if let Ok(out) = std::env::var("LARP_TITLE_OUT") {
        std::fs::write(out, &table).expect("LARP_TITLE_OUT");
    }
    println!("{} programs{}: {counts:?}", files.len(), if plant != Plant::None || planted.is_some() { ", inputs changed on the card" } else { "" });
    assert!(files.len() > counts.get("NOT RUN").copied().unwrap_or(0), "nothing ran");
}

/// Offsets as `first-last` in hex, a new stretch where more than an instruction's length (20 bytes)
/// lies between two.
fn stretches(at: &BTreeSet<usize>) -> String {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &o in at {
        match runs.last_mut() {
            Some(run) if o - run.1 <= 20 => run.1 = o,
            _ => runs.push((o, o)),
        }
    }
    runs.iter().map(|(a, b)| format!("{a:x}-{b:x}")).collect::<Vec<_>>().join(" ")
}

#[test]
fn reached_offsets_read_as_stretches() {
    assert_eq!(stretches(&[0, 8, 0x14, 0x28, 0x100].into()), "0-28 100-100");
    assert_eq!(stretches(&BTreeSet::new()), "");
}

#[test]
fn a_spread_of_the_open_rules_takes_what_lies_in_it_and_nothing_else() {
    let of = |x: f32, y: f32, others: &[f32]| within(x.to_bits(), y.to_bits(), others.iter().map(|o| o.to_bits()));
    let wide = of(2.0, 2.01, &[1.99, 2.0, 2.02]).expect("between two moved runs");
    assert!((wide - 0.03 / 2.02).abs() < 1e-6);
    assert!(of(2.0, 2.04, &[1.99, 2.02]).is_some(), "past them by less than they lie apart");
    assert!(of(2.0, 2.06, &[1.99, 2.02]).is_none(), "must fail: further off than that");
    assert!(of(2.0, 2.000_001, &[2.0; 12]).is_none(), "must fail: the open rules do not move it");
    assert!(of(2.0, 2.1, &[]).is_none(), "must fail: no rule is open");
    assert!(within(3, 4, [3, 4, 3].into_iter()).is_some(), "a whole number one moved run gives");
    assert!(within(3, 5, [3, 3].into_iter()).is_none(), "must fail: one that none gives");
    // and the runs move open results alone, by a last place
    let next = || crate::reference::num::nudge();
    assert_eq!(next(), 0.0);
    let moves: Vec<f64> = crate::reference::num::nudged(7, || (0..300).map(|_| next()).collect());
    assert!([-1.0, 0.0, 1.0].iter().all(|m| moves.iter().filter(|&x| x == m).count() > 60));
    assert_ne!(moves, crate::reference::num::nudged(8, || (0..300).map(|_| next()).collect::<Vec<_>>()));
    assert_eq!(next(), 0.0);
}

#[test]
fn a_targets_pixels_each_have_one_lane_and_halves_their_value() {
    let all: BTreeSet<(usize, usize)> = (0..TILES as usize).flat_map(|g| (0..64).map(move |l| pixel_of(g, l))).collect();
    assert_eq!(all.len(), SIDE * SIDE);
    assert!(all.iter().all(|&(x, y)| x < SIDE && y < SIDE));
    // lane 1 is right of lane 0, lane 2 below it
    assert_eq!([0, 1, 2, 3, 4].map(|l| pixel_of(5, l)), [(8, 8), (9, 8), (8, 9), (9, 9), (10, 8)]);
    let want = [1.0f32, -2.5, 0.0, f32::INFINITY, 2.0f32.powi(-24), 2.0f32.powi(-14)];
    assert_eq!([0x3C00, 0xC100, 0, 0x7C00, 1, 0x400].map(half), want.map(f32::to_bits));
    // every half stays itself, and the next 32-bit float toward it from outside gives it too
    for h in (0..=0xFFFFu32).filter(|h| h & 0x7FFF <= 0x7C00) {
        assert_eq!(toward_zero(half(h)), h, "{h:04x}");
        if h & 0x7FFF < 0x7BFF {
            assert_eq!(toward_zero(half(h + 1) - 1), h, "{h:04x}: just below the next");
        }
    }
    assert_eq!([65536.0f32, -1e30, 1e-9, -1e-9].map(|x| toward_zero(x.to_bits())), [0x7BFF, 0xFBFF, 0, 0x8000]);
}

#[test]
fn made_up_views_say_the_same_on_both_sides() {
    let shapes =
        [Shape::Constants, Shape::Raw, Shape::Structured(4), Shape::Structured(336), Shape::Typed(false), Shape::Typed(true)];
    for shape in shapes {
        let d = shape.descriptor(0x0123_0000);
        assert_eq!(d[0], 0x0123_0000);
        assert!(shape.bytes() as usize <= bytes(), "{shape:?}");
        assert_eq!(d[3] & 0xFFF, 0xFAC, "{shape:?}");
        assert!(d[1] >> 31 == 0 && d[3] >> 23 & 1 == 0, "{shape:?}: no swizzle, no lane index");
        assert_eq!(d[1] >> 16, shape.console().0);
    }
    // halves that are no number on both sides, and (must fail) one that is a number on one
    assert!(nan_halves(0x7E00_3C00, 0xFF44_3C00) && nan_halves(0x3C00_7C01, 0x3C00_FE00));
    assert!(!nan_halves(0x7E00_3C00, 0x7C00_3C00) && !nan_halves(0x7E00_3C00, 0x7E00_3C01));
    // the last tries hold small whole numbers alone
    assert!((0..4096).all(|i| made(1 | 4 << 16, 3, i, 16) < 64 && made(1 | 6 << 16, 3, i, 16) % 4 == 0));
    assert!((0..4096).any(|i| made(1, 3, i, 16) > 64));
    // the seed changes the values, and enough of them are counts
    let values = |seed: u32| (0..64).flat_map(move |k| (0..64).map(move |i| made(seed, k, i, 16)));
    assert!(values(1).ne(values(2)));
    assert!(values(1).filter(|&x| x < 64).count() > 1024);
}

/// AUTOREWRITE-1, the offline sameness check (`tools/same/same.sh` runs it): a program's native form
/// (NATIVE-PROGRAMS) against, where each exists, the console's own run on the reference (which the
/// oracle's chip cases hold to the chip: `reference::igpu_tests`), a chip case of the whole
/// program, and the translation the game runs, all on the same inputs: made up from seeds, with edge
/// values in the floats ([`EDGE`]), or a captured draw's ([`captured`]).
///
/// Compared is what the card draws or keeps: a mesh program's drawn triangles (within its counts,
/// not culled, three corners apart) with every output of their corners and of the triangle by name;
/// a pixel program's targets as the tap reads them back; a compute program's written views. Each
/// pairing gets its own verdict; the one that decides is the native form's against the chip, else
/// against the reference, else against the translation.
mod same {
    use std::path::Path;

    use super::*;
    use crate::profile::{Draw, ViewKind};

    /// `s_sendmsg`'s GS_ALLOC_REQ (M0: the primitives from bit 12, the vertices below).
    pub(super) const GS_ALLOC_REQ: u16 = 9;
    /// Floats this many units in the last place apart (or `LARP_SAME_ULP`, if more) are close.
    pub(super) const CLOSE_ULP: u64 = 64;
    /// The tap layout's version (`tools/same/tap.py`).
    const TAP_VERSION: &str = "same-tap 2";
    const HEADER: usize = 4;
    /// A vertex's 32 output rows; a primitive's, and its corners behind them.
    const VERTEX_DWORDS: usize = 128;
    const PRIMITIVE_DWORDS: usize = VERTEX_DWORDS + 4;
    /// The dwords of a thread's record in a chip case ([`chip_case`]).
    const CHIP_RECORD: usize = 64;
    const CHANNELS: [&str; 4] = ["x", "y", "z", "w"];
    /// The most groups a dispatch and seeds a run `same` takes (`LARP_SAME_GROUPS`, `LARP_SAME_SEEDS`).
    const MOST_GROUPS: u32 = 64;
    const MOST_SEEDS: u32 = 16;
    /// On the card (`LARP_SAME_GRID`, on unless `0`): a captured dispatch's own groups (`groups x y z`), at
    /// most this many, translated and native on all of them; and the game's own output after the
    /// dispatch (its `after` records) against both.
    const GRID_CAP: u64 = 1 << 22;
    pub(super) const ALL_GROUPS: &str = "translated : native, the dispatch's own groups";
    pub(super) const GAME_TRANSLATED: &str = "game : translated, its own groups";
    pub(super) const GAME_NATIVE: &str = "game : native, its own groups";

    thread_local! {
        /// `LARP_SAME_EDGE`: [`edged`] values in the read views.
        pub(super) static EDGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// While `same` runs: a line on stderr for each run of the reference, with this process's memory.
        static TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// While `same` runs: when the reference's time is up (`LARP_SAME_REFERENCE_SECONDS`).
        static DEADLINE: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    }

    /// What [`super::expected`] gives when [`DEADLINE`] has passed (no retry: [`super::tried`] does not know it).
    pub(super) const LATE: &str = "the reference's time is up (LARP_SAME_REFERENCE_SECONDS)";
    /// Whether the reference's time is up.
    pub(super) fn late() -> bool {
        DEADLINE.get().is_some_and(|d| std::time::Instant::now() > d)
    }
    /// A line of [`TRACE`].
    pub(super) fn traced(what: impl FnOnce() -> String) {
        if TRACE.get() {
            eprintln!("same:   {} [{} MB]", what(), private_mb());
        }
    }

    /// This process's private memory in MB (what the guard stops it at).
    pub(super) fn private_mb() -> u64 {
        #[repr(C)]
        #[derive(Default)]
        struct Counters {
            cb: u32,
            faults: u32,
            peak_working_set: usize,
            working_set: usize,
            peak_paged_pool: usize,
            paged_pool: usize,
            peak_nonpaged_pool: usize,
            nonpaged_pool: usize,
            pagefile: usize,
            peak_pagefile: usize,
            private: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
            fn GetCurrentProcess() -> isize;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Counters::default() };
        // SAFETY: the pseudo handle of this process and a counters record of the size `cb` says (PROCESS_MEMORY_COUNTERS_EX).
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        if ok == 0 { 0 } else { (c.private / (1 << 20)) as u64 }
    }

    /// The step `same` is at, for the guard's message.
    static STEP: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

    /// The guard of one `same` run: past `mb` MB of private memory or `secs` seconds it writes a
    /// STOPPED result line (to stdout and `out`) and ends the process, so a run can neither eat the
    /// memory nor hang over into a game run.
    fn guard(name: String, mb: u64, secs: u64, out: Option<String>) {
        let began = std::time::Instant::now();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(200));
                let (used, t) = (private_mb(), began.elapsed().as_secs());
                let why = if used > mb {
                    format!("private memory {used} MB passed the cap of {mb} MB (LARP_SAME_MEMORY_MB)")
                } else if t >= secs {
                    format!("not done in {secs} s (LARP_SAME_SECONDS)")
                } else {
                    continue;
                };
                let at = STEP.lock().map(|s| s.clone()).unwrap_or_default();
                let line = format!("SAME-RESULT\t{name}\tSTOPPED\t0\t-\t{why}; at: {at}");
                eprintln!("same: STOPPED: {why}; the last step: {at}");
                println!("{line}");
                if let Some(out) = &out {
                    use std::io::Write as _;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(out) {
                        let _ = writeln!(f, "{line}");
                    }
                }
                std::process::exit(3);
            }
        });
    }

    /// The edge values a read view gets in place of every third float (whole numbers are kept, so
    /// counts and indices stay what made the program end): zeros of both signs, the least
    /// denormals, the greatest numbers, the infinities and a NaN.
    pub(super) const EDGES: [u32; 9] = [0, 0x8000_0000, 1, 0x807F_FFFF, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000];

    /// Whether `w` is a float the made-up values give (no whole number, no small count).
    pub(super) fn floaty(w: u32) -> bool {
        let f = f32::from_bits(w);
        w >= 1 << 24 && f.is_finite() && f != 0.0 && f.fract() != 0.0
    }

    /// [`EDGES`] in the read buffer views' floats, every third one.
    /// Values a set gives as they are (`<view> <byte> <value>...`, `from`) keep them: they are
    /// counts, indices and layouts as often as floats; made-up and `random` floats take the edges.
    pub(super) fn edged(all: &mut [Vec<u32>], b: &Bindings, sets: &[Set]) {
        let mut given: BTreeSet<(usize, usize)> = BTreeSet::new();
        for s in sets.iter().filter(|s| !s.constant) {
            let Some(k) = b.views.iter().position(|v| v.place == s.place) else { continue };
            let dwords = match &s.what {
                What::Values(v) => v.len(),
                What::From(_, _, bytes) => bytes / 4,
                _ => continue,
            };
            for t in 0..s.times {
                let at = (s.byte + t * s.apart) / 4;
                given.extend((at..at + dwords).map(|i| (k, i)));
            }
        }
        for (k, words) in all.iter_mut().enumerate() {
            if b.views[k].written || b.views[k].shape.image() {
                continue;
            }
            let mut n = 0usize;
            for (_, w) in words.iter_mut().enumerate().filter(|(i, w)| floaty(**w) && !given.contains(&(k, *i))) {
                if n % 3 == 0 {
                    *w = EDGES[(n / 3 + k) % EDGES.len()];
                }
                n += 1;
            }
        }
    }

    /// A place in what a program gives: (group, triangle, corner, output, channel) of a mesh
    /// program, corner 3 being the triangle's own outputs; (y, x, 0, output, channel) of a pixel;
    /// (view, dword, 0, "", 0) of a compute program.
    pub(super) type Key = (u32, u32, u32, String, u32);
    pub(super) type Values = BTreeMap<Key, u32>;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Kind {
        Mesh,
        Pixel,
        Compute,
        /// RECOMP-VS: (instance, vertex, 0, output, channel).
        Vertex,
    }

    fn channel(j: u32) -> &'static str {
        CHANNELS.get(j as usize).copied().unwrap_or("?")
    }

    pub(super) fn place(kind: Kind, k: &Key) -> String {
        match kind {
            Kind::Mesh if k.2 == 3 => format!("group {} triangle {} {}.{}", k.0, k.1, k.3, channel(k.4)),
            Kind::Mesh => format!("group {} triangle {} corner {} {}.{}", k.0, k.1, k.2, k.3, channel(k.4)),
            Kind::Pixel => format!("pixel ({}, {}) {}.{}", k.1, k.0, k.3, channel(k.4)),
            Kind::Compute => format!("view {} byte {:#x}", k.0, 4 * k.1),
            Kind::Vertex => format!("instance {} vertex {} {}.{}", k.0, k.1, k.3, channel(k.4)),
        }
    }

    /// An output's name as every side's signature gives it: its semantic and index.
    pub(super) fn output(name: &str, index: u32) -> String {
        format!("{}{index}", name.to_ascii_uppercase())
    }

    fn distinct(c: [u32; 3]) -> bool {
        c[0] != c[1] && c[1] != c[2] && c[0] != c[2]
    }

    /// The triangles a console program's lanes draw, from their records (the reference's exports,
    /// the translation's tap, a chip case's): `record(r, d)` is dword `d` of record `r` (group
    /// times `threads` plus thread), `None` where nothing was stored. `numbered`: dword 60 is the
    /// primitive's number (the translation's tap; else the thread's is, and a record with corners
    /// is a primitive that is not null). `counts`: the vertices and primitives a group asked
    /// (GS_ALLOC_REQ; none: no bound). `elements`: the outputs by element of the translation.
    pub(super) fn lanes_drawn(
        record: &dyn Fn(usize, usize) -> Option<u32>,
        groups: u32,
        threads: usize,
        counts: &BTreeMap<u32, (u32, u32)>,
        elements: &[(usize, String)],
        numbered: bool,
    ) -> Values {
        let mut out = Values::new();
        for g in 0..groups {
            let (vertices, primitives) = counts.get(&g).copied().unwrap_or((u32::MAX, u32::MAX));
            for t in 0..threads {
                let r = g as usize * threads + t;
                let p = if numbered {
                    match record(r, 60) {
                        Some(p) => p,
                        None => continue,
                    }
                } else {
                    t as u32
                };
                let (Some(a), Some(b), Some(c)) = (record(r, 61), record(r, 62), record(r, 63)) else { continue };
                // (9 bits a corner: the bit above each is its edge flag)
                let corners = [a, b, c].map(|x| x & 0x1FF);
                if p >= primitives || !distinct(corners) || corners.iter().any(|&v| v >= vertices) {
                    continue;
                }
                for (k, &v) in corners.iter().enumerate() {
                    if v as usize >= threads {
                        out.insert((g, p, k as u32, "(a vertex past the threads)".to_owned(), 0), v);
                        continue;
                    }
                    let rv = g as usize * threads + v as usize;
                    for (id, name) in elements {
                        for j in 0..4 {
                            if let Some(x) = record(rv, placed(id * 4) + j) {
                                out.insert((g, p, k as u32, name.clone(), j as u32), x);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The tap's layout (`tools/same/tap.py`): its heap slot, the program's most vertices and
    /// primitives, a group's dwords, and the outputs (element, name, kind, rows).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct Layout {
        pub(super) slot: usize,
        pub(super) vertices: usize,
        pub(super) primitives: usize,
        pub(super) group: usize,
        pub(super) vertex: Vec<(usize, String, u32, u32)>,
        pub(super) primitive: Vec<(usize, String, u32, u32)>,
    }

    pub(super) fn layout(text: &str) -> Result<Layout, String> {
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next().unwrap_or_default().split_whitespace().collect();
        let n = |i: usize| head.get(i).and_then(|x| x.parse::<usize>().ok()).ok_or_else(|| format!("a tap layout's first line: {}", head.join(" ")));
        if head.len() != 10 || head[..2].join(" ") != TAP_VERSION || head[2] != "slot" || head[4] != "vertices" || head[6] != "primitives" || head[8] != "group" {
            return Err(format!("not a tap layout of {TAP_VERSION}: {}", head.join(" ")));
        }
        let mut l = Layout { slot: n(3)?, vertices: n(5)?, primitives: n(7)?, group: n(9)?, vertex: Vec::new(), primitive: Vec::new() };
        if l.group != HEADER + l.vertices * VERTEX_DWORDS + l.primitives * PRIMITIVE_DWORDS {
            return Err("a tap layout whose group is not its records".to_owned());
        }
        for line in lines.filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let num = |i: usize| f.get(i).and_then(|x| x.parse::<u32>().ok()).ok_or_else(|| format!("a tap layout's line: {line}"));
            if f.len() != 7 {
                return Err(format!("a tap layout's line: {line}"));
            }
            let e = (num(1)? as usize, output(f[2], num(3)?), num(4)?, num(5)?);
            match f[0] {
                "vertex" => l.vertex.push(e),
                "primitive" => l.primitive.push(e),
                _ => return Err(format!("a tap layout's line: {line}")),
            }
        }
        Ok(l)
    }

    /// The triangles a native mesh program draws, from its tap ([`Layout`]): within its counts,
    /// not culled (`SV_CullPrimitive`, kind 30), three corners apart and below the vertex count.
    pub(super) fn native_drawn(tap: &[u32], l: &Layout, groups: u32, notes: &mut BTreeSet<String>) -> Values {
        let mut out = Values::new();
        let cull = l.primitive.iter().find(|e| e.2 == 30).map(|e| e.0);
        for g in 0..groups {
            let base = g as usize * l.group;
            let d = |i: usize| tap.get(base + i).copied().filter(|&x| x != NOTHING);
            let (Some(vertices), Some(primitives)) = (d(0), d(1)) else {
                notes.insert(format!("group {g}: the native form set no counts"));
                continue;
            };
            if vertices as usize > l.vertices || primitives as usize > l.primitives {
                notes.insert(format!("group {g}: counts {vertices} and {primitives} past the program's most"));
            }
            for p in 0..primitives.min(l.primitives as u32) {
                let at = HEADER + l.vertices * VERTEX_DWORDS + p as usize * PRIMITIVE_DWORDS;
                let (Some(a), Some(b), Some(c)) = (d(at + VERTEX_DWORDS), d(at + VERTEX_DWORDS + 1), d(at + VERTEX_DWORDS + 2)) else {
                    notes.insert(format!("a primitive within the count without corners (group {g} primitive {p}, and maybe more)"));
                    continue;
                };
                let corners = [a, b, c];
                let culled = cull.and_then(|id| d(at + id * 4)).is_some_and(|x| x != 0);
                if culled || !distinct(corners) || corners.iter().any(|&v| v >= vertices.min(l.vertices as u32)) {
                    continue;
                }
                for (k, &v) in corners.iter().enumerate() {
                    let vat = HEADER + v as usize * VERTEX_DWORDS;
                    for (id, name, _, rows) in &l.vertex {
                        for row in 0..*rows as usize {
                            let name = if row == 0 { name.clone() } else { format!("{name}+{row}") };
                            for j in 0..4 {
                                if let Some(x) = d(vat + (id + row) * 4 + j) {
                                    out.insert((g, p, k as u32, name.clone(), j as u32), x);
                                }
                            }
                        }
                    }
                }
                for (id, name, ..) in l.primitive.iter().filter(|e| e.2 != 30) {
                    for j in 0..4 {
                        if let Some(x) = d(at + id * 4 + j) {
                            out.insert((g, p, 3, name.clone(), j as u32), x);
                        }
                    }
                }
            }
        }
        out
    }

    /// A pixel record's dword by name: a target's channel, the depth, whether the pixel lives.
    fn pixel_output(d: usize) -> (String, u32) {
        match d {
            DEPTH => ("SV_DEPTH".to_owned(), 0),
            LIVES => ("(lives)".to_owned(), 0),
            _ => (format!("SV_TARGET{}", d / 4), (d % 4) as u32),
        }
    }

    /// A pixel program's targets as the tap reads them back (or the reference's exports, by the
    /// same dwords).
    pub(super) fn pixels(tap: impl Iterator<Item = (usize, u32)>) -> Values {
        tap.filter(|&(_, x)| x != NOTHING)
            .map(|(i, x)| {
                let r = i / RECORD;
                let (name, ch) = pixel_output(i % RECORD);
                (((r / SIDE) as u32, (r % SIDE) as u32, 0, name, ch), x)
            })
            .collect()
    }

    /// RECOMP-VS: what a vertex program gives each vertex (or the reference's exports, by the same
    /// dwords): the channels its outputs have (`has`), named as `elements` does.
    pub(super) fn vertices(tap: impl Iterator<Item = (usize, u32)>, threads: usize, has: &dyn Fn(usize) -> bool, elements: &[(usize, String)]) -> Values {
        tap.filter(|&(i, x)| x != NOTHING && has(i % RECORD))
            .filter_map(|(i, x)| {
                let (r, d) = (i / RECORD, i % RECORD);
                let name = elements.iter().find(|e| e.0 == d / 4)?.1.clone();
                Some((((r / threads) as u32, (r % threads) as u32, 0, name, (d % 4) as u32), x))
            })
            .collect()
    }

    /// View `k` of `v` as a set of its records ([`ORDER_FREE`]): a record is the view's element (a
    /// structured view's stride, a typed view's four channels, a dword of a raw view or an image),
    /// keyed by its own bits and which of the alike it is, so that a record one side alone has is that
    /// one difference and moves no other's place.
    pub(super) fn as_sets(b: &Bindings, v: &Values, k: u32) -> Values {
        let record = match b.views[k as usize].shape {
            Shape::Structured(s) => (s as usize / 4).max(1),
            Shape::Typed(false) | Shape::Constants => 4,
            Shape::Typed(true) => 2,
            _ => 1,
        };
        let words: Vec<u32> = v.range((k, 0, 0, String::new(), 0)..(k + 1, 0, 0, String::new(), 0)).map(|(_, &x)| x).collect();
        let mut records: Vec<&[u32]> = words.chunks(record).collect();
        records.sort_unstable();
        let mut out = Values::new();
        // (two records of one key have other values: the comparison sees them, only their pairing is open)
        let mut alike: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for r in records {
            let key = r.iter().fold(0x9E37_79B9, |h, &w| mix(h ^ w));
            let nth = alike.entry(key).or_default();
            out.extend(r.iter().enumerate().map(|(c, &x)| ((k, key, *nth, String::new(), c as u32), x)));
            *nth += 1;
        }
        out
    }

    /// A compute program's written views, every dword.

    pub(super) fn views(b: &Bindings, got: &[Option<Vec<u32>>]) -> Values {
        let mut out = Values::new();
        for (k, v) in got.iter().enumerate() {
            let Some(v) = v else { continue };
            for (i, &x) in v.iter().enumerate().take(b.views[k].shape.kept().max(super::same_sizes::of(b.views[k].place)) / 4) {
                out.insert((k as u32, i as u32, 0, String::new(), 0), x);
            }
        }
        out
    }

    /// The reference's side: what its first order gives where every order gives the same, how
    /// many places the order moves, and the runs the open rules move ([`Want::spread`]).
    pub(super) fn reference_side(kind: Kind, want: &Want, b: &Bindings, groups: u32, threads: usize, elements: &[(usize, String)]) -> (Values, usize, Vec<Values>) {
        let of_tap = |tap: &BTreeMap<usize, u32>| match kind {
            Kind::Mesh => lanes_drawn(&|r, d| tap.get(&(r * RECORD + d)).copied(), groups, threads, &want.counts, elements, false),
            Kind::Vertex => vertices(tap.iter().map(|(&i, &x)| (i, x)), threads, &|_| true, elements),
            _ => pixels(tap.iter().map(|(&i, &x)| (i, x))),
        };
        let of_views = |after: &dyn Fn(usize) -> Option<Vec<u32>>| {
            let got: Vec<Option<Vec<u32>>> = (0..b.views.len()).map(|k| if b.views[k].written { after(k) } else { None }).collect();
            views(b, &got)
        };
        let orders: Vec<Values> = match kind {
            Kind::Compute => (0..want.after.first().map_or(0, Vec::len)).map(|o| of_views(&|k| want.after[k].get(o).cloned())).collect(),
            _ => want.tap.iter().map(of_tap).collect(),
        };
        let Some(first) = orders.first() else { return (Values::new(), 0, Vec::new()) };
        let mut kept = Values::new();
        let mut racing = 0;
        let keys: BTreeSet<&Key> = orders.iter().flat_map(|o| o.keys()).collect();
        for k in keys {
            let x = first.get(k);
            if orders.iter().all(|o| o.get(k) == x) {
                if let Some(&x) = x {
                    kept.insert(k.clone(), x);
                }
            } else {
                racing += 1;
            }
        }
        let spread = match kind {
            Kind::Compute => want.spread.iter().map(|s| of_views(&|k| s.0.get(k).cloned())).collect(),
            _ => want.spread.iter().map(|s| of_tap(&s.1)).collect(),
        };
        (kept, racing, spread)
    }

    /// Units in the last place between two floats, counting across zero (+0 and -0 are one
    /// apart); `None` where either is no finite float of normal size or zero (whole numbers below
    /// 2^23 are denormals as floats: they differ as numbers, not by places).
    pub(super) fn ulps(x: u32, y: u32) -> Option<u64> {
        let float = |w: u32| {
            let e = w & 0x7F80_0000;
            e != 0x7F80_0000 && (e != 0 || w & 0x7FFF_FFFF == 0)
        };
        if !float(x) || !float(y) {
            return None;
        }
        let ordered = |w: u32| if w >> 31 == 1 { -i64::from(w & 0x7FFF_FFFF) - 1 } else { i64::from(w) };
        Some(ordered(x).abs_diff(ordered(y)))
    }

    /// What [`judged`] set aside, over the seeds.
    #[derive(Debug, Default, Clone, Copy)]
    pub(super) struct Judged {
        /// Places where the native has the translation's value and the reference another: the
        /// device's rounding or the translation's way, shared, not the native's.
        pub(super) shared: usize,
        /// The most float places apart among them (0: none a float).
        pub(super) shared_ulp: u64,
        /// Places where the native has the reference's value and the translation another.
        pub(super) fixed: usize,
        /// Places where the native has the value of the reference under the device's rule
        /// ([`crate::reference::num::fma_twice`]) and not the console's.
        pub(super) device: usize,
    }

    /// The native judged by the reference, the translation the tie-break (AUTOREWRITE-1: a native
    /// program is right where it is the reference's, even where the translation is not; where it
    /// is the translation's to the bit and the reference differs from both, the difference is the
    /// device's or the translation's, which the native replaces as it was). Gives the reference's
    /// and the native's values without the shared places, to pair as any two sides.
    pub(super) fn judged(r: &Values, t: &Values, n: &Values, device: Option<&Values>) -> (Values, Values, Judged) {
        let mut j = Judged::default();
        let (mut rr, mut nn) = (r.clone(), n.clone());
        for (k, &x) in r {
            let Some(&y) = n.get(k) else { continue };
            if y != x && device.and_then(|d| d.get(k)) == Some(&y) {
                j.device += 1;
                rr.remove(k);
                nn.remove(k);
                continue;
            }
            let Some(&z) = t.get(k) else { continue };
            if y != x && y == z {
                j.shared += 1;
                j.shared_ulp = j.shared_ulp.max(ulps(x, y).unwrap_or(0));
                rr.remove(k);
                nn.remove(k);
            } else if y == x && z != x {
                j.fixed += 1;
            }
        }
        (rr, nn, j)
    }

    /// The pairing that judges the native ([`judged`]).
    pub(super) const JUDGED: &str = "the native, judged";
    /// Translated against native in the views the translation itself gives in another order on a
    /// second run on the same inputs (atomics: an append buffer's counter, a group's slots in shared
    /// memory), each view as a set of its records ([`as_sets`]); "translated : native" is then the
    /// other views, bit for bit.
    pub(super) const ORDER_FREE: &str = "translated : native, as sets";
    /// `--retap`: the translation read through tools/same/tap.py's tap, as the native is read.
    const RETAPPED: &str = "translated (tap.py)";
    const RETAPPED_NATIVE: &str = "translated (tap.py) : native";
    const REFERENCE_RETAPPED: &str = "reference : translated (tap.py)";
    /// The translation read through the translator's own test tap against through tap.py's.
    const TAPS: &str = "translator's tap : tap.py's";

    const DEVICE_TRANSLATED: &str = "device reference : translated";
    const DEVICE_RETAPPED: &str = "device reference : translated (tap.py)";

    /// The loud lines where the translation is not the console's own run (the reference), and
    /// whose fault it is. The reading of the translation trusted is tap.py's where `--retap` ran
    /// (the native's own tap), else the translator's own test tap. Where the reference under the
    /// device's rule for FMad (the product rounded first) has the translation's values to the
    /// bit, the difference is the device's rounding of the translation's FMad, which D3D allows,
    /// not a fault of the translation; and where the two readings of one translation differ, the
    /// translator's test tap is at fault, not the translation.
    pub(super) fn fault(pairs: &BTreeMap<&str, Pairing>) -> Vec<String> {
        let differ = |p: &str| pairs.get(p).is_some_and(|t| t.word() == "DIFFERENT");
        let ran = |p: &str| pairs.get(p).is_some_and(|t| t.ran && t.word() != "NOTHING");
        let first = |p: &str| pairs.get(p).map(|t| t.first.clone()).unwrap_or_default();
        let count = |p: &str| pairs.get(p).map_or(0, |t| t.differ + t.only[0] + t.only[1]);
        let retapped = ran(REFERENCE_RETAPPED);
        let (reading, device) = if retapped { (REFERENCE_RETAPPED, DEVICE_RETAPPED) } else { ("reference : translated", DEVICE_TRANSLATED) };
        let mut lines = Vec::new();
        if differ(reading) {
            if ran(device) && !differ(device) {
                lines.push(format!(
                    "no translator fault: the translation differs from the console's own run (the reference) only where this device rounds FMad's product first ({} values; the reference under that rule has the translation's values to the bit; D3D lets FMad round once or twice)",
                    count(reading)
                ));
            } else {
                let how = if retapped { "read through tap.py, past the device's rounding" } else { "read through the translator's own test tap; `--retap` reads it through tap.py too" };
                let at = if ran(device) { first(device) } else { first(reading) };
                lines.push(format!("TRANSLATOR FAULT ({how}): the translation differs from the console's own run: {at}"));
            }
        }
        if retapped && differ(TAPS) {
            lines.push(format!(
                "TAP FAULT, not the translation's: the translator's own test tap (`xcost::TAP`) reads the translation apart from tap.py's reading of it ({} values): {}",
                count(TAPS),
                first(TAPS)
            ));
        }
        lines
    }

    impl Judged {
        /// What was set aside, for the verdict line.
        pub(super) fn said(&self) -> String {
            let mut s = String::new();
            if self.device > 0 {
                s += &format!("; {} places are the device's rounding: the console's code with FMad's product rounded first (as the device runs it) gives the native's value to the bit", self.device);
            }
            if self.shared > 0 {
                let ulp = if self.shared_ulp > 0 { format!(", up to {} ulp", self.shared_ulp) } else { String::new() };
                s += &format!("; {} places differ from the reference as the translation does, to the bit (the device's rounding or the translation's way, not the native's{ulp})", self.shared);
            }
            if self.fixed > 0 {
                s += &format!("; {} places where the native is the reference's and the translation is not", self.fixed);
            }
            s
        }
    }

    /// One pairing of sides, over the seeds.
    #[derive(Debug, Default, Clone)]
    pub(super) struct Pairing {
        pub(super) ran: bool,
        pub(super) compared: usize,
        pub(super) equal: usize,
        /// No number on both sides, with other bits.
        pub(super) nans: usize,
        /// Close floats ([`CLOSE_ULP`]) by output, and the most places apart.
        pub(super) close: BTreeMap<String, usize>,
        pub(super) ulp: u64,
        /// Where the reference's open rules give the other side's value ([`within`]).
        pub(super) open: usize,
        /// Places one side has and the other not.
        pub(super) only: [usize; 2],
        pub(super) differ: usize,
        /// The places that differ or one side alone has, by output (a compute program's view, a
        /// drawn output's element): which outputs a DIFFERENT is in, and how many values each.
        pub(super) by: BTreeMap<String, usize>,
        pub(super) first: String,
        pub(super) more: Vec<String>,
    }

    impl Pairing {
        fn note(&mut self, line: String) {
            if self.first.is_empty() {
                self.first.clone_from(&line);
            }
            if self.more.len() < SHOWN {
                self.more.push(line);
            }
        }

        /// `a` against `b` (names `[a, b]`); `spread`: the reference's moved runs, where `a` is it.
        pub(super) fn pair(&mut self, kind: Kind, names: [&str; 2], a: &Values, b: &Values, spread: &[Values], close: u64) {
            self.ran = true;
            let out = |k: &Key| if kind == Kind::Compute { format!("view {}", k.0) } else { format!("{}.{}", k.3, channel(k.4)) };
            let shown = |x: u32| format!("{x:08x} = {}", f32::from_bits(x));
            for (k, &x) in a {
                let Some(&y) = b.get(k) else {
                    self.only[0] += 1;
                    *self.by.entry(out(k)).or_default() += 1;
                    self.note(format!("{}: {} {}, {} draws or keeps nothing there", place(kind, k), names[0], shown(x), names[1]));
                    continue;
                };
                self.compared += 1;
                if x == y {
                    self.equal += 1;
                } else if nan(x) && nan(y) {
                    self.nans += 1;
                } else if !spread.is_empty() && within(x, y, spread.iter().filter_map(|s| s.get(k).copied())).is_some() {
                    self.open += 1;
                } else if let Some(u) = ulps(x, y).filter(|&u| u <= close) {
                    self.ulp = self.ulp.max(u);
                    *self.close.entry(format!("{}.{}", k.3, channel(k.4))).or_default() += 1;
                } else {
                    self.differ += 1;
                    *self.by.entry(out(k)).or_default() += 1;
                    self.note(format!("{}: {} {}, {} {}", place(kind, k), names[0], shown(x), names[1], shown(y)));
                }
            }
            for (k, &y) in b.iter().filter(|(k, _)| !a.contains_key(*k)) {
                self.only[1] += 1;
                *self.by.entry(out(k)).or_default() += 1;
                self.note(format!("{}: {} draws or keeps nothing there, {} {}", place(kind, k), names[0], names[1], shown(y)));
            }
        }

        /// The verdict's first word: SAME, WITHIN, OPEN, DIFFERENT, NOTHING or NOT RUN.
        pub(super) fn word(&self) -> &'static str {
            match () {
                _ if !self.ran => "NOT RUN",
                _ if self.differ > 0 || self.only != [0, 0] => "DIFFERENT",
                _ if self.compared == 0 => "NOTHING",
                _ if !self.close.is_empty() => "WITHIN",
                _ if self.open > 0 => "OPEN",
                _ => "SAME",
            }
        }

        pub(super) fn verdict(&self) -> String {
            let counted = |n: usize| if n > 0 { format!("; {n} NaNs with other bits") } else { String::new() };
            match self.word() {
                "NOT RUN" => "NOT RUN".to_owned(),
                "NOTHING" => "NOTHING TO COMPARE (nothing drawn or kept on either side)".to_owned(),
                "DIFFERENT" => format!(
                    "DIFFERENT: {} differ, {} and {} on one side alone, of {} compared; by output: {}; first {}",
                    self.differ,
                    self.only[0],
                    self.only[1],
                    self.compared,
                    self.by.iter().map(|(o, n)| format!("{o} {n}")).collect::<Vec<_>>().join(", "),
                    self.first
                ),
                "WITHIN" => {
                    let by: Vec<String> = self.close.iter().map(|(o, n)| format!("{o} {n}")).collect();
                    let n: usize = self.close.values().sum();
                    format!("SAME WITHIN {} ULP: {n} of {} values ({}){}", self.ulp, self.compared, by.join(", "), counted(self.nans))
                }
                "OPEN" => format!("SAME WITHIN THE OPEN RULES: {} of {} values as a moved run has them{}", self.open, self.compared, counted(self.nans)),
                _ => format!("SAME: {} values bit for bit{}", self.compared, counted(self.nans)),
            }
        }
    }

    /// A chip case of a whole program (`builds\igpu-oracle`, made as AUTOREWRITE.md says): its
    /// `out` lines in address order are the lanes' records as the translation's tap has them
    /// (dword 60 the primitive's number, 61-63 its corners), its `counts <group> <vertices>
    /// <primitives>` lines what GS_ALLOC_REQ asked.
    pub(super) fn chip_case(text: &str) -> Result<(Vec<u32>, BTreeMap<u32, (u32, u32)>), String> {
        let mut outs: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut counts = BTreeMap::new();
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.first() {
                Some(&"out") if f.len() == 3 => {
                    let at = u64::from_str_radix(f[1].trim_start_matches("0x"), 16).map_err(|_| format!("a case's line: {line}"))?;
                    let bytes = (0..f[2].len() / 2).map(|i| u8::from_str_radix(&f[2][2 * i..2 * i + 2], 16)).collect::<Result<Vec<u8>, _>>().map_err(|_| format!("a case's line: {line}"))?;
                    outs.push((at, bytes));
                }
                Some(&"counts") if f.len() == 4 => {
                    let n = |i: usize| f[i].parse::<u32>().map_err(|_| format!("a case's line: {line}"));
                    counts.insert(n(1)?, (n(2)?, n(3)?));
                }
                _ => {}
            }
        }
        outs.sort_by_key(|o| o.0);
        let Some(&(first, _)) = outs.first() else { return Err("a case without out lines".to_owned()) };
        let mut tap: Vec<u8> = Vec::new();
        for (at, bytes) in outs {
            let from = (at - first) as usize;
            if tap.len() < from {
                tap.resize(from, 0xFF);
            }
            tap.truncate(from);
            tap.extend(bytes);
        }
        Ok((dwords(&tap), counts))
    }

    /// The values a captured draw (`LARP_SHADER_PROFILE`, `LARP_PROGRAM_CAPTURE`) gives the views
    /// and root constants, as sets ([`Set`]), the most bytes a view of it holds, and what it does
    /// not give. `params`: the program's root parameters (kind, slot, first user-data dword,
    /// dwords); `user`: the register of user-data dword 0.
    pub(super) fn captured(d: &Draw, params: &[(RootType, u8, u8, u32)], user: usize) -> (Vec<Set>, usize, Vec<String>) {
        let mut sets = Vec::new();
        let mut most = 0usize;
        let mut notes = Vec::new();
        let sgpr = |reg: usize| d.sgprs.iter().find(|s| usize::from(s.0) == reg).map(|s| s.1);
        let bytes_at = |address: u64, len: u64| -> Option<Vec<u32>> {
            let a = d.areas.iter().find(|a| a.at <= address && address < a.at + a.bytes.len() as u64)?;
            let from = (address - a.at) as usize;
            let to = (from + len as usize).min(a.bytes.len());
            Some(dwords(&a.bytes[from..from + (to - from) / 4 * 4]))
        };
        let values = |place: Place, words: Vec<u32>| Set { place, constant: false, byte: 0, times: 1, apart: 0, what: What::Values(words) };
        let buffer = |kind: &ViewKind| match *kind {
            ViewKind::Buffer { address, len, stride, .. } => Some((address, len, if stride == 0 { Shape::Raw } else { Shape::Structured(stride) })),
            ViewKind::Constants { address, len } => Some((address, len, Shape::Constants)),
            _ => None,
        };
        for &(root, slot, first, dwords_of) in params {
            let reg = user + usize::from(first);
            match root {
                RootType::Constants => match (0..dwords_of as usize).map(|i| sgpr(reg + i)).collect::<Option<Vec<u32>>>() {
                    Some(v) => sets.push(Set { place: Place::Root(slot), constant: true, byte: 0, times: 1, apart: 0, what: What::Values(v) }),
                    None => notes.push(format!("root constants {slot}: not captured, made up")),
                },
                RootType::Descriptor => {
                    let address = sgpr(reg).zip(sgpr(reg + 1)).map(|(lo, hi)| u64::from(lo) | u64::from(hi) << 32);
                    match address.and_then(|a| bytes_at(a, 4 << 20)) {
                        Some(words) => {
                            most = most.max(words.len() * 4);
                            sets.push(values(Place::Root(slot), words));
                        }
                        None => notes.push(format!("root view {slot}: its bytes are not captured, made up")),
                    }
                }
                RootType::Table | RootType::ResourceHeap => {
                    let Some(base) = sgpr(reg) else {
                        notes.push(format!("root parameter {slot}: its address is not captured"));
                        continue;
                    };
                    let (span, step) = if root == RootType::Table { (TABLE_BYTES as u32, 4) } else { (32 * OWN as u32, 32) };
                    for v in &d.views {
                        let off = (v.at as u32).wrapping_sub(base);
                        if off >= span || off % step != 0 {
                            continue;
                        }
                        let place = if root == RootType::Table { Place::Table(slot, off / 4) } else { Place::Heap((off / 32) as usize) };
                        let Some((address, len, shape)) = buffer(&v.kind) else {
                            if matches!(v.kind, ViewKind::Texture { .. }) {
                                notes.push(format!("{place:?}: a texture, its texels made up"));
                            }
                            continue;
                        };
                        // (a buffer of stride 0 is a typed view or a raw one, which the capture does not
                        // tell: picked from the heap, its shape is the one the reference's instruction
                        // finds, as with made-up values, the same on both sides. Forced raw, the
                        // reference read it through a descriptor of stride 0, element 0 at every index,
                        // where the card's typed read took each index's own: db875f50's meshlet list)
                        let typed_or_raw = matches!(v.kind, ViewKind::Buffer { stride: 0, .. });
                        match bytes_at(address, len) {
                            Some(words) => {
                                most = most.max(words.len() * 4);
                                if matches!(place, Place::Heap(_)) && !typed_or_raw {
                                    sets.push(Set { place, constant: false, byte: 0, times: 1, apart: 0, what: What::View(shape, false) });
                                }
                                sets.push(values(place, words));
                            }
                            None => notes.push(format!("{place:?}: its bytes are not captured, made up")),
                        }
                    }
                }
                _ => {}
            }
        }
        notes.extend(d.notes.iter().cloned());
        let most = if most > MADE_BYTES { most.next_multiple_of(1 << 16) } else { MADE_BYTES };
        (sets, most, notes)
    }

    /// Each buffer view's console address and bytes by where the program finds it, as [`captured`]
    /// reads them (a root view's bytes unknown: 4 MiB).
    fn view_addresses(d: &Draw, params: &[(RootType, u8, u8, u32)], user: usize) -> Vec<(Place, u64, u64)> {
        let sgpr = |reg: usize| d.sgprs.iter().find(|s| usize::from(s.0) == reg).map(|s| s.1);
        let mut out = Vec::new();
        for &(root, slot, first, _) in params {
            let reg = user + usize::from(first);
            match root {
                RootType::Descriptor => {
                    if let Some(a) = sgpr(reg).zip(sgpr(reg + 1)).map(|(lo, hi)| u64::from(lo) | u64::from(hi) << 32) {
                        out.push((Place::Root(slot), a, 4 << 20));
                    }
                }
                RootType::Table | RootType::ResourceHeap => {
                    let Some(base) = sgpr(reg) else { continue };
                    let (span, step) = if root == RootType::Table { (TABLE_BYTES as u32, 4) } else { (32 * OWN as u32, 32) };
                    for v in &d.views {
                        let off = (v.at as u32).wrapping_sub(base);
                        if off >= span || off % step != 0 {
                            continue;
                        }
                        let place = if root == RootType::Table { Place::Table(slot, off / 4) } else { Place::Heap((off / 32) as usize) };
                        if let ViewKind::Buffer { address, len, .. } = v.kind {
                            out.push((place, address, len));
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Each texture view of the capture by where the program finds it, with the view's console
    /// address (its `view` record's) and what the capture says of it (as [`captured`] places buffer views).
    fn texture_places<'d>(d: &'d Draw, params: &[(RootType, u8, u8, u32)], user: usize) -> Vec<(Place, u64, &'d ViewKind)> {
        let sgpr = |reg: usize| d.sgprs.iter().find(|s| usize::from(s.0) == reg).map(|s| s.1);
        let mut out = Vec::new();
        for &(root, slot, first, _) in params {
            if !matches!(root, RootType::Table | RootType::ResourceHeap) {
                continue;
            }
            let Some(base) = sgpr(user + usize::from(first)) else { continue };
            let (span, step) = if root == RootType::Table { (TABLE_BYTES as u32, 4) } else { (32 * OWN as u32, 32) };
            for v in &d.views {
                let off = (v.at as u32).wrapping_sub(base);
                if off >= span || off % step != 0 {
                    continue;
                }
                if matches!(v.kind, ViewKind::Texture { .. }) {
                    let place = if root == RootType::Table { Place::Table(slot, off / 4) } else { Place::Heap((off / 32) as usize) };
                    out.push((place, v.at, &v.kind));
                }
            }
        }
        out
    }

    /// Each typed buffer view of the capture with its host format (` f<format>`) by where the program
    /// finds it, of the formats [`typed_bytes`] knows.
    fn typed_places(d: &Draw, params: &[(RootType, u8, u8, u32)], user: usize) -> Vec<(Place, u32)> {
        let sgpr = |reg: usize| d.sgprs.iter().find(|s| usize::from(s.0) == reg).map(|s| s.1);
        let mut out = Vec::new();
        for &(root, slot, first, _) in params {
            if !matches!(root, RootType::Table | RootType::ResourceHeap) {
                continue;
            }
            let Some(base) = sgpr(user + usize::from(first)) else { continue };
            let (span, step) = if root == RootType::Table { (TABLE_BYTES as u32, 4) } else { (32 * OWN as u32, 32) };
            for v in &d.views {
                let off = (v.at as u32).wrapping_sub(base);
                if off >= span || off % step != 0 {
                    continue;
                }
                if let ViewKind::Buffer { stride: 0, format, .. } = v.kind
                    && format != 0
                    && typed_bytes(format).is_some()
                {
                    let place = if root == RootType::Table { Place::Table(slot, off / 4) } else { Place::Heap((off / 32) as usize) };
                    out.push((place, format));
                }
            }
        }
        out
    }

    /// The captured images a replay can hold as the game had them, into [`REAL`]: each texture view
    /// with its texels before the dispatch (`texels` records), by where the program finds it; and
    /// what of them it cannot (said, the image then made up as before).
    fn real_images(d: &Draw, params: &[(RootType, u8, u8, u32)], user: usize) -> (Vec<(Place, u16)>, Vec<String>) {
        let (mut out, mut said, mut images) = (Vec::new(), Vec::new(), Vec::new());
        for (place, at, kind) in texture_places(d, params, user) {
            let ViewKind::Texture { id, format: seen, size: [_, _, deep], mips, dim } = *kind else { continue };
            if out.iter().any(|o: &(Place, u16)| o.0 == place) {
                continue;
            }
            let Some(t) = d.texels.iter().find(|t| t.view == at && !t.after) else {
                said.push(format!("{place:?}: an image without texels in the capture: made up in the replay"));
                continue;
            };
            let [w, h, depth] = t.size.map(|n| n.max(1));
            let depth = depth * t.slices.max(1);
            let (texel, block) = block_bytes(t.format).map_or((t.texel, 1), |b| (b, 4));
            let packed = |[w, h, d]: [u32; 3]| w.div_ceil(block) as usize * h.div_ceil(block) as usize * d as usize * texel as usize;
            if texel == 0 || t.bytes.len() != packed([w, h, depth]) || (dim == 3 && depth != 6) || w % block + h % block != 0 {
                said.push(format!("{place:?}: texels the replay cannot hold (format {}, {} bytes for {w}x{h}x{depth} of {}): made up", t.format, t.bytes.len(), t.texel));
                continue;
            }
            if t.level > 0 {
                said.push(format!("{place:?}: its texels are of level {} (level 0 past the capture's bound): the replay holds that level alone", t.level));
            }
            if dim != 2 && depth < deep {
                said.push(format!("{place:?}: {depth} of the image's {deep} layers in the capture: the others made up in the replay"));
            }
            // (the host's texture may be of another format of the same bytes: a shared exponent's is one
            // of 32-bit whole numbers, for the program that writes it. The program reads through its view's)
            let format = if seen == 67 && t.texel == 4 { seen } else { typed_as(t.format, seen) };
            // (the view's further levels, as long as each is there whole)
            let mut below: Vec<Vec<u8>> = Vec::new();
            for level in 1..mips.clamp(1, 16) {
                let half = |n: u32| (n >> level).max(1);
                let size = [half(w), half(h), if dim == 2 { half(depth) } else { depth }];
                let one = d.texels.iter().find(|o| !o.after && o.view == at && o.level == t.level + level && o.format == t.format && o.bytes.len() == packed(size));
                let Some(one) = one.filter(|_| w.max(h).max(if dim == 2 { depth } else { 1 }) >> level > 0) else { break };
                below.push(one.bytes.clone());
            }
            if 1 + below.len() < mips as usize {
                said.push(format!("{place:?}: {} of its {mips} levels in the capture: a sample of a smaller one takes the last of them", 1 + below.len()));
            }
            let after = d.texels.iter().find(|a| a.view == at && a.after && a.size == t.size && a.format == t.format).map(|a| a.bytes.clone());
            out.push((place, images.len() as u16));
            images.push(RealImage { dim, size: [w, h, depth], format: DXGI_FORMAT(format as i32), texel, block, rows: t.bytes.clone(), below, after, level: t.level, id });
        }
        REAL.with_borrow_mut(|r| *r = images);
        (out, said)
    }

    /// `b` and `held` with the captured images in place ([`real_images`]): their shapes
    /// [`Shape::Real`] (of the dimension the program's instructions name), their texels as the host's
    /// rows; `None` where the program reads none of them. A view of whole numbers (atomics) takes an
    /// image of one 32-bit channel alone, as 32-bit whole numbers.
    pub(super) fn real_bindings(b: &Bindings, held: &[Vec<u32>], reals: &[(Place, u16)], typed: &[(Place, u32)]) -> Option<(Bindings, Vec<Vec<u32>>)> {
        let mut rb = b.clone();
        let mut rh = held.to_vec();
        let mut any = false;
        // (a typed view as the game's: its host format)
        for v in rb.views.iter_mut().filter(|v| matches!(v.shape, Shape::Typed(_))) {
            if let Some(&(_, f)) = typed.iter().find(|t| t.0 == v.place) {
                v.shape = Shape::TypedAs(f as u8);
                any = true;
            }
        }
        for (k, v) in rb.views.iter_mut().enumerate() {
            let Some(&(_, n)) = reals.iter().find(|r| r.0 == v.place) else { continue };
            if !matches!(v.shape, Shape::Image(_)) {
                continue;
            }
            let (dim, whole) = (v.shape.dim(), v.shape.whole());
            // (a view the reference's groups never reached stands as 2D, whatever it is: the capture's
            // own dimension where the image is more than that)
            let dim = real(n, |r| if dim < 2 && r.size[2] > 1 || dim == 0 && r.size[1] > 1 { r.dim } else { dim });
            let fits = REAL.with_borrow_mut(|r| {
                let m = &mut r[usize::from(n)];
                if whole {
                    if m.texel != 4 || !matches!(m.format.0, 39 | 41 | 42 | 43) {
                        return false;
                    }
                    m.format = DXGI_FORMAT_R32_UINT;
                }
                if (dim == 3) != (m.dim == 3) {
                    return false;
                }
                m.dim = dim;
                true
            });
            if !fits {
                continue;
            }
            v.shape = Shape::Real(n);
            rh[k] = laid_whole(n);
            any = true;
        }
        // (an image the game's dispatch wrote and no view found so far writes: the reference's few
        // groups did not come to its store. Its one view is then the written one; of several the
        // capture does not tell which, and [`unseen`] says what stays uncompared)
        for &(place, n) in reals {
            let id = real(n, |r| r.after.is_some().then_some(r.id));
            let Some(id) = id else { continue };
            if reals.iter().filter(|r| real(r.1, |i| i.id) == id).count() != 1 {
                continue;
            }
            let k = rb.views.iter().position(|v| v.place == place).unwrap_or_else(|| {
                rb.views.push(View { place, shape: Shape::Real(n), written: true });
                rh.push(Vec::new());
                rb.views.len() - 1
            });
            if rh[k].is_empty() || (rb.views[k].shape.image() && !rb.views[k].written) {
                rb.views[k].shape = Shape::Real(n);
                rb.views[k].written = true;
                rh[k] = laid_whole(n);
                any = true;
            }
        }
        any.then_some((rb, rh))
    }

    /// The bits of dword `i` of view `k` that are the view's: of a captured image's rows the bytes of
    /// its texels (a row may end inside a dword, the rest of its pitch is nobody's), else all.
    fn own_bits(b: &Bindings, k: u32, i: u32) -> u32 {
        let shape = b.views[k as usize].shape;
        if !matches!(shape, Shape::Real(_)) {
            return !0;
        }
        let left = shape.level_row(0).saturating_sub(i * 4 % shape.pitch());
        if left >= 4 { !0 } else { (1 << (8 * left)) - 1 }
    }

    /// `v` without what is no view's own ([`own_bits`]).
    fn own_values(b: &Bindings, v: Values) -> Values {
        v.into_iter()
            .filter_map(|(k, x)| {
                let bits = own_bits(b, k.0, k.1);
                (bits != 0).then_some((k, x & bits))
            })
            .collect()
    }

    /// The bytes of a written view's own dword before the run, of the inputs `held`.
    fn before_of(held: &[Vec<u32>], b: &Bindings, k: &Key) -> Option<u32> {
        held.get(k.0 as usize)?.get(k.1 as usize).map(|w| w & own_bits(b, k.0, k.1))
    }

    /// How many of the game's values `game` are not what the views `held` before the dispatch.
    fn altered(game: &Values, held: &[Vec<u32>], b: &Bindings) -> usize {
        game.iter().filter(|(k, x)| before_of(held, b, k) != Some(**x)).count()
    }

    /// What the game's dispatch changed (its `after` records against the bytes before it) that is not
    /// among `compared`, the game's values held against the replay's: a view the replay did not take
    /// for a written one, or bytes past what it compares. A replay is no proof of these.
    fn unseen(d: &Draw, b: &Bindings, places: &[(Place, u64, u64)], compared: &Values) -> Vec<String> {
        let mut out = Vec::new();
        let (mut at, mut images) = (BTreeSet::new(), BTreeSet::new());
        for key in compared.keys() {
            let v = &b.views[key.0 as usize];
            if let Shape::Real(n) = v.shape {
                images.insert(real(n, |r| (r.id, r.level)));
            } else if let Some(p) = places.iter().find(|p| p.0 == v.place) {
                at.insert(p.1 + 4 * u64::from(key.1));
            }
        }
        for a in &d.afters {
            let mut missed = 0;
            for (j, w) in a.bytes.chunks_exact(4).enumerate() {
                let here = a.at + 4 * j as u64;
                let before = d.areas.iter().find_map(|o| o.bytes.get(here.checked_sub(o.at)? as usize..)?.get(..4));
                missed += usize::from(before != Some(w) && !at.contains(&here));
            }
            if missed > 0 {
                out.push(format!("the game changed {missed} dwords at {:#x} (0x{:x} bytes) that no compared view covers", a.at, a.bytes.len()));
            }
        }
        for t in d.texels.iter().filter(|t| t.after) {
            let id = d.views.iter().find(|v| v.at == t.view).and_then(|v| if let ViewKind::Texture { id, .. } = v.kind { Some(id) } else { None });
            if id.is_some_and(|id| images.contains(&(id, t.level))) {
                continue;
            }
            let before = d.texels.iter().find(|o| !o.after && o.view == t.view && o.level == t.level && o.slice == t.slice);
            if before.is_none_or(|o| o.bytes != t.bytes) {
                out.push(format!("the game changed the image of view {:x} (level {}) that no compared view covers", t.view, t.level));
            }
        }
        out
    }

    /// The game's own output after the dispatch (`after` records) in the written views, keyed as
    /// [`views`] keys them (dword `i` of view `k` is the view's address + 4 i); a captured image's
    /// after its texels after the dispatch, the dwords of its rows' bytes alone.
    fn game_views(d: &Draw, b: &Bindings, places: &[(Place, u64, u64)]) -> Values {
        let mut out = Values::new();
        for (k, v) in b.views.iter().enumerate().filter(|(_, v)| v.written) {
            if let Shape::Real(n) = v.shape {
                let Some(words) = real(n, |r| r.after.as_ref().map(|a| laid(v.shape, a))) else { continue };
                out.extend(words.iter().enumerate().map(|(i, &w)| ((k as u32, i as u32, 0, String::new(), 0), w)));
                continue;
            }
            let Some(&(_, address, len)) = places.iter().find(|p| p.0 == v.place) else { continue };
            let end = address + (v.shape.kept().max(super::same_sizes::of(v.place)) as u64).min(len);
            for a in &d.afters {
                for (j, w) in a.bytes.chunks_exact(4).enumerate() {
                    let at = a.at + 4 * j as u64;
                    if at < address || at + 4 > end || (at - address) % 4 != 0 {
                        continue;
                    }
                    out.insert((k as u32, ((at - address) / 4) as u32, 0, String::new(), 0), u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
                }
            }
        }
        own_values(b, out)
    }

    fn env(name: &str) -> Option<String> {
        std::env::var(name).ok().filter(|v| !v.trim().is_empty())
    }

    fn read(path: &str) -> Result<String, String> {
        std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
    }

    #[test]
    #[ignore = "AUTOREWRITE-1: tools/same/same.sh runs it, a program a run"]
    fn same_outputs_as_the_translation() {
        let container = env("LARP_SAME_CONTAINER").expect("LARP_SAME_CONTAINER: the console program's container");
        let native = env("LARP_SAME_NATIVE").expect("LARP_SAME_NATIVE: the native form (a mesh program's tapped by tools/same/tap.py)");
        // (`LARP_SAME_NAME`: the program's name, `<hash>.<stage>`, where the file is a tapped copy)
        let name = env("LARP_SAME_NAME").unwrap_or_else(|| Path::new(&native).file_name().unwrap_or_default().to_string_lossy().into_owned());
        // (RECOMP-1, `LARP_LIFT_ROUNDING=<cut>-<half>`: a rounded pixel pipeline's form, the
        // translation made with its rounding, as the lifter made the native; tools/same/bulk-same.sh)
        let rounding = super::super::lift::draw::rounding_from_env();
        let line = match crate::emit::ports::with_export_rounding(rounding, || run(&container, &native)) {
            Ok(line) => line,
            Err(e) => format!("SAME-RESULT\t{name}\tNOT RUN\t0\t-\t{}", e.replace(['\n', '\t'], " ")),
        };
        println!("{line}");
        if let Some(out) = env("LARP_SAME_OUT") {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&out).expect("LARP_SAME_OUT");
            writeln!(f, "{line}").expect("LARP_SAME_OUT");
        }
    }

    /// The whole check of one program; its result line.
    fn run(container: &str, native_path: &str) -> Result<String, String> {
        let name = env("LARP_SAME_NAME").unwrap_or_else(|| Path::new(native_path).file_name().unwrap_or_default().to_string_lossy().into_owned());
        let (seeds, from, groups) = (number("LARP_SAME_SEEDS", 2), number("LARP_SAME_SEED", 1), number("LARP_SAME_GROUPS", 4));
        // (a case limit: a shell's GROUPS is the user's group id, 197121, and once ran as the group count)
        if !(1..=MOST_GROUPS).contains(&groups) || !(1..=MOST_SEEDS).contains(&seeds) {
            return Err(format!("LARP_SAME_GROUPS={groups} / LARP_SAME_SEEDS={seeds}: from 1 to {MOST_GROUPS} groups and 1 to {MOST_SEEDS} seeds"));
        }
        let limit = u64::from(number("LARP_SAME_ULP", 0));
        let close = CLOSE_ULP.max(limit);
        let edge = number("LARP_SAME_EDGE", 0) == 1;
        EDGE.set(edge);
        let warp = number("LARP_SAME_WARP", 1) == 1;
        // (`LARP_SAME_REFERENCE=0`: the native form against the translation alone)
        let with_reference = number("LARP_SAME_REFERENCE", 1) == 1;
        let began = std::time::Instant::now();
        // Bounds (AUTOREWRITE-1, after a run that kept growing past 5 GB): the whole run, its memory, the reference's part.
        guard(name.clone(), number("LARP_SAME_MEMORY_MB", 2048).into(), number("LARP_SAME_SECONDS", 150).into(), env("LARP_SAME_OUT"));
        let reference_secs = number("LARP_SAME_REFERENCE_SECONDS", 60);
        TRACE.set(number("LARP_SAME_TRACE", 1) == 1);
        let step = |what: &str| {
            eprintln!("same: {:7.1} s {what} [{} MB]", began.elapsed().as_secs_f64(), private_mb());
            if let Ok(mut s) = STEP.lock() {
                *s = what.to_owned();
            }
        };
        let _one = crate::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::emit::set_host_max_wave(32);
        // (`LARP_SAME_HOST_NVIDIA=1`: the translation as an NVIDIA host has it on the software
        // device too, its user-data rows with the host's zero: the interface a native form made
        // for the game's host binds, as the lifter's are (`lift.rs`); else the device's own)
        crate::emit::set_host_nvidia(!warp || number("LARP_SAME_HOST_NVIDIA", 0) == 1);
        crate::emit::set_host_native_fp16(true);
        let bytes = std::fs::read(container).map_err(|e| format!("{container}: {e}"))?;
        let c = Container::parse(&bytes).map_err(|e| format!("{e:?}"))?;
        let native = translated_program(&c).map_err(|e| format!("{e:?}"))?;
        let mut cs = Stage::of(&native, &bytes)?;
        let mut ns = Stage::of(&native, &bytes)?;
        let kind = match (&cs.pixel, &cs.mesh) {
            (Some(_), _) => Kind::Pixel,
            (None, Some(m)) if m.vertex => Kind::Vertex,
            (None, Some(_)) => Kind::Mesh,
            (None, None) => Kind::Compute,
        };
        let mut sets = match env("LARP_SAME_SET") {
            Some(f) => set(&read(&f)?),
            None => Vec::new(),
        };
        let mut view_bytes = MADE_BYTES;
        let mut inputs = "made up".to_owned();
        let mut captured_draw: Option<Draw> = None;
        let mut reals: Vec<(Place, u16)> = Vec::new();
        let mut typed: Vec<(Place, u32)> = Vec::new();
        REAL.with_borrow_mut(Vec::clear);
        super::same_sizes::set(Vec::new());
        super::same_sizes::whole(&[], &[]);
        if let Some(f) = env("LARP_SAME_INPUTS") {
            let mut d = Draw::parse(&read(&f)?)?;
            // (RECOMP-1: the capture's files of big read views, `same_inputs::blobs`)
            // (RECOMP-1: big views of their own size, `same_sizes`; LARP_SAME_SHARED_MB=0, the default: one size)
            let shared = (number("LARP_SAME_SHARED_MB", 0) as usize) << 20;
            for n in same_inputs::blobs(&mut d, Path::new(&f).parent().unwrap_or(Path::new(".")), u64::from(number("LARP_SAME_BLOB_MB", if shared > 0 { 256 } else { 16 })) << 20) {
                println!("same: {name}: the capture: {n}");
            }
            let params: Vec<(RootType, u8, u8, u32)> = super::same_sizes::once(native.layout.iter().map(|p| (p.root, p.slot, p.user_data, p.sgprs)));
            let (more, most, notes) = captured(&d, &params, cs.user);
            let (most, own) = super::same_sizes::split(&more, most, shared);
            for (p, n) in &own {
                println!("same: {name}: the capture: {p:?}: a view of its own size, {n:#x} bytes");
            }
            super::same_sizes::set(own);
            let ends = super::same_sizes::whole(&more, &view_addresses(&d, &params, cs.user));
            println!("same: {name}: the capture: {ends} buffer view(s) whole: 0 past their end, as the game's bounds give");
            for n in &notes {
                println!("same: {name}: the capture: {n}");
            }
            inputs = format!("captured ({} values, views of {most} bytes)", more.len());
            sets.extend(more);
            view_bytes = most;
            // (TRAIN 21 Dec 20:18: the captured images, their real size, format and texels, in the
            // translation's and the native form's runs; LARP_SAME_REAL=0: made up as before)
            if number("LARP_SAME_REAL", 1) == 1 {
                let (r, said) = real_images(&d, &params, cs.user);
                for n in &said {
                    println!("same: {name}: the capture: {n}");
                }
                if !r.is_empty() {
                    println!("same: {name}: the capture: {} image(s) replayed with their own texels, size and format", r.len());
                }
                reals = r;
                typed = typed_places(&d, &params, cs.user);
                if !typed.is_empty() {
                    println!("same: {name}: the capture: {} typed view(s) of the game's own format", typed.len());
                }
            }
            captured_draw = Some(d);
        }
        with_view_bytes(view_bytes, || -> Result<String, String> {
            if kind == Kind::Mesh {
                crate::emit::xcost::TAP.set(Some(TAP as u32));
            }
            let short = crate::emit::xcost::TAP_RECORD.replace(RECORD as u32);
            let shader = crate::emit::translate_with_lists(&bytes);
            crate::emit::xcost::TAP.set(None);
            crate::emit::xcost::TAP_RECORD.set(short);
            let shader = shader.map_err(|e| format!("not translated: {e:?}"))?;
            // (`--retap`, phase 1: the translation without the translator's own test tap, for
            // tools/same/tap.py to tap as it taps the native, so both forms are read one way)
            if let Some(to) = env("LARP_SAME_KEEP_TRANSLATION").filter(|_| kind == Kind::Mesh) {
                let plain = crate::emit::translate_with_lists(&bytes).map_err(|e| format!("not translated: {e:?}"))?;
                std::fs::write(&to, &plain.dxil).map_err(|e| format!("{to}: {e}"))?;
                // (and the translation with the translator's own test tap, to look at)
                std::fs::write(format!("{to}.xcost.dxil"), &shader.dxil).map_err(|e| format!("{to}: {e}"))?;
                return Ok(format!("SAME-KEPT\t{name}\t{to}"));
            }
            step(&format!("translated ({} bytes of DXIL)", shader.dxil.len()));
            let mut b = bindings(&native, &cs, &shader.half_views, &sets)?;
            cs.outputs(&native, &bytes, &shader.dxil)?;
            ns.outputs(&native, &bytes, &shader.dxil)?;
            let mut own = shader.clone();
            own.dxil = std::fs::read(native_path).map_err(|e| format!("{native_path}: {e}"))?;
            // (`--retap`, phase 2: the translation read through tap.py's tap, a side of its own)
            let retap = match env("LARP_SAME_RETAPPED").filter(|_| kind == Kind::Mesh) {
                Some(p) => {
                    let l = layout(&read(&format!("{p}.layout"))?)?;
                    if l.slot != TAP {
                        return Err(format!("the retapped translation's tap at slot {}, not {TAP}", l.slot));
                    }
                    let mut form = shader.clone();
                    form.dxil = std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?;
                    let mut rs = Stage::of(&native, &bytes)?;
                    rs.outputs(&native, &bytes, &shader.dxil)?;
                    if let Some(m) = &mut rs.mesh {
                        m.tap_dwords = Some(groups as usize * l.group);
                    }
                    Some((form, rs, l))
                }
                None => None,
            };
            let tap = match kind {
                Kind::Mesh => {
                    let l = layout(&read(&format!("{native_path}.layout"))?)?;
                    if l.slot != TAP {
                        return Err(format!("a tap at slot {}, not {TAP}", l.slot));
                    }
                    if let Some(m) = &mut ns.mesh {
                        m.tap_dwords = Some(groups as usize * l.group);
                    }
                    Some(l)
                }
                _ => None,
            };
            let osg = Container::parse(&shader.dxil).map_err(|e| format!("{e:?}"))?;
            let elements: Vec<(usize, String)> = match osg.part(crate::dxbc::FourCC::OSG1) {
                Some(part) => crate::emit::signature(part.data)
                    .map_err(|e| format!("{e:?}"))?
                    .iter()
                    .enumerate()
                    .map(|(id, e)| (id, output(&e.name, e.index)))
                    .collect(),
                None => Vec::new(),
            };
            // (none left out in silence)
            let room = if kind == Kind::Vertex { RECORD / 4 } else { MESH_OUTPUTS };
            if elements.len() > room {
                return Err(format!("{} outputs, past the {room} the check reads", elements.len()));
            }
            let host = checked_device(warp)?;
            let threads = cs.threads.iter().product::<u32>() as usize;
            let chip = env("LARP_SAME_ORACLE").map(|f| read(&f).and_then(|t| chip_case(&t)));
            let mut pairs: BTreeMap<&str, Pairing> = BTreeMap::new();
            let (mut refused, mut open, mut notes) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
            let (mut racing, mut ran) = (0, 0);
            let mut assumed = BTreeSet::new();
            let mut set_aside = Judged::default();
            // (the views the translation gave in another order on a second run, every seed's: [`ORDER_FREE`])
            let mut moving_all: BTreeSet<u32> = BTreeSet::new();
            step("the software device made");
            // (the reference's time is for all the seeds together)
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(reference_secs.into());
            for seed in from..from + seeds {
                step(&format!("seed {seed}: the reference runs"));
                DEADLINE.set(Some(deadline));
                let referenced = with_reference.then(|| found(&native, &cs, &mut b, &sets, seed, groups, &mut assumed));
                DEADLINE.set(None);
                let (want, held, made_by) = match referenced {
                    Some(Ok((want, held, made_by))) => (Some(want), held, made_by),
                    Some(Err(e)) => {
                        refused.insert(e);
                        (None, contents(&b, seed, &sets), seed)
                    }
                    None => (None, contents(&b, seed, &sets), seed),
                };
                step(&format!("seed {seed}: the reference {}", if want.is_some() { "ran" } else { "did not run" }));
                // (the same inputs under the device's rule for FMad: what of a difference is the device's)
                let device = want.as_ref().and_then(|_| crate::reference::num::fma_twice(|| expected(&native, &cs, &b, &held, &sets, made_by, groups)).ok());
                let said = |e: String| format!("seed {seed}: {e}{}", host.said());
                // (the translation's and the native form's runs: with the captured images in place, as
                // the game had them; the reference keeps its own made-up ones, so its lines are left out)
                let real_run = real_bindings(&b, &held, &reals, &typed);
                let (bt, held) = match &real_run {
                    Some((rb, rh)) => (rb, rh.clone()),
                    None => (&b, held),
                };
                if real_run.is_some() {
                    notes.insert("the reference's lines left out: the translation and the native form ran on the captured images and typed views' formats, the reference on made-up ones".to_owned());
                }
                // (the software device refuses a compute pipeline that keeps the console's wave of
                // 32, its waves being of other lanes (`buffer_tests.rs`): where the reference ran,
                // the translation's side is then left out and the native judged by the reference
                // alone, no tie-break, which is the stricter judge)
                let compute = cs.mesh.is_none() && cs.pixel.is_none();
                let (got_t, tap_t, left) = match dispatched(&host, &shader, &cs, bt, &held, &sets, made_by, groups, Plant::None) {
                    Ok((g, t)) => (g, t, false),
                    Err(e) if warp && compute && want.is_some() && e.starts_with("the pipeline") => {
                        notes.insert(format!(
                            "the translation not run: the software device refused its pipeline ({e}; a console wave of 32 it keeps): the native judged by the reference alone, no tie-break"
                        ));
                        (Vec::new(), Vec::new(), true)
                    }
                    Err(e) => return Err(said(format!("the translation: {e}"))),
                };
                step(&format!("seed {seed}: the translation {}", if left { "left out" } else { "ran" }));
                let (got_n, tap_n) = dispatched(&host, &own, &ns, bt, &held, &sets, made_by, groups, Plant::None).map_err(|e| said(format!("the native form: {e}")))?;
                step(&format!("seed {seed}: the native form ran"));
                // (RECOMP-1, `same_counts`: with the captured images or typed formats in place the reference ran on
                // made-up ones; the translator's tap is cut by the translation's own counts, from its tap.py run)
                let tap_r = match &retap {
                    Some((form, rs, _)) => Some(dispatched(&host, form, rs, bt, &held, &sets, made_by, groups, Plant::None).map_err(|e| said(format!("the translation through tap.py: {e}")))?.1),
                    None => None,
                };
                let counts = match (&real_run, &retap, &tap_r) {
                    (Some(_), Some((_, _, l)), Some(tr)) => super::same_counts::of(tr, l.group, groups),
                    _ => want.as_ref().map(|w| w.counts.clone()).unwrap_or_default(),
                };
                let (t, n) = match (&tap, kind) {
                    (Some(l), _) => (
                        lanes_drawn(&|r, d| tap_t.get(r * RECORD + d).copied().filter(|&x| x != NOTHING), groups, threads, &counts, &elements, true),
                        native_drawn(&tap_n, l, groups, &mut notes),
                    ),
                    (None, Kind::Vertex) => {
                        let has = |d: usize| cs.mesh.as_ref().is_some_and(|m| m.fed.has(d));
                        let of = |tap: &[u32]| vertices(tap.iter().copied().enumerate(), threads, &has, &elements);
                        (of(&tap_t), of(&tap_n))
                    }
                    (None, Kind::Pixel) => (pixels(tap_t.iter().copied().enumerate()), pixels(tap_n.iter().copied().enumerate())),
                    _ => (views(bt, &got_t), views(bt, &got_n)),
                };
                // (`LARP_SAME_RECORDS=<from>-<to>`: the translator's tap's records of group 0, raw)
                if let Some((a, z)) = env("LARP_SAME_RECORDS").and_then(|r| r.split_once('-').and_then(|(a, z)| Some((a.parse::<usize>().ok()?, z.parse::<usize>().ok()?)))) {
                    for r in a..=z.min(threads.saturating_sub(1)) {
                        let d = |i: usize| tap_t.get(r * RECORD + i).map_or("-".to_owned(), |&x| if x == NOTHING { ".".to_owned() } else { format!("{x:x}") });
                        eprintln!("same:   record {r}: pos {} {} {} {} | 60.. {} {} {} {}", d(0), d(1), d(2), d(3), d(60), d(61), d(62), d(63));
                    }
                }
                // (`LARP_SAME_TAP_DUMP=<file>`: the native form's tap, raw little-endian dwords, at
                // `<file>.<seed>`: what a probe put in it, for finding where a native form goes wrong)
                if let Some(to) = env("LARP_SAME_TAP_DUMP") {
                    let raw: Vec<u8> = tap_n.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(format!("{to}.{seed}"), raw).map_err(|e| format!("{to}: {e}"))?;
                }
                traced(|| {
                    let written = |tap: &[u32]| tap.iter().filter(|&&x| x != NOTHING && x != 0).count();
                    let first = tap.as_ref().map(|_| (tap_n.first().copied(), tap_n.get(1).copied()));
                    format!(
                        "seed {seed}: tap dwords written (not 0): translated {} of {}, native {} of {} (group 0 counts {first:x?}); reference counts {:?}; kept: translated {}, native {}",
                        written(&tap_t),
                        tap_t.len(),
                        written(&tap_n),
                        tap_n.len(),
                        want.as_ref().map(|w| w.counts.clone()),
                        t.len(),
                        n.len()
                    )
                });
                // (atomics give places in the order lanes come: an append buffer's counter, a group's
                // slots in shared memory. Where translated and native part in a compute view, the
                // translation runs again on the same inputs; a view it gives otherwise itself is
                // compared as a set of its records ([`ORDER_FREE`]), the other views bit for bit)
                let (mut t_kept, mut n_kept) = (None, None);
                if kind == Kind::Compute && !left && t != n {
                    let parted: BTreeSet<u32> = t.iter().filter(|(k, x)| n.get(*k) != Some(*x)).map(|(k, _)| k.0).collect();
                    match dispatched(&host, &shader, &cs, bt, &held, &sets, made_by, groups, Plant::None) {
                        Err(e) => {
                            notes.insert(format!("the translation's second run: {e}"));
                        }
                        Ok((again, _)) => {
                            step(&format!("seed {seed}: the translation ran again"));
                            let t2 = views(bt, &again);
                            let moving: BTreeSet<u32> = t.iter().filter(|(k, x)| t2.get(*k) != Some(*x)).map(|(k, _)| k.0).collect();
                            let alike: Vec<u32> = parted.iter().copied().filter(|&v| !moving.contains(&v) && as_sets(bt, &t, v) == as_sets(bt, &n, v)).collect();
                            if !alike.is_empty() {
                                notes.insert(format!(
                                    "view(s) {alike:?}: translated and native part in order alone (as sets of records the same), but the translation gave its order twice: left DIFFERENT"
                                ));
                            }
                            if !moving.is_empty() {
                                notes.insert(format!(
                                    "view(s) {moving:?}: the translation gives them in another order on a second run on the same inputs (atomics): compared as sets of records ({ORDER_FREE})"
                                ));
                                moving_all.extend(moving.iter().copied());
                                let set = |v: &Values| moving.iter().flat_map(|&k| as_sets(bt, v, k)).collect::<Values>();
                                pairs.entry(ORDER_FREE).or_default().pair(kind, ["translated", "native"], &set(&t), &set(&n), &[], close);
                                let keep = |v: &Values| v.iter().filter(|(k, _)| !moving.contains(&k.0)).map(|(k, &x)| (k.clone(), x)).collect::<Values>();
                                t_kept = Some(keep(&t));
                                n_kept = Some(keep(&n));
                            }
                        }
                    }
                }
                if !left {
                    pairs.entry("translated : native").or_default().pair(kind, ["translated", "native"], t_kept.as_ref().unwrap_or(&t), n_kept.as_ref().unwrap_or(&n), &[], close);
                }
                let retapped = match &retap {
                    Some((_, _, l)) => {
                        let tap_r = tap_r.as_deref().unwrap_or_default();
                        let mut own_notes = BTreeSet::new();
                        let r = native_drawn(&tap_r, l, groups, &mut own_notes);
                        notes.extend(own_notes.into_iter().map(|n| format!("the translation through tap.py: {}", n.replace("the native form", "it"))));
                        step(&format!("seed {seed}: the translation through tap.py ran"));
                        pairs.entry(RETAPPED_NATIVE).or_default().pair(kind, [RETAPPED, "native"], &r, &n, &[], close);
                        pairs.entry(TAPS).or_default().pair(kind, ["translator's tap", "tap.py's"], &t, &r, &[], close);
                        Some(r)
                    }
                    None => None,
                };
                if let Some(want) = want.as_ref().filter(|_| real_run.is_none()) {
                    let (r, moved, spread) = reference_side(kind, want, &b, groups, threads, &elements);
                    racing += moved;
                    ran += 1;
                    open.extend(want.open.iter().copied());
                    pairs.entry("reference : native").or_default().pair(kind, ["reference", "native"], &r, &n, &spread, close);
                    if !left {
                        pairs.entry("reference : translated").or_default().pair(kind, ["reference", "translated"], &r, &t, &spread, close);
                    }
                    if let Some(rt) = &retapped {
                        pairs.entry(REFERENCE_RETAPPED).or_default().pair(kind, ["reference", RETAPPED], &r, rt, &spread, close);
                    }
                    let d = device.as_ref().map(|w| reference_side(kind, w, &b, groups, threads, &elements).0);
                    if let Some(d) = &d {
                        pairs.entry("device reference : native").or_default().pair(kind, ["device reference", "native"], d, &n, &[], close);
                        if !left {
                            pairs.entry(DEVICE_TRANSLATED).or_default().pair(kind, ["device reference", "translated"], d, &t, &[], close);
                        }
                        if let Some(rt) = &retapped {
                            pairs.entry(DEVICE_RETAPPED).or_default().pair(kind, ["device reference", RETAPPED], d, rt, &[], close);
                        }
                    }
                    // (the tie-break reads the translation as the native is read, through tap.py, where it could)
                    let (jr, jn, j) = judged(&r, if left { &r } else { retapped.as_ref().unwrap_or(&t) }, &n, d.as_ref());
                    pairs.entry(JUDGED).or_default().pair(kind, ["reference", "native"], &jr, &jn, &spread, close);
                    set_aside.shared += j.shared;
                    set_aside.shared_ulp = set_aside.shared_ulp.max(j.shared_ulp);
                    set_aside.fixed += j.fixed;
                    set_aside.device += j.device;
                }
                // (a chip case is one set of inputs: the first seed's, as the case was made from it)
                if let (Some(Ok((case, counts))), true, Kind::Mesh) = (&chip, seed == from, kind) {
                    let c = lanes_drawn(&|r, d| case.get(r * CHIP_RECORD + d).copied().filter(|&x| d < CHIP_RECORD && x != NOTHING), groups, threads, counts, &elements, true);
                    pairs.entry("chip : native").or_default().pair(kind, ["chip", "native"], &c, &n, &[], close);
                }
            }
            // (the proof on the card, AUTOREWRITE 21 Dec: the dispatch's own groups as the capture has
            // them, translated and native on every one; and the game's own output after the dispatch,
            // what the translation wrote in the game, against both)
            if kind == Kind::Compute && !warp && number("LARP_SAME_GRID", 1) == 1 {
                match captured_draw.as_ref().and_then(|d| d.groups.map(|g| (d, g))) {
                    None => {
                        notes.insert("the dispatch's own groups: not in the capture (the groups run are 0..N along x alone)".to_owned());
                    }
                    Some((d, dims)) => {
                        let total: u64 = dims.iter().map(|&n| u64::from(n)).product();
                        let parts = super::group_base(&shader).is_some() && super::group_base(&own).is_some();
                        if total == 0 || total > GRID_CAP || dims[1] > super::PART || dims[2] > super::PART || (dims[0] > super::PART && !parts) {
                            notes.insert(format!("the dispatch's own groups {dims:?}: not run (none, past {GRID_CAP}, or more in a dimension than the host runs and no group base)"));
                        } else {
                            step(&format!("the dispatch's own groups {dims:?}"));
                            let held = contents(&b, from, &sets);
                            let real_run = real_bindings(&b, &held, &reals, &typed);
                            let (bt, held) = match &real_run {
                                Some((rb, rh)) => (rb, rh.clone()),
                                None => (&b, held),
                            };
                            GRID.set(Some(dims));
                            let t = dispatched(&host, &shader, &cs, bt, &held, &sets, from, groups, Plant::None);
                            let n = dispatched(&host, &own, &ns, bt, &held, &sets, from, groups, Plant::None);
                            // (more groups than the seeds' runs: a view may take its order from them only here, and
                            // the game's order is another run's, so the translation always runs again)
                            let mut moving_all = moving_all.clone();
                            if let Ok((gt, _)) = &t
                                && let Ok((again, _)) = dispatched(&host, &shader, &cs, bt, &held, &sets, from, groups, Plant::None)
                            {
                                let (one, two) = (views(bt, gt), views(bt, &again));
                                moving_all.extend(one.iter().filter(|(k, x)| two.get(*k) != Some(*x)).map(|(k, _)| k.0));
                            }
                            GRID.set(None);
                            match (t, n) {
                                (Ok((gt, _)), Ok((gn, _))) => {
                                    // (views the translation gave in another order on a second run: as
                                    // sets of records here too, [`ORDER_FREE`])
                                    let ordered = |v: Values| -> Values {
                                        if moving_all.is_empty() {
                                            return v;
                                        }
                                        let mut out: Values = v.iter().filter(|(k, _)| !moving_all.contains(&k.0)).map(|(k, &x)| (k.clone(), x)).collect();
                                        out.extend(moving_all.iter().flat_map(|&k| as_sets(bt, &v, k)));
                                        out
                                    };
                                    if !moving_all.is_empty() {
                                        notes.insert(format!("the dispatch's own groups: view(s) {moving_all:?} compared as sets of records against each other and the game's (their order is the card's)"));
                                    }
                                    let (t_all, n_all) = (own_values(bt, views(bt, &gt)), own_values(bt, views(bt, &gn)));
                                    let (t, n) = (ordered(t_all.clone()), ordered(n_all.clone()));
                                    pairs.entry(ALL_GROUPS).or_default().pair(kind, ["translated", "native"], &t, &n, &[], close);
                                    let params: Vec<(RootType, u8, u8, u32)> = super::same_sizes::once(native.layout.iter().map(|p| (p.root, p.slot, p.user_data, p.sgprs)));
                                    let places = view_addresses(d, &params, cs.user);
                                    let mut game = game_views(d, bt, &places);
                                    game.retain(|k, _| t_all.contains_key(k));
                                    // (what the proof does not see is said, and tools/same/proof.py takes
                                    // the program for unproven)
                                    for line in unseen(d, bt, &places, &game) {
                                        println!("same: {name}: the capture: {line}");
                                    }
                                    for v in bt.views.iter().filter(|v| matches!(v.shape, Shape::Image(_)) && reals.iter().any(|r| r.0 == v.place)) {
                                        println!("same: {name}: the capture: {:?}: its texels do not fit the view the program reads: made up in the replay", v.place);
                                    }
                                    // (a record in which the dispatch changed nothing agrees with a program that
                                    // stores nothing: the translation then runs on the written views' bytes turned
                                    // over, and what it stores there must be the game's)
                                    let changed = altered(&game, &held, bt);
                                    if !game.is_empty() {
                                        notes.insert(format!("the game's record: the dispatch changed {changed} of its {} compared values", game.len()));
                                    }
                                    if !game.is_empty() && changed == 0 {
                                        let turned: Vec<Vec<u32>> = held.iter().zip(&bt.views).map(|(h, v)| if v.written { h.iter().map(|w| !w).collect() } else { h.clone() }).collect();
                                        GRID.set(Some(dims));
                                        let again = dispatched(&host, &shader, &cs, bt, &turned, &sets, from, groups, Plant::None);
                                        GRID.set(None);
                                        let (stored, its) = match &again {
                                            Ok((g, _)) => {
                                                let v: Values = own_values(bt, views(bt, g)).into_iter().filter(|(k, _)| game.contains_key(k)).collect();
                                                let stored: Values = v.into_iter().filter(|(k, x)| before_of(&turned, bt, k) != Some(*x)).collect();
                                                (stored.len(), stored.iter().filter(|(k, x)| game.get(*k) == Some(*x)).count())
                                            }
                                            Err(_) => (0, 0),
                                        };
                                        notes.insert(format!("the game's record: on its written views turned over the replay stores {stored} values, {its} of them the game's"));
                                        if its == 0 {
                                            println!("same: {name}: the capture: the game's record shows no output (its dispatch changed nothing, and the replay stores none of its values)");
                                        }
                                    }
                                    if game.is_empty() {
                                        notes.insert("the game's output: no after records in the written views (a capture without copies after the dispatch)".to_owned());
                                    } else {
                                        // (sets of the same dwords: the game's record may have fewer than the view)
                                        let only = |side: &Values| -> Values { ordered(side.iter().filter(|(k, _)| game.contains_key(*k)).map(|(k, v)| (k.clone(), *v)).collect()) };
                                        let (of_t, of_n) = (only(&t_all), only(&n_all));
                                        let game = ordered(game.clone());
                                        pairs.entry(GAME_TRANSLATED).or_default().pair(kind, ["game", "translated"], &game, &of_t, &[], close);
                                        pairs.entry(GAME_NATIVE).or_default().pair(kind, ["game", "native"], &game, &of_n, &[], close);
                                    }
                                }
                                (Err(e), _) | (_, Err(e)) => {
                                    notes.insert(format!("the dispatch's own groups: not run ({e})"));
                                }
                            }
                        }
                    }
                }
            }
            // (RECOMP-1, TRAIN 21 Dec 20:36: a graphics program on a captured draw, which of the inputs it reads
            // are made up by the replay ([`same_inputs`]; `LARP_SAME_INPUT_PROBE=1`): the line bulk-same reads)
            if kind != Kind::Compute && captured_draw.is_some() && number("LARP_SAME_INPUT_PROBE", 0) == 1 && !late() {
                let labels: Vec<String> = b.views.iter().map(|v| format!("{:?} {}", v.place, if v.shape.image() { "image" } else { "buffer" })).collect();
                let run = |held: &[Vec<u32>], seed: u32| dispatched(&host, &shader, &cs, &b, held, &sets, seed, groups, Plant::None);
                // (a root view has no size and the capture a window of it: held longer here, made up past the window)
                let reach = (number("LARP_SAME_ROOT_MB", super::same_sizes::ROOT_REACH_MB) as usize) << 20;
                let sizes = super::same_sizes::reaching(&b.views, reach);
                let mut probed = same_inputs::probe(&labels, &contents(&b, from, &sets), &contents(&b, from + 1, &sets), from, from + 1, kind == Kind::Pixel, run);
                // (a view the replay holds shorter than the draw's buffer: a read past it gives 0 on every
                // seed, which the probe cannot tell from a read of nothing: not probed, said)
                if let Some(d) = &captured_draw {
                    let params: Vec<(RootType, u8, u8, u32)> = super::same_sizes::once(native.layout.iter().map(|p| (p.root, p.slot, p.user_data, p.sgprs)));
                    let lens = view_addresses(d, &params, cs.user);
                    probed.failed.extend(same_inputs::short(&labels, &b.views.iter().map(|v| if matches!(v.place, Place::Root(_)) { Some(u64::from(super::same_sizes::ROOT_REACH_MB) << 20) } else { lens.iter().find(|l| l.0 == v.place).map(|l| l.2) }).collect::<Vec<_>>(), &b.views.iter().map(|v| super::same_sizes::of(v.place) as u64).collect::<Vec<_>>()));
                }
                super::same_sizes::set(sizes);
                eprintln!("{}", probed.line(&name));
                step("the made-up inputs probed");
            }
            let mut out = String::new();
            let _ = writeln!(
                out,
                "same: {name} against {} ({kind:?}, seeds {from}..{}, {groups} groups, inputs {inputs}{}, translated and native on {})",
                Path::new(container).file_name().unwrap_or_default().to_string_lossy(),
                from + seeds - 1,
                if edge { ", edge values in the floats" } else { "" },
                if warp { "the software device" } else { "the card" },
            );
            let order = [
                JUDGED,
                "chip : native",
                "reference : native",
                "device reference : native",
                "translated : native",
                ORDER_FREE,
                ALL_GROUPS,
                GAME_TRANSLATED,
                GAME_NATIVE,
                "reference : translated",
                DEVICE_TRANSLATED,
                RETAPPED_NATIVE,
                REFERENCE_RETAPPED,
                DEVICE_RETAPPED,
                TAPS,
            ];
            for p in order {
                let line = match (pairs.get(p), p) {
                    (Some(t), JUDGED) => format!("{}{}", t.verdict(), set_aside.said()),
                    (Some(t), _) => t.verdict(),
                    (None, "chip : native") => match &chip {
                        Some(Err(e)) => format!("NOT RUN: the case: {e}"),
                        _ => "no case of this program (the oracle's 6,074 cases are single instructions and short kernels)".to_owned(),
                    },
                    // (the sides of `--retap` are said only when it was asked)
                    (None, RETAPPED_NATIVE | REFERENCE_RETAPPED | DEVICE_RETAPPED | TAPS | ORDER_FREE | ALL_GROUPS | GAME_TRANSLATED | GAME_NATIVE) => continue,
                    (None, "device reference : native" | DEVICE_TRANSLATED) if ran > 0 => "NOT RUN: the reference under the device's rule refused".to_owned(),
                    (None, _) if !with_reference => "NOT RUN (LARP_SAME_REFERENCE=0)".to_owned(),
                    (None, _) => format!("NOT RUN: the reference refuses every seed: {}", refused.iter().cloned().collect::<Vec<_>>().join(" | ")),
                };
                let _ = writeln!(out, "  {p:<26} {line}");
                if let Some(t) = pairs.get(p).filter(|t| t.word() == "DIFFERENT") {
                    t.more.iter().skip(1).for_each(|m| {
                        let _ = writeln!(out, "      {m}");
                    });
                }
            }
            for line in fault(&pairs) {
                let _ = writeln!(out, "  {line}");
            }
            if ran < seeds && ran > 0 {
                let _ = writeln!(out, "  the reference ran {ran} of {seeds} seeds; refused: {}", refused.iter().cloned().collect::<Vec<_>>().join(" | "));
            }
            if racing > 0 {
                let _ = writeln!(out, "  {racing} places the order of the reference's groups and lanes moves: left out");
            }
            if !open.is_empty() {
                let _ = writeln!(out, "  the reference leans on open rules: {}", open.iter().copied().collect::<Vec<_>>().join("; "));
            }
            for n in &notes {
                let _ = writeln!(out, "  note: {n}");
            }
            print!("{out}");
            let decisive = ["chip : native", JUDGED, "translated : native"]
                .into_iter()
                .find(|p| pairs.get(p).is_some_and(|t| t.ran && t.word() != "NOTHING"))
                .unwrap_or("translated : native");
            let t = pairs.get(decisive).cloned().unwrap_or_default();
            let more = if decisive == JUDGED { set_aside.said() } else { String::new() };
            Ok(format!("SAME-RESULT\t{name}\t{}\t{}\t{decisive}\t{}{more}", t.word(), t.ulp, t.verdict().replace(['\n', '\t'], " ")))
        })
    }

    #[test]
    fn the_native_is_judged_by_the_reference_with_the_translation_as_tie_break() {
        let k = |n: u32| (0, n, 0, "SV_POSITION0".to_owned(), 0);
        let f = |x: f32| x.to_bits();
        let r: Values = [(k(0), f(1.0)), (k(1), f(2.0)), (k(2), f(3.0))].into();
        // place 1: both forms round the same other way; place 2: the translation is wrong, the native right
        let t: Values = [(k(0), f(1.0)), (k(1), f(2.0) + 9), (k(2), 0x12)].into();
        let n: Values = [(k(0), f(1.0)), (k(1), f(2.0) + 9), (k(2), f(3.0))].into();
        let (jr, jn, j) = judged(&r, &t, &n, None);
        assert_eq!((j.shared, j.shared_ulp, j.fixed), (1, 9, 1));
        let mut p = Pairing::default();
        p.pair(Kind::Mesh, ["reference", "native"], &jr, &jn, &[], CLOSE_ULP);
        assert_eq!((p.word(), p.compared), ("SAME", 2));
        // the native's own difference stays one
        let wrong: Values = [(k(0), f(1.5)), (k(1), f(2.0) + 9), (k(2), f(3.0))].into();
        let (jr, jn, _) = judged(&r, &t, &wrong, None);
        // a place the device's rule explains is the device's
        let d: Values = [(k(0), f(1.5))].into();
        let (_, _, jd) = judged(&r, &t, &wrong, Some(&d));
        assert_eq!(jd.device, 1);
        let mut p = Pairing::default();
        p.pair(Kind::Mesh, ["reference", "native"], &jr, &jn, &[], CLOSE_ULP);
        assert_eq!(p.word(), "DIFFERENT");
        assert!(j.said().contains("1 places differ from the reference as the translation does") && j.said().contains("1 places where the native is the reference's"));
    }

    #[test]
    fn a_translation_apart_from_the_reference_is_said_with_whose_fault_it_is() {
        let k = |n: u32| (0, n, 0, "SV_POSITION0".to_owned(), 0);
        let r: Values = [(k(0), 1.0f32.to_bits()), (k(1), 2.0f32.to_bits())].into();
        let rounded: Values = [(k(0), 1.0f32.to_bits()), (k(1), 2.0f32.to_bits() + 900)].into();
        let wrong: Values = [(k(0), 1.0f32.to_bits()), (k(1), 0x12)].into();
        let paired = |a: &Values, b: &Values| {
            let mut p = Pairing::default();
            p.pair(Kind::Mesh, ["a", "b"], a, b, &[], CLOSE_ULP);
            p
        };
        let said = |pairs: &BTreeMap<&str, Pairing>| fault(pairs).iter().map(|l| l.split(':').next().unwrap_or_default().to_owned()).collect::<Vec<_>>();
        let mut pairs: BTreeMap<&str, Pairing> = BTreeMap::new();
        pairs.insert("reference : translated", paired(&r, &r));
        assert!(fault(&pairs).is_empty(), "the same: no line");
        pairs.insert("reference : translated", paired(&r, &wrong));
        assert_eq!(said(&pairs), ["TRANSLATOR FAULT (read through the translator's own test tap; `--retap` reads it through tap.py too)"]);
        // the device's rounding: the reference under the device's rule has the translation's values
        pairs.insert("reference : translated", paired(&r, &rounded));
        pairs.insert(DEVICE_TRANSLATED, paired(&rounded, &rounded));
        assert_eq!(said(&pairs), ["no translator fault"]);
        // --retap: tap.py reads the device's rounding alone, the translator's tap a wrong vertex
        pairs.insert("reference : translated", paired(&r, &wrong));
        pairs.insert(DEVICE_TRANSLATED, paired(&rounded, &wrong));
        pairs.insert(REFERENCE_RETAPPED, paired(&r, &rounded));
        pairs.insert(DEVICE_RETAPPED, paired(&rounded, &rounded));
        pairs.insert(TAPS, paired(&wrong, &rounded));
        assert_eq!(said(&pairs), ["no translator fault", "TAP FAULT, not the translation's"]);
        // and a translation wrong through both taps, past the device's rounding
        pairs.insert(REFERENCE_RETAPPED, paired(&r, &wrong));
        pairs.insert(DEVICE_RETAPPED, paired(&rounded, &wrong));
        pairs.insert(TAPS, paired(&wrong, &wrong));
        assert_eq!(said(&pairs), ["TRANSLATOR FAULT (read through tap.py, past the device's rounding)"]);
    }

    #[test]
    fn floats_count_places_across_zero_and_whole_numbers_do_not() {
        assert_eq!(ulps(1.0f32.to_bits(), 1.0f32.to_bits() + 3), Some(3));
        assert_eq!(ulps(0, 0x8000_0000), Some(1), "the two zeros are one place apart");
        assert_eq!(ulps(f32::MIN_POSITIVE.to_bits(), (-f32::MIN_POSITIVE).to_bits()), Some(2 * 0x0080_0000 + 1));
        assert_eq!(ulps(3, 4), None, "small whole numbers are no floats here");
        assert_eq!(ulps(0x7F80_0000, 0x7F7F_FFFF), None, "an infinity is no place away");
    }

    #[test]
    fn edge_values_go_into_the_read_views_floats_alone() {
        let view = |written| View { place: Place::Root(0), shape: Shape::Raw, written };
        let b = Bindings { views: vec![view(false), view(true)], tables: Vec::new() };
        let floats: Vec<u32> = (0..30).map(|i| (1.5f32 + i as f32).to_bits()).chain([7, 1.0f32.to_bits()]).collect();
        let mut all = vec![floats.clone(), floats.clone()];
        edged(&mut all, &b, &[]);
        assert_eq!(all[1], floats, "a written view keeps what it holds");
        let changed: Vec<usize> = (0..floats.len()).filter(|&i| all[0][i] != floats[i]).collect();
        assert_eq!(changed, (0..30).step_by(3).collect::<Vec<_>>());
        assert_eq!(&all[0][30..], &[7, 1.0f32.to_bits()], "whole numbers stay");
        assert!(EDGES.iter().all(|e| all[0].contains(e)), "every edge value is used");
    }

    /// A group of 4 threads: three vertices, a triangle, a triangle of two corners alike, one with
    /// a corner past the count, and a null one; the same on the native tap (the last culled).
    fn one_group() -> (BTreeMap<usize, u32>, Vec<u32>, Layout) {
        let mut lanes = BTreeMap::new();
        for v in 0..4usize {
            for j in 0..4 {
                lanes.insert(v * RECORD + j, (v as f32 + j as f32 / 8.0).to_bits());
            }
        }
        for (t, c) in [(0usize, [0u32, 1, 2]), (1, [1, 1, 2]), (2, [0, 1, 3])] {
            for (k, x) in c.into_iter().enumerate() {
                // (the edge flags, which the hardware does not read as a corner)
                lanes.insert(t * RECORD + 61 + k, x | 0x200);
            }
        }
        let l = layout("same-tap 2 slot 527 vertices 4 primitives 4 group 1044\nvertex 0 SV_Position 0 3 1 4\nprimitive 0 SV_CullPrimitive 0 30 1 1\n").unwrap();
        let mut tap = vec![NOTHING; l.group];
        tap[0] = 3;
        tap[1] = 4;
        for v in 0..4 {
            for j in 0..4 {
                tap[HEADER + v * VERTEX_DWORDS + j] = (v as f32 + j as f32 / 8.0).to_bits();
            }
        }
        let prim = |p: usize| HEADER + 4 * VERTEX_DWORDS + p * PRIMITIVE_DWORDS;
        for (p, c, cull) in [(0usize, [0u32, 1, 2], 0u32), (1, [1, 1, 2], 0), (2, [0, 1, 3], 0), (3, [0, 1, 2], 1)] {
            tap[prim(p)] = cull;
            tap[prim(p) + VERTEX_DWORDS..prim(p) + VERTEX_DWORDS + 3].copy_from_slice(&c);
        }
        (lanes, tap, l)
    }

    #[test]
    fn the_lanes_records_and_the_native_tap_draw_the_same_triangles() {
        let (lanes, tap, l) = one_group();
        let counts = BTreeMap::from([(0, (3, 4))]);
        let elements = vec![(0, output("SV_Position", 0))];
        let r = lanes_drawn(&|r, d| lanes.get(&(r * RECORD + d)).copied(), 1, 4, &counts, &elements, false);
        let mut notes = BTreeSet::new();
        let n = native_drawn(&tap, &l, 1, &mut notes);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(r.keys().map(|k| (k.1, k.2)).collect::<BTreeSet<_>>(), BTreeSet::from([(0, 0), (0, 1), (0, 2)]), "one triangle drawn");
        assert_eq!(r.len(), 12);
        assert_eq!(r, n);
        let mut t = Pairing::default();
        t.pair(Kind::Mesh, ["reference", "native"], &r, &n, &[], CLOSE_ULP);
        assert_eq!((t.word(), t.compared), ("SAME", 12));
        // (a corner moved by a place, and one far off: the second decides)
        let mut near = n.clone();
        *near.get_mut(&(0, 0, 1, "SV_POSITION0".to_owned(), 2)).unwrap() += 1;
        let mut t = Pairing::default();
        t.pair(Kind::Mesh, ["reference", "native"], &r, &near, &[], CLOSE_ULP);
        assert_eq!(t.word(), "WITHIN");
        assert!(t.verdict().starts_with("SAME WITHIN 1 ULP: 1 of 12 values (SV_POSITION0.z 1)"), "{}", t.verdict());
        *near.get_mut(&(0, 0, 2, "SV_POSITION0".to_owned(), 0)).unwrap() = 9.0f32.to_bits();
        let mut t = Pairing::default();
        t.pair(Kind::Mesh, ["reference", "native"], &r, &near, &[], CLOSE_ULP);
        assert_eq!(t.word(), "DIFFERENT");
        assert!(t.first.starts_with("group 0 triangle 0 corner 2 SV_POSITION0.x: reference 40000000 = 2, native 41100000 = 9"), "{}", t.first);
    }

    #[test]
    fn an_output_past_the_fifteenth_is_read_on_both_sides() {
        let (mut lanes, mut tap, mut l) = one_group();
        // (the native tap is linear; a lane's record has the primitive's dwords in between)
        for v in 0..4usize {
            for j in 0..2 {
                lanes.insert(v * RECORD + placed(15 * 4) + j, (v * 10 + j) as u32);
                tap[HEADER + v * VERTEX_DWORDS + 15 * 4 + j] = (v * 10 + j) as u32;
            }
        }
        l.vertex.push((15, output("TEXCOORD", 7), 0, 1));
        assert_eq!((placed(59), placed(60), placed(MESH_OUTPUTS * 4 - 1)), (59, 64, RECORD - 1));
        let elements = vec![(0, output("SV_Position", 0)), (15, output("TEXCOORD", 7))];
        let r = lanes_drawn(&|r, d| lanes.get(&(r * RECORD + d)).copied(), 1, 4, &BTreeMap::from([(0, (3, 4))]), &elements, false);
        let n = native_drawn(&tap, &l, 1, &mut BTreeSet::new());
        assert_eq!((r.len(), &r), (3 * 6, &n));
        // must fail: that output alone, one place off
        tap[HEADER + VERTEX_DWORDS + 15 * 4 + 1] += 1;
        let n = native_drawn(&tap, &l, 1, &mut BTreeSet::new());
        let mut t = Pairing::default();
        t.pair(Kind::Mesh, ["reference", "native"], &r, &n, &[], CLOSE_ULP);
        assert_eq!((t.word(), t.differ), ("DIFFERENT", 1));
    }

    #[test]
    fn a_triangle_drawn_on_one_side_alone_is_a_difference() {
        let (lanes, mut tap, l) = one_group();
        // the native form culls its first triangle
        tap[HEADER + 4 * VERTEX_DWORDS] = 1;
        let elements = vec![(0, output("SV_Position", 0))];
        let r = lanes_drawn(&|r, d| lanes.get(&(r * RECORD + d)).copied(), 1, 4, &BTreeMap::from([(0, (3, 4))]), &elements, false);
        let n = native_drawn(&tap, &l, 1, &mut BTreeSet::new());
        assert!(n.is_empty());
        let mut t = Pairing::default();
        t.pair(Kind::Mesh, ["reference", "native"], &r, &n, &[], CLOSE_ULP);
        assert_eq!((t.word(), t.only), ("DIFFERENT", [12, 0]));
        assert!(t.first.contains("native draws or keeps nothing there"), "{}", t.first);
    }

    #[test]
    fn the_translations_tap_numbers_its_primitives_and_counts_bound_them() {
        let (mut lanes, ..) = one_group();
        lanes.insert(60, 5);
        let elements = vec![(0, output("SV_Position", 0))];
        let r = |counts: &BTreeMap<u32, (u32, u32)>| lanes_drawn(&|r, d| lanes.get(&(r * RECORD + d)).copied(), 1, 4, counts, &elements, true);
        assert_eq!(r(&BTreeMap::new()).keys().map(|k| k.1).collect::<BTreeSet<_>>(), BTreeSet::from([5]));
        assert!(r(&BTreeMap::from([(0, (3, 5))])).is_empty(), "primitive 5 is past a count of 5");
    }

    #[test]
    fn a_tap_layout_reads_back_and_a_wrong_one_is_refused() {
        let l = layout("same-tap 2 slot 527 vertices 128 primitives 128 group 33284\nvertex 0 SV_Position 0 3 1 4\n").unwrap();
        assert_eq!((l.slot, l.vertices, l.primitives, l.group), (527, 128, 128, 33284));
        assert_eq!(l.vertex, vec![(0, "SV_POSITION0".to_owned(), 3, 1)]);
        assert!(layout("same-tap 2 slot 527 vertices 128 primitives 128 group 33285\n").is_err());
        assert!(layout("same-tap 1 slot 527 vertices 128 primitives 128 group 33284\n").is_err());
    }

    #[test]
    fn a_chip_case_reads_as_the_lanes_records() {
        let text = "name whole db875f50\nout 0x1000 0100000002000000\nout 0x1008 03000000\ncounts 0 3 1\nmem 0x2000 ff\n";
        let (tap, counts) = chip_case(text).unwrap();
        assert_eq!(tap, vec![1, 2, 3]);
        assert_eq!(counts, BTreeMap::from([(0, (3, 1))]));
        assert!(chip_case("name x\n").is_err());
    }

    #[test]
    fn a_captured_draw_gives_its_values_to_the_views_it_names() {
        let mut d = Draw::default();
        // user data from s8: 0 the table, 1-2 a root view's address, 3 a constant
        d.sgprs = vec![(8, 0x10_0000, "table".to_owned()), (9, 0x5000, "lo".to_owned()), (10, 0x1, "hi".to_owned()), (11, 42, "c".to_owned())];
        d.areas.push(crate::profile::Area { at: 0x8000, bytes: (0u32..64).flat_map(u32::to_le_bytes).collect(), what: "a view".to_owned() });
        d.areas.push(crate::profile::Area { at: 0x1_0000_5000, bytes: 7u32.to_le_bytes().repeat(8), what: "a root view".to_owned() });
        d.views.push(crate::profile::View { at: 0x10_0020, kind: ViewKind::Buffer { address: 0x8010, len: 32, stride: 0, format: 0 }, what: String::new() });
        d.views.push(crate::profile::View { at: 0x10_0040, kind: ViewKind::Texture { id: 1, format: 0, size: [4, 4, 1], mips: 1, dim: 1 }, what: String::new() });
        let params = [(RootType::Table, 1, 0, 1), (RootType::Descriptor, 2, 1, 2), (RootType::Constants, 3, 3, 1)];
        let (sets, most, notes) = captured(&d, &params, 8);
        let got: Vec<(Place, bool, Vec<u32>)> = sets
            .iter()
            .filter_map(|s| match &s.what {
                What::Values(v) => Some((s.place, s.constant, v.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(got, vec![(Place::Table(1, 8), false, (4..12).collect()), (Place::Root(2), false, vec![7; 8]), (Place::Root(3), true, vec![42])]);
        assert_eq!(most, MADE_BYTES);
        assert!(notes.iter().any(|n| n.contains("a texture, its texels made up")), "{notes:?}");
    }

    #[test]
    fn a_change_of_the_game_that_no_view_compares_is_said() {
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let area = |v: &[u32]| crate::profile::Area { at: 0x8000, bytes: words(v), what: String::new() };
        let mut d = Draw { areas: vec![area(&[1, 2, 3, 4])], afters: vec![area(&[1, 9, 3, 8])], ..Draw::default() };
        let b = Bindings { views: vec![View { place: Place::Heap(2), shape: Shape::Raw, written: true }], tables: Vec::new() };
        let places = [(Place::Heap(2), 0x8000, 16)];
        let all = game_views(&d, &b, &places);
        assert!(unseen(&d, &b, &places, &all).is_empty());
        // (the last dword not compared, then none: unchanged dwords are never missed)
        let some: Values = all.into_iter().filter(|(k, _)| k.1 < 3).collect();
        assert!(unseen(&d, &b, &places, &some)[0].contains("changed 1 dwords"));
        assert!(unseen(&d, &b, &places, &Values::new())[0].contains("changed 2 dwords"));

        // A 3D image the reference never came to: its one view is taken in, as 3D and written.
        d = Draw { sgprs: vec![(8, 0x20_0000, String::new())], ..Draw::default() };
        d.views.push(crate::profile::View { at: 0x20_0060, kind: ViewKind::Texture { id: 7, format: 61, size: [3, 2, 2], mips: 1, dim: 2 }, what: String::new() });
        for (after, bytes) in [(false, vec![0u8; 12]), (true, (0..12).collect())] {
            d.texels.push(crate::profile::Texels { view: 0x20_0060, after, level: 0, slice: 0, slices: 1, size: [3, 2, 2], format: 61, texel: 1, bytes, what: String::new() });
        }
        assert!(unseen(&d, &b, &places, &Values::new())[0].contains("image of view 200060"));
        let (reals, said) = real_images(&d, &[(RootType::ResourceHeap, 0, 0, 1)], 8);
        assert!(said.is_empty() && reals.len() == 1, "{said:?}");
        // (a second written view of the image is the same image, a read one its own copy)
        let n = reals[0].1;
        let view = |k, written| View { place: Place::Heap(k), shape: Shape::Real(n), written };
        let two = Bindings { views: vec![view(3, true), view(4, false), view(5, true)], tables: Vec::new() };
        assert_eq!([0, 1, 2].map(|k| super::one_image(&two, k)), [None, None, Some(0)]);
        for views in [vec![], vec![View { place: Place::Heap(3), shape: Shape::Image(1), written: false }]] {
            let held = vec![vec![0; 4]; views.len()];
            let (rb, rh) = real_bindings(&Bindings { views, tables: Vec::new() }, &held, &reals, &[]).unwrap();
            assert_eq!((rb.views.len(), rb.views[0].written, rb.views[0].shape.dim(), rb.views[0].shape.size()), (1, true, 2, [3, 2, 2]));
            assert_eq!(rh[0].len(), 256);
            // (each row's three bytes, though a row ends inside a dword)
            let game = game_views(&d, &rb, &[]);
            assert_eq!(game.values().copied().collect::<Vec<_>>(), vec![0x02_0100, 0x05_0403, 0x08_0706, 0x0B_0A09]);
            assert!(unseen(&d, &rb, &[], &game).is_empty());
            // (its texels were 0 before: every dword of four rows changed; none against its own output)
            assert_eq!(altered(&game, &rh, &rb), 4);
            let after = vec![real(reals[0].1, |r| laid(Shape::Real(reals[0].1), r.after.as_ref().unwrap()))];
            assert_eq!(altered(&game, &after, &rb), 0);
        }
    }

    #[test]
    fn a_record_one_set_lacks_is_the_one_difference() {
        let b = Bindings { views: vec![View { place: Place::Heap(2), shape: Shape::Structured(8), written: true }], tables: Vec::new() };
        let of = |v: &[u32]| as_sets(&b, &v.iter().enumerate().map(|(i, &x)| ((0, i as u32, 0, String::new(), 0), x)).collect(), 0);
        let all = of(&[1, 2, 3, 4, 5, 6, 1, 2]);
        assert_eq!(all.len(), 8, "both of the alike");
        assert_eq!(all, of(&[5, 6, 1, 2, 1, 2, 3, 4]), "in any order");
        // must fail: sorted and held place by place, every record after the missing one differed
        let fewer = of(&[3, 4, 5, 6, 1, 2]);
        assert_eq!((fewer.len(), all.iter().filter(|(k, x)| fewer.get(*k) != Some(*x)).count()), (6, 2));
        assert_ne!(all, of(&[1, 2, 3, 4, 5, 6, 2, 1]), "a record's own dwords have their places");
    }

    #[test]
    fn a_captured_image_has_its_blocks_and_levels() {
        // A BC1 image of 16 x 8, three levels in the view and two in the capture.
        let mut d = Draw { sgprs: vec![(8, 0x20_0000, String::new())], ..Draw::default() };
        d.views.push(crate::profile::View { at: 0x20_0060, kind: ViewKind::Texture { id: 7, format: 71, size: [16, 8, 1], mips: 3, dim: 1 }, what: String::new() });
        for (level, size, n) in [(0, [16, 8, 1], 64u8), (1, [8, 4, 1], 16)] {
            d.texels.push(crate::profile::Texels { view: 0x20_0060, after: false, level, slice: 0, slices: 1, size, format: 71, texel: 0, bytes: (0..n).collect(), what: String::new() });
        }
        let (reals, said) = real_images(&d, &[(RootType::ResourceHeap, 0, 0, 1)], 8);
        assert!(reals.len() == 1 && said.len() == 1 && said[0].contains("2 of its 3 levels"), "{said:?}");
        let s = Shape::Real(reals[0].1);
        assert_eq!((s.levels(), s.pitch(), s.level_rows(0), s.level_at(1), s.level_bytes(1), s.kept()), (2, 256, 2, 512, 256, 768));
        let whole = super::laid_whole(reals[0].1);
        // (row 0 of blocks, row 1, level 1)
        assert_eq!([0, 64, 128].map(|i| whole[i]), [0x0302_0100, 0x2322_2120, 0x0302_0100]);
        // must fail without the block rows: the level's bytes are not its texels times a texel's
        d.texels[0].bytes.pop();
        assert!(real_images(&d, &[(RootType::ResourceHeap, 0, 0, 1)], 8).0.is_empty());
        assert_eq!([(39, 41), (39, 21), (53, 56), (28, 29)].map(|(t, s)| super::typed_as(t, s)), [41, 41, 56, 28]);
    }

    #[test]
    fn a_captured_heap_buffer_of_stride_0_takes_the_shape_its_reader_finds() {
        let mut d = Draw::default();
        // user data from s8: the heap's address; entries 32 bytes apart
        d.sgprs = vec![(8, 0x20_0000, "heap".to_owned())];
        d.areas.push(crate::profile::Area { at: 0x8000, bytes: (0u32..64).flat_map(u32::to_le_bytes).collect(), what: "a list".to_owned() });
        d.views.push(crate::profile::View { at: 0x20_0040, kind: ViewKind::Buffer { address: 0x8000, len: 64, stride: 0, format: 0 }, what: String::new() });
        d.views.push(crate::profile::View { at: 0x20_0060, kind: ViewKind::Buffer { address: 0x8000, len: 64, stride: 16, format: 0 }, what: String::new() });
        let (sets, ..) = captured(&d, &[(RootType::ResourceHeap, 0, 0, 1)], 8);
        let shapes: Vec<(Place, Shape)> = sets
            .iter()
            .filter_map(|s| match s.what {
                What::View(shape, _) => Some((s.place, shape)),
                _ => None,
            })
            .collect();
        // (stride 0: no shape given, the instruction finds it; a stride: its records)
        assert_eq!(shapes, vec![(Place::Heap(3), Shape::Structured(16))]);
        let valued: Vec<Place> = sets.iter().filter(|s| matches!(s.what, What::Values(_))).map(|s| s.place).collect();
        assert_eq!(valued, vec![Place::Heap(2), Place::Heap(3)]);
    }
}
