//! A native replacement against the translation it replaces, on the device: both run
//! with the translation's interface (one root signature, `Host::compute_pipeline`), on
//! one set of synthetic views made from a list of the program's table entries, and
//! every byte of every view the program writes is compared, except the texels where
//! runs of the translation itself differ (its own races, counted and printed). A planted replacement (one
//! constant changed) must differ: the positive control that the comparison sees the
//! outputs. The program's container and the files are the title's and ours, outside
//! the tree, so the test is ignored and named by the environment:
//!
//! - `LARP_EQUIV_CONTAINER`: the console container (`<hash>.compute.cdxil`);
//! - `LARP_EQUIV_VIEWS`: its table entries, a line each: `<user-data dword> <byte in the
//!   table> <kind as dxc -dumpbin prints the handle>` (from the translation's
//!   disassembly; every heap handle of the program traces to one);
//! - `LARP_EQUIV_REPLACEMENT`: the replacement's container (compiled as the build does);
//! - `LARP_EQUIV_PLANTED`: a replacement that must give other bytes;
//! - `LARP_EQUIV_PREPASS`, `LARP_EQUIV_PLANTED_PREPASS`: a constant-bank native's prepass (DC-NATIVE-3;
//!   run before every dispatch of the replacement) and its must-fail form; `LARP_EQUIV_KONST_DWORD`
//!   (default 6) the user-data dword of the constants' slot;
//! - `LARP_EQUIV_REPS` (default 64): dispatches per timed batch (5 batches; 256 for DC-NATIVE-3);
//! - `LARP_EQUIV_GROUPS` (default 16): groups dispatched;
//! - `LARP_EQUIV_RUNS` (default 4): runs of the translation that find its own races;
//! - `LARP_EQUIV_ULP` (default 0): last places a float may differ by (counted; see the test);
//! - `LARP_EQUIV_FILL` (default `1`): the float views' range ([`fill_range`]);
//! - `LARP_EQUIV_SCENE` (default 1): the traced scene's size ([`scene_vertices`]);
//! - `LARP_EQUIV_APART`: a scene whose boxes do not overlap ([`apart`]);
//! - `LARP_EQUIV_TWICE`: a scene that holds every triangle twice (hits at one distance, [`scene_vertices`]);
//! - `LARP_EQUIV_KEEP`: a folder for the bytes of the exact test's differing views;
//! - `LARP_EQUIV_TRANSLATION`: an edited translation that stands in for the program's own (finding which of
//!   the two sides is at fault);
//! - `LARP_EQUIV_ONLY`: the one structure that is not empty ([`only`]);
//! - `LARP_EQUIV_TIME_ONLY`: the translation's time alone (choosing inputs for timing);
//! - `LARP_EQUIV_DUMP`: also write the translation's container there (the form a launch
//!   makes, with the heap's null slot and title limit set; `larp translate` sets neither),
//!   which is what a replacement is written from (`equiv_dump_translation` does only that).
//!
//! `cargo test -p larp-shader --lib equiv -- --ignored --nocapture`.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::HostShader;
use super::by_hash::Rule;
use super::host::Host;
use super::sites;
use crate::native::RootType;

pub(super) mod against_reference;
mod screen;

/// The view heap's size and title limit the replacements are compiled for
/// (`shaders/replace/view_heap_layout.hlsli`).
pub(super) const HEAP: u32 = 1_000_000;
pub(super) const TITLE_LIMIT: u32 = HEAP - 1 - 1 - (1 << 17) - (1 << 18);
/// The first heap slot of the entries' views; slot 0 is a raw view of zeros.
const FIRST: u32 = 16;
/// Where each table's list starts in `t252`, in dwords.
const LIST: [u32; 2] = [0, 512];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Raw,
    Typed,
    Tex1,
    Tex2,
    /// A 2-D texture of another size than all the others (`Texture2D<4xF32>:16x64`): for a program that
    /// reads the size of a texture it picks by a number.
    Tex2Tall,
    Tex2U,
    Tex2Arr,
    Tex3,
    Tex3U,
    Rw2,
    Rw3,
    /// The kinds only [`exact_replacements_on_the_device`] lists.
    TypedU,
    Cube,
    RwTyped,
    RwRaw,
    /// One 32-bit integer a texel (image atomics).
    Rw2One,
    /// Integer texels the program writes.
    Rw2U,
    /// A typed buffer of integers the program writes.
    RwTypedU,
}

impl Kind {
    fn parse(s: &str) -> Option<Kind> {
        Some(match s {
            "ByteAddressBuffer" => Kind::Raw,
            "TypedBuffer<4xF32>" => Kind::Typed,
            "Texture1D<4xF32>" => Kind::Tex1,
            "Texture2D<4xF32>" => Kind::Tex2,
            "Texture2D<4xF32>:16x64" => Kind::Tex2Tall,
            "Texture2D<4xU32>" => Kind::Tex2U,
            "Texture2DArray<4xF32>" => Kind::Tex2Arr,
            "Texture3D<4xF32>" => Kind::Tex3,
            "Texture3D<4xU32>" => Kind::Tex3U,
            "RWTexture2D<4xF32>" => Kind::Rw2,
            "RWTexture3D<4xF32>" => Kind::Rw3,
            "TypedBuffer<U32>" | "TypedBuffer<4xU32>" => Kind::TypedU,
            "TextureCube<4xF32>" => Kind::Cube,
            "RWTypedBuffer<4xF32>" | "RWTypedBuffer<F32>" => Kind::RwTyped,
            "RWTypedBuffer<4xU32>" | "RWTypedBuffer<U32>" => Kind::RwTypedU,
            "RWByteAddressBuffer" => Kind::RwRaw,
            "RWTexture2D<U32>" => Kind::Rw2One,
            "RWTexture2D<4xU32>" => Kind::Rw2U,
            _ => return None,
        })
    }
    fn written(self) -> bool {
        matches!(self, Kind::Rw2 | Kind::Rw3 | Kind::RwTyped | Kind::RwRaw | Kind::Rw2One | Kind::Rw2U | Kind::RwTypedU)
    }
    fn format(self) -> DXGI_FORMAT {
        match self {
            Kind::Tex2U | Kind::Tex3U | Kind::TypedU | Kind::Rw2U | Kind::RwTypedU => DXGI_FORMAT_R32G32B32A32_UINT,
            Kind::Rw2One => DXGI_FORMAT_R32_UINT,
            _ => DXGI_FORMAT_R32G32B32A32_FLOAT,
        }
    }
    /// Width, height, depth or layers.
    fn size(self) -> (u32, u32, u32) {
        if screen::on() && matches!(self, Kind::Tex2 | Kind::Tex2U | Kind::Rw2 | Kind::Rw2One | Kind::Rw2U) {
            return (screen::SIDE, screen::SIDE, 1);
        }
        match self {
            Kind::Tex1 => (64, 1, 1),
            Kind::Tex2 | Kind::Tex2U | Kind::Rw2 | Kind::Rw2One | Kind::Rw2U => (64, 32, 1),
            Kind::Tex2Tall => (16, 64, 1),
            Kind::Cube => (16, 16, 6),
            Kind::Tex2Arr => (32, 32, 4),
            Kind::Tex3 | Kind::Tex3U => (16, 16, 16),
            Kind::Rw3 => (32, 16, 72),
            Kind::Raw | Kind::Typed | Kind::TypedU | Kind::RwTyped | Kind::RwTypedU | Kind::RwRaw => (4096, 1, 1),
        }
    }
    /// Dwords a texel (a raw view counts as one of four).
    fn dwords(self) -> usize {
        if self == Kind::Rw2One { 1 } else { 4 }
    }
    /// The bytes compared as one: a texel, or a dword of a raw view.
    fn unit(self) -> usize {
        if matches!(self, Kind::RwRaw | Kind::Rw2One) { 4 } else { 16 }
    }
    fn layered(self) -> bool {
        matches!(self, Kind::Tex2Arr | Kind::Cube)
    }
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    table: usize,
    byte: u32,
    kind: Kind,
    /// Byte places of a raw view held at 0 (`zero=<byte>,...` on its line; at most 4).
    zero: [u32; 4],
    /// Byte places the program reads as integers (`int=<byte>,...`; `int=*`: all).
    ints: &'static [u32],
    /// Added to those integers (`add=256`).
    add: u32,
    /// Byte places that hold a size, a whole float from 16 to 1039 (`big=<byte>,...`).
    big: &'static [u32],
    /// Byte places that hold 0xFFFF, what the title gives a walk's pass limit (`cap=<byte>,...`).
    cap: &'static [u32],
    /// Every dword is a packed word: these bits set, only those kept (`bits=<set>/<kept>`, hexadecimal).
    bits: Option<(u32, u32)>,
    /// Byte places that hold a given float (`set=<byte>:<float>,...`), so that a program's rays meet
    /// what they march through and its loops run as in the game.
    set: &'static [(u32, f32)],
    /// These byte places hold these words (`at=<byte>:<hexadecimal>,...`): what a case must have to reach the rays.
    at: &'static [(u32, u32)],
    /// Element n holds the tile (n % 4, n / 4 % 2) as x | y << 8 with these bits set (`grid=<set>`, hexadecimal): the
    /// 64 x 32 targets in tiles of 16 pixels, each once.
    grid: Option<u32>,
    /// A list of dword pairs: pair n's second dword holds the tile (n % 8, n / 8 % 4) as x | y << 11 with these bits
    /// set, its first the other word (`pairs=<set>/<first>`, hexadecimal): the 64 x 32 targets in tiles of 8 pixels.
    pairs: Option<(u32, u32)>,
    /// The same with one dword an element (`words=<set>`).
    words: Option<u32>,
    /// The material records of 116 bytes by which a ray program tests a cut-out triangle (`cut=half`: the scene's
    /// second geometry is cut out; `cut=all`: both), in [`against_reference`]'s scene.
    cut: Option<bool>,
}

/// `int=tiles`: element n holds the tile (n % 8, n / 8 % 8) as x | y << 8, each group its own.
const TILES: u32 = u32::MAX - 1;
/// `int=keys`: element n holds a word whose two high bytes no other of 256 neighbours has (a sort whose
/// words with one byte alike may take their places in any order then has one result).
const KEYS: u32 = u32::MAX - 2;

/// What [`exact_replacements_on_the_device`] varies between its cases; all zero for the other tests.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Vary {
    seed: u32,
    /// Every 16th float dword is one of [`SPECIAL`].
    edge: bool,
    /// Floats in [-4, 4), not [0, 1).
    wide: bool,
    /// The dispatch's y and z groups (0: 1).
    y: u32,
    /// The translation walks the title's own nodes ([`title_scene`]) and the replacement queries the
    /// host's structure of the same triangles, all of them opaque (what a cut-out triangle does is
    /// read from the title's materials, which only [`Vary::leaves`] makes).
    walk: bool,
    /// Half of the triangles are cut out by an alpha texture ([`leaf_word`]).
    leaves: Option<Leaves>,
}

/// The cut-outs of a case.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Leaves {
    /// Rejects after which the title takes a candidate without a test.
    budget: u32,
    /// Which tree the triangles hang in, the host's and the title's: the same triangles, instances and
    /// indices, met in another order.
    tree: u32,
    /// One record's reject spends the whole budget (the title's class 3).
    three: bool,
    /// The pixels' words let the title cut the budget of the path 0 to one reject (bit 27).
    cut: bool,
    /// Both geometries are cut out, not the second alone.
    both: bool,
    /// The textures have one level (the CPU's model of the title's samples takes no more).
    flat: bool,
}

thread_local! {
    static VARY: std::cell::Cell<Vary> = const { std::cell::Cell::new(Vary { seed: 0, edge: false, wide: false, y: 0, walk: false, leaves: None }) };
}

/// The inputs at the limits: zeros of both signs, denormals, infinities, NaN, the largest and
/// smallest normal numbers, the ends of the unorm range.
const SPECIAL: [u32; 16] = [
    0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
    0x0080_0000, 0x3F80_0000, 0xBF80_0000, 0x3F7F_FFFF, 0x7F80_0001,
];

fn entries(text: &str) -> Vec<Entry> {
    let mut v = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut f = line.split_whitespace();
        let (Some(ud), Some(byte), Some(kind)) = (f.next(), f.next(), f.next()) else { panic!("bad line {line:?}") };
        let mut zero = [u32::MAX; 4];
        let mut ints: &'static [u32] = &[];
        let mut add = 0;
        let mut big: &'static [u32] = &[];
        let mut cap: &'static [u32] = &[];
        let mut bits = None;
        let mut set: &'static [(u32, f32)] = &[];
        let mut at: &'static [(u32, u32)] = &[];
        let mut grid = None;
        let mut pairs = None;
        let mut words = None;
        let mut cut = None;
        for field in f {
            let list = |v: &str| v.split(',').filter(|b| !b.is_empty()).map(|b| b.parse().expect("byte")).collect::<Vec<u32>>();
            match field.split_once('=') {
                Some(("zero", v)) => {
                    for (k, b) in list(v).into_iter().enumerate() {
                        zero[k] = b;
                    }
                }
                Some(("int", "*")) => ints = &[u32::MAX],
                Some(("int", "tiles")) => ints = &[TILES],
                Some(("int", "keys")) => ints = &[KEYS],
                Some(("big", v)) => big = list(v).leak(),
                Some(("cap", v)) => cap = list(v).leak(),
                Some(("grid", v)) => grid = Some(u32::from_str_radix(v, 16).expect("hexadecimal")),
                Some(("pairs", v)) => {
                    let (set, first) = v.split_once('/').expect("set/first");
                    let hex = |s: &str| u32::from_str_radix(s, 16).expect("hexadecimal");
                    pairs = Some((hex(set), hex(first)));
                }
                Some(("words", v)) => words = Some(u32::from_str_radix(v, 16).expect("hexadecimal")),
                Some(("at", v)) => {
                    let one = |p: &str| {
                        let (b, w) = p.split_once(':').expect("byte:word");
                        (b.parse().expect("byte"), u32::from_str_radix(w, 16).expect("hexadecimal"))
                    };
                    at = v.split(',').map(one).collect::<Vec<_>>().leak();
                }
                Some(("bits", v)) => {
                    let (set, kept) = v.split_once('/').expect("set/kept");
                    let hex = |s: &str| u32::from_str_radix(s, 16).expect("hexadecimal");
                    bits = Some((hex(set), hex(kept)));
                }
                Some(("set", v)) => {
                    let one = |p: &str| p.split_once(':').and_then(|(b, x)| Some((b.parse().ok()?, x.parse().ok()?)));
                    set = v.split(',').map(|p| one(p).expect("set=<byte>:<float>")).collect::<Vec<_>>().leak();
                }
                Some(("cut", "half")) => cut = Some(false),
                Some(("cut", "all")) => cut = Some(true),
                Some(("add", v)) => add = v.parse().expect("add"),
                Some(("int", v)) => ints = list(v).leak(),
                _ => panic!("bad field {field:?}"),
            }
        }
        let table = match ud {
            "4" => 0,
            "5" => 1,
            other => panic!("user-data dword {other}: tables 4 and 5 only"),
        };
        let kind = Kind::parse(kind).unwrap_or_else(|| panic!("kind {kind:?}"));
        v.push(Entry { table, byte: byte.parse().expect("byte"), kind, zero, ints, add, big, cap, bits, at, grid, pairs, words, set, cut });
    }
    v
}

/// The synthetic dwords of entry `e`, element `i`: floats in [0, 1) for float views,
/// small integers for integer ones, 0 at a raw view's `zero` places, and for the tile
/// list (table 1 +32) a tile word a group (x and y in the low two bytes of a normal float),
/// so no two groups write one texel; groups whose tile is off the targets compute and
/// store nothing that lands.
fn word(e: &Entry, n: usize, i: usize) -> u32 {
    if let Some(&(_, x)) = e.set.iter().find(|s| s.0 == 4 * i as u32) {
        return x.to_bits();
    }
    let vary = VARY.get();
    if let Some(&(_, w)) = e.at.iter().find(|a| a.0 == 4 * i as u32) {
        return w;
    }
    if let Some(w) = e.cut.filter(|_| vary.leaves.is_some()).and_then(|_| cut_word(i)) {
        return w;
    }
    if let Some(set) = e.grid {
        let n = i as u32 / 4;
        return n % 4 | (n / 4 % 2) << 8 | set;
    }
    let tile = |n: u32, set: u32| n % 8 | (n / 8 % 4) << 11 | set;
    if let Some((set, first)) = e.pairs {
        return if i % 2 == 1 { tile(i as u32 / 2, set) } else { first };
    }
    if let Some(set) = e.words {
        return tile(i as u32, set);
    }
    let mut x = (n as u32).wrapping_mul(0x9E37_79B9) ^ (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x2545_F491;
    x ^= vary.seed.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    if let Some(w) = vary.leaves.filter(|l| !l.flat).and_then(|l| leaf_word(l, e, i, x)) {
        return w;
    }
    match e.kind {
        Kind::Typed if e.table == 1 && e.byte == 32 => {
            // Element k (its .x, dword 4k) is tile (2k mod 256, 2 (2k div 256)): no two
            // tiles side by side, so the targets of a third of the resolution (cells of
            // 3 x 3 pixels) never take one cell from two groups.
            let k = i as u32 / 4;
            0x3F80_0000 | ((2 * k >> 8) * 2 & 0xFF) << 8 | (2 * k & 0xFF)
        }
        Kind::Raw if e.zero.contains(&(4 * i as u32)) => 0,
        _ if e.cap.contains(&(4 * i as u32)) => 0xFFFF,
        _ if e.bits.is_some() => e.bits.map_or(0, |(set, kept)| x & kept | set),
        // (an integer texture with an `int` field takes that field's values, below)
        Kind::Tex2U | Kind::Tex3U if e.ints.is_empty() => x & 0xFF,
        // (the exact test) counts and indices: small, often the first ones.
        Kind::Rw2One => 0,
        Kind::Rw2U | Kind::RwTypedU => x & 0xFF,
        _ if e.big.contains(&(4 * i as u32)) => ((16 + (x >> 22)) as f32).to_bits(),
        _ if e.ints.first() == Some(&TILES) => {
            let n = (i / 4) as u32;
            n % 8 | (n / 8 % 8) << 8
        }
        _ if e.ints.first() == Some(&KEYS) => {
            let n = (i / 4) as u32 + vary.seed;
            (n.wrapping_mul(167) & 255) << 24 | (n.wrapping_mul(59) & 255) << 16 | x & 0xFFFF
        }
        _ if e.ints.first() == Some(&u32::MAX) || e.ints.contains(&(4 * i as u32)) => {
            e.add + if x >> 29 == 0 { x & 1 } else { x & 0x3F }
        }
        Kind::TypedU => x & 0x003F_003F,
        _ if vary.edge && x >> 28 == 0 => SPECIAL[(x >> 20 & 15) as usize],
        _ if vary.wide => ((f32::from_bits(0x3F80_0000 | x >> 9) - 1.5) * 8.0).to_bits(),
        _ => {
            let (scale, signed) = fill_range();
            let u = f32::from_bits(0x3F80_0000 | x >> 9) - 1.0;
            ((if signed { 2.0 * u - 1.0 } else { u }) * scale).to_bits()
        }
    }
}

/// The heap slots of the cut-outs' index buffer, UV buffers (floats; signed 16-bit) and textures.
const LEAF_INDICES: u32 = 0x8000;
const LEAF_UVS: u32 = LEAF_INDICES + 1;
const LEAF_TEXTURES: u32 = LEAF_INDICES + 4;
const LEAF_TEXELS: u32 = 512;
/// The dwords of a material record (116 bytes), two records an instance.
const LEAF_RECORD: usize = 29;

/// What the reflection traces (6d7fe7745ab9c6d8 and its five relatives) need to meet cut-out triangles, in place of
/// the synthetic dword `x`: a material record for every geometry of every instance, with its buffers, texture, UV
/// transform and threshold; the constants that turn the alpha test on and give its budget; a pixel of its own for
/// every lane; pixel words that ask for a ray.
fn leaf_word(l: Leaves, e: &Entry, i: usize, x: u32) -> Option<u32> {
    let n = (i / 4) as u32;
    Some(match (e.table, e.byte, e.kind) {
        (0, 576, Kind::Raw) => {
            let record = (i / LEAF_RECORD) as u32;
            let instance = record / 2;
            match i % LEAF_RECORD {
                // (class 3: a reject spends the whole budget, the test reads level 3)
                0 if l.three && instance == 3 => 3,
                0 => 0,
                // (corners 0 and 2 change places)
                1 => (instance & 1) << 6,
                3 => LEAF_INDICES,
                // (one for all of a case: the title's bodies read the UVs through the buffer of the wave's first lane
                // (6d7fe774 0x1768, 0x5B30: no loop over the lanes' own), the replacements through the lane's)
                // (`LARP_CUT_UVS=1`: each instance its own, so that the lanes of a wave meet both: for the programs
                // whose bodies loop over the lanes' buffers, 08e50a38 and 0fa0a1fc)
                4 if env("LARP_CUT_UVS").is_some() => LEAF_UVS + (instance >> 1 & 1),
                4 => LEAF_UVS + (VARY.get().seed & 1),
                13 => LEAF_TEXTURES + (instance >> 2 & 1),
                17 => 0.9f32.to_bits(),
                18 => 1.15f32.to_bits(),
                19 => 0.13f32.to_bits(),
                20 => 0.27f32.to_bits(),
                21 => 0.5f32.to_bits(),
                _ => return None,
            }
        }
        (0, 4128, Kind::Raw) => match 4 * i {
            // (the width of each path's picture, by which a ray's record is found: a pixel of its own for every lane)
            0 | 16 | 32 => 64f32.to_bits(),
            // (the title's limit of passes)
            428 => 0xFFFF,
            // (on for every path; near and far budget the same, to 1.0)
            616 => 0x7FFF_FFFF,
            708 | 712 | 716 => l.budget | l.budget << 8 | 0x3C00 << 16,
            // (the cone's growth of each path)
            172 => 0.0005f32.to_bits(),
            368 => 0.002f32.to_bits(),
            632 => 0.004f32.to_bits(),
            _ => return None,
        },
        // A group's tile of 8 x 4 pixels, or its first place in the list of pixels, and that list.
        (1, 32, Kind::Typed) => (n % 8 * 8) | (n / 8 % 8 * 4) << 16,
        (1, 64, Kind::Typed) => 32 * n,
        (1, 96, Kind::Typed) => n % 64 | (n / 64 % 32) << 16,
        // A pixel that asks for a ray: bit 31, not 29; bit 28 and its normal as they come.
        (1, 608 | 640, Kind::Rw2U) => x & 0x10FF_FFFF | 0x8000_0000 | u32::from(l.cut) << 27,
        _ => return None,
    })
}

/// Dword `i` of a view of material records (`cut=`): no two geometries of an instance, nor two neighbouring instances,
/// with one set of buffers, so that the lanes of a wave meet index buffers of another base and UV buffers of another
/// format, stride and base side by side. The second alpha test (bit 18 of the first dword, where a program has it) is
/// on for two instances of three.
fn cut_word(i: usize) -> Option<u32> {
    let record = (i / LEAF_RECORD) as u32;
    let (instance, geometry) = (record / 2, record & 1);
    Some(match i % LEAF_RECORD {
        0 => u32::from(instance % 3 != 0) << 18,
        1 => (instance & 1) << 6,
        3 => [LEAF_INDICES, LEAF_INDICES + 3][(instance >> 1 & 1 ^ geometry) as usize],
        4 => LEAF_UVS + (instance & 1 ^ geometry),
        13 => LEAF_TEXTURES + (instance >> 2 & 1),
        14 => 0,
        17 => 0.9f32.to_bits(),
        18 => 1.15f32.to_bits(),
        19 => 0.13f32.to_bits(),
        20 => 0.27f32.to_bits(),
        21 => 0.5f32.to_bits(),
        _ => return None,
    })
}

/// The cut-outs' index buffer in the title's packed form (the candidate bodies' reads): clusters of 32 triangles
/// with 7-bit local indices, a word a triangle behind them, and 16-bit indices behind those. Triangle `t` of either
/// geometry has the corners 3t, 3t + 1, 3t + 2, its UVs stored in another order.
/// `spare`: clusters that no triangle is in, which move all that lies behind the clusters.
fn leaf_indices(spare: u32) -> Vec<u32> {
    const CLUSTERS: u32 = SCENE_TRIANGLES / 2 / 32;
    let triangles = SCENE_TRIANGLES / 2;
    let mut words = vec![CLUSTERS + spare, triangles, 0];
    for c in 0..CLUSTERS + spare {
        words.extend([0, 96 * c, 0, 0]);
    }
    words.extend((0..triangles).map(|t| {
        let k = 3 * (t % 32);
        k | (k + 1) << 7 | (k + 2) << 14 | (t / 32) << 21
    }));
    let corner = |v: u32| (v * 5 + 7) % (3 * triangles);
    words.extend((0..3 * triangles / 2).map(|p| corner(2 * p) | corner(2 * p + 1) << 16));
    words
}

/// A UV buffer, as floats or as signed 16-bit numbers of a scale: no two corners alike, no symmetry.
fn leaf_uvs(floats: bool, seed: u32) -> Vec<u32> {
    const AT: u32 = 128;
    let stride = if floats { 8 } else { 4 };
    let mut words = vec![0; AT as usize / 4];
    words[3] = (if floats { 2 } else { 1 }) | (stride / 4) << 5 | (AT / 4) << 9;
    // (the second stream: the same numbers from another one on, so another base, and the stride of the first)
    words[4] = (if floats { 2 } else { 1 }) | (stride / 4) << 5 | ((AT + 24 * stride) / 4) << 9;
    words[31] = 1.75f32.to_bits();
    for v in 0..3 * SCENE_TRIANGLES / 2 + 24 {
        let mut x = v.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B) ^ 0x1EAF_0000;
        x ^= x >> 15;
        x = x.wrapping_mul(0x2C1B_3C6D);
        x ^= x >> 12;
        x = x.wrapping_mul(0x297A_2D39);
        x ^= x >> 15;
        if floats {
            let unit = |b: u32| (f32::from_bits(0x3F80_0000 | (b & 0xFFFF) << 7) - 1.5) * 3.0;
            words.extend([unit(x).to_bits(), unit(x >> 16).to_bits()]);
        } else {
            words.push(x);
        }
    }
    words
}

/// Level `level` of a cut-outs' texture: holes of 16, 8, 4, ... texels, other ones at every level, about half of them.
fn leaf_texels(level: u32, seed: u32) -> Vec<u32> {
    let n = LEAF_TEXELS >> level;
    let cell = (16u32 >> level).max(1);
    // (with one level the cut is in every channel: the bodies test different ones)
    let clear = if VARY.get().leaves.is_some_and(|l| l.flat) { 0 } else { 0x00FF_FFFF };
    (0..n * n)
        .map(|i| {
            let (u, v) = (i % n / cell, i / n / cell);
            let mut x = (u | v << 10 | level << 20).wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0xC2B2_AE35);
            x ^= x >> 15;
            x = x.wrapping_mul(0x2C1B_3C6D);
            x ^= x >> 13;
            if x >> 8 & 1 == 0 { clear } else { 0xFFFF_FFFF }
        })
        .collect()
}

/// The cut-outs' buffers by their heap slots.
fn leaf_buffers(seed: u32) -> [(u32, Vec<u32>); 4] {
    [
        (LEAF_INDICES, leaf_indices(0)),
        (LEAF_INDICES + 3, leaf_indices(1)),
        (LEAF_UVS, leaf_uvs(true, seed)),
        (LEAF_UVS + 1, leaf_uvs(false, seed)),
    ]
}

/// Puts the cut-outs' buffers and textures at their heap slots.
fn leaf_views(
    device: &ID3D12Device,
    cl: &ID3D12GraphicsCommandList,
    at: &dyn Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE,
    keep: &mut Vec<ID3D12Resource>,
) -> Result<(), String> {
    let seed = VARY.get().seed;
    for (slot, words) in leaf_buffers(seed) {
        let r = upload(device, &words);
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: words.len() as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        // SAFETY: a live buffer of that many dwords; a slot of the caller's heap.
        unsafe { device.CreateShaderResourceView(&r, Some(&desc), at(slot)) };
        keep.push(r);
    }
    let levels = if VARY.get().leaves.is_some_and(|l| l.flat) { 1 } else { LEAF_TEXELS.ilog2() + 1 };
    for k in 0..2 {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(LEAF_TEXELS),
            Height: LEAF_TEXELS,
            DepthOrArraySize: 1,
            MipLevels: levels as u16,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions; the copies' sources and targets live in `keep` until the list has run.
        unsafe {
            device
                .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
                .map_err(|e| e.to_string())?;
            let tex = made.ok_or("a cut-outs' texture")?;
            for level in 0..levels {
                let n = LEAF_TEXELS >> level;
                let pitch = (4 * n).next_multiple_of(256);
                let texels = leaf_texels(level, seed + 100 * k);
                let mut rows = vec![0u32; (pitch / 4 * n) as usize];
                for y in 0..n as usize {
                    let (row, n) = (y * pitch as usize / 4, n as usize);
                    rows[row..row + n].copy_from_slice(&texels[y * n..(y + 1) * n]);
                }
                let up = upload(device, &rows);
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&up),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: n, Height: n, Depth: 1, RowPitch: pitch },
                        },
                    },
                };
                let target = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
                };
                cl.CopyTextureRegion(&target, 0, 0, 0, &source, None);
                keep.push(up);
            }
            cl.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: levels, ..Default::default() } },
            };
            device.CreateShaderResourceView(&tex, Some(&view), at(LEAF_TEXTURES + k));
            keep.push(tex);
        }
    }
    Ok(())
}

/// `LARP_EQUIV_FILL`: the float views' values, `[s]<scale>` (default `1`: [0, 1); `s2`:
/// [-2, 2)). Equivalence holds on any; timing depends on how far the inputs take the
/// program's loops.
fn fill_range() -> (f32, bool) {
    static F: std::sync::OnceLock<(f32, bool)> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        let v = env("LARP_EQUIV_FILL").unwrap_or_default();
        let (signed, rest) = v.strip_prefix('s').map_or((false, v.as_str()), |r| (true, r));
        (rest.parse().unwrap_or(1.0), signed)
    })
}

struct Run {
    /// Each written view's bytes, by entry.
    outputs: Vec<(usize, Vec<u8>)>,
    /// Microseconds a dispatch, over `reps` dispatches between two timestamps.
    us: f64,
    /// The same for every turn of [`run_made`].
    all: Vec<f64>,
    /// The first dwords of the root view u252, where the program has it: a replacement's own counts.
    counts: [u32; 4],
}

/// The root view of a replacement's counts.
const SLOT_COUNTS: u8 = 252;

fn run(host: &Host, shader: &HostShader, list: &[Entry], groups: u32, reps: u32) -> Result<Run, String> {
    run_with(host, shader, None, list, groups, reps)
}

/// DC-NATIVE-3: a constant-bank native's dispatch-uniform values, `KONST_BYTES` at most, written by its
/// one-thread prepass through a raw view in `KONST_UAV` and read by the program through a constant view
/// of the same bytes in `KONST_CBV`; the user-data dword `konst_dword()` names the slot each reads
/// (larp-gpu native.rs `konst_region`, draw.rs `native_konst_record`: the game's order).
const KONST_BYTES: u32 = 4096;
const KONST_UAV: u32 = 8;
const KONST_CBV: u32 = 9;
/// The first heap slot of the title memory copies' views ([`super::shader::SLOT_MEMORY`]).
const MEMORY: u32 = 10;
/// The title address of [`title_scene`]'s structure.
const TITLE_SCENE: u32 = 0x1234_0000;
const SCENE_TRIANGLES: u32 = 256;
/// The root UAV of the hit triangles' positions (`crate::rt::SLOT_POOL` of larp-gpu) and where the
/// scene's copy begins in it.
const SLOT_POSITIONS: u8 = 254;
const POSITIONS_AT: u32 = 64;

/// The positions' pool with the one copy of the scene's bottom level (`shaders/replace/README.md`, "The
/// hit triangle's positions"): its two geometries of half the triangles each.
fn scene_positions(vertices: &[u32]) -> Vec<u32> {
    let mut words = vec![0; POSITIONS_AT as usize / 4];
    words.extend([2, 0, SCENE_TRIANGLES / 2, SCENE_TRIANGLES]);
    words.extend(vertices);
    words
}

/// `LARP_EQUIV_KONST_DWORD` (default 6): the user-data dword of the constants' slot.
fn konst_dword() -> usize {
    env("LARP_EQUIV_KONST_DWORD").map_or(6, |d| d.parse().expect("konst dword"))
}

/// [`run`], with a prepass (compiled with the program's root signature) dispatched as one group before
/// every dispatch of the program, as the game does: prepass writes the region, a transition makes it
/// constant-buffer readable, the program reads it, a transition returns it.
fn run_with(host: &Host, shader: &HostShader, prepass: Option<&[u8]>, list: &[Entry], groups: u32, reps: u32) -> Result<Run, String> {
    let (root, pso) = host.compute_pipeline(shader)?;
    let pre = prepass.map(|d| host.compute_pipeline_with(&root, d)).transpose()?;
    run_made(host, &[(shader, &root, &pso)], pre, list, groups, reps)
}

/// A barrier on every unordered access.
fn all_written() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

/// A program as [`run_made`] takes it: its translation, root signature and pipeline.
type Made<'a> = (&'a HostShader, &'a ID3D12RootSignature, &'a ID3D12PipelineState);

/// [`run_with`] with the pipelines already made. Several of them run one after the other on the same resources, each
/// `reps` times between timestamps of its own ([`Run::all`]).
fn run_made(host: &Host, turns: &[Made], pre: Option<ID3D12PipelineState>, list: &[Entry], groups: u32, reps: u32) -> Result<Run, String> {
    let device = &host.device;
    let e = |e: windows::core::Error| e.to_string();
    // SAFETY: D3D12 calls on live objects with valid descriptions; every resource outlives
    // the list's execution, which is waited for.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .map_err(e)?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
        let cl: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(e)?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let at = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot as usize * step };
        let mut keep: Vec<ID3D12Resource> = Vec::new();
        let raw_srv = |n: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        // Slot 0, the null slot and the heap view: raw views of zeros.
        let zeros = buffer(device, 1 << 23, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
        for slot in [0, HEAP - 1, TITLE_LIMIT + 1] {
            device.CreateShaderResourceView(&zeros, Some(&raw_srv(1 << 21)), at(slot));
        }
        // The entries' views.
        let mut list_words = vec![0u32; 1024];
        let mut written: Vec<(usize, ID3D12Resource)> = Vec::new();
        for (n, en) in list.iter().enumerate() {
            let slot = FIRST + n as u32;
            list_words[(LIST[en.table] + en.byte / 32) as usize] = slot;
            let (w, h, d) = en.kind.size();
            let texels = (w * h * d) as usize;
            let data = screen::words(en, n, texels * en.kind.dwords());
            match en.kind {
                Kind::Raw => {
                    let r = upload(device, &data);
                    device.CreateShaderResourceView(&r, Some(&raw_srv(data.len() as u32)), at(slot));
                    keep.push(r);
                }
                Kind::RwTyped | Kind::RwTypedU | Kind::RwRaw => {
                    let up = upload(device, &data);
                    let r = buffer(device, 4 * data.len() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
                    cl.CopyResource(&r, &up);
                    cl.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    let typed = en.kind != Kind::RwRaw;
                    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: if typed { en.kind.format() } else { DXGI_FORMAT_R32_TYPELESS },
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                FirstElement: 0,
                                NumElements: if typed { texels as u32 } else { data.len() as u32 },
                                StructureByteStride: 0,
                                CounterOffsetInBytes: 0,
                                Flags: if typed { D3D12_BUFFER_UAV_FLAG_NONE } else { D3D12_BUFFER_UAV_FLAG_RAW },
                            },
                        },
                    };
                    device.CreateUnorderedAccessView(&r, None, Some(&desc), at(slot));
                    written.push((n, r.clone()));
                    keep.push(up);
                    keep.push(r);
                }
                Kind::Typed | Kind::TypedU => {
                    let r = upload(device, &data);
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: en.kind.format(),
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: texels as u32, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE },
                        },
                    };
                    device.CreateShaderResourceView(&r, Some(&desc), at(slot));
                    keep.push(r);
                }
                _ => {
                    let tex = texture(device, en.kind)?;
                    fill(device, &cl, &tex, en.kind, &data, &mut keep)?;
                    if en.kind.written() {
                        let flat = matches!(en.kind, Kind::Rw2 | Kind::Rw2One | Kind::Rw2U);
                        let dim = if flat { D3D12_UAV_DIMENSION_TEXTURE2D } else { D3D12_UAV_DIMENSION_TEXTURE3D };
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: en.kind.format(),
                            ViewDimension: dim,
                            Anonymous: if flat {
                                D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } }
                            } else {
                                D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: d } }
                            },
                        };
                        device.CreateUnorderedAccessView(&tex, None, Some(&desc), at(slot));
                        written.push((n, tex.clone()));
                    } else {
                        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: en.kind.format(),
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            ..Default::default()
                        };
                        match en.kind {
                            Kind::Tex1 => {
                                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() };
                            }
                            Kind::Tex2 | Kind::Tex2Tall | Kind::Tex2U => {
                                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
                            }
                            Kind::Cube => {
                                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                                desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() };
                            }
                            Kind::Tex2Arr => {
                                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: d, ..Default::default() };
                            }
                            _ => {
                                desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() };
                            }
                        }
                        device.CreateShaderResourceView(&tex, Some(&desc), at(slot));
                    }
                    keep.push(tex);
                }
            }
        }
        if VARY.get().leaves.is_some() {
            leaf_views(device, &cl, &at, &mut keep)?;
        }
        let lists = upload(device, &list_words);
        let mut counted: Option<ID3D12Resource> = None;
        let konst = if pre.is_some() {
            let k = buffer(device, u64::from(KONST_BYTES), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: KONST_BYTES / 4, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
                },
            };
            device.CreateUnorderedAccessView(&k, None, Some(&uav), at(KONST_UAV));
            device.CreateConstantBufferView(
                Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: k.GetGPUVirtualAddress(), SizeInBytes: KONST_BYTES }),
                at(KONST_CBV),
            );
            Some(k)
        } else {
            None
        };
        // Root parameters: user data, then the root views in register order.
        cl.SetDescriptorHeaps(&[Some(heap.clone())]);
        let stamps: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * turns.len() as u32, NodeMask: 0 }, &mut q)
                .map_err(e)?;
            q.ok_or("query heap")?
        };
        let stamp_back = buffer(device, 16 * turns.len() as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        let mut the_scene = None;
        for (turn, &(shader, root, pso)) in turns.iter().enumerate() {
            cl.SetComputeRootSignature(root);
            cl.SetPipelineState(pso);
            let mut views: Vec<(u8, u8)> = shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            // (a program that traces rays: the one scene, at every structure view)
            if the_scene.is_none() && views.iter().any(|&(r, k)| k == 1 && sites::is_rtas_slot(r)) {
                the_scene = Some(scene(device, &cl, &mut keep)?);
            }
            let scene = the_scene.clone();
            for (k, &(reg, kind)) in views.iter().enumerate() {
                let param = 1 + k as u32;
                match (reg, kind) {
                    (r, 1) if sites::is_rtas_slot(r) && only().is_some_and(|k| r != sites::SLOT_RTAS + k) => {
                        cl.SetComputeRootShaderResourceView(param, empty(device, &cl, &mut keep)?.GetGPUVirtualAddress());
                    }
                    (r, 1) if sites::is_rtas_slot(r) => {
                        cl.SetComputeRootShaderResourceView(param, scene.as_ref().ok_or("no scene")?.GetGPUVirtualAddress());
                    }
                    (super::shader::SLOT_TABLES, 1) => cl.SetComputeRootShaderResourceView(param, lists.GetGPUVirtualAddress()),
                    (super::shader::SLOT_MEMORY, 1) if VARY.get().walk => {
                        // The directory: one page of title memory, in copy 1 (heap slot MEMORY + 1; slot MEMORY
                        // itself reads zeros and drops writes).
                        let mut pages = vec![0u32; 2 * super::shader::MEMORY_PAGES as usize];
                        pages[2 * (TITLE_SCENE >> 16) as usize] = 1;
                        let directory = upload(device, &pages);
                        let image = title_scene(&scene_vertices(SCENE_TRIANGLES, VARY.get().seed));
                        let up = upload(device, &image);
                        let held = buffer(device, 4 * image.len() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
                        cl.CopyResource(&held, &up);
                        cl.ResourceBarrier(&[transition(&held, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: DXGI_FORMAT_R32_TYPELESS,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                Buffer: D3D12_BUFFER_UAV {
                                    FirstElement: 0,
                                    NumElements: image.len() as u32,
                                    StructureByteStride: 0,
                                    CounterOffsetInBytes: 0,
                                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                                },
                            },
                        };
                        device.CreateUnorderedAccessView(None, None, Some(&desc), at(MEMORY));
                        device.CreateUnorderedAccessView(&held, None, Some(&desc), at(MEMORY + 1));
                        cl.SetComputeRootShaderResourceView(param, directory.GetGPUVirtualAddress());
                        keep.extend([directory, up, held]);
                    }
                    // (COMPUTE-1, the batch screen only) a table's constant view through a root view of its own holds what its
                    // list entry holds
                    (r, kind @ (0 | 1)) if screen::on() && super::is_direct_constant_slot(r) => {
                        let d = shader.direct_constants.iter().find(|d| d.root_slot == r).ok_or("a direct slot of no constant view")?;
                        let found = list.iter().position(|e| e.table == usize::from(d.table_param) && e.byte == 32 * d.entry);
                        let mut data = match found {
                            Some(n) => screen::words(&list[n], n, 16384),
                            None => screen::constants(u32::from(d.table_param) << 16 | d.entry, 16384),
                        };
                        data.resize(16384 + 64, 0);
                        let b = upload(device, &data);
                        if kind == 0 {
                            cl.SetComputeRootConstantBufferView(param, b.GetGPUVirtualAddress());
                        } else {
                            cl.SetComputeRootShaderResourceView(param, b.GetGPUVirtualAddress());
                        }
                        keep.push(b);
                    }
                    (_, 0) => cl.SetComputeRootConstantBufferView(param, zeros.GetGPUVirtualAddress()),
                    (_, 1) => cl.SetComputeRootShaderResourceView(param, zeros.GetGPUVirtualAddress()),
                    (r, 2) if VARY.get().walk && (r == SLOT_POSITIONS || sites::is_rtas_slot(r)) => {
                        let words = if r == SLOT_POSITIONS {
                            scene_positions(&scene_vertices(SCENE_TRIANGLES, VARY.get().seed))
                        } else {
                            vec![POSITIONS_AT; INSTANCES.len()]
                        };
                        let up = upload(device, &words);
                        let held = buffer(device, 4 * words.len() as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
                        cl.CopyResource(&held, &up);
                        cl.ResourceBarrier(&[transition(&held, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                        cl.SetComputeRootUnorderedAccessView(param, held.GetGPUVirtualAddress());
                        keep.extend([up, held]);
                    }
                    (_, 2) => {
                        // (a layer's own record, not the program's output)
                        let r = buffer(device, 1 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
                        cl.SetComputeRootUnorderedAccessView(param, r.GetGPUVirtualAddress());
                        if reg == SLOT_COUNTS {
                            counted = Some(r.clone());
                        }
                        keep.push(r);
                    }
                    _ => return Err(format!("a root UAV u{reg}: not made here")),
                }
            }
            // (LARP_EQUIV_ONLY: the structures but one are empty for the title's walk too; its addresses in the
            // user data's order)
            let mut addresses: Vec<u32> =
                shader.user_data.iter().filter(|u| u.root == RootType::Other(super::shader::USER_VIEW_ADDRESS)).map(|u| u.index as u32).collect();
            addresses.sort_unstable();
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match u.root {
                    // (the exact test: a list's table is its user-data dword's, whatever its slot)
                    RootType::Table if VARY.get().seed != 0 && (4..6).contains(&u.index) => LIST[u.index as usize - 4] * 32,
                    RootType::Table if u.slot <= 1 => LIST[u.slot as usize] * 32,
                    // (the traces' path: 0, 1 or 2)
                    RootType::Constants if VARY.get().leaves.is_some_and(|l| !l.flat) => VARY.get().seed % 3,
                    // `LARP_EQUIV_CONSTANTS=<number>`: what every constant the title passes holds
                    RootType::Constants if VARY.get().seed == 0 && env("LARP_EQUIV_CONSTANTS").is_some() => {
                        env("LARP_EQUIV_CONSTANTS").and_then(|v| v.parse().ok()).expect("LARP_EQUIV_CONSTANTS: a number")
                    }
                    RootType::Constants if VARY.get().seed != 0 => constant(u.index as usize),
                    RootType::Other(super::USER_TABLE_WORD) => {
                        let root = shader.user_data.iter().find(|r| r.root == RootType::Table && r.slot == u.slot)
                            .ok_or("no root for promoted table word")?;
                        let k = if VARY.get().seed != 0 && (4..6).contains(&root.index) {
                            root.index as usize - 4
                        } else {
                            u.slot as usize
                        };
                        let at = *LIST.get(k).ok_or("missing test table")? + screen::entry_of(list, k, u.dword / 8);
                        *list_words.get(at as usize).ok_or("missing test entry")?
                    }
                    RootType::Other(super::USER_TABLE_SHIFT) => screen::shift(),
                    // (the screen: the title's own reflections)
                    RootType::Other(super::shader::USER_REFLECTIONS) if screen::on() => 0,
                    RootType::Other(super::shader::USER_GROUP_BASE) => 0,
                    RootType::Other(super::shader::USER_MEMORY_BASE) if VARY.get().walk => MEMORY,
                    // (every structure view of the program is the one scene)
                    RootType::Other(super::shader::USER_VIEW_ADDRESS) if VARY.get().seed != 0 => {
                        let k = addresses.iter().position(|&a| a == u.index as u32);
                        TITLE_SCENE + if only().is_some_and(|o| k != Some(o as usize)) { EMPTY_AT } else { 0 }
                    }
                    RootType::Other(o) if o == super::shader::USER_VIEW_ADDRESS + 1 && VARY.get().seed != 0 => 0,
                    // (the dword that names the title's structure: the shader does not read it)
                    RootType::Other(o) if (sites::USER_RTAS..sites::USER_RTAS + u32::from(sites::RTAS_VIEWS)).contains(&o) => 0,
                    other => return Err(format!("user data {other:?} not made here")),
                };
            }
            cl.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            if pre.is_some() {
                let k = konst_dword();
                if k >= ud.len() || shader.user_data.iter().any(|u| u.index as usize == k) {
                    return Err(format!("user-data dword {k} is not free in this program's {} dwords", ud.len()));
                }
            }
            if turn > 0 {
                cl.ResourceBarrier(&[all_written()]);
            }
            cl.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 2 * turn as u32);
            for k in 0..reps.max(1) {
                if k > 0 {
                    cl.ResourceBarrier(&[all_written()]);
                }
                if let (Some(pre), Some(k)) = (&pre, &konst) {
                    let at_k = konst_dword() as u32;
                    cl.SetComputeRoot32BitConstant(0, KONST_UAV, at_k);
                    cl.SetPipelineState(pre);
                    cl.Dispatch(1, 1, 1);
                    cl.ResourceBarrier(&[transition(k, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)]);
                    cl.SetComputeRoot32BitConstant(0, KONST_CBV, at_k);
                    cl.SetPipelineState(pso);
                    cl.Dispatch(groups, 1, 1);
                    cl.ResourceBarrier(&[transition(k, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                } else {
                    cl.Dispatch(groups, VARY.get().y.max(1), 1);
                }
            }
            cl.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 2 * turn as u32 + 1);
        }
        cl.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * turns.len() as u32, &stamp_back, 0);
        // (`LARP_EQUIV_COUNTS=<n>`: the first n dwords of the counts, at most 1024, to the output)
        let told = env("LARP_EQUIV_COUNTS").map_or(4, |n| n.parse::<usize>().expect("LARP_EQUIV_COUNTS").clamp(4, 1024));
        let counts_back = buffer(device, 4 * told as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        if let Some(c) = &counted {
            cl.ResourceBarrier(&[transition(c, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            cl.CopyBufferRegion(&counts_back, 0, c, 0, 4 * told as u64);
        }
        // Read the written views back.
        let mut backs = Vec::new();
        for (n, tex) in &written {
            cl.ResourceBarrier(&[transition(tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            if matches!(list[*n].kind, Kind::RwTyped | Kind::RwTypedU | Kind::RwRaw) {
                let size = tex.GetDesc().Width;
                let back = buffer(device, size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
                cl.CopyResource(&back, tex);
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                (fp.Footprint.Depth, fp.Footprint.RowPitch) = (1, size as u32);
                backs.push((*n, back, fp, 1, size));
                continue;
            }
            let (fp, rows, row, total) = footprint(device, tex);
            let back = buffer(device, total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            cl.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            backs.push((*n, back, fp, rows, row));
        }
        cl.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&cl).map_err(e)?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
        queue.Signal(&fence, 1).map_err(e)?;
        while fence.GetCompletedValue() < 1 {
            if device.GetDeviceRemovedReason().is_err() {
                return Err(format!("device removed: {:?}", device.GetDeviceRemovedReason()));
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let all: Vec<f64> = {
            let mut p = std::ptr::null_mut();
            stamp_back.Map(0, None, Some(&mut p)).map_err(e)?;
            let t = std::slice::from_raw_parts(p.cast::<[u64; 2]>(), turns.len()).to_vec();
            stamp_back.Unmap(0, None);
            let hz = queue.GetTimestampFrequency().map_err(e)?;
            t.iter().map(|t| t[1].saturating_sub(t[0]) as f64 * 1e6 / hz as f64 / f64::from(reps.max(1))).collect()
        };
        let us = all[0];
        let mut counts = [0; 4];
        if counted.is_some() {
            let mut p = std::ptr::null_mut();
            counts_back.Map(0, None, Some(&mut p)).map_err(e)?;
            counts = *p.cast::<[u32; 4]>();
            if told > 4 {
                eprintln!("  the replacement's counts: {:?}", std::slice::from_raw_parts(p.cast::<u32>(), told));
            }
            counts_back.Unmap(0, None);
        }
        let mut outputs = Vec::new();
        for (n, back, fp, rows, row) in backs {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).map_err(e)?;
            let depth = fp.Footprint.Depth as usize;
            let pitch = fp.Footprint.RowPitch as usize;
            let mut bytes = Vec::with_capacity(depth * rows as usize * row as usize);
            for z in 0..depth {
                for y in 0..rows as usize {
                    let at = p.cast::<u8>().add(fp.Offset as usize + (z * rows as usize + y) * pitch);
                    bytes.extend_from_slice(std::slice::from_raw_parts(at, row as usize));
                }
            }
            back.Unmap(0, None);
            outputs.push((n, bytes));
        }
        drop(keep);
        drop(konst);
        Ok(Run { outputs, us, all, counts })
    }
}

/// A triangle's corner coordinates in the scene of [`scene`]: in a cube of side 16 about the origin
/// (the rays' origins are sums of a few of the inputs' floats), each triangle about 2 across; all of it
/// `LARP_EQUIV_SCENE` times as large (default 1: the distant sun shadow reads how far from the camera a
/// hit is, within 140 or beyond 200, which 16 reaches).
fn scene_vertices(triangles: u32, seed: u32) -> Vec<u32> {
    let scale: f32 = env("LARP_EQUIV_SCENE").map_or(1.0, |v| v.parse().expect("LARP_EQUIV_SCENE"));
    let unit = |k: u32| {
        let mut x = k.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0xC2B2_AE35) ^ 0x5CE1_1E00;
        x ^= x >> 15;
        x = x.wrapping_mul(0x2C1B_3C6D);
        x ^= x >> 12;
        x = x.wrapping_mul(0x297A_2D39);
        x ^= x >> 15;
        f32::from_bits(0x3F80_0000 | x >> 9) - 1.5
    };
    if apart() {
        // (the cell of t in 8 x 8 x 4 over the same cube; its corners well inside, the whole of it)
        return (0..triangles)
            .flat_map(|t| (0..9).map(move |c| (t, c)))
            .map(|(t, c)| {
                let (cell, side) = match c % 3 {
                    0 => (t % 8, 2.0),
                    1 => (t / 8 % 8, 2.0),
                    _ => (t / 64, 4.0),
                };
                (scale * (side * (cell as f32 + 0.5 + 0.45 * unit(12 * t + 3 + c)) - 8.0)).to_bits()
            })
            .collect();
    }
    // (`LARP_EQUIV_TWICE=1`: every second triangle is the one before it again, so that every hit has an equal)
    let twice = env("LARP_EQUIV_TWICE").is_some();
    let place = move |t: u32| if twice { t & !1 } else { t };
    // (cut-out triangles are three times as long: a ray meets many of them)
    let long = if VARY.get().leaves.is_some() { 9.0 } else { 3.0 };
    (0..triangles)
        .flat_map(|t| (0..9).map(move |c| (t, c)))
        .map(|(t, c)| {
            let side = if t < triangles / 2 { 3.0 } else { long };
            (scale * (16.0 * unit(12 * place(t) + c % 3) + side * unit(12 * place(t) + 3 + c))).to_bits()
        })
        .collect()
}

/// `LARP_EQUIV_APART=1`: every triangle in a cell of its own, and one instance: no two boxes of the title's tree
/// overlap, so a walk that visits the nearest box first ends at the nearest hit, and a query that ends at the
/// nearest hit must agree with it in every ray.
fn apart() -> bool {
    env("LARP_EQUIV_APART").is_some()
}

/// An instance's mask: only the first's under [`apart`].
fn mask_of(k: usize, mask: u32) -> u32 {
    // (with cut-outs every instance is one the reflections' rays ask for)
    let mask = if VARY.get().leaves.is_some() { mask | 0x40 } else { mask };
    if apart() && k > 0 { 0 } else { mask }
}

/// `LARP_EQUIV_ONLY=<k>`: only the program's structure `k` (by its root view, and by its address' place in the user
/// data) holds the scene, the others are empty: a program that asks a second structure only where the first has no
/// hit gets to it. The two orders are one: where they are not, nothing would be equal.
fn only() -> Option<u8> {
    env("LARP_EQUIV_ONLY").map(|v| v.parse().expect("LARP_EQUIV_ONLY"))
}

/// A root constant by its user-data dword: one small number for all of a case, but those that
/// `LARP_REFERENCE_CONSTANTS=<dword>:<hexadecimal>,...` gives.
fn constant(dword: usize) -> u32 {
    let given = env("LARP_REFERENCE_CONSTANTS").and_then(|v| {
        v.split(',').find_map(|c| {
            let (at, word) = c.split_once(':').expect("dword:word");
            (at.parse() == Ok(dword)).then(|| u32::from_str_radix(word, 16).expect("hexadecimal"))
        })
    });
    given.unwrap_or(VARY.get().seed.wrapping_mul(0x9E37_79B9) >> 29)
}

/// Where the image of [`title_scene`] holds an empty structure.
const EMPTY_AT: u32 = 0xF000;

/// A structure without an instance.
fn empty(device: &ID3D12Device, cl: &ID3D12GraphicsCommandList, keep: &mut Vec<ID3D12Resource>) -> Result<ID3D12Resource, String> {
    use windows::core::Interface;
    let e = |e: windows::core::Error| e.to_string();
    let device5: ID3D12Device5 = device.cast().map_err(e)?;
    let l4: ID3D12GraphicsCommandList4 = cl.cast().map_err(e)?;
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 0,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    let state = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    // SAFETY: plain descriptions of live resources; `keep` holds both of them until the list has run.
    unsafe {
        device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
        let made = buffer(device, info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, state, true);
        let scratch = buffer(device, info.ScratchDataSizeInBytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
        l4.BuildRaytracingAccelerationStructure(
            &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: made.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            },
            None,
        );
        cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
            },
        }]);
        keep.push(scratch);
        keep.push(made.clone());
        Ok(made)
    }
}

/// The structure the ray programs trace here: one bottom level of 256 triangles (half of them
/// opaque, half not, so the sites with a candidate body have candidates) under six instances,
/// turned, scaled, mirrored and moved, with masks that some sites leave out. Both programs of a
/// comparison query this one structure with the host's ray query: what is compared is the rays they
/// make and what they do with the hits, not the title's own walk of its nodes.
fn scene(device: &ID3D12Device, cl: &ID3D12GraphicsCommandList, keep: &mut Vec<ID3D12Resource>) -> Result<ID3D12Resource, String> {
    use windows::core::Interface;
    const TRIANGLES: u32 = SCENE_TRIANGLES;
    let leaves = VARY.get().leaves;
    let walk = VARY.get().walk && leaves.is_none();
    let e = |e: windows::core::Error| e.to_string();
    let device5: ID3D12Device5 = device.cast().map_err(e)?;
    let l4: ID3D12GraphicsCommandList4 = cl.cast().map_err(e)?;
    let vertices = upload(device, &scene_vertices(TRIANGLES, VARY.get().seed));
    // SAFETY: plain descriptions of live resources; `keep` holds every one of them until the list has run.
    unsafe {
        let geometry = |first: u32, opaque: bool| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: if opaque { D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE } else { D3D12_RAYTRACING_GEOMETRY_FLAG_NONE },
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexCount: 3 * TRIANGLES / 2,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vertices.GetGPUVirtualAddress() + u64::from(first) * 36,
                        StrideInBytes: 12,
                    },
                    ..Default::default()
                },
            },
        };
        // (another tree: built another way, with 64 triangles more that no ray meets, under an index of their own)
        let other = leaves.is_some_and(|l| l.tree != 0);
        let both = leaves.is_some_and(|l| l.both);
        let mut geometries = vec![geometry(0, !both), geometry(TRIANGLES / 2, walk)];
        let flags = if other {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
        };
        if other {
            let away: Vec<u32> = scene_vertices(64, 99).iter().map(|&v| (f32::from_bits(v) + 40_000.0).to_bits()).collect();
            let away = upload(device, &away);
            let mut more = geometry(0, true);
            more.Anonymous.Triangles.VertexCount = 3 * 64;
            more.Anonymous.Triangles.VertexBuffer.StartAddress = away.GetGPUVirtualAddress();
            geometries.push(more);
            keep.push(away);
        }
        let mut build = |inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS| {
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
            let state = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
            let made = buffer(device, info.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, state, true);
            let scratch = buffer(device, info.ScratchDataSizeInBytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
            l4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: made.GetGPUVirtualAddress(),
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            // (a UAV barrier on everything: the next build or the dispatch reads this one)
            cl.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
                },
            }]);
            keep.push(scratch);
            keep.push(made.clone());
            made
        };
        let bottom = build(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: flags,
            NumDescs: geometries.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() },
        });
        let instances = INSTANCES;
        let mut words = Vec::new();
        for (k, (rows, mask)) in instances.iter().enumerate() {
            let at = bottom.GetGPUVirtualAddress();
            words.extend(rows.iter().map(|v| v.to_bits()));
            // (instance ID and mask; the cut-outs' record and flags, else none; the bottom level's address)
            words.extend([instance_id(k) | mask_of(k, *mask) << 24, instance_flags(k), at as u32, (at >> 32) as u32]);
        }
        let descs = upload(device, &words);
        let top = build(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: instances.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: descs.GetGPUVirtualAddress() },
        });
        keep.push(vertices);
        keep.push(descs);
        Ok(top)
    }
}

/// The scene's instances, object to world in rows of 3 x 4, with their masks: as it is, turned about
/// z, mirrored in x (its front faces are back faces), half the size, stretched, moved away. The
/// title's sites ask for 0xA0, 218 and 255, among others.
const INSTANCES: [([f32; 12], u32); 6] = [
    ([1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.], 0xFF),
    ([0., -1., 0., 1., 1., 0., 0., -2., 0., 0., 1., 3.], 0x02),
    ([-1., 0., 0., 0.5, 0., 1., 0., 0.25, 0., 0., 1., -0.75], 0x08),
    ([0.5, 0., 0., -1., 0., 0.5, 0., 1., 0., 0., 0.5, 0.], 0x25),
    ([1., 0.25, 0., 2., 0., 1.5, 0., 0., 0., 0., 0.75, 1.], 0x80),
    ([0., 0., 1., 30., 0., 1., 0., -20., -1., 0., 0., 10.], 0x50),
];
/// (Bit 23: the title tests the alpha of the instance's cut-outs; one instance is without it.)
fn instance_id(k: usize) -> u32 {
    3 * k as u32 + 1 | if VARY.get().leaves.is_some() && k != 5 { 1 << 23 } else { 0 }
}
/// The second dword of an instance: with cut-outs its first material record, and bit 24 (both faces), bit 25 (the
/// other winding is the front) or both on some.
fn instance_flags(k: usize) -> u32 {
    if VARY.get().leaves.is_none() {
        return 0;
    }
    2 * k as u32 | [0, 1, 2, 0, 3, 0][k] << 24
}

type Bounds = [[f32; 3]; 2];
const NOWHERE: Bounds = [[f32::MAX; 3], [f32::MIN; 3]];
fn around(a: Bounds, b: Bounds) -> Bounds {
    [std::array::from_fn(|k| a[0][k].min(b[0][k])), std::array::from_fn(|k| a[1][k].max(b[1][k]))]
}

/// The image of the same scene in the title's node format (`crate::bvh`; the two levels, the
/// instance node and the header as 17829ac71aab4e8d's walk reads them, 0x7ec-0x17d0), for title
/// address [`TITLE_SCENE`]. Top level at 0, bottom level at [`BOTTOM`]. A level's header: the root
/// pointer at 48, the first node's byte at 52, the parent table's byte at 56 (one pointer per 64
/// bytes of nodes: where the walk goes on when its short stack has run over). An instance node (kind
/// 6, 128 bytes): mask and ID at 48, flags at 52, the bottom level's root pointer at 56 (bit 31: the
/// transform is a translation), its address / 256 at 60, world to object from 64 (the translation,
/// then the 3 x 3 rows), its index at 112. A leaf: the triangle's corners, its word at 48 (bit 0:
/// opaque; the geometry's index from bit 8), its index in the geometry at 52 and 56, 9 at 60
/// (I weighs the second corner, J the third). Boxes are widened by a little over the rounding of a
/// slab test, so a box never loses a triangle the node test would hit.
fn title_scene(vertices: &[u32]) -> Vec<u32> {
    const BOTTOM: u32 = 0x800;
    let mut image = vec![0u32; 1 << 14];
    let corner = |t: usize, v: usize, c: usize| f32::from_bits(vertices[9 * t + 3 * v + c]);
    let wide = |b: Bounds| [b[0].map(|v| v - 2e-4 * (1.0 + v.abs())), b[1].map(|v| v + 2e-4 * (1.0 + v.abs()))];
    let bounds = |t: usize| {
        (0..3).fold(NOWHERE, |b, v| {
            let p = std::array::from_fn(|c| corner(t, v, c));
            around(b, [p, p])
        })
    };
    // A box node of 32-bit floats (kind 5) at byte `at` of the level at `base`.
    fn boxes(image: &mut [u32], base: u32, at: u32, children: &[(u32, Bounds)]) {
        let w = ((base + at) / 4) as usize;
        for k in 0..4 {
            // (no child: a box switched off, its minimum x a NaN; a box turned inside out is an endless one to a
            // test that takes each axis's nearer and farther face, as ours does)
            let (pointer, b) = children.get(k).copied().unwrap_or((crate::bvh::NONE, [[f32::NAN; 3]; 2]));
            image[w + k] = pointer;
            for (i, v) in b.iter().flatten().enumerate() {
                image[w + 4 + 6 * k + i] = v.to_bits();
            }
        }
    }
    // The bottom level: its triangles split in four by their middles until each is a leaf.
    let mut next = 0x80u32;
    let mut parents: Vec<(u32, u32)> = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn split(
        image: &mut [u32],
        next: &mut u32,
        parents: &mut Vec<(u32, u32)>,
        vertices: &[u32],
        of: &mut [usize],
        bounds: &dyn Fn(usize) -> Bounds,
        wide: &dyn Fn(Bounds) -> Bounds,
        axis: usize,
    ) -> (u32, Bounds) {
        let at = *next;
        if let [t] = *of {
            *next += 64;
            let w = ((BOTTOM + at) / 4) as usize;
            image[w..w + 9].copy_from_slice(&vertices[9 * t..9 * t + 9]);
            let half = SCENE_TRIANGLES as usize / 2;
            let solid = VARY.get().leaves.is_none_or(|l| t < half && !l.both);
            image[w + 12] = u32::from(solid) | ((t / half) as u32) << 8;
            (image[w + 13], image[w + 14]) = ((t % half) as u32, (t % half) as u32);
            image[w + 15] = 1 | 2 << 2;
            return (at / 64 << 3, wide(bounds(t)));
        }
        *next += 128;
        let me = at / 64 << 3 | 5;
        let middle = |t: usize, a: usize| bounds(t)[0][a] + bounds(t)[1][a];
        let mut children = Vec::new();
        of.sort_by(|&a, &b| middle(a, axis).total_cmp(&middle(b, axis)));
        let (n, b) = (of.len().div_ceil(2), (axis + 1) % 3);
        for half in of.chunks_mut(n) {
            half.sort_by(|&x, &y| middle(x, b).total_cmp(&middle(y, b)));
            for quarter in half.chunks_mut(n.div_ceil(2)) {
                children.push(split(image, next, parents, vertices, quarter, bounds, wide, (axis + 2) % 3));
            }
        }
        boxes(image, BOTTOM, at, &children);
        parents.extend(children.iter().map(|c| (c.0, me)));
        (me, children.iter().fold(NOWHERE, |b, c| around(b, c.1)))
    }
    let mut all: Vec<usize> = (0..vertices.len() / 9).collect();
    let first = VARY.get().leaves.map_or(0, |l| l.tree as usize);
    let (root, hull) = split(&mut image, &mut next, &mut parents, vertices, &mut all, &bounds, &wide, first);
    let header = |image: &mut [u32], base: u32, root: u32, table: u32| {
        let w = (base / 4) as usize;
        (image[w + 12], image[w + 13], image[w + 14]) = (root, 0x80, table);
    };
    header(&mut image, BOTTOM, root, next);
    let table = (BOTTOM + next) / 4;
    for units in 0..(next - 0x80) / 64 {
        image[(table + units) as usize] = crate::bvh::NONE;
    }
    for (child, parent) in parents {
        image[(table + (child >> 3) - 2) as usize] = parent;
    }
    // The top level: a root, two boxes of three instances each.
    let mut tops = Vec::new();
    for (k, (m, mask)) in INSTANCES.iter().enumerate() {
        let at = 0x200 + 0x80 * k as u32;
        let w = (at / 4) as usize;
        let d = |i: usize| f64::from(m[i]);
        let (c0, c1, c2) = (d(5) * d(10) - d(6) * d(9), d(6) * d(8) - d(4) * d(10), d(4) * d(9) - d(5) * d(8));
        let det = d(0) * c0 + d(1) * c1 + d(2) * c2;
        let inverse = [
            [c0, d(2) * d(9) - d(1) * d(10), d(1) * d(6) - d(2) * d(5)],
            [c1, d(0) * d(10) - d(2) * d(8), d(2) * d(4) - d(0) * d(6)],
            [c2, d(1) * d(8) - d(0) * d(9), d(0) * d(5) - d(1) * d(4)],
        ]
        .map(|r| r.map(|v| v / det));
        let moved = inverse.map(|r| -(r[0] * d(3) + r[1] * d(7) + r[2] * d(11)));
        let words = moved.iter().chain(inverse.iter().flatten()).map(|&v| (v as f32).to_bits());
        for (i, v) in words.enumerate() {
            image[w + 16 + i] = v;
        }
        // (the first instance is a translation: the walk's short way)
        let only_moved = if k == 0 { 1 << 31 } else { 0 };
        image[w + 12] = instance_id(k) | mask_of(k, *mask) << 24;
        image[w + 13] = instance_flags(k);
        image[w + 14] = root | only_moved;
        image[w + 15] = (TITLE_SCENE + BOTTOM) >> 8;
        image[w + 28] = k as u32;
        // (the box it hangs in, where the walk goes back up from its bottom level)
        image[w + 29] = (0x100 + 0x80 * (k as u32 / 3)) / 64 << 3 | 5;
        let world = (0..8).fold(NOWHERE, |b, c| {
            let p: [f32; 3] = std::array::from_fn(|i| hull[c >> i & 1][i]);
            let q = std::array::from_fn(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]);
            around(b, [q, q])
        });
        tops.push((at / 64 << 3 | 6, wide(world)));
    }
    let inner: Vec<(u32, Bounds)> = tops
        .chunks(3)
        .enumerate()
        .map(|(k, three)| {
            let at = 0x100 + 0x80 * k as u32;
            boxes(&mut image, 0, at, three);
            (at / 64 << 3 | 5, three.iter().fold(NOWHERE, |b, c| around(b, c.1)))
        })
        .collect();
    boxes(&mut image, 0, 0x80, &inner);
    // Its parent table, behind the last instance (0x500).
    let (top, table) = (0x80 / 64 << 3 | 5, 0x500u32);
    header(&mut image, 0, top, table);
    let entry = |pointer: u32| ((table >> 2) + (pointer >> 3) - 2) as usize;
    image[entry(top)] = crate::bvh::NONE;
    for (k, (pointer, _)) in inner.iter().enumerate() {
        image[entry(*pointer)] = top;
        for (instance, _) in &tops[3 * k..3 * k + 3] {
            image[entry(*instance)] = *pointer;
        }
    }
    // The empty structure: one box node without a child.
    assert!(BOTTOM + next + next / 16 < EMPTY_AT, "the scene reaches the empty structure");
    boxes(&mut image, EMPTY_AT, 0x80, &[]);
    header(&mut image, EMPTY_AT, top, 0x100);
    image[((EMPTY_AT + 0x100) / 4 + (top >> 3) - 2) as usize] = crate::bvh::NONE;
    image
}

/// Must hold: every instance and every triangle hangs in the title's tree once, inside every box
/// above it, with the parent table naming the box it hangs in; and an instance's matrix undoes the
/// host's.
#[test]
fn title_scene_holds_every_triangle_once() {
    let vertices = scene_vertices(SCENE_TRIANGLES, 3);
    let image = title_scene(&vertices);
    let f = |w: usize| f32::from_bits(image[w]);
    let mut instances = Vec::new();
    let mut open = vec![image[12]];
    let up = |p: u32| image[((image[14] >> 2) + (p >> 3) - (image[13] >> 6)) as usize];
    assert_eq!(up(image[12]), crate::bvh::NONE);
    while let Some(p) = open.pop() {
        let w = (p >> 3 << 4) as usize;
        match p & 7 {
            5 => {
                for &c in image[w..w + 4].iter().filter(|&&c| c != crate::bvh::NONE) {
                    assert_eq!(up(c), p);
                    open.push(c);
                }
            }
            6 => {
                assert_eq!(image[w + 29], up(p));
                instances.push(w);
            }
            k => panic!("kind {k} in the top level"),
        }
    }
    instances.sort_unstable();
    assert_eq!(instances.len(), INSTANCES.len());
    for (&w, (m, mask)) in instances.iter().zip(&INSTANCES) {
        assert_eq!(image[w + 12] >> 24, *mask);
        assert_eq!(image[w + 15] << 8, TITLE_SCENE + 0x800);
        let o = [0.5f32, -2.0, 3.0];
        let q: [f32; 3] = std::array::from_fn(|r| m[4 * r] * o[0] + m[4 * r + 1] * o[1] + m[4 * r + 2] * o[2] + m[4 * r + 3]);
        for r in 0..3 {
            let back = f(w + 16 + r) + (0..3).map(|c| f(w + 19 + 3 * r + c) * q[c]).sum::<f32>();
            assert!((back - o[r]).abs() < 1e-4, "row {r}: {back} for {}", o[r]);
        }
    }
    let base = 0x200;
    let shift = (image[base + 13] >> 6).wrapping_sub(image[base + 14] >> 2);
    let mut found = Vec::new();
    let mut open = vec![(image[base + 12], crate::bvh::NONE, Vec::<Bounds>::new())];
    while let Some((p, parent, inside)) = open.pop() {
        assert_eq!(image[base + (p >> 3).wrapping_sub(shift) as usize], parent);
        let w = base + (p >> 3 << 4) as usize;
        if p & 7 == 5 {
            for k in (0..4).filter(|&k| image[w + k] != crate::bvh::NONE) {
                let b = |i: usize| std::array::from_fn(|c| f(w + 4 + 6 * k + 3 * i + c));
                open.push((image[w + k], p, inside.iter().copied().chain([[b(0), b(1)]]).collect()));
            }
            continue;
        }
        assert_eq!((p & 7, image[w + 12] & 1, image[w + 15]), (0, 1, 9));
        for i in 0..9 {
            assert!(inside.iter().all(|b| b[0][i % 3] < f(w + i) && f(w + i) < b[1][i % 3]));
        }
        found.push(image[w..w + 9].to_vec());
    }
    let mut want: Vec<Vec<u32>> = vertices.chunks(9).map(<[u32]>::to_vec).collect();
    found.sort_unstable();
    want.sort_unstable();
    assert_eq!(found, want);
}

/// Must hold: the scene of two seeds is two scenes, and its corners are where rays from the origin meet them.
#[test]
fn scene_vertices_are_seeded_and_near() {
    let (a, b) = (scene_vertices(64, 1), scene_vertices(64, 2));
    assert_eq!(a.len(), 64 * 9);
    assert_eq!(a, scene_vertices(64, 1));
    assert!(a.iter().zip(&b).filter(|(a, b)| a != b).count() > 500);
    assert!(a.iter().all(|&v| f32::from_bits(v).abs() <= 9.5));
}

pub(super) fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
        .expect("CreateCommittedResource");
    r.expect("resource")
}

pub(super) fn upload(device: &ID3D12Device, words: &[u32]) -> ID3D12Resource {
    let r = buffer(device, (words.len().max(1) * 4) as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    // SAFETY: a mapped upload buffer of at least `words.len()` dwords.
    unsafe {
        let mut at = std::ptr::null_mut();
        r.Map(0, None, Some(&mut at)).expect("Map");
        std::ptr::copy_nonoverlapping(words.as_ptr(), at.cast::<u32>(), words.len());
        r.Unmap(0, None);
    }
    r
}

fn texture(device: &ID3D12Device, kind: Kind) -> Result<ID3D12Resource, String> {
    let (w, h, d) = kind.size();
    let dim = match kind {
        Kind::Tex1 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        Kind::Tex3 | Kind::Tex3U | Kind::Rw3 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        _ => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: dim,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: d as u16,
        MipLevels: 1,
        Format: kind.format(),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: if kind.written() { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut r) }
        .map_err(|e| e.to_string())?;
    r.ok_or_else(|| "texture".to_owned())
}

/// Subresource 0's (or a 3-D texture's) placed footprint, rows, row bytes and total.
pub(super) fn footprint(device: &ID3D12Device, tex: &ID3D12Resource) -> (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64) {
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row, mut total) = (0u32, 0u64, 0u64);
    // SAFETY: out pointers to locals; one subresource.
    unsafe {
        let desc = tex.GetDesc();
        device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row), Some(&mut total));
    }
    (fp, rows, row, total)
}

/// Fills a texture (every array layer) with `data`, rows of `width` texels of 16 bytes,
/// and leaves it readable or, written by the program, in the unordered state.
fn fill(
    device: &ID3D12Device,
    cl: &ID3D12GraphicsCommandList,
    tex: &ID3D12Resource,
    kind: Kind,
    data: &[u32],
    keep: &mut Vec<ID3D12Resource>,
) -> Result<(), String> {
    let (w, _h, d) = kind.size();
    let layers = if kind.layered() { d } else { 1 };
    let depth = if layers == 1 { d } else { 1 };
    let row_texels = w as usize * kind.dwords();
    // SAFETY: the footprints are the device's for this texture; the upload buffer holds them all.
    unsafe {
        let desc = tex.GetDesc();
        let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); layers as usize];
        let mut rows = vec![0u32; layers as usize];
        let mut rowb = vec![0u64; layers as usize];
        let mut total = 0u64;
        device.GetCopyableFootprints(
            &desc,
            0,
            layers,
            0,
            Some(fps.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            Some(rowb.as_mut_ptr()),
            Some(&mut total),
        );
        let up = buffer(device, total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        let mut src = 0usize;
        for (l, fp) in fps.iter().enumerate() {
            for z in 0..depth as usize {
                for y in 0..rows[l] as usize {
                    let at = p.cast::<u8>().add(fp.Offset as usize + (z * rows[l] as usize + y) * fp.Footprint.RowPitch as usize);
                    std::ptr::copy_nonoverlapping(data[src..src + row_texels].as_ptr().cast::<u8>(), at, row_texels * 4);
                    src += row_texels;
                }
            }
        }
        up.Unmap(0, None);
        for (l, fp) in fps.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: l as u32 },
            };
            let s = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
            };
            cl.CopyTextureRegion(&dst, 0, 0, 0, &s, None);
        }
        let to = if kind.written() {
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        };
        cl.ResourceBarrier(&[transition(tex, D3D12_RESOURCE_STATE_COPY_DEST, to)]);
        keep.push(up);
    }
    Ok(())
}

pub(super) fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

/// Per written view, the texels (of 16 bytes) where some runs of the translation differ
/// from the first: the program's own races (lanes and groups that store to one texel of a
/// target of a third of the resolution, last writer wins), excluded from the comparison
/// and counted.
type Unstable = Vec<Vec<bool>>;

fn unstable(runs: &[Run]) -> Unstable {
    let first = &runs[0];
    first
        .outputs
        .iter()
        .enumerate()
        .map(|(k, (_, x))| {
            (0..x.len() / 16)
                .map(|t| runs[1..].iter().any(|r| r.outputs[k].1[16 * t..16 * t + 16] != x[16 * t..16 * t + 16]))
                .collect()
        })
        .collect()
}

/// Last-place distance of two f32 bit patterns of one sign (both finite), else `None`.
fn ulps(a: u32, b: u32) -> Option<u32> {
    let finite = |x: u32| x & 0x7F80_0000 != 0x7F80_0000;
    (a >> 31 == b >> 31 && finite(a) && finite(b)).then(|| a.abs_diff(b))
}

/// What two runs' written views differ in: the texels (of 16 bytes) that differ beyond
/// `ulp` last places in any component (the report lines), and the texels that differ
/// within it (counted, with the largest distance). The translation's own racing texels
/// are left out. Every written view is R32G32B32A32_FLOAT.
struct Compared {
    beyond: Vec<String>,
    near: usize,
    near_max: u32,
}

fn differences(a: &Run, b: &Run, list: &[Entry], skip: &Unstable, ulp: u32) -> Compared {
    let mut c = Compared { beyond: Vec::new(), near: 0, near_max: 0 };
    let word = |v: &[u8], i: usize| u32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap());
    for (k, ((n, x), (_, y))) in a.outputs.iter().zip(&b.outputs).enumerate() {
        let mut differ = Vec::new();
        for t in 0..x.len() / 16 {
            if skip[k][t] || x[16 * t..16 * t + 16] == y[16 * t..16 * t + 16] {
                continue;
            }
            let d = (0..4).map(|j| ulps(word(x, 4 * t + j), word(y, 4 * t + j))).try_fold(0u32, |m, u| u.map(|u| m.max(u)));
            match d {
                Some(d) if d <= ulp => {
                    c.near += 1;
                    c.near_max = c.near_max.max(d);
                }
                _ => differ.push(t),
            }
        }
        if !differ.is_empty() {
            let show = |b: &[u8], t: usize| -> String { (0..4).map(|j| format!("{:08x}", word(b, 4 * t + j))).collect::<Vec<_>>().join(" ") };
            let some: Vec<String> = differ.iter().take(4).map(|&t| format!("texel {t}: {} vs {}", show(x, t), show(y, t))).collect();
            c.beyond.push(format!(
                "table {} +{} ({:?}): {} texels differ; {}",
                list[*n].table,
                list[*n].byte,
                list[*n].kind,
                differ.len(),
                some.join("; ")
            ));
        }
    }
    c
}

pub(super) fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// The program translated as a launch translates it: the heap's null slot and title
/// limit set as `larp-gpu` descriptor.rs sets them for a heap of [`HEAP`] views; written
/// to `LARP_EQUIV_DUMP` when that is set.
pub(super) fn translate_as_launched(container: &str) -> HostShader {
    super::shader::set_view_heap_limit(HEAP - 1);
    super::shader::set_view_title_limit(TITLE_LIMIT);
    super::WHOLE_FORM.take();
    let mut translated = super::translate(&std::fs::read(container).expect("container")).expect("translate");
    let tried = super::WHOLE_FORM.take();
    if !tried.is_empty() {
        // (a form asked for and refused leaves the one without it: named, so that no comparison
        // is taken for one of the form asked for)
        eprintln!("{container}: LARP_LANE_EXACT's whole-wave form: {tried:?}");
    }
    if let Some(dump) = env("LARP_EQUIV_DUMP") {
        std::fs::write(&dump, &translated.dxil).expect("LARP_EQUIV_DUMP");
        eprintln!("wrote the translation to {dump}");
    }
    if let Some(other) = env("LARP_EQUIV_TRANSLATION") {
        translated.dxil = std::fs::read(&other).expect("LARP_EQUIV_TRANSLATION");
        eprintln!("the translation is replaced by {other}");
    }
    translated
}

/// `LARP_GATHER_BITS` on the device: each program of `LARP_EXACT_LIST` (the lines of
/// [`exact_replacements_on_the_device`], with `<table>:<byte>`, the view its gathers read packed
/// words from, in the replacement's place) on the same words behind a float view and behind an
/// integer view, which the card's gather gives unchanged. With the switch the two are equal bit
/// for bit; without it they differ, and so does the planted form (the texel beside the right one).
#[test]
#[ignore = "the title's programs, named by LARP_EXACT_LIST: run by hand on the device"]
fn gather_bits_on_the_device() {
    use super::ports::with_gather_bits;
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let cases: u32 = env("LARP_EXACT_CASES").map_or(6, |c| c.parse().expect("cases"));
    let text = std::fs::read_to_string(env("LARP_EXACT_LIST").expect("LARP_EXACT_LIST")).expect("the list");
    let host = Host::new().expect("device");
    let (mut bad, mut seen) = (Vec::new(), std::collections::BTreeSet::new());
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let [hash, container, views, at, x, y] = f[..] else { panic!("bad line {line:?}") };
        let (x, y): (u32, u32) = (x.parse().expect("groups x"), y.parse().expect("groups y"));
        let (table, byte) = at.split_once(':').expect("table:byte");
        let (table, byte): (usize, u32) = (table.parse().expect("table"), byte.parse().expect("byte"));
        let [off, on, planted] = [(false, false), (true, false), (true, true)].map(|(on, plant)| with_gather_bits(on, plant, || translate_as_launched(container)));
        assert_ne!(off.dxil, on.dxil, "{hash}: no gather of packed words");
        // (a program that reads the title's memory gets the scene there)
        let walk = off.root_srvs.contains(&super::shader::SLOT_MEMORY);
        // The words: a count above a byte (a small number, so a denormal), every bit pattern, NaNs.
        for (name, bits) in [("counts", (0, 0x3FFF)), ("any bits", (0, u32::MAX)), ("not numbers", (0x7F80_0000, 0x80FF_FFFF))] {
            let held = |kind: Kind| {
                let mut list = entries(&std::fs::read_to_string(views).expect("views"));
                let e = list.iter_mut().find(|e| e.table == table && e.byte == byte).expect("the view is in the list");
                (e.kind, e.bits) = (kind, Some(bits));
                list
            };
            let (float, whole) = (held(Kind::Tex2), held(Kind::Tex2U));
            let (mut written, mut n) = (0usize, [0usize; 3]);
            for case in 0..cases {
                VARY.set(Vary { seed: case + 1, edge: case % 3 == 1, wide: case % 3 == 2, y, walk, leaves: None });
                let run = |s: &HostShader, list: &[Entry]| run(&host, s, list, x, 1).unwrap_or_else(|e| panic!("{hash} case {case}: {e}"));
                let want = run(&off, &whole);
                written += want.outputs.iter().map(|o| o.1.len()).sum::<usize>();
                for (k, s) in [&off, &on, &planted].into_iter().enumerate() {
                    let got = run(s, &float);
                    n[k] += want.outputs.iter().zip(&got.outputs).map(|(a, b)| a.1.chunks(4).zip(b.1.chunks(4)).filter(|(a, b)| a != b).count()).sum::<usize>();
                }
            }
            eprintln!("{hash} {name}: dwords that differ from the integer view's: off {}, on {}, planted {} of {}", n[0], n[1], n[2], written / 4);
            if n[1] != 0 {
                bad.push(format!("{hash} {name}"));
            }
            // (a program whose gathered words reach no output of these scenes shows nothing)
            if n[0] > 0 && n[2] > 0 {
                seen.insert(hash.to_string());
            } else {
                eprintln!("{hash} {name}: NOT SHOWN, the controls reach no output");
            }
        }
    }
    VARY.set(Vary::default());
    eprintln!("shown on {} programs: {seen:?}", seen.len());
    assert!(bad.is_empty(), "not the integer view's words: {bad:?}");
    assert!(!seen.is_empty(), "the controls saw nothing in any program");
}

#[test]
#[ignore = "a title's program, named by LARP_EQUIV_CONTAINER and LARP_EQUIV_DUMP: run by hand"]
fn equiv_dump_translation() {
    let (Some(container), Some(_)) = (env("LARP_EQUIV_CONTAINER"), env("LARP_EQUIV_DUMP")) else {
        panic!("LARP_EQUIV_CONTAINER and LARP_EQUIV_DUMP name the program and where its translation goes");
    };
    // PERF-PORT-1: `LARP_EQUIV_LAUNCH_NV=1` sets the host facts an RTX 5080 launch sets
    // (`larp-gpu` host.rs: 32-lane waves, NVIDIA, native 16-bit ops) before translating, so the
    // dump is the launch's DXIL there (the offline numbers and the switch-off byte identity).
    if env("LARP_EQUIV_LAUNCH_NV").is_some() {
        super::set_host_max_wave(32);
        super::set_host_nvidia(true);
        super::set_host_native_fp16(true);
    }
    // A replacement for the existing compute oracle. Change only the
    // selected program's texture-store data to check output observability.
    if env("LARP_EQUIV_REG_PLANT").as_deref() == Some("1") {
        let before = super::bitcode::reg_budget::TEST.replace(Some((true, true)));
        translate_as_launched(&container);
        super::bitcode::reg_budget::TEST.set(before);
        return;
    }
    if env("LARP_EQUIV_JOIN_PLANT").is_some() {
        super::ports::with_mask_joins(true, true, || translate_as_launched(&container));
        return;
    }
    translate_as_launched(&container);
}

/// The forms `LARP_WAVE_WHOLE` and `LARP_LANE_EXACT` tried for `LARP_EQUIV_CONTAINER` as launched
/// (`LARP_EQUIV_LAUNCH_NV`), and what each said: why a program kept the form it has.
#[test]
#[ignore = "a program named by LARP_EQUIV_CONTAINER: run by hand"]
fn equiv_forms_said() {
    let Some(container) = env("LARP_EQUIV_CONTAINER") else { panic!("LARP_EQUIV_CONTAINER names the program") };
    if env("LARP_EQUIV_LAUNCH_NV").is_some() {
        super::set_host_max_wave(32);
        super::set_host_nvidia(true);
        super::set_host_native_fp16(true);
    }
    super::FORMS_SAID.take();
    let t = translate_as_launched(&container);
    eprintln!("{container}: {} bytes, digest {}", t.dxil.len(), blake3::hash(&t.dxil));
    for said in super::FORMS_SAID.take() {
        eprintln!("FORM {said}");
    }
}

/// One program's outputs against another's, over the units ([`Kind::unit`]) of one written view.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Exact {
    /// Units some run of the program changed from what the view held.
    touched: usize,
    /// Units that differ between the translation's own runs (its races).
    racing: usize,
    /// Units that differ, races left out; of them, those that are NaN on both sides.
    differ: usize,
    nan_bits: usize,
    /// For a view with races: the units as a multiset (a list whose order the lanes race for) differ,
    /// where the translation's own runs agree on it.
    set_differs: bool,
    /// The units that differ are the same multiset in another order (a list the lanes append to).
    order_only: bool,
    /// The first unit that differs: its index and the two values.
    first: Option<(usize, [u32; 4], [u32; 4])>,
}

fn exact_view(kind: Kind, held: &[u8], t: &[&[u8]], r: &[u8]) -> Exact {
    let u = kind.unit();
    let mut e = Exact::default();
    let value = |b: &[u8]| {
        let mut v = [0u32; 4];
        for (k, w) in b.chunks(4).enumerate() {
            v[k] = u32::from_le_bytes(w.try_into().unwrap());
        }
        v
    };
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    for i in 0..t[0].len() / u {
        let at = u * i..u * (i + 1);
        let (a, b) = (&t[0][at.clone()], &r[at.clone()]);
        e.touched += usize::from(t.iter().any(|t| t[at.clone()] != held[at.clone()]));
        if t[1..].iter().any(|t| t[at.clone()] != *a) {
            e.racing += 1;
        } else if a != b {
            let (a, b) = (value(a), value(b));
            if (0..4).all(|k| a[k] == b[k] || (nan(a[k]) && nan(b[k]))) {
                e.nan_bits += 1;
            } else {
                e.differ += 1;
                e.first = e.first.or(Some((i, a, b)));
            }
        }
    }
    if e.racing > 0 || e.differ > 0 {
        let set = |x: &[u8]| {
            let mut v: Vec<Vec<u8>> = x.chunks(u).map(<[u8]>::to_vec).collect();
            v.sort_unstable();
            v
        };
        let first = set(t[0]);
        let same = set(r) == first;
        e.set_differs = e.racing > 0 && t[1..].iter().all(|t| set(t) == first) && !same;
        e.order_only = e.differ > 0 && same;
    }
    e
}

/// Must fail where it must: a planted unit is found, a NaN's payload is told apart, a race is left
/// out, and a list in another order is the same set until one of its units is another.
#[test]
fn exact_view_sees_what_it_must() {
    let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let held = bytes(&[0; 8]);
    let a = bytes(&[1, 2, 3, 0x7FC0_0000, 5, 6, 7, 0]);
    let same = exact_view(Kind::RwRaw, &held, &[&a, &a], &a);
    assert_eq!(same, Exact { touched: 7, ..Exact::default() });
    let b = bytes(&[1, 2, 3, 0x7FC0_0001, 5, 6, 9, 0]);
    let e = exact_view(Kind::RwRaw, &held, &[&a, &a], &b);
    assert!(!e.order_only);
    assert_eq!((e.differ, e.nan_bits, e.first), (1, 1, Some((6, [7, 0, 0, 0], [9, 0, 0, 0]))));
    let swapped = bytes(&[2, 1, 3, 0x7FC0_0000, 5, 6, 7, 0]);
    let e = exact_view(Kind::RwRaw, &held, &[&a, &swapped], &swapped);
    assert_eq!((e.racing, e.differ, e.set_differs), (2, 0, false));
    let e = exact_view(Kind::RwRaw, &held, &[&a, &a], &swapped);
    assert_eq!((e.differ, e.order_only), (2, true));
    let other = bytes(&[2, 8, 3, 0x7FC0_0000, 5, 6, 7, 0]);
    assert!(exact_view(Kind::RwRaw, &held, &[&a, &swapped], &other).set_differs);
}

/// Every replacement named in `LARP_EXACT_LIST` (a line each: `<hash> <container> <views file>
/// <replacement's container> <groups x> <groups y>`; `#` a comment) against its translation as the
/// launch makes it, bit for bit, every written view compared: `LARP_EXACT_CASES` (default 12) input
/// sets each, one in three with the limits' values among its floats ([`SPECIAL`]), one in three
/// with floats of both signs. Nothing is excused: a difference is printed and counted, and the
/// test fails at the end with the programs that differ. A program whose translation changes no unit of a
/// view has not been tested there: the line says `NOT REACHED`. The control: the replacement on
/// other inputs must differ from the translation's first result.
#[test]
#[ignore = "the title's programs and the built replacements, named by LARP_EXACT_LIST: run by hand on the device"]
fn exact_replacements_on_the_device() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let cases: u32 = env("LARP_EXACT_CASES").map_or(12, |c| c.parse().expect("cases"));
    let text = std::fs::read_to_string(env("LARP_EXACT_LIST").expect("LARP_EXACT_LIST")).expect("the list");
    let mut host = Host::new().expect("device");
    let mut bad = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let [hash, container, views, replacement, x, y] = f[..] else { panic!("bad line {line:?}") };
        let (x, y): (u32, u32) = (x.parse().expect("groups x"), y.parse().expect("groups y"));
        // (`@pairs`, `@branches`, `@wide` in the name: held to the translation that rule makes)
        let rule = [("@pairs", Rule::LanePairs), ("@branches", Rule::ConsoleBranches), ("@wide", Rule::WaveWide)];
        super::by_hash::TEST_RULE.set(rule.into_iter().find(|r| hash.contains(r.0)).map(|r| r.1));
        let translated = translate_as_launched(container);
        let list = entries(&std::fs::read_to_string(views).expect("views"));
        let mut ours = HostShader { dxil: std::fs::read(replacement).expect("replacement"), ..translated.clone() };
        // A program whose translation walks the title's nodes: ours takes the host's structures instead.
        let walk = translated.root_srvs.contains(&super::shader::SLOT_MEMORY);
        if walk {
            ours.root_srvs.extend((0..sites::RTAS_VIEWS).map(|k| sites::SLOT_RTAS + k));
            ours.root_srvs.sort_unstable();
            ours.root_srvs.dedup();
            // (and the positions of the hit triangles, for those that read them: shaders/replace/README.md)
            ours.root_uavs.extend([sites::SLOT_RTAS, sites::SLOT_RTAS + 1, SLOT_POSITIONS]);
            ours.root_uavs.sort_unstable();
            ours.root_uavs.dedup();
        }
        let mut sum: Vec<(Exact, u32)> = Vec::new();
        let (mut ran, mut control, mut order) = (0, false, 0);
        let mut first: Option<Run> = None;
        for case in 0..cases {
            let vary = Vary { seed: case + 1, edge: case % 3 == 1, wide: case % 3 == 2, y, walk, leaves: None };
            VARY.set(vary);
            let got = (|| {
                let t = (0..3).map(|_| run(&host, &translated, &list, x, 1)).collect::<Result<Vec<_>, _>>()?;
                let r = run(&host, &ours, &list, x, 1)?;
                unsafe { host.device.GetDeviceRemovedReason() }.map_err(|e| format!("device lost: {e}"))?;
                Ok::<_, String>((t, r))
            })();
            let (t, r) = match got {
                Ok(g) => g,
                Err(why) => {
                    eprintln!("{hash} case {case}: NOT RUN: {why}");
                    // (a refusal is the same for every case; a lost device is not)
                    if why.contains("not made here") {
                        break;
                    }
                    match Host::new() {
                        Ok(h) => host = h,
                        Err(e) => panic!("{hash}: no device after case {case}: {e}"),
                    }
                    continue;
                }
            };
            ran += 1;
            sum.resize(t[0].outputs.len(), (Exact::default(), 0));
            for (k, (n, a)) in t[0].outputs.iter().enumerate() {
                let kind = list[*n].kind;
                let held: Vec<u8> = (0..a.len() / 4).flat_map(|i| word(&list[*n], *n, i).to_le_bytes()).collect();
                let runs: Vec<&[u8]> = t.iter().map(|t| t.outputs[k].1.as_slice()).collect();
                let e = exact_view(kind, &held, &runs, &r.outputs[k].1);
                let wrong = (e.differ > 0 && !e.order_only) || e.set_differs;
                order += u32::from(e.order_only);
                if let Some(dir) = env("LARP_EQUIV_KEEP").filter(|_| wrong) {
                    // (the translation's and the replacement's bytes of a view that differs, to look at)
                    let name = format!("{dir}/{hash}.{case}.{n}");
                    std::fs::write(format!("{name}.t"), runs[0]).expect("LARP_EQUIV_KEEP");
                    std::fs::write(format!("{name}.r"), &r.outputs[k].1).expect("LARP_EQUIV_KEEP");
                }
                if wrong && sum[k].1 < 3 {
                    eprintln!("{hash} case {case} {vary:?} table {} +{} {kind:?}: {e:x?}", list[*n].table, list[*n].byte);
                }
                let s = &mut sum[k];
                s.0.touched += e.touched;
                s.0.racing += e.racing;
                s.0.differ += e.differ;
                s.0.nan_bits += e.nan_bits;
                s.0.set_differs |= e.set_differs;
                s.1 += u32::from(wrong);
            }
            if let Some(first) = &first {
                control |= first.outputs.iter().zip(&r.outputs).any(|(a, b)| a.1 != b.1);
            } else {
                first = t.into_iter().next();
            }
        }
        let written: Vec<usize> = list.iter().enumerate().filter(|(_, e)| e.kind.written()).map(|(n, _)| n).collect();
        let (mut equal, mut reached) = (ran > 0, ran > 0);
        for (k, (e, c)) in sum.iter().enumerate() {
            let en = &list[written[k]];
            let say = if e.touched == 0 { "NOT REACHED" } else if *c > 0 { "DIFFERS" } else { "equal" };
            equal &= *c == 0;
            reached &= e.touched > 0;
            eprintln!(
                "{hash} table {} +{} {:?}: {say}: {} units written, {} racing, {} differ, {} NaN bits only, set differs {}, in {c} of {ran} cases",
                en.table, en.byte, en.kind, e.touched, e.racing, e.differ, e.nan_bits, e.set_differs
            );
        }
        let say = if !equal { "NOT EQUAL" } else if reached { "EQUAL" } else { "EQUAL WHERE REACHED" };
        eprintln!("{hash}: {say} ({ran} of {cases} cases ran, {order} views equal in another order, control {})", if control { "sees other inputs" } else { "SAW NOTHING" });
        if !equal {
            bad.push(hash.to_owned());
        }
    }
    VARY.set(Vary::default());
    assert!(bad.is_empty(), "not equal to their translation: {bad:?}");
}

/// The reflection traces among cut-out triangles ([`leaf_word`]), each line of `LARP_CUT_LIST`: `<hash> <container>
/// <views file> <the replacement> <the same spending the budget by distance, tools/near-first, with NF_COUNTS> <the
/// replacement with its barycentrics changed over> <groups x> <groups y>`, between tabs. `LARP_CUT_CASES` (default 9)
/// input sets, over the three paths. `LARP_CUT_ROWS` ends after that many of the rows, `LARP_CUT_RAY` prints one ray,
/// `LARP_CUT_DUMP` names a folder for both sides' records.
///
/// With a budget no ray spends, the order the candidates come in means nothing: both forms must write what the
/// translation writes, whose candidates come from its own walk of the title's nodes. (That the comparison sees a
/// fault is shown by the other rows, where the changed barycentrics must lie further from the title than the
/// replacement as it is; here no leaf is cut by its texture, so they change nothing.) One thing is let through: a hit distance (+576) apart by rounding, at most 1e-5 of its size, for the card's
/// own intersection is not the title's arithmetic. Class, instance, record, triangle, flags, barycentrics and every
/// other view must be the same to the bit.
///
/// Where a budget is spent, which leaf is taken untested hangs on the order, and no form equals the title's walk: its
/// own two trees do not agree either. That is a deviation, not a pass, and is printed as one, with how far each form
/// is from the title's walk of one tree and that walk from itself on the other. What these rows do demand: the form
/// that spends by distance writes the same from two host trees, and the replacement as it is does not (the control).
/// A run that kept no candidate, or with leaves to cut rejected none, has shown nothing and fails.
#[test]
#[ignore = "the title's programs and the built replacements, named by LARP_CUT_LIST: run by hand on the device"]
fn cut_outs_on_the_device() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let cases: u32 = env("LARP_CUT_CASES").map_or(9, |c| c.parse().expect("cases"));
    let text = std::fs::read_to_string(env("LARP_CUT_LIST").expect("LARP_CUT_LIST")).expect("the list");
    let host = Host::new().expect("device");
    let mut bad = Vec::new();
    for (passes, line) in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        let [hash, container, views, present, near, turned, x, y] = f[..] else { panic!("bad line {line:?}") };
        let (x, y): (u32, u32) = (x.parse().expect("groups x"), y.parse().expect("groups y"));
        let translated = translate_as_launched(container);
        assert!(translated.root_srvs.contains(&super::shader::SLOT_MEMORY), "{hash}: its translation walks no nodes");
        let list = entries(&std::fs::read_to_string(views).expect("views"));
        let ours = |path: &str| {
            let mut s = HostShader { dxil: std::fs::read(path).expect("replacement"), ..translated.clone() };
            s.root_srvs.extend((0..sites::RTAS_VIEWS).map(|k| sites::SLOT_RTAS + k));
            s.root_srvs.sort_unstable();
            s.root_srvs.dedup();
            s.root_uavs.extend([sites::SLOT_RTAS, sites::SLOT_RTAS + 1, SLOT_COUNTS, SLOT_POSITIONS]);
            s.root_uavs.sort_unstable();
            s.root_uavs.dedup();
            s
        };
        let (present, near, turned) = (ours(present), ours(near), ours(turned));
        // Units a view differs in ([`exact_view`]: a list the lanes append to may hold its records in another
        // order), by view, and the units the first side wrote.
        let apart = |a: &[Run; 2], b: &[Run; 2], views: &mut Vec<u32>| {
            let mut wrote = 0;
            views.resize(a[0].outputs.len(), 0);
            for (k, (n, o)) in a[0].outputs.iter().enumerate() {
                let held: Vec<u8> = (0..o.len() / 4).flat_map(|i| word(&list[*n], *n, i).to_le_bytes()).collect();
                let runs: Vec<&[u8]> = a.iter().map(|r| r.outputs[k].1.as_slice()).collect();
                let e = exact_view(list[*n].kind, &held, &runs, &b[0].outputs[k].1);
                wrote += e.touched as u32;
                if (e.differ > 0 && !e.order_only) || e.set_differs {
                    views[k] += e.differ.max(1) as u32;
                }
            }
            wrote
        };
        // (two of the programs hold every view 32 bytes before the others')
        let back = if list.iter().any(|e| e.table == 1 && e.byte == 640 && e.kind.written()) { 0 } else { 32 };
        let (records, distances) = (512 - back, 576 - back);
        // (one ray to print whether it differs or not)
        let only = env("LARP_CUT_RAY").map(|r| r.parse::<usize>().expect("LARP_CUT_RAY"));
        let rows = [(250, false, false), (250, false, true), (1, false, true), (2, false, true), (4, false, true), (12, false, true), (6, true, true)];
        for (budget, three, cut) in rows.into_iter().take(env("LARP_CUT_ROWS").map_or(7, |r| r.parse().expect("LARP_CUT_ROWS"))) {
            let (mut views, mut wrote, mut counts) = (vec![Vec::new(); 7], 0, [0u32; 4]);
            // Of the hit distances (+576), as it is and by distance against the title's walk, and the title's between
            // two trees: by how much they differ, of their size (to 1e-6, 1e-5, 1e-4, 1e-3, more; one side no hit).
            let mut far = [[0u32; 6]; 3];
            // And of the rays' records (+512, three dwords a ray): the rays, those that differ in class, instance,
            // record, triangle, flags, in a barycentric by more than its last bit and by that, and in the half distance.
            let mut fields = [[0u32; 9]; 3];
            for case in 0..cases {
                let go = |shader: &HostShader, tree: u32| -> [Run; 2] {
                    let leaves = Some(Leaves { budget, tree, three, cut, both: false, flat: false });
                    VARY.set(Vary { seed: case + 1, wide: case % 2 == 1, y, walk: true, leaves, ..Vary::default() });
                    std::array::from_fn(|_| run(&host, shader, &list, x, 1).unwrap_or_else(|e| panic!("{hash} case {case}: {e}")))
                };
                let (t0, t1) = (go(&translated, 0), go(&translated, 1));
                let (p0, p1, n0, n1) = (go(&present, 0), go(&present, 1), go(&near, 0), go(&near, 1));
                let b0 = go(&turned, 0);
                let of = [(&p0, &t0), (&n0, &t0), (&b0, &t0), (&p0, &p1), (&n0, &n1), (&t0, &t1), (&t0, &t0)];
                let mut written = 0;
                for (views, (a, b)) in views.iter_mut().zip(of) {
                    written = apart(a, b, views);
                }
                wrote += written;
                let mut shown = 0;
                for (which, (fields, (a, b))) in fields.iter_mut().zip([(&p0, &t0), (&n0, &t0), (&t0, &t1)]).enumerate() {
                    let of = |r: &Run| -> Vec<u32> {
                        let o = r.outputs.iter().find(|o| list[o.0].byte == records).expect("the rays' records");
                        let typed = list[o.0].kind.unit() / 4;
                        o.1.chunks(4 * typed).map(|w| u32::from_le_bytes(w[..4].try_into().unwrap())).collect()
                    };
                    let (a, b) = (of(&a[0]), of(&b[0]));
                    if which == 0 && !cut {
                        eprintln!("  case {case}: {} dwords of records", a.len());
                    }
                    if let Some(dir) = env("LARP_CUT_DUMP").filter(|_| which == 0) {
                        for (side, words) in [("ours", &a), ("title", &b)] {
                            let name = format!("{dir}/{hash}-{passes}-{case}-{cut}-{budget}-{side}.bin");
                            std::fs::write(name, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("LARP_CUT_DUMP");
                        }
                    }
                    for (ray, (a, b)) in a.chunks_exact(3).zip(b.chunks_exact(3)).enumerate() {
                        let n = list.iter().position(|e| e.kind.written() && e.byte == records).unwrap();
                        let held = |i: usize| word(&list[n], n, list[n].kind.unit() / 4 * i);
                        if (0..3).all(|k| a[k] == held(3 * ray + k) && b[k] == held(3 * ray + k)) {
                            continue;
                        }
                        fields[0] += 1;
                        let near = |s: u32, w: usize| ((a[w] >> s & 2047) as i32 - (b[w] >> s & 2047) as i32).abs();
                        let bary = near(16, 0).max(near(0, 2));
                        let wrong = [
                            a[0] >> 27 != b[0] >> 27,
                            (a[1] ^ b[1]) & 1023 != 0,
                            a[1] >> 17 != b[1] >> 17,
                            (a[2] ^ b[2]) & 0x0FFF_F800 != 0,
                            (a[2] ^ b[2]) & 0xF000_0000 != 0 || (a[0] ^ b[0]) & 0x8000 != 0,
                            bary > 1,
                            bary == 1,
                            (a[0] ^ b[0]) & 0x7FFF != 0,
                        ];
                        for (f, w) in fields[1..].iter_mut().zip(wrong) {
                            *f += u32::from(w);
                        }
                        if which == 0 && only.map_or(wrong[..6].contains(&true) && shown < 4, |o| o == ray) {
                            shown += 1;
                            let say = |w: &[u32]| {
                                format!(
                                    "class {} instance {} record {} triangle {} flags {:x} bary {} {} t {:04x} ({w:08x?})",
                                    w[0] >> 27, w[1] & 1023, w[1] >> 17, w[2] >> 11 & 0x1FFFF, w[2] >> 28, w[2] & 2047,
                                    w[0] >> 16 & 2047, w[0] & 0x7FFF
                                )
                            };
                            eprintln!("  case {case} ray {ray}: ours {} | the title {}", say(a), say(b));
                        }
                    }
                }
                let mut shown = 0;
                for (which, (far, (a, b))) in far.iter_mut().zip([(&p0, &t0), (&n0, &t0), (&t0, &t1)]).enumerate() {
                    for ((n, a), (_, b)) in a[0].outputs.iter().zip(&b[0].outputs).filter(|o| list[o.0.0].byte == distances) {
                        let unit = list[*n].kind.unit();
                        for (k, (a, b)) in a.chunks(unit).zip(b.chunks(unit)).enumerate().filter(|(_, (a, b))| a != b) {
                            let [a, b] = [a, b].map(|v| f32::from_le_bytes(v[..4].try_into().unwrap()));
                            let by = (a - b).abs() / a.abs().max(b.abs());
                            let class = if a <= 0.0 || b <= 0.0 || by.is_nan() {
                                5
                            } else {
                                [1e-6, 1e-5, 1e-4, 1e-3].iter().filter(|&&l| by > l).count()
                            };
                            far[class] += 1;
                            if which == 0 && class > 1 && shown < 6 {
                                shown += 1;
                                eprintln!("  case {case} distance {k}: ours {a:?} | the title {b:?}");
                            }
                        }
                    }
                }
                for (sum, n) in counts.iter_mut().zip(n0[0].counts) {
                    *sum += n;
                }
            }
            let sums: Vec<u32> = views.iter().map(|v| v.iter().sum()).collect();
            let [present_title, near_title, turned_title, present_trees, near_trees, title_trees, itself] = sums[..] else {
                unreachable!()
            };
            eprintln!("  hit distances apart, as it is / by distance / the title's two trees: {far:?}");
            eprintln!(
                "  rays, then those apart in class, instance, record, triangle, flags, barycentrics, their last bit, half \
                 distance, as it is / by distance / the title's two trees: {fields:?}"
            );
            let written: Vec<&Entry> = list.iter().filter(|e| e.kind.written()).collect();
            for (k, e) in written.iter().enumerate().filter(|(k, _)| views.iter().any(|v| v[*k] > 0)) {
                let of: Vec<u32> = views.iter().map(|v| v[k]).collect();
                eprintln!("  table {} +{} {:?}: {of:?}", e.table, e.byte, e.kind);
            }
            let name = format!("{hash} budget {budget}{}", if cut { "" } else { ", never cut" });
            eprintln!(
                "{name}{}: {wrote} units written; against the title's walk: as it is {present_title}, by \
                 distance {near_title}, barycentrics changed over {turned_title}; between two trees: as it is \
                 {present_trees}, by distance {near_trees}, the title's walk {title_trees}; by distance: candidates \
                 kept {}, taken untested {}, rejected {}, casts after the first {}",
                if three { " and a class-3 record" } else { "" },
                counts[0],
                counts[2],
                counts[1],
                counts[3]
            );
            assert_eq!(itself, 0);
            // Units apart in any view but the hit distances, whose rounding `far` sorts out.
            let others = |which: usize| -> u32 {
                written.iter().zip(&views[which]).filter(|(e, _)| e.byte != distances).map(|(_, n)| n).sum()
            };
            let fault = if cut {
                let other = fields[0][1..7].iter().max().unwrap();
                eprintln!("{name}: NOT THE TITLE'S where a budget is spent: at least {other} of {} rays hit something else", fields[0][0]);
                counts[1] == 0 || counts[2] == 0 || near_trees != 0 || present_trees == 0 || others(2) <= others(0)
            } else {
                let wrong = [0, 1].map(|which| others(which) + far[which][2..].iter().sum::<u32>());
                eprintln!("{name}: units apart by more than rounding: as it is {}, by distance {}", wrong[0], wrong[1]);
                wrote == 0 || fields[0][0] == 0 || counts[0] == 0 || counts[1] != 0 || counts[2] != 0 || wrong != [0, 0]
            };
            if fault {
                bad.push(name);
            }
        }
    }
    VARY.set(Vary::default());
    assert!(bad.is_empty(), "not as they must be: {bad:?}");
}

#[test]
#[ignore = "a title's program and a replacement, named by LARP_EQUIV_*: run by hand on the device"]
fn equiv_replacement_writes_what_the_translation_writes() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(container), Some(views), Some(replacement)) =
        (env("LARP_EQUIV_CONTAINER"), env("LARP_EQUIV_VIEWS"), env("LARP_EQUIV_REPLACEMENT"))
    else {
        panic!("LARP_EQUIV_CONTAINER, LARP_EQUIV_VIEWS and LARP_EQUIV_REPLACEMENT name the program, its views and the replacement");
    };
    let groups: u32 = env("LARP_EQUIV_GROUPS").map_or(16, |g| g.parse().expect("groups"));
    // Match equiv_dump_translation when comparing final launch DXIL files.
    if env("LARP_EQUIV_LAUNCH_NV").is_some() {
        super::set_host_max_wave(32);
        super::set_host_nvidia(true);
        super::set_host_native_fp16(true);
    }
    let translated = translate_as_launched(&container);
    let list = entries(&std::fs::read_to_string(&views).expect("views"));
    assert!(list.iter().any(|e| e.kind.written()), "no written view listed");
    let host = Host::new().expect("device");
    let with = |path: &str| HostShader { dxil: std::fs::read(path).expect("replacement"), ..translated.clone() };
    // DC-NATIVE-3: a constant-bank native runs its prepass first (LARP_EQUIV_PREPASS, the `prepass`
    // variant); LARP_EQUIV_PLANTED_PREPASS (NATIVE_PREPASS + NATIVE_PLANTED=1: every value's low bit
    // flipped) must then be caught with the good program, the control that the constants are read.
    let prepass: Option<Vec<u8>> = env("LARP_EQUIV_PREPASS").map(|p| std::fs::read(p).expect("prepass"));
    let pre = prepass.as_deref();
    let t = run(&host, &translated, &list, groups, 1).expect("the translation");
    // The positive control that the program ran and wrote: texels the translation
    // changed from what the views held.
    let t0 = t.outputs.iter().map(|(_, b)| b.len()).sum::<usize>();
    let changed: usize = t
        .outputs
        .iter()
        .map(|(n, b)| {
            let held: Vec<u8> = (0..b.len() / 4).flat_map(|i| word(&list[*n], *n, i).to_le_bytes()).collect();
            b.chunks(16).zip(held.chunks(16)).filter(|(x, y)| x != y).count()
        })
        .sum();
    eprintln!("the translation wrote {changed} texels of {}", t0 / 16);
    assert!(changed > 0, "the translation wrote nothing: the inputs do not reach its stores");
    if env("LARP_EQUIV_TIME_ONLY").is_some() {
        let mut a: Vec<f64> = (0..3).map(|_| run(&host, &translated, &list, groups, 8).expect("timing").us).collect();
        a.sort_by(f64::total_cmp);
        eprintln!("fill {:?}: translation {:.2} us a dispatch of {groups} groups, {changed} texels written", fill_range(), a[1]);
        return;
    }
    // The translation's own races: texels that differ between runs of the translation
    // itself are left out (and counted per view); every other byte of every written view
    // must match. A must-fail control below shows the rest is compared.
    let runs: u32 = env("LARP_EQUIV_RUNS").map_or(4, |r| r.parse().expect("runs"));
    let mut all = vec![t];
    for _ in 1..runs {
        all.push(run(&host, &translated, &list, groups, 1).expect("the translation again"));
    }
    let skip = unstable(&all);
    let t = &all[0];
    for (k, (n, b)) in t.outputs.iter().enumerate() {
        let racy = skip[k].iter().filter(|u| **u).count();
        eprintln!(
            "table {} +{} ({:?}): {} texels, {racy} differ between {runs} runs of the translation (its own races; left out)",
            list[*n].table,
            list[*n].byte,
            list[*n].kind,
            b.len() / 16
        );
    }
    let racy_total: usize = skip.iter().map(|v| v.iter().filter(|u| **u).count()).sum();
    assert!(racy_total < changed, "every written texel races: nothing stable left to compare");
    if env("LARP_EQUIV_EXACT_STABLE").is_some() {
        assert_eq!(racy_total, 0, "exact-output gate cannot omit any racing texel");
    }
    // LARP_EQUIV_ULP (default 0 = every byte): last places a float may differ by, for a
    // replacement compiled with IEEE strictness (dxc -Gis: every operation precise)
    // against a translation whose operations carry no precise mark, so the driver may
    // fuse its multiply-adds (one rounding where the replacement has two). Counted.
    let ulp: u32 = env("LARP_EQUIV_ULP").map_or(0, |u| u.parse().expect("ulp"));
    if env("LARP_EQUIV_EXACT_STABLE").is_some() {
        assert_eq!(ulp, 0, "exact-output gate requires bit-for-bit parity");
    }
    let r = run_with(&host, &with(&replacement), pre, &list, groups, 1).expect("the replacement");
    let diff = differences(t, &r, &list, &skip, ulp);
    eprintln!(
        "compared {} written views, {} bytes, {racy_total} racing texels left out; {} texels differ within {ulp} last places (largest {})",
        t.outputs.len(),
        t0,
        diff.near,
        diff.near_max
    );
    assert!(diff.beyond.is_empty(), "the replacement differs from the translation: {:#?}", diff.beyond);
    if let Some(planted) = env("LARP_EQUIV_PLANTED") {
        let p = run_with(&host, &with(&planted), pre, &list, groups, 1).expect("the planted replacement");
        let diff = differences(t, &p, &list, &skip, ulp);
        eprintln!("planted: {:?}", diff.beyond);
        assert!(!diff.beyond.is_empty(), "a planted wrong replacement was not caught: the comparison does not see the outputs");
        if pre.is_some() {
            let bad = env("LARP_EQUIV_PLANTED_PREPASS").expect("LARP_EQUIV_PLANTED_PREPASS: the must-fail prepass of a constant-bank native");
            let bad = std::fs::read(bad).expect("planted prepass");
            let p = run_with(&host, &with(&replacement), Some(&bad), &list, groups, 1).expect("the planted prepass");
            let diff = differences(t, &p, &list, &skip, ulp);
            eprintln!("planted prepass: {:?}", diff.beyond);
            assert!(!diff.beyond.is_empty(), "a planted wrong prepass was not caught: the program does not read the constants");
        }
    } else {
        panic!("LARP_EQUIV_PLANTED names the must-fail replacement: without it the comparison is not shown to see anything");
    }
    // Card time a dispatch, the two alternated (timing only: the targets read and
    // written keep changing, which both see alike).
    let reps: u32 = env("LARP_EQUIV_REPS").map_or(64, |r| r.parse().expect("reps"));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        a.push(run(&host, &translated, &list, groups, reps).expect("timing").us);
        b.push(run_with(&host, &with(&replacement), pre, &list, groups, reps).expect("timing").us);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (ta, tb) = (med(&mut a), med(&mut b));
    eprintln!(
        "card time a dispatch of {groups} groups (replacement: prepass included when set), median of 5 x {reps}: translation {ta:.2} us, replacement {tb:.2} us ({:.2}x); runs {a:.2?} / {b:.2?}",
        ta / tb
    );
}

/// GPU-RECOMPILE-1: translator switches as `LARP_EQUIV_SWITCHES` names them, a comma list
/// of `legacy`, `maxmin`, `clamp`, `f16=<form>`, `loads=<bits>` (unnamed = off), read as
/// (f16 form, legacy, loads, spec bits).
pub(super) fn switch_set(text: &str) -> (u8, bool, u32, u32) {
    super::xcost::parse_set(text, true).unwrap_or_else(|e| panic!("LARP_EQUIV_SWITCHES: {e}"))
}

/// PERF-PORT-1 item 3: `LARP_LOOP_EXIT` / `LARP_JOIN_EDGES` (ambrosia-works ca64b8f7, default
/// off) against the translation with both off, on the device, every written byte compared as
/// [`equiv_switches_write_what_the_translation_writes`] does, then both timed.
///
/// - `LARP_EQUIV_CONTAINER`, `LARP_EQUIV_VIEWS`, `LARP_EQUIV_GROUPS`, `LARP_EQUIV_RUNS`,
///   `LARP_EQUIV_ULP`, `LARP_EQUIV_REPS`: as there;
/// - `LARP_EQUIV_LOOP`: `exit`, `edges` or `both`, the switches on.
///
/// The must-fail control is each switch's planted wrong form (`emit::loop_plant`): it must
/// differ, or the comparison is not shown to reach what the switch changed. A program the
/// switches leave as it is is reported (NO EVENT) and not compared.
#[test]
#[ignore = "a title's program, named by LARP_EQUIV_*: run by hand on the device"]
fn equiv_loop_switches_write_what_the_translation_writes() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(container), Some(views), Some(which)) =
        (env("LARP_EQUIV_CONTAINER"), env("LARP_EQUIV_VIEWS"), env("LARP_EQUIV_LOOP"))
    else {
        panic!("LARP_EQUIV_CONTAINER, LARP_EQUIV_VIEWS and LARP_EQUIV_LOOP name the program, its views and the switches");
    };
    let (exit, edges) = match which.as_str() {
        "exit" => (true, false),
        "edges" => (false, true),
        "both" => (true, true),
        other => panic!("LARP_EQUIV_LOOP={other}: exit, edges or both"),
    };
    let plant = if exit { super::PLANT_LOOP_EXIT } else { 0 } | if edges { super::PLANT_JOIN_EDGES } else { 0 };
    let groups: u32 = env("LARP_EQUIV_GROUPS").map_or(16, |g| g.parse().expect("groups"));
    let off = super::with_loop_switches(false, false, || translate_as_launched(&container));
    let on = super::with_loop_switches(exit, edges, || translate_as_launched(&container));
    let planted =
        super::with_loop_switches(exit, edges, || super::with_loop_plant(plant, || translate_as_launched(&container)));
    eprintln!(
        "LARP_EQUIV_LOOP={which}: {} -> {} bytes of DXIL (planted {}); on {} off",
        off.dxil.len(),
        on.dxil.len(),
        planted.dxil.len(),
        if on.dxil == off.dxil { "==" } else { "!=" }
    );
    if on.dxil == off.dxil {
        eprintln!("NO EVENT: the switches change nothing in this program (nothing compared, nothing timed)");
        return;
    }
    assert_ne!(planted.dxil, on.dxil, "nothing planted: the switches' sites were not reached");
    let list = entries(&std::fs::read_to_string(&views).expect("views"));
    assert!(list.iter().any(|e| e.kind.written()), "no written view listed");
    let host = Host::new().expect("device");
    let runs: u32 = env("LARP_EQUIV_RUNS").map_or(4, |r| r.parse().expect("runs"));
    let mut all = Vec::new();
    for _ in 0..runs.max(1) {
        all.push(run(&host, &off, &list, groups, 1).expect("the translation"));
    }
    let skip = unstable(&all);
    let t = &all[0];
    let written: usize = t.outputs.iter().map(|(_, b)| b.len() / 16).sum();
    let racy: usize = skip.iter().map(|v| v.iter().filter(|u| **u).count()).sum();
    assert!(racy < written, "every written texel races: nothing stable left to compare");
    let ulp: u32 = env("LARP_EQUIV_ULP").map_or(0, |u| u.parse().expect("ulp"));
    let r = run(&host, &on, &list, groups, 1).expect("the switched translation");
    let diff = differences(t, &r, &list, &skip, ulp);
    eprintln!(
        "compared {} written views, {written} texels, {racy} racing left out; {} texels differ beyond {ulp} last places, {} within (largest {})",
        t.outputs.len(),
        diff.beyond.len(),
        diff.near,
        diff.near_max
    );
    assert!(diff.beyond.is_empty(), "the switched translation differs from the translation: {:#?}", diff.beyond);
    let p = run(&host, &planted, &list, groups, 1).expect("the planted translation");
    let pd = differences(t, &p, &list, &skip, ulp);
    eprintln!("planted: {} texels differ (views, with the texels: {:?})", pd.beyond.len(), pd.beyond);
    assert!(
        !pd.beyond.is_empty(),
        "the planted form was not caught: what the switch changed does not reach the compared outputs with these inputs (absence of observation, not a pass)"
    );
    let reps: u32 = env("LARP_EQUIV_REPS").map_or(64, |r| r.parse().expect("reps"));
    // A correctness-only run still requires both exact agreement and a detected mutation.
    if reps == 0 {
        eprintln!("timing disabled by LARP_EQUIV_REPS=0");
        return;
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        a.push(run(&host, &off, &list, groups, reps).expect("timing").us);
        b.push(run(&host, &on, &list, groups, reps).expect("timing").us);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (ta, tb) = (med(&mut a), med(&mut b));
    eprintln!("card time a dispatch of {groups} groups, median of 5 x {reps}: off {ta:.2} us, {which} {tb:.2} us ({:.3}x)", ta / tb);
}

/// OWN-LEADS-1 B: `LARP_EQUIV_BASE=launch` compares against the launch's own translation (the
/// play flags in this process's environment: the runner exports the play launcher's `-Set`
/// and its fixed `LARP_*`), not against every switch off, and translates as on the RTX 5080.
pub(super) fn launch_base() -> bool {
    env("LARP_EQUIV_BASE").as_deref() == Some("launch")
}

/// The program's hash from a container's file name (`<16 hex>.<stage>.cdxil`), if it has one.
pub(super) fn container_hash(container: &str) -> Option<u64> {
    let name = std::path::Path::new(container).file_name()?.to_str()?;
    u64::from_str_radix(name.get(..16)?, 16).ok().filter(|h| *h != 0)
}

/// Under [`launch_base`]: `(base, set on top)`, after checking that the base given as overrides
/// translates `containers` byte for byte as the plain launch does, and that
/// `LARP_RECOMPILE=best` listing each program with `raw` translates it as `set on top` does.
pub(super) fn launch_sets(containers: &[&str], raw: super::xcost::Set) -> (super::xcost::Set, super::xcost::Set) {
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let base = super::xcost::launch_set();
    let on = super::xcost::on_top(base, raw);
    eprintln!("LARP_EQUIV_BASE=launch: base {base:?}, with the set {on:?}");
    for c in containers {
        let plain = translate_as_launched(c).dxil;
        assert!(translate_switched(c, base).dxil == plain, "{c}: the launch's switches given as overrides do not translate as the launch (launch_set misses a switch)");
        if let Some(h) = container_hash(c) {
            let best = {
                let _b = super::xcost::BestOverride::set(h, raw);
                let _e = super::by_hash::enter_hash(h);
                translate_as_launched(c).dxil
            };
            let with = {
                let _e = super::by_hash::enter_hash(h);
                translate_switched(c, on).dxil
            };
            assert!(best == with, "{c}: LARP_RECOMPILE=best listing {h:016x} does not translate as the measured set on the launch");
            eprintln!("{c}: base = the launch's translation, LARP_RECOMPILE=best = the measured form (both byte for byte)");
        }
    }
    (base, on)
}

/// The program translated as a launch translates it with switches `set` on this thread.
pub(super) fn translate_switched(container: &str, set: (u8, bool, u32, u32)) -> HostShader {
    let _o = super::xcost::Override::set(set.0, set.1, set.2);
    let _s = super::xcost::SpecOverride::set(set.3);
    translate_as_launched(container)
}

/// GPU-RECOMPILE-1: the translation with translator switches on against the translation
/// with every switch off, on the device, every written byte compared (as
/// [`equiv_replacement_writes_what_the_translation_writes`], whose inputs and views it
/// takes), then both timed. The switches leave the program's interface as it is, so both
/// run with one root signature.
///
/// - `LARP_EQUIV_SWITCHES`: the switches on ([`switch_set`]), e.g. `legacy,maxmin,clamp`.
///   The must-fail control is the same set with each site a pass left out made wrong
///   (`xcost::SPEC_PLANT`): it must differ, or the comparison is not shown to see the sites
///   (a set that leaves nothing out of this program is reported and not compared: no event,
///   said as such). A `probe-*` entry (tests only) leaves out every site of a pattern
///   whether proved or not: NOT exact; its run prints the differences and the time and
///   asserts nothing about equality (the upper bound of what the pattern costs).
/// - `LARP_EQUIV_VODKA`: clean-up passes of `LARP_VODKA_PASSES` too (see the body).
/// - `LARP_EQUIV_TRANSLATE=1`: the translations alone, without a device (see the body).
#[test]
#[ignore = "a title's program and translator switches, named by LARP_EQUIV_*: run by hand on the device"]
fn equiv_switches_write_what_the_translation_writes() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(container), Some(views), Some(switches)) =
        (env("LARP_EQUIV_CONTAINER"), env("LARP_EQUIV_VIEWS"), env("LARP_EQUIV_SWITCHES"))
    else {
        panic!("LARP_EQUIV_CONTAINER, LARP_EQUIV_VIEWS and LARP_EQUIV_SWITCHES name the program, its views and the switches");
    };
    let set = switch_set(&switches);
    let probe = set.3 & (super::xcost::SPEC_PROBE_LEGACY | super::xcost::SPEC_PROBE_MAXMIN) != 0;
    let groups: u32 = env("LARP_EQUIV_GROUPS").map_or(16, |g| g.parse().expect("groups"));
    // OWN-LEADS-1 B: against the launch's translation, with the set on top of its switches
    let (base, set) = if launch_base() { launch_sets(&[&container], set) } else { ((super::xcost::F16_BITS, false, 0, 0), set) };
    let keep_cuts = if launch_base() { super::xcost::SPEC_PLANT_KEEP_CUTS } else { 0 };
    let off = translate_switched(&container, base);
    let before = (super::xcost::counts(), super::xcost::spec_counts());
    let uni_before = super::xcost::uniform_counts();
    let (rm_before, lat_before) = (super::xcost::remat_counts(), super::xcost::latency_counts());
    let sink_before = super::xcost::sink_counts();
    // `LARP_EQUIV_VODKA` (DRAW-TIME-1): these pass bits of `LARP_VODKA_PASSES` too in the
    // switched form, `1` for `LARP_VODKA_FOR` naming the program, as the game sets it: bits alone
    // do nothing to a program outside the launch's `LARP_XLATE_SCOPE`. The wrong form is then
    // wrong in these passes alone, so a set the launch has on already tests them by themselves.
    let named = env("LARP_EQUIV_VODKA").is_some_and(|v| v.trim() == "1");
    let vodka = env("LARP_EQUIV_VODKA").map_or(0, |v| match v.trim() {
        "1" => super::ports::VODKA_FOR_PASSES,
        n => n.parse::<u32>().expect("LARP_EQUIV_VODKA: 1 or pass bits") & super::ports::VODKA_ALL,
    });
    let switched = |spec: u32, plant: u32| {
        let made = || translate_switched(&container, (set.0, set.1, set.2, spec));
        match (vodka, named) {
            (0, _) => made(),
            (_, true) => super::ports::with_vodka_for(Some("1"), || super::ports::with_vodka_plant(plant, made)),
            _ => super::ports::with_vodka_passes(vodka, plant, made),
        }
    };
    let on = switched(set.3, 0);
    let sink = super::xcost::sink_counts();
    eprintln!(
        "sink: {} candidates, {} moved to another block, {} moved down in their block; refusals since the start {:?}",
        sink.0 - sink_before.0, sink.1 - sink_before.1, sink.2 - sink_before.2, super::xcost::sink_refusals()
    );
    let after = (super::xcost::counts(), super::xcost::spec_counts());
    let uni_after = super::xcost::uniform_counts();
    let (rm, lat) = (super::xcost::remat_counts(), super::xcost::latency_counts());
    eprintln!(
        "remat: {} values read in another block, {} copies made, {} reading blocks left alone; latency: {} reads seen, {} issued above their branch, {} loop reads seen, {} next-step reads issued",
        rm.0 - rm_before.0, rm.1 - rm_before.1, rm.2 - rm_before.2,
        lat.0 - lat_before.0, lat.1 - lat_before.1, lat.2 - lat_before.2, lat.3 - lat_before.3
    );
    eprintln!("latency refusals since the start: {:?}", super::xcost::latency_refusals());
    eprintln!(
        "uniform reads {} seen / {} marked, {} branches marked, {} wave tests folded",
        uni_after.0 - uni_before.0, uni_after.1 - uni_before.1, uni_after.2 - uni_before.2, uni_after.3 - uni_before.3
    );
    eprintln!(
        "switches {switches}: legacy guards {} seen / {} left out; max/min fixes {} / {}; clamps {} / {}; {} -> {} bytes of DXIL",
        after.0.1 - before.0.1,
        after.0.2 - before.0.2,
        after.1.0 - before.1.0,
        after.1.1 - before.1.1,
        after.1.2 - before.1.2,
        after.1.3 - before.1.3,
        off.dxil.len(),
        on.dxil.len()
    );
    if on.dxil == off.dxil {
        eprintln!("NO EVENT: the switches change nothing in this program (nothing compared, nothing timed)");
        return;
    }
    // `LARP_EQUIV_TRANSLATE=1`: the translations alone, no device: whether the set changes the
    // program and whether its planted fault is in the wrong form.
    if env("LARP_EQUIV_TRANSLATE").is_some_and(|v| v == "1") {
        if named {
            let placed: Vec<usize> = (1..=5).filter(|r| switched(set.3, super::ports::SELECT_TREE_RULES[r - 1]).dxil != on.dxil).collect();
            eprintln!("translated only: changed, by the rules {placed:?}");
        } else {
            let planted = if vodka != 0 { switched(set.3, vodka) } else { switched(set.3 | super::xcost::SPEC_PLANT | keep_cuts, 0) };
            eprintln!("translated only: changed, planted fault {}", if planted.dxil == on.dxil { "NOT PLACED" } else { "placed" });
        }
        return;
    }
    let list = entries(&std::fs::read_to_string(&views).expect("views"));
    assert!(list.iter().any(|e| e.kind.written()), "no written view listed");
    // Phase lines: run2 (12-10 23:56) ended six arms with exit code 1 and no panic text at
    // different points (U_Lim: an outside kill or the driver); the last phase line says where.
    eprintln!("phase: device");
    let host = Host::new().expect("device");
    eprintln!("phase: translation runs");
    let runs: u32 = env("LARP_EQUIV_RUNS").map_or(4, |r| r.parse().expect("runs"));
    let mut all = Vec::new();
    for _ in 0..runs.max(1) {
        all.push(run(&host, &off, &list, groups, 1).expect("the translation"));
    }
    let skip = unstable(&all);
    let t = &all[0];
    let written: usize = t.outputs.iter().map(|(_, b)| b.len() / 16).sum();
    let racy: usize = skip.iter().map(|v| v.iter().filter(|u| **u).count()).sum();
    assert!(racy < written, "every written texel races: nothing stable left to compare");
    let ulp: u32 = env("LARP_EQUIV_ULP").map_or(0, |u| u.parse().expect("ulp"));
    let r = run(&host, &on, &list, groups, 1).expect("the switched translation");
    let diff = differences(t, &r, &list, &skip, ulp);
    eprintln!(
        "compared {} written views, {written} texels, {racy} racing left out; {} texels differ beyond {ulp} last places, {} within (largest {})",
        t.outputs.len(),
        diff.beyond.len(),
        diff.near,
        diff.near_max
    );
    if named {
        // one planted fault for each rule of the pass that this program meets: all must be seen
        assert!(diff.beyond.is_empty(), "the switched translation differs from the translation: {:#?}", diff.beyond);
        let (mut placed, mut unseen) = (0, Vec::new());
        for rule in 1..=5 {
            let planted = switched(set.3, super::ports::SELECT_TREE_RULES[rule - 1]);
            if planted.dxil == on.dxil {
                continue;
            }
            placed += 1;
            let p = run(&host, &planted, &list, groups, 1).expect("the planted translation");
            let seen = differences(t, &p, &list, &skip, ulp).beyond.len();
            eprintln!("planted in rule {rule}: {seen} texels differ");
            if seen == 0 {
                unseen.push(rule);
            }
        }
        eprintln!("planted: rules placed {placed}, not seen {unseen:?}");
        assert!(placed > 0, "nothing planted: the pass changed this program by no rule");
        // (timed all the same; the verdict on the unseen ones is the line above)
    } else if !probe {
        assert!(diff.beyond.is_empty(), "the switched translation differs from the translation: {:#?}", diff.beyond);
        let planted = if vodka != 0 { switched(set.3, vodka) } else { switched(set.3 | super::xcost::SPEC_PLANT | keep_cuts, 0) };
        assert_ne!(planted.dxil, on.dxil, "nothing planted: no site a pass left out (the f16 / loads switches have no plant here: use equiv_replacement_writes_what_the_translation_writes with LARP_EQUIV_PLANTED)");
        eprintln!("phase: planted run");
        let p = run(&host, &planted, &list, groups, 1).expect("the planted translation");
        let pd = differences(t, &p, &list, &skip, ulp);
        eprintln!("planted: {} texels differ (views, with the texels: {:?})", pd.beyond.len(), pd.beyond);
        assert!(!pd.beyond.is_empty(), "the planted form was not caught: the sites left out do not reach the compared outputs with these inputs (absence of observation, not a pass)");
    }
    let reps: u32 = env("LARP_EQUIV_REPS").map_or(64, |r| r.parse().expect("reps"));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for round in 0..5 {
        eprintln!("phase: timing round {round}");
        a.push(run(&host, &off, &list, groups, reps).expect("timing").us);
        b.push(run(&host, &on, &list, groups, reps).expect("timing").us);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (ta, tb) = (med(&mut a), med(&mut b));
    eprintln!(
        "card time a dispatch of {groups} groups, median of 5 x {reps}: translation {ta:.2} us, switches {switches} {tb:.2} us ({:.3}x){}; runs {a:.2?} / {b:.2?}",
        ta / tb,
        if probe { " [PROBE: not exact, an upper bound of the pattern's cost]" } else { "" }
    );
}

/// TRANSLATOR-2 (`LARP_WAVE_WHOLE`): the card time of a program as it is translated and as two
/// console lanes to a thread, every other switch as the environment has it, on the inputs of
/// `LARP_EQUIV_VIEWS`. The two write different bytes where the halves decide apart, which is why
/// the form exists: the count is printed and nothing is asserted about it.
#[test]
#[ignore = "a title's program, named by LARP_EQUIV_CONTAINER and LARP_EQUIV_VIEWS: run by hand"]
fn wave_whole_card_time() {
    use super::ports::{WAVE_AS_IS, WAVE_PAIRS, WAVE_WHOLE, with_wave_whole};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(container), Some(views)) = (env("LARP_EQUIV_CONTAINER"), env("LARP_EQUIV_VIEWS")) else {
        panic!("LARP_EQUIV_CONTAINER and LARP_EQUIV_VIEWS name the program and its views");
    };
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let form = |v: u8| with_wave_whole(v, || translate_as_launched(&container));
    // (`LARP_EQUIV_FORM=exchange`: halves that exchange, where the pairs do not take the program)
    let exchange = env("LARP_EQUIV_FORM").is_some_and(|f| f == "exchange");
    let (off, on) = (form(WAVE_AS_IS), form(if exchange { WAVE_WHOLE } else { WAVE_PAIRS }));
    assert_ne!(off.dxil, on.dxil, "the form changes nothing in this program");
    if exchange {
        assert_eq!(form(WAVE_PAIRS).dxil, off.dxil, "the pairs take this program: no halves that exchange");
    }
    let groups: u32 = env("LARP_EQUIV_GROUPS").map_or(4096, |g| g.parse().expect("groups"));
    let reps: u32 = env("LARP_EQUIV_REPS").map_or(64, |r| r.parse().expect("reps"));
    let list = entries(&std::fs::read_to_string(&views).expect("views"));
    let host = Host::new().expect("device");
    let (a, b) = (run(&host, &off, &list, groups, 1).expect("as it is"), run(&host, &on, &list, groups, 1).expect("pairs"));
    let differ = differences(&a, &b, &list, &unstable(std::slice::from_ref(&a)), 0);
    let (mut t_off, mut t_on) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        t_off.push(run(&host, &off, &list, groups, reps).expect("timing").us);
        t_on.push(run(&host, &on, &list, groups, reps).expect("timing").us);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (m_off, m_on) = (med(&mut t_off), med(&mut t_on));
    eprintln!(
        "card time of {groups} groups, median of 5 x {reps}: as it is {m_off:.2} us ({} bytes), as one wave {m_on:.2} us ({} bytes), {:.2}x the time; {} views differ; runs {t_off:.2?} / {t_on:.2?}",
        off.dxil.len(),
        on.dxil.len(),
        m_on / m_off,
        differ.beyond.len()
    );
}

#[test]
#[ignore = "requires play flags, LARP_RECOMPILE=best and LARP_OWN_CONTAINERS"]
fn own_real_best_table() {
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let root = std::path::PathBuf::from(env("LARP_OWN_CONTAINERS").unwrap());
    assert!(super::xcost::recompile_best_on());
    let rows = super::xcost::parse_best(super::xcost::BEST_TABLE);
    let listed = rows.len();
    assert!(listed >= 3, "the table lost a row");
    for (h, set) in rows {
        let path = root.join(format!("{h:016x}.compute.cdxil"));
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(super::by_hash::hash(&crate::Container::parse(&bytes).unwrap()), h);
        let c = path.to_str().unwrap();
        let real = translate_as_launched(c).dxil;
        let base = super::xcost::launch_set();
        assert!(real == translate_switched(c, super::xcost::on_top(base, set)).dxil);
        assert!(real != translate_switched(c, base).dxil);
        eprintln!("{h:016x} real best differs from base and matches measured form");
    }
    assert_eq!(super::xcost::best_count(), listed);
}

/// Real probe resolve, stock and optimized with identical host facts. Require
/// a smaller translation and an observable error from taking the wrong arm.
#[test]
#[ignore = "LARP_NATIVE_DIR with the 34fb51b8 container, DXC and a wave32 device"]
fn probe_exec_34fb51b8_bit_parity() {
    use super::bitcode::reg_budget::with_probe_exec;
    use super::native_dc2_tests as dc;
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_max_wave(32);
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let dir = std::path::PathBuf::from(env("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR"));
    let container = std::fs::read(dir.join("34fb51b8a0312e82.cdxil")).expect("34fb51b8 container");
    let [off, on, wrong] = [(false, false), (true, false), (true, true)]
        .map(|(enable, plant)| with_probe_exec(enable, plant, || dc::translate_as_launched(&container)));
    let stock = dc::dumpbin(&off.dxil);
    let candidate = dc::dumpbin(&on.dxil);
    let selects = |ir: &str| ir.matches(" = select i1 ").count();
    eprintln!("34fb51b8: selects {} -> {}, bytes {} -> {}", selects(&stock), selects(&candidate), off.dxil.len(), on.dxil.len());
    assert!(selects(&candidate) < selects(&stock), "no EXEC selects removed");
    assert!(wrong.dxil != on.dxil, "no wrong-arm control");
    let typed = dc::typed_entries(&stock);
    let host = Host::new().expect("device");
    let (root, a) = host.compute_pipeline(&off).expect("stock pipeline");
    let b = host.compute_pipeline_with(&root, &on.dxil).expect("optimized pipeline");
    let bad = host.compute_pipeline_with(&root, &wrong.dxil).expect("wrong-arm pipeline");
    let mut caught = false;
    for mode in 0..5 {
        let case = dc::case_34fb(&typed, 64, 32, 300 + u64::from(mode), mode);
        let run = |p: &ID3D12PipelineState| dc::run(&host, &root, &off, &[p], &case, 1, None);
        let expected = run(&a);
        let actual = run(&b);
        let (_, wrote, _, _) = dc::coverage(&expected);
        assert!(wrote > 0, "case {mode}: no writes");
        assert!(expected.written == actual.written, "case {mode}: {} differing words", dc::compare(&expected, &actual, 0.0, 0.0).differ);
        caught |= expected.written != run(&bad).written;
        eprintln!("34fb51b8 case {mode}: {wrote} written, bit-equal");
    }
    assert!(caught, "no case observed the wrong arm");
}
