//! TRANSLATOR-2, piece 2c, the title's own programs: whole compute programs, translated by the production path ([`translate`]) and dispatched on the card,
//! against the reference ([`crate::reference`]) running the console's machine code.
//!
//! Nothing is captured from a title: every view the program's own record names is made up here,
//! its values from a seed ([`made`]), once as console memory with the console's descriptors
//! and once as host resources with the host's views. What the record does not say (the records of
//! a view, the format of a typed one, its bounds rule) is chosen so that both sides mean the same
//! ([`Shape`]); a difference outside a view's bounds is therefore this test's choice, not proof.
//!
//! An image is four floats a texel with one mip level; its dimension is that of the first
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
//! program's own race and is left out, counted. A program the reference does not end, refuses or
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
//! - `LARP_TITLE_CORNER`: 1 or 2, other values in a pixel program's flat inputs ([`first_corner`]);
//! - `LARP_TITLE_ROUND`: a pixel program's colours against the reference's halves as they leave it
//!   (`LARP_EXPORT_HALF`): `half`, rounded by the translation for float targets, every bit; `cut`,
//!   for fixed-point ones, as 10 bits and as 8 of sRGB keep them; `none`, not rounded: the control,
//!   which has to differ.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::super::super::shader::{USER_GROUP_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO};
use super::super::super::ports::{ExportRounding, with_export_rounding};
use super::super::super::{SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, is_direct_constant_slot, translate, translated_program};
use super::*;
use crate::dxbc::Container;
use crate::native::Usage;
use crate::reference::{CODE, Dispatch, Memory, Order, Param, Start, Wanted, asked, mistaken, run_from as reference, unmade};

/// The bytes of every made-up view.
const BYTES: usize = 0x4000;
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
const AREA_STEP: u64 = 0x1_0000;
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
    /// An image of the console's instruction dimension: 0 to 2 for 1D to 3D, 5 for a 2D array.
    Image(u8),
}

impl Shape {
    /// The view's stride, records, bounds rule and format on the console.
    fn console(self) -> (u32, u32, u32, u32) {
        let n = BYTES as u32;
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
            Shape::Unmade | Shape::Image(_) => unreachable!("an image is no buffer"),
        }
    }
    fn image(self) -> bool {
        matches!(self, Shape::Unmade | Shape::Image(_))
    }
    /// Width, height, and depth or layers. A row is a multiple of 256 bytes, as both sides have it.
    fn size(self) -> [u32; 3] {
        match self {
            Shape::Image(0) => [64, 1, 1],
            Shape::Image(2 | 5) => [16, 16, 4],
            _ => [32, 32, 1],
        }
    }
    /// The textures copied one by one: an array's layers.
    fn layers(self) -> u32 {
        if self == Shape::Image(5) { self.size()[2] } else { 1 }
    }
    /// What the table holds of view `k` at `at`.
    fn words(self, k: usize, at: u64) -> Vec<u32> {
        let kind = match self {
            Shape::Unmade => return unmade(k as u32).to_vec(),
            Shape::Image(0) => 8,
            Shape::Image(1) => 9,
            Shape::Image(2) => 10,
            Shape::Image(_) => 13,
            _ => return self.descriptor(at).to_vec(),
        };
        let [w, h, d] = self.size().map(|n| n - 1);
        let select = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        vec![(at >> 8) as u32, (at >> 40) as u32 | 77 << 20 | (w & 3) << 30, w >> 2 | h << 14, select | kind << 28, d, 0, 0, 0]
    }
    /// Dword `i` of view `k`.
    fn held(self, seed: u32, k: usize, i: usize) -> u32 {
        if !self.image() {
            return made(seed, k, i, self.columns());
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
            Wanted::Image(dim @ (0..=2 | 5)) => Shape::Image(dim),
            Wanted::Image(dim) => return Err(format!("an image of dimension {dim}")),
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
            _ => 0,
        }
    }
    /// The bytes of its memory that the card's resource has: all of a buffer's, an image's texels.
    fn kept(self) -> usize {
        if self.image() { self.size().iter().product::<u32>() as usize * 16 } else { BYTES }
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
            Shape::Constants => BYTES / 4,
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
            (ResourceType::Srv | ResourceType::Uav, s) if s % 4 == 0 && s as usize <= BYTES => Shape::Structured(s),
            (kind, s) => return Err(format!("a {kind:?} of stride {s}")),
        };
        let view = View { place, shape, written: u.kind == ResourceType::Uav };
        if let Some(old) = views.insert(place, view.clone())
            && (old.shape != view.shape || old.written != view.written)
        {
            return Err(format!("two kinds of view at {place:?}"));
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
    let mut all: Vec<Vec<u32>> = (0..b.views.len()).map(|k| (0..BYTES / 4).map(|i| b.views[k].shape.held(seed, k, i)).collect()).collect();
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
    /// By export target: the output element, and the first of its channels in the target.
    exports: BTreeMap<u8, Vec<(u32, u8, u8)>>,
}

/// The dwords of a thread's record in the tap.
const RECORD: usize = 64;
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
                    mesh: Some(Mesh { stride: threads.max(ms.max_vertices).max(ms.max_primitives), vertex: false, exports: BTreeMap::new() }),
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
            StageIo::Vs { inputs, .. } if inputs.is_empty() => Ok(Stage {
                threads: [64, 1, 1],
                lds_bytes: 0,
                user: 0,
                user_sgprs: 32,
                sgprs: 40,
                ids: 0,
                groups: [None; 3],
                mesh: Some(Mesh { stride: 0, vertex: true, exports: BTreeMap::new() }),
                pixel: None,
            }),
            StageIo::Vs { .. } => Err("a vertex program with attributes".to_owned()),
            _ => Err("no compute, mesh, vertex or pixel program".to_owned()),
        }
    }

    /// Where the exports land among the translation's output elements.
    fn outputs(&mut self, native: &NativeProgram, dxil: &[u8]) -> Result<(), String> {
        if let Some(pixel) = &mut self.pixel {
            return pixel.signatures(native, dxil);
        }
        let (Some(mesh), StageIo::Ms(crate::native::MeshIo { outputs, .. }) | StageIo::Vs { outputs, .. }) = (&mut self.mesh, &native.io) else {
            return Ok(());
        };
        let c = Container::parse(dxil).map_err(|e| format!("{e:?}"))?;
        let part = c.part(crate::dxbc::FourCC::OSG1).ok_or("no output signature")?;
        let elements = super::super::super::signature(part.data).map_err(|e| format!("{e:?}"))?;
        let at = |id: usize| (id as u32, elements[id].col, elements[id].cols);
        if let Some(id) = elements.iter().position(|e| e.kind == 3) {
            mesh.exports.insert(12, vec![(id as u32, 0, 4)]);
        }
        let named = |r: u32| outputs.iter().any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r);
        for o in outputs.iter().filter(|o| o.param & 0x80 == 0) {
            if o.fp16 {
                return Err("16-bit outputs".to_owned());
            }
            let row = if o.usage == Usage::Other(0) && !mesh.vertex {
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
    /// By view, in each order of the run.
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
            let k = (at.wrapping_sub(AREAS) / AREA_STEP) as usize;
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
        if !tried(&e) || tries == TRIES {
            return Err(e);
        }
    }
}

fn expected(native: &NativeProgram, cs: &Stage, b: &Bindings, held: &[Vec<u32>], sets: &[Set], seed: u32, groups: u32) -> Result<Want, String> {
    let table_at = |slot: u8| b.tables.iter().position(|&t| t == slot).map(|t| TABLES + (t * TABLE_BYTES) as u64);
    let area_at = |k: usize| AREAS + k as u64 * AREA_STEP;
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
            for (w, x) in v.shape.words(k, area_at(k)).into_iter().enumerate() {
                first.write(t + 4 * (u64::from(dword) + w as u64), 4, x)?;
            }
        } else if let Place::Heap(entry) = v.place {
            for (w, x) in v.shape.words(k, area_at(k)).into_iter().enumerate() {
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
    let mut want = Want { after: vec![Vec::new(); b.views.len()], open: BTreeSet::new(), reached: BTreeSet::new(), tap: Vec::new(), halves: BTreeSet::new(), empty: BTreeSet::new(), spread: Vec::new(), leans: false };
    let lanes = if native.wave64 { 64 } else { 32 };
    let threads = cs.threads.iter().product::<u32>() as usize;
    let orders = [(Order::Forward, false), (Order::Backward, true), (Order::Mixed(1), false), (Order::Mixed(2), true)];
    let moved = (1..=SPREAD).map(|n| (Order::Forward, false, n));
    'runs: for (order, back, nudge) in orders.into_iter().map(|(o, b)| (o, b, 0)).chain(moved) {
        if nudge > 0 && want.open.is_empty() {
            break;
        }
        let mut mem = first.clone();
        let mut tap = BTreeMap::new();
        let views = views_at..views_at + b.views.len();
        for g in 0..groups {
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
            if let Some(Mesh { vertex: true, .. }) = &cs.mesh {
                from.vgprs = vec![(0..threads as u32).collect(), vec![0; threads], vec![0; threads], vec![g; threads]];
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
            let r = match crate::reference::num::nudged(nudge << 8 | u32::from(nudge > 0) * (g + 1), || reference(&native.code, &d, &from, &mut mem)) {
                Ok(r) => r,
                // (moved, it reads where no memory is: the plain run stands)
                Err(_) if nudge > 0 => continue 'runs,
                Err(e) => return Err(e),
            };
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
                    for &(id, col, cols) in mesh.exports.get(&e.target).into_iter().flatten().filter(|o| o.0 < 15) {
                        for (ch, c) in e.channels.iter().enumerate().skip(col.into()).take(cols.into()) {
                            if let Some(c) = c {
                                tap.insert(record + id as usize * 4 + ch - usize::from(col), c[lane]);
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
            let views = mem.0.iter().skip(views_at).take(b.views.len()).map(|(_, bytes)| dwords(bytes)).collect();
            want.spread.push((views, tap));
            continue;
        }
        want.tap.push(tap);
        for (k, (_, bytes)) in mem.0.iter().skip(views_at).take(b.views.len()).enumerate() {
            if !b.views[k].written && *bytes != first.0[views_at + k].1 {
                return Err(format!("{STORED}{k}"));
            }
            want.after[k].push(dwords(bytes));
        }
    }
    Ok(want)
}

/// A texture of `shape`, to be copied to first.
fn texture(device: &ID3D12Device, shape: Shape, written: bool) -> Result<ID3D12Resource, String> {
    let [w, h, d] = shape.size();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: match shape {
            Shape::Image(0) => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            Shape::Image(2) => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            _ => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        },
        Width: w.into(),
        Height: h,
        DepthOrArraySize: d as u16,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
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

/// The shader's view of it, of the dimension its instructions name.
fn shown(shape: Shape) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    (desc.ViewDimension, desc.Anonymous) = match shape {
        Shape::Image(0) => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() } },
        ),
        Shape::Image(2) => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } },
        ),
        Shape::Image(5) => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: shape.size()[2], ..Default::default() },
            },
        ),
        _ => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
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

/// The rows of a layer of a texture of `shape` in a buffer that has the texture from byte `at`.
fn rows(r: &ID3D12Resource, shape: Shape, at: u64, layer: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    let [w, h, d] = shape.size();
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as in [`texel`].
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: at + u64::from(layer * w * 16 * h),
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    Width: w,
                    Height: h,
                    Depth: d / shape.layers(),
                    RowPitch: w * 16,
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
        host.streamed_pipeline(shader, RECORD as u32 * 4)?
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
        (None, true) => groups as usize * cs.threads[0] as usize * RECORD * 4,
        _ => 256,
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
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let up = uploaded(device, &bytes)?;
            if v.shape.image() {
                let r = texture(device, v.shape, v.written)?;
                for layer in 0..v.shape.layers() {
                    list.CopyTextureRegion(&texel(&r, layer), 0, 0, 0, &rows(&up, v.shape, 0, layer), None);
                }
                let state = if v.written { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE };
                list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, state)]);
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
                let r = buffer(device, BYTES as u64, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
                list.CopyResource(&r, &up);
                list.ResourceBarrier(&[transition(&r, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                keep.push(up);
                r
            } else {
                up
            };
            let (format, n, raw) = match v.shape {
                Shape::Typed(true) => (DXGI_FORMAT_R16G16B16A16_UINT, v.shape.bytes() / 8, false),
                Shape::Typed(false) => (DXGI_FORMAT_R32G32B32A32_FLOAT, v.shape.bytes() / 16, false),
                _ => (DXGI_FORMAT_R32_TYPELESS, v.shape.bytes() / 4, true),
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
                // The address of a table's view as the console's descriptor has it.
                RootType::Other(o) if o == USER_VIEW_ADDRESS || o == USER_VIEW_ADDRESS + 1 => {
                    let place = Place::Table(u.slot, u.dword);
                    let k = b.views.iter().position(|v| v.place == place).ok_or("an address of no view")?;
                    if o == USER_VIEW_ADDRESS { (AREAS + k as u64 * AREA_STEP) as u32 } else { 0 }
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
            list.Dispatch(groups, 1, 1);
        }
        let pictures = if cs.pixel.is_some() { Some(Pictures::drawn(device, &list, shader, &mut keep)?) } else { None };
        let size = BYTES * b.views.len().max(1);
        // (behind them the draw's statistics)
        let back = buffer(device, (size + tap_bytes + 256) as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        if mesh {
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
                list.ResourceBarrier(&[transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                if v.shape.image() {
                    for layer in 0..v.shape.layers() {
                        list.CopyTextureRegion(&rows(&back, v.shape, (k * BYTES) as u64, layer), 0, 0, 0, &texel(r, layer), None);
                    }
                } else {
                    list.CopyBufferRegion(&back, (k * BYTES) as u64, r, 0, BYTES as u64);
                }
            }
        }
        list.Close().map_err(|e| format!("the list: {e}"))?;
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
        let out = b.views.iter().enumerate().map(|(k, v)| v.written.then(|| dwords(&all[k * BYTES..][..BYTES]))).collect();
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
            None if mesh => dwords(&all[size..size + tap_bytes]),
            None => Vec::new(),
        };
        back.Unmap(0, None);
        drop((keep, held, zeros, strides, lists, tap, samplers, pictures));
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
fn compare_tap(t: &mut Tally, pixel: bool, loose: bool, seed: u32, want: &Want, got: &[u32], by: &mut BTreeMap<usize, [usize; 2]>, round: Round) {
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
    // (Of a pixel only whether it lives: a channel the console leaves out has no value on the card.)
    let own = if pixel { LIVES..LIVES + 1 } else { 0..60 };
    for (k, &y) in got.iter().enumerate() {
        if y != NOTHING && own.contains(&(k % RECORD)) && !keys.contains(&k) && !want.empty.contains(&(k / RECORD)) {
            t.differs(false, NOTHING, y, std::iter::empty(), || format!("seed {seed} thread {} output dword {}, not exported", k / RECORD, k % RECORD));
        }
    }
}

fn compare(t: &mut Tally, b: &Bindings, contents: &[Vec<u32>], seed: u32, want: &Want, got: &[Option<Vec<u32>>]) {
    for (k, v) in b.views.iter().enumerate() {
        let Some(got) = &got[k] else { continue };
        let runs = &want.after[k];
        for i in 0..v.shape.kept() / 4 {
            let (x, y) = (runs[0][i], got[i]);
            let held = contents[k][i];
            t.touched += usize::from(runs.iter().any(|r| r[i] != held));
            if runs.iter().any(|r| r[i] != x) {
                t.racing += 1;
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
    // (what a mesh program writes also goes to the tap; compute programs have none)
    super::super::super::xcost::TAP.set(Some(TAP as u32));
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
            cs.outputs(&native, &shader.dxil)?;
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
                    let (got, tap) = match dispatched(on, &shader, &cs, &b, &held, &sets, made_by, n, plant) {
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
                        compare_tap(&mut t, cs.pixel.is_some(), seed & 1 == 0 && b.images(), seed, &want, &tap, &mut by, round);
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
    println!("{} programs{}: {counts:?}", files.len(), if plant != Plant::None { ", inputs changed on the card" } else { "" });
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
        assert!(shape.bytes() as usize <= BYTES, "{shape:?}");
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
