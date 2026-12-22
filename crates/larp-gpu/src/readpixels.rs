//! `LARP_READ_PIXELS` (off unless set): what a compute program wrote at a patch of an image, and the
//! constant words it read, saved frame by frame beside the recorded pictures (`crate::capture`).
//!
//! `<program>:<table>:<byte>@x,y,w,h` is an image: the program's hash (its first 8 digits or more),
//! the console user-data dword that names the table (the N of a listing's `{sN, 0}`), the view's byte
//! in the table, and the part, in the image's own pixels. `@@` takes the part before the dispatch
//! too: where an indirect dispatch had no groups, both are the same. `<program>:<table>:<byte>=b,b`
//! are words of a constant view, by their bytes. `<program>:<table>:<byte>#first,count` are dwords of
//! a buffer view, read or written (`##`: before the dispatch too); `#0,0` is the whole view, at most
//! [`MOST_DWORDS`]. Items are separated by `;`.
//!
//! Of an image the level and the first slice its view names are saved, and `pixels.txt` says which.
//! One the program writes is in unordered access at its dispatch; of one it only reads the layout is
//! what the list and those submitted left it in. Either is put back after the copy. A depth image is
//! refused: the host copies those whole only.
//!
//! The title records lists up to a whole present ahead of the one that shows them, so a present's
//! number at the recording would be wrong. Each copy is followed on the card by a tag of its own, and
//! belongs to the first recorded present, which waits for the card, that finds the tag. What landed
//! at the first present of a run may be older and is left out.
//!
//! `rr-hit:0:0@x,y,w,h` is no program's: the hit distance DLSS Ray Reconstruction is given (`crate::rr`),
//! in pixels of the render size.
//!
//! Nothing the title reads changes. The recorded presents wait for the card, so such a run says
//! nothing about speed.

use std::collections::VecDeque;
use std::io::Write as _;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::CardBack;

pub(crate) const SWITCH: &str = "LARP_READ_PIXELS";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum What {
    Image { part: [u32; 4], before: bool },
    Words(Vec<u32>),
    /// The first dword in the view and how many (0: to the view's end).
    Buffer { part: [u32; 2], before: bool },
}

impl What {
    /// Taken before the dispatch too.
    pub(crate) fn before(&self) -> bool {
        matches!(self, What::Image { before: true, .. } | What::Buffer { before: true, .. })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    program: String,
    /// The console user-data dword of the table.
    pub(crate) table: u32,
    /// The view's byte in the table.
    pub(crate) byte: u32,
    pub(crate) what: What,
}

/// The name that stands for a program's hash where Ray Reconstruction's hit distance is meant.
pub(crate) const RR_HIT: &str = "rr-hit";

/// The widest and tallest part.
const MOST: u32 = 512;
/// The most dwords of a buffer.
const MOST_DWORDS: u32 = 1 << 18;

fn number(text: &str) -> Option<u32> {
    let text = text.trim();
    match text.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

/// The name before the colons, and the table and byte behind them.
fn view_of(text: &str) -> Option<(String, u32, u32)> {
    let mut view = text.split(':');
    let name = view.next()?.trim().to_ascii_lowercase();
    let (table, byte) = (number(view.next()?)?, number(view.next()?)?);
    (view.next().is_none() && byte % 32 == 0).then_some((name, table, byte))
}

fn is_hash(name: &str) -> bool {
    (8..=16).contains(&name.len()) && name.bytes().all(|c| c.is_ascii_hexdigit())
}

/// `<program>:<table>:<byte>` alone, as an item begins (`LARP_FINITE_COUNT`, `crate::rr::finite`).
pub(crate) fn program_view(text: &str) -> Option<(String, u32, u32)> {
    view_of(text).filter(|(name, ..)| is_hash(name))
}

fn item(text: &str) -> Option<Item> {
    let (view, rest) = text.split_at(text.find(['@', '=', '#'])?);
    let (program, table, byte) = view_of(view)?;
    let given = program == RR_HIT && (table, byte) == (0, 0) && rest.starts_with('@') && !rest.starts_with("@@");
    if !(is_hash(&program) || given) {
        return None;
    }
    let (before, list) = match rest.strip_prefix("@@").or_else(|| rest.strip_prefix("##")) {
        Some(list) => (true, list),
        None => (false, &rest[1..]),
    };
    let numbers: Vec<u32> = list.split(',').map(number).collect::<Option<_>>()?;
    let what = if rest.starts_with('@') {
        let part: [u32; 4] = numbers.try_into().ok()?;
        if part[2..].iter().any(|&n| n == 0 || n > MOST) || part[..2].iter().any(|&n| n > 1 << 16) {
            return None;
        }
        What::Image { part, before }
    } else if rest.starts_with('#') {
        let part: [u32; 2] = numbers.try_into().ok()?;
        if part[1] > MOST_DWORDS || part[0] > 1 << 28 {
            return None;
        }
        What::Buffer { part, before }
    } else {
        if numbers.iter().any(|&n| n % 4 != 0 || n > 1 << 16) {
            return None;
        }
        What::Words(numbers)
    };
    Some(Item { program, table, byte, what })
}

/// The items of the switch's value; the first part that is none, as an error.
fn parse(value: &str) -> Result<Vec<Item>, &str> {
    value.split(';').map(str::trim).filter(|t| !t.is_empty()).map(|t| item(t).ok_or(t)).collect()
}

/// The switch's items, none when it is off.
fn items() -> &'static [Item] {
    let asked = ASKED.load(std::sync::atomic::Ordering::Acquire);
    if !asked.is_null() {
        // SAFETY: a list [`ask`] made and never gives back.
        return unsafe { &*asked };
    }
    static ITEMS: OnceLock<Vec<Item>> = OnceLock::new();
    ITEMS.get_or_init(|| {
        let Ok(value) = std::env::var(SWITCH) else { return Vec::new() };
        let why = match parse(&value) {
            Ok(items) if items.is_empty() => return items,
            Ok(_) if crate::capture::folder().is_none() => "LARP_CAPTURE names no folder".to_owned(),
            Ok(items) => {
                let n = items.len();
                tracing::info!("{SWITCH}: READING {n} view(s) while frames are recorded (pixels.txt); no shader, constant or picture changes");
                return items;
            }
            Err(bad) => format!("not understood: {bad:?}"),
        };
        tracing::warn!("{SWITCH}: NOTHING READ, {why}");
        Vec::new()
    })
}

/// The items the control port asks for (`crate::control`), in place of the switch's; null: none. A
/// list stays for the rest of the run, since a recording thread may be reading it.
static ASKED: std::sync::atomic::AtomicPtr<Vec<Item>> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// The control port's items from here on, as [`SWITCH`] writes them.
pub(crate) fn ask(value: &str) -> Result<(), String> {
    let items = parse(value).map_err(|bad| format!("not understood: {bad:?}"))?;
    if items.is_empty() {
        return Err("no view is named".into());
    }
    begin(Box::into_raw(Box::new(items)));
    Ok(())
}

/// The switch's items again.
pub(crate) fn unask() {
    begin(std::ptr::null_mut());
}

/// Another list of items: what waits belongs to the one before it.
fn begin(items: *mut Vec<Item>) {
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(records) = records.as_mut() {
        records.waiting.clear();
        records.said.clear();
        records.last = None;
    }
    ASKED.store(items, std::sync::atomic::Ordering::Release);
}

/// Whether the items are the control port's.
fn asked() -> bool {
    !ASKED.load(std::sync::atomic::Ordering::Relaxed).is_null()
}

/// Whether the lists recorded now may be of a recorded frame.
pub(crate) fn near() -> bool {
    if asked() {
        return crate::control::views_near();
    }
    !items().is_empty() && crate::capture::run_near(crate::queue::presented() + 1, 2)
}

/// The items of the program `hash`, with their numbers.
pub(crate) fn of(hash: &str) -> impl Iterator<Item = (usize, &'static Item)> {
    items().iter().enumerate().filter(move |(_, i)| hash.starts_with(i.program.as_str()))
}

/// The bytes the copies wait in until their present.
const RING: u64 = 128 << 20;
/// The bytes before an image's rows: the tag.
const HEAD: u64 = 512;

/// Where the next record of `len` bytes goes in a ring of `size`: counted without end from `next`,
/// never across the end, and only if nothing from `oldest` on is in its way.
fn place(next: u64, oldest: Option<u64>, len: u64, size: u64) -> Option<u64> {
    let len = len.next_multiple_of(HEAD);
    let at = if next % size + len > size { next.next_multiple_of(size) } else { next };
    (len <= size && at + len - oldest.unwrap_or(at) <= size).then_some(at)
}

/// What a record holds.
#[derive(Clone, Debug)]
enum Held {
    /// Rows `pitch` bytes apart, `row` of them the part's, and the rest of the line.
    Image { row: usize, pitch: usize, rows: usize, about: String },
    /// The words' bytes in the view, of `size` bytes.
    Words { at: Vec<u32>, size: u32 },
    /// `bytes` of a buffer, and the rest of the line.
    Buffer { bytes: usize, about: String },
}

struct Record {
    tag: u32,
    item: usize,
    before: bool,
    /// Its place, counted without end ([`place`]).
    at: u64,
    held: Held,
}

#[derive(Default)]
struct Records {
    tag: u32,
    next: u64,
    waiting: VecDeque<Record>,
    /// The last recorded present.
    last: Option<u64>,
    /// What was already said of an item that could not be read.
    said: Vec<(usize, String)>,
}

static RECORDS: Mutex<Option<Records>> = Mutex::new(None);

struct Ring {
    buffer: ID3D12Resource,
    data: usize,
}
// SAFETY: the mapping is read only where the card has written, behind its tags.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

fn ring() -> Option<&'static Ring> {
    static MADE: OnceLock<Option<Ring>> = OnceLock::new();
    MADE.get_or_init(|| {
        let (buffer, data) = crate::host::host()?.shared_buffer(crate::hostmem::Pool::Diagnostics, RING)?;
        // SAFETY: the mapping is the buffer's whole size; nothing ran with it yet.
        unsafe { std::ptr::write_bytes(data, 0, RING as usize) };
        Some(Ring { buffer, data: data as usize })
    })
    .as_ref()
}

fn write_lines(text: &str) {
    if asked() {
        return crate::control::views_lines(text);
    }
    let Some(folder) = crate::capture::folder() else { return };
    let file = std::fs::OpenOptions::new().create(true).append(true).open(folder.join("pixels.txt"));
    let _ = file.and_then(|mut f| f.write_all(text.as_bytes()));
}

fn name(item: &Item) -> String {
    format!("{}:{}:{:#x}", item.program, item.table, item.byte)
}

/// Item `i` could not be read: said once for each reason, in `pixels.txt` and the log.
pub(crate) fn refused(i: usize, why: &str) {
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let said = &mut records.get_or_insert_default().said;
    if said.iter().any(|(k, w)| *k == i && w == why) {
        return;
    }
    said.push((i, why.to_owned()));
    tracing::warn!("{SWITCH}: view {} not read: {why}", i + 1);
    let Some(item) = items().get(i) else { return };
    write_lines(&format!("- {} {} not read: {why}\n", i + 1, name(item)));
}

/// A tag and a place for a record of `len` bytes; none when those waiting fill the ring.
fn take(records: &mut Records, len: u64) -> Option<(u32, u64)> {
    let at = place(records.next, records.waiting.front().map(|r| r.at), len, RING)?;
    records.next = at + len.next_multiple_of(HEAD);
    records.tag = records.tag.wrapping_add(1).max(1);
    Some((records.tag, at))
}

/// The level, the slice and the depth a written view names first (`desc`: its description's words;
/// none: the whole resource's), or none for a view of no 2D or 3D texture.
pub(crate) fn named(desc: Option<&[u32; 10]>, dimension: D3D12_RESOURCE_DIMENSION) -> Option<[u32; 3]> {
    if dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        return None;
    }
    let Some(d) = desc else { return Some([0; 3]) };
    match D3D12_UAV_DIMENSION(d[1] as i32) {
        D3D12_UAV_DIMENSION_UNKNOWN => Some([0; 3]),
        D3D12_UAV_DIMENSION_TEXTURE2D => Some([d[2], 0, 0]),
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => Some([d[2], d[3], 0]),
        D3D12_UAV_DIMENSION_TEXTURE3D => Some([d[2], 0, d[3]]),
        _ => None,
    }
}

/// [`named`] of a view a program reads through: the most detailed level it names, and its first slice.
pub(crate) fn named_read(desc: Option<&[u32; 10]>, dimension: D3D12_RESOURCE_DIMENSION) -> Option<[u32; 3]> {
    let Some(d) = desc else { return named(None, dimension) };
    let volume = dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    match D3D12_SRV_DIMENSION(d[1] as i32) {
        D3D12_SRV_DIMENSION_UNKNOWN => named(None, dimension),
        D3D12_SRV_DIMENSION_TEXTURE2D if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some([d[4], 0, 0]),
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY if dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some([d[4], d[6], 0]),
        D3D12_SRV_DIMENSION_TEXTURE3D if volume => Some([d[4], 0, 0]),
        _ => None,
    }
}

/// How many slices a view that [`named`] (written) or [`named_read`] takes names, from its first on, of
/// a texture of `layers`: an array view's own count (all ones: to the last), one else.
pub(crate) fn named_slices(desc: Option<&[u32; 10]>, written: bool, first: u32, layers: u32) -> u32 {
    let asked = match desc {
        Some(d) if written && d[1] as i32 == D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 => d[4],
        Some(d) if !written && d[1] as i32 == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 => d[7],
        _ => 1,
    };
    asked.min(layers.saturating_sub(first)).max(1)
}

#[test]
fn an_array_view_names_its_slices() {
    let (mut read, mut write) = ([0u32; 10], [0u32; 10]);
    (read[1], read[6], read[7]) = (D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32, 2, 4);
    (write[1], write[3], write[4]) = (D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32, 1, u32::MAX);
    assert_eq!(named_slices(Some(&read), false, 2, 6), 4);
    assert_eq!(named_slices(Some(&read), false, 4, 6), 2);
    assert_eq!(named_slices(Some(&write), true, 1, 6), 5);
    // (no array view: one)
    assert_eq!(named_slices(None, true, 0, 6), 1);
    read[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
    assert_eq!(named_slices(Some(&read), false, 0, 6), 1);
}

/// An image part as it is copied.
#[derive(Clone, Copy)]
struct Part {
    sub: u32,
    /// Left, top, depth.
    from: [u32; 3],
    footprint: D3D12_SUBRESOURCE_FOOTPRINT,
    /// The bytes of one of its rows.
    row: u32,
}

/// The part `[x, y, w, h]` of `texture` at `[level, slice, depth]`, or why there is none.
fn part_of(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    [level, slice, depth]: [u32; 3],
    [x, y, w, h]: [u32; 4],
) -> Result<Part, String> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let (levels, layers) = (u32::from(d.MipLevels), u32::from(d.DepthOrArraySize));
    let volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let (slices, depths) = if volume { (1, (layers >> level.min(15)).max(1)) } else { (layers, 1) };
    if d.SampleDesc.Count != 1 || level >= levels || slice >= slices || depth >= depths {
        return Err(format!("level {level}, slice {slice}, depth {depth} of {levels}, {slices}, {depths}"));
    }
    let (width, height) = ((d.Width as u32 >> level).max(1), (d.Height >> level).max(1));
    if x + w > width || y + h > height {
        return Err(format!("the part {x},{y},{w},{h} is not inside the image, {width}x{height}"));
    }
    let sub = level + slice * levels;
    let (mut whole, mut row) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0u64);
    // SAFETY: outputs for one subresource.
    unsafe { device.GetCopyableFootprints(&d, sub, 1, 0, Some(&mut whole), None, Some(&mut row), None) };
    let texel = (row / u64::from(width)) as u32;
    if !(1..=16).contains(&texel) || u64::from(texel) * u64::from(width) != row {
        return Err(format!("format {} has no whole bytes a pixel", d.Format.0));
    }
    let footprint = D3D12_SUBRESOURCE_FOOTPRINT {
        Format: whole.Footprint.Format,
        Width: w,
        Height: h,
        Depth: 1,
        RowPitch: (w * texel).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
    };
    Ok(Part { sub, from: [x, y, depth], footprint, row: w * texel })
}

/// Records the copy of `part` of `texture`, whose subresource ranges are in `layouts` and are left in
/// them, to byte `at` of `buffer`.
fn copy_part(
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    layouts: &[([u32; 6], u32)],
    part: &Part,
    buffer: &ID3D12Resource,
    at: u64,
) {
    use crate::barriers::{ACCESS_COPY_SOURCE, bracket_known, record_textures};
    let (there, back) = bracket_known(texture, layouts, ACCESS_COPY_SOURCE);
    let ([x, y, z], f) = (part.from, part.footprint);
    record_textures(list, &there);
    // SAFETY: an open list; locations that borrow live resources for the call; the part is inside the
    // subresource (`part_of`) and its rows inside the buffer (the caller's place).
    unsafe {
        let there = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: at, Footprint: f },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: part.sub },
        };
        let texels = D3D12_BOX { left: x, top: y, front: z, right: x + f.Width, bottom: y + f.Height, back: z + 1 };
        list.CopyTextureRegion(&there, 0, 0, 0, &from, Some(&texels));
    }
    record_textures(list, &back);
}

/// Records on `list`, at a dispatch, the copy of item `i`'s part of `texture`, which the dispatch
/// writes through a view described by `desc`, or only reads: `read` is then the texture.
pub(crate) fn image(
    list: &crate::host::HostList,
    i: usize,
    texture: &ID3D12Resource,
    desc: Option<&[u32; 10]>,
    read: Option<&crate::resource::HostTexture>,
    part: [u32; 4],
    before: bool,
) {
    let (Some(host), Some(ring)) = (crate::host::host(), ring()) else { return };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let written = read.is_none();
    let at = if written { named(desc, d.Dimension) } else { named_read(desc, d.Dimension) };
    let Some(at) = at else { return refused(i, "the view is of no 2D or 3D texture") };
    let copied = match part_of(&host.device, texture, at, part) {
        Ok(copied) => copied,
        Err(why) => return refused(i, &why),
    };
    let layouts = match read {
        None => vec![([copied.sub, 0, 0, 0, 0, 0], crate::barriers::LAYOUT_UNORDERED_ACCESS)],
        Some(_) if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 => {
            return refused(i, "a depth image, which the host copies whole only");
        }
        Some(copy) if copy.rest().is_some() => return refused(i, "an image of the layer's own, not read here"),
        Some(copy) => list.layouts_for_read_copy(copy, crate::barriers::LAYOUT_GENERIC_READ),
    };
    let f = copied.footprint;
    let Some((upload, from, _, data)) = list.scratch_view(256) else { return };
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let records = records.get_or_insert_default();
    let Some((tag, place)) = take(records, HEAD + u64::from(f.RowPitch) * u64::from(f.Height)) else { return };
    copy_part(&list.list, texture, &layouts, &copied, &ring.buffer, place % RING + HEAD);
    // SAFETY: 256 bytes of the list's upload memory; ranges inside both buffers.
    unsafe {
        std::ptr::copy_nonoverlapping(tag.to_le_bytes().as_ptr(), data, 4);
        list.noted(crate::emptylists::WORK);
        list.list.CopyBufferRegion(&ring.buffer, place % RING, &*upload, from, 4);
    }
    let [x, y, w, h] = part;
    let about = format!(
        "part {x},{y},{w},{h} of {}x{} level {} slice {} depth {} format {} bytes {}{}",
        d.Width,
        d.Height,
        at[0],
        at[1],
        at[2],
        f.Format.0,
        copied.row / w,
        if written { "" } else { " only read" }
    );
    let held = Held::Image { row: copied.row as usize, pitch: f.RowPitch as usize, rows: h as usize, about };
    records.waiting.push_back(Record { tag, item: i, before, at: place, held });
}

/// Records on `list` the copy of a constant view's `size` bytes, on the card at byte `offset` of
/// `buffer`, for item `i`'s words.
pub(crate) fn words(list: &crate::host::HostList, i: usize, (buffer, offset): (&ID3D12Resource, u64), size: u32, at: &[u32]) {
    let Some(ring) = ring() else { return };
    if at.iter().any(|a| a + 4 > size) {
        return refused(i, &format!("a word past the view's {size} bytes"));
    }
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let records = records.get_or_insert_default();
    let Some((tag, place)) = take(records, CardBack::BLOCK + u64::from(size)) else { return };
    let back = CardBack { buffer: &ring.buffer, at: place % RING, tag, word: 0 };
    if list.card_constants_edit(buffer, offset, u64::from(size), None, Some(&back)) {
        let held = Held::Words { at: at.to_vec(), size };
        records.waiting.push_back(Record { tag, item: i, before: false, at: place, held });
    }
}

/// The first byte and the bytes of `part` of a buffer view of `len` bytes, or why there is none.
fn dwords_of([first, count]: [u32; 2], len: u64) -> Result<(u64, u64), String> {
    let (from, left) = (u64::from(first) * 4, (len / 4).saturating_sub(u64::from(first)));
    let count = if count == 0 { left.min(u64::from(MOST_DWORDS)) } else { u64::from(count) };
    if count == 0 || count > left {
        return Err(format!("dwords {first},{count} are not inside the view, {} dwords", len / 4));
    }
    Ok((from, count * 4))
}

/// Records on `list`, at a dispatch, the copy of item `i`'s dwords of a buffer view of `len` bytes,
/// which is at byte `offset` of the card's copy `shadow`.
pub(crate) fn buffer(
    list: &crate::host::HostList,
    i: usize,
    shadow: &crate::shadow::Shadow,
    (offset, len): (u64, u64),
    part: [u32; 2],
    before: bool,
) {
    let Some(ring) = ring() else { return };
    let (from, bytes) = match dwords_of(part, len) {
        Ok(at) => at,
        Err(why) => return refused(i, &why),
    };
    // SAFETY: a live buffer.
    if offset + from + bytes > unsafe { shadow.buffer.GetDesc() }.Width {
        return refused(i, "the view goes past the card's copy of the buffer");
    }
    let Some((upload, tag_from, _, data)) = list.scratch_view(256) else { return };
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let records = records.get_or_insert_default();
    let Some((tag, place)) = take(records, HEAD + bytes) else { return };
    // SAFETY: an open list; 256 bytes of its upload memory; ranges inside the buffers (above, `take`).
    // The stores before are waited for, and the stores after wait for the copy.
    unsafe {
        std::ptr::copy_nonoverlapping(tag.to_le_bytes().as_ptr(), data, 4);
        list.noted(crate::emptylists::WORK);
        list.list.ResourceBarrier(&crate::uavtarget::barriers([shadow]));
        list.list.CopyBufferRegion(&ring.buffer, place % RING + HEAD, &shadow.buffer, offset + from, bytes);
        list.list.CopyBufferRegion(&ring.buffer, place % RING, &*upload, tag_from, 4);
    }
    crate::barriers::copies_before_stores(&list.list);
    let about = format!("dwords {},{} of {}", part[0], bytes / 4, len / 4);
    records.waiting.push_back(Record { tag, item: i, before, at: place, held: Held::Buffer { bytes: bytes as usize, about } });
}

/// The lines of `pixels.txt` and the files of recorded present `frame`, of what landed for it:
/// `bytes` gives some of a record's bytes, from one on.
fn frame_of(
    frame: u64,
    items: &[Item],
    landed: &[Record],
    bytes: impl Fn(&Record, usize, usize) -> Vec<u8>,
) -> (String, Vec<(String, Vec<u8>)>) {
    let (mut lines, mut files) = (String::new(), Vec::new());
    for (i, item) in items.iter().enumerate() {
        let mut times = [0; 2];
        for r in landed.iter().filter(|r| r.item == i) {
            times[usize::from(r.before)] += 1;
            let time = times[usize::from(r.before)];
            let when = if r.before { "before" } else { "after" };
            let head = format!("{frame} {} {} {when} {time}", i + 1, name(item));
            // (The item's number: two items may take other parts of one view.)
            let file = format!("frame-{frame}-{}-{}-{:x}-{when}-{time}.bin", i + 1, item.program, item.byte);
            match &r.held {
                Held::Buffer { bytes: len, about } => {
                    lines.push_str(&format!("{head} {about} {file}\n"));
                    files.push((file, bytes(r, HEAD as usize, *len)));
                }
                Held::Image { row, pitch, rows, about } => {
                    let part = (0..*rows).flat_map(|y| bytes(r, HEAD as usize + y * pitch, *row)).collect();
                    lines.push_str(&format!("{head} {about} {file}\n"));
                    files.push((file, part));
                }
                Held::Words { at, size } => {
                    lines.push_str(&format!("{head} constants of {size} bytes"));
                    for a in at {
                        let b = bytes(r, CardBack::BLOCK as usize + *a as usize, 4);
                        let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        lines.push_str(&format!(" +{a:#x}={w:#010x}({w}, {:?})", f32::from_bits(w)));
                    }
                    lines.push('\n');
                }
            }
        }
        if times == [0; 2] {
            lines.push_str(&format!("{frame} {} {} NOT DISPATCHED\n", i + 1, name(item)));
        }
    }
    (lines, files)
}

/// Takes the records whose tag is there, by `tag_at`, out of `waiting`, in their order.
fn landed_of(waiting: &mut VecDeque<Record>, tag_at: impl Fn(&Record) -> u32) -> Vec<Record> {
    let (landed, left): (VecDeque<_>, VecDeque<_>) = std::mem::take(waiting).into_iter().partition(|r| tag_at(r) == r.tag);
    *waiting = left;
    landed.into()
}

/// At the present of frame `frame`, `recorded` if its picture is saved, for which the card was
/// waited for: what landed since the last one is this frame's.
pub(crate) fn present(frame: u64, recorded: bool) {
    if items().is_empty() || !(recorded || near()) {
        return;
    }
    let Some(ring) = ring() else { return };
    let mut records = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let records = records.get_or_insert_default();
    let bytes = |r: &Record, from: usize, len: usize| -> Vec<u8> {
        let at = ring.data + (r.at % RING) as usize + from;
        // SAFETY: inside the record, which is inside the mapping.
        (0..len).map(|k| unsafe { std::ptr::read_volatile((at + k) as *const u8) }).collect()
    };
    let landed = landed_of(&mut records.waiting, |r| {
        let b = bytes(r, 0, 4);
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    });
    if !recorded {
        return;
    }
    let follows = records.last.is_some_and(|last| last + 1 == frame);
    records.last = Some(frame);
    if !follows {
        write_lines(&format!("{frame} first of a run: {} record(s) of it or of frames before it left out\n", landed.len()));
        return;
    }
    let (lines, files) = frame_of(frame, items(), &landed, bytes);
    write_lines(&lines);
    let folder = if asked() { crate::control::views_folder() } else { crate::capture::folder().cloned() };
    let Some(folder) = folder else { return };
    for (file, part) in files {
        if let Err(e) = std::fs::write(folder.join(&file), part) {
            tracing::warn!(%e, "{SWITCH}: {file} not written");
        }
    }
}

#[cfg(test)]
#[path = "readpixels_tests.rs"]
mod tests;
