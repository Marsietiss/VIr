//! `LARP_PROGRAM_CAPTURE_CARD` (AUTOREWRITE-2): a captured draw's card-written ranges, read back
//! from the card.
//!
//! Right after the draw, on its list ([`send`]): a wait for the work before
//! (`crate::barriers::Wait::BufferCopyBefore`), a copy of each range from the host buffer that
//! holds it (`crate::shadow::find`: a piece's buffer, memory the card owns, a buffer the card has
//! taken) into one read-back buffer, and a wait after (`BufferCopyAfter`). A step at the list's
//! submission notes the submission's number; once the card has finished it
//! (`crate::host::finished`), a frame's turn reads the bytes and writes the draw's file
//! ([`landed`]). A list that is not submitted within [`FLIGHT_FRAMES`] frames: the draw goes to its
//! file without the bytes, and says so.
//!
//! The ranges asked are those the capture refused as card-written and the program does not write
//! (`super::Mapped::ask_back`), so the bytes after the draw are the bytes it read.
//!
//! What the program writes (`super::Mapped::take_writes`) and the images it names
//! (`super::Image`): copied right BEFORE the draw too ([`open`], from `super::before`, a dispatch's
//! images only), into the same read-back buffer: the written ranges' bytes before are the draw's
//! input (in place state, history), their bytes after it the translation's own output in the game;
//! an image the program reads gives its texels before, one it writes before and after. An image's
//! level is the one its view names (a read one: the next smaller level while it is larger than
//! [`TEXEL_IMAGE_CAP`]; a dispatch's: every level its view has); every slice its view names; all of a volume's depths; [`TEXEL_DRAW_CAP`] a draw. Cost of a
//! captured dispatch: two waits for the card before it, two after, a layout change there and back
//! for each image, the copies (at most 2 x `WRITE_CAP` + [`TEXEL_DRAW_CAP`] + `DRAW_CAP` bytes).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use larp_shader::profile::Draw;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Back, Image, land, land_card};
use crate::host::HostList;
use crate::shadow::Shadow;
use larp_shader::profile::Texels;

/// Bytes of one image's texels a capture reads back at most (its level), and of all of a draw's.
pub(super) const TEXEL_IMAGE_CAP: u64 = 8 << 20;
pub(super) const TEXEL_DRAW_CAP: u64 = 32 << 20;
/// The same of a dispatch, whose proof needs every image it reads and writes (compute-5: 13 of 57 programs
/// lacked one, up to 38 MB). What is past [`TEXEL_IMAGE_CAP`] holds room in flight and lands as a file
/// (`drawinputs::reserve`, `drawinputs::land_texels`).
const DISPATCH_IMAGE_CAP: u64 = 48 << 20;
const DISPATCH_DRAW_CAP: u64 = 160 << 20;
/// A texture copy's place in the read-back buffer is on this many bytes.
const IMAGE_ALIGN: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;

/// Frames a read-back waits for its list's submission to finish before its draw is written
/// without it.
const FLIGHT_FRAMES: u64 = 600;
/// Each range's place in the read-back buffer is on this many bytes.
const ALIGN: u64 = 256;

/// A draw whose copies are on a list.
struct Flight {
    name: String,
    draw: Draw,
    backs: Vec<Back>,
    /// Each range's place in the buffer and its bytes there (cut where its host buffer ends), or
    /// why it was not copied.
    places: Vec<Result<(u64, u64), String>>,
    buffer: ID3D12Resource,
    /// The submission that runs the copies (0: not submitted yet).
    ordinal: Arc<AtomicU64>,
    /// The frame the copies were recorded in.
    frame: u64,
    /// With copies before the draw ([`open`]): the written ranges, their places before and after
    /// and their bytes; the images and their places.
    writes: Vec<Back>,
    write_places: Vec<Result<(u64, u64, u64), String>>,
    images: Vec<Image>,
    shots: Vec<Result<Placed, String>>,
    /// The dispatch's own arguments ([`Arguments`]): their place and records.
    arguments: Option<(u64, u32)>,
}

/// Where the card reads a dispatch's group counts: `records` of three dwords, [`crate::indirect::PART_BYTES`]
/// apart (one, or the parts of a count past the host's bound), from byte `at` of `buffer`.
pub(crate) struct Arguments<'a> {
    pub(crate) buffer: &'a ID3D12Resource,
    pub(crate) at: u64,
    pub(crate) records: u32,
}

/// The groups of the `records` in `bytes` ([`Arguments`]): the parts' counts in x together.
fn groups_of(bytes: &[u8], records: u32) -> Option<[u32; 3]> {
    let dword = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let (mut x, step) = (0u32, crate::indirect::PART_BYTES as usize);
    for r in 0..records as usize {
        x = x.checked_add(dword(r * step)?)?;
    }
    Some([x, dword(4)?, dword(8)?])
}

/// An image's copy: what its texels are, and where each depth lies in the read-back buffer.
#[derive(Clone)]
struct Placed {
    level: u32,
    slice: u32,
    /// Its slices (one of a volume), and the size of each.
    slices: u32,
    size: [u32; 3],
    format: u32,
    /// Bytes of a row of texels (or of blocks), the rows of a depth, the bytes between rows.
    row: u64,
    rows: u32,
    pitch: u64,
    /// The place of each depth's (or slice's) rows, before the draw and (written) after it.
    before: Vec<u64>,
    after: Vec<u64>,
    /// The bytes it holds in flight (`drawinputs::reserve`), 0 for a small one.
    held: u64,
}

/// One image to copy ([`open`]): its host texture, its layouts at the draw, its subresource, the
/// footprint of a depth.
struct Shot {
    texture: ID3D12Resource,
    layouts: Vec<([u32; 6], u32)>,
    /// The first subresource, and from one slice's to the next's (0: a volume, its depths in one).
    sub: u32,
    step: u32,
    footprint: D3D12_SUBRESOURCE_FOOTPRINT,
    /// A depth image: the host copies its depth plane whole only.
    whole: bool,
    placed: Placed,
}

/// The copies right before a captured draw ([`open`]): the read-back buffer, and the copies the
/// draw's end makes into it ([`send_open`]).
pub(crate) struct Open {
    buffer: Option<ID3D12Resource>,
    backs: Vec<Result<(Arc<Shadow>, u64, u64, u64), String>>,
    writes: Vec<Result<(Arc<Shadow>, u64, u64, u64, u64), String>>,
    shots: Vec<Result<Shot, String>>,
    arguments: Option<(u64, u32)>,
}

/// The texels of image `i` to copy, placed from `end` on: its level (the view's; a read image's
/// next smaller while larger than [`TEXEL_IMAGE_CAP`]), every slice the view names, every depth.
fn shot(list: &HostList, i: &Image, end: &mut u64, total: &mut u64, dispatch: bool) -> Result<Shot, String> {
    let (image_cap, draw_cap) = if dispatch { (DISPATCH_IMAGE_CAP, DISPATCH_DRAW_CAP) } else { (TEXEL_IMAGE_CAP, TEXEL_DRAW_CAP) };
    use crate::descriptor::View as V;
    let host = crate::host::host().ok_or("no host")?;
    let view = crate::descriptor::view(i.handle).ok_or("the heap entry names nothing at the draw")?;
    let mut from_registry = None;
    let view = match view {
        // (an image the title filled in memory, `crate::texevents`: the registry's texture, at rest
        // readable by every shader once its first copy is on the queue)
        V::Placed(false, ..) if crate::texevents::takes(&view) => {
            let (hosted, words) = crate::texevents::lookup(&view).map_err(|_| "a placed image the registry has no texture for")?;
            let texture = hosted.made().filter(|_| hosted.ready()).ok_or("a placed image whose texels are not on the card yet")?.clone();
            from_registry = Some((texture, crate::barriers::state_layout(hosted.rest().0 as u32)));
            V::Shader(0, Some(words))
        }
        V::Placed(true, ..) => return Err("an image the title placed that the program writes (no host view of it)".to_owned()),
        V::Placed(false, ..) => crate::descriptor::host::placed_texture(&view).ok_or("a placed image the host has no texture for")?,
        v => v,
    };
    let (resource, desc, written) = match view {
        V::Unordered(r, _, d) => (r, d, true),
        V::Shader(r, d) => (r, d, false),
        _ => return Err("no texture view".to_owned()),
    };
    let copy = match &from_registry {
        Some(_) => None,
        None => Some(crate::resource::host_copy_made(resource as crate::object::This).ok_or("no host texture made")?),
    };
    let texture = match (&copy, &from_registry) {
        (Some(copy), _) => copy.texture.clone(),
        (_, Some((texture, _))) => texture.clone(),
        _ => return Err("no host texture".to_owned()),
    };
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let named = if written { crate::readpixels::named(desc.as_ref(), d.Dimension) } else { crate::readpixels::named_read(desc.as_ref(), d.Dimension) };
    let [first, slice, _] = named.ok_or("a view of no 2D or 3D texture")?;
    if d.SampleDesc.Count != 1 {
        return Err("a multisampled image".to_owned());
    }
    let depth = d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
    // SAFETY: an open list.
    if depth && (written || !dispatch || unsafe { list.list.GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT) {
        return Err("a depth image (copied for a dispatch on the graphics queue that reads it alone)".to_owned());
    }
    let read_layouts = if written {
        None
    } else if let Some((_, layout)) = &from_registry {
        // (every subresource in the one layout)
        Some(vec![([u32::MAX, 0, 0, 0, 0, 0], *layout)])
    } else {
        let copy = copy.as_ref().ok_or("no host texture")?;
        if copy.rest().is_some() {
            return Err("an image of the layer's own".to_owned());
        }
        Some(list.layouts_for_read_copy(copy, crate::barriers::LAYOUT_GENERIC_READ))
    };
    let (levels, layers) = (u32::from(d.MipLevels), u32::from(d.DepthOrArraySize));
    let volume = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if volume { 1 } else { crate::readpixels::named_slices(desc.as_ref(), written, slice, layers) };
    let mut level = first + i.more;
    // (a further level: of those the view names on the host's texture)
    let last = first.saturating_add(desc.as_ref().filter(|_| !written).map_or(u32::MAX, |d| d[5])).min(levels);
    if i.more > 0 && level >= last {
        return Err(format!("level {level} of {last}"));
    }
    let (sub, footprint, rows, row, depths) = loop {
        if level >= levels || (!volume && slice >= layers) {
            return Err(format!("level {level}, slice {slice} of {levels}, {layers}"));
        }
        let sub = level + if volume { 0 } else { slice * levels };
        let (mut whole, mut rows, mut row) = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(), 0u32, 0u64);
        // SAFETY: outputs for one subresource.
        unsafe { host.device.GetCopyableFootprints(&d, sub, 1, 0, Some(&mut whole), Some(&mut rows), Some(&mut row), None) };
        let depths = whole.Footprint.Depth.max(1);
        let bytes = u64::from(whole.Footprint.RowPitch) * u64::from(rows) * u64::from(depths * slices);
        if bytes <= image_cap {
            break (sub, whole.Footprint, rows, row, depths);
        }
        if written || i.more > 0 || level + 1 >= levels {
            return Err(format!("{bytes} bytes at level {level}, more than {image_cap} an image"));
        }
        level += 1;
    };
    let depth_bytes = u64::from(footprint.RowPitch) * u64::from(rows);
    let bytes = depth_bytes * u64::from(depths * slices) * if written { 2 } else { 1 };
    if *total + bytes > draw_cap {
        return Err(format!("past the draw's {draw_cap} bytes of texels"));
    }
    let held = if depth_bytes * u64::from(depths * slices) > TEXEL_IMAGE_CAP { bytes } else { 0 };
    if held > 0 && !super::drawinputs::reserve(held) {
        return Err(format!("{bytes} bytes: no room in flight"));
    }
    *total += bytes;
    let mut place = |n: u32| {
        (0..n)
            .map(|_| {
                let at = end.next_multiple_of(IMAGE_ALIGN);
                *end = at + depth_bytes;
                at
            })
            .collect::<Vec<u64>>()
    };
    let before = place(depths * slices);
    let after = if written { place(depths * slices) } else { Vec::new() };
    let layouts = read_layouts.unwrap_or_else(|| (0..slices).map(|k| ([sub + k * levels, 0, 0, 0, 0, 0], crate::barriers::LAYOUT_UNORDERED_ACCESS)).collect());
    let placed = Placed {
        level,
        slice: if volume { 0 } else { slice },
        slices,
        size: [footprint.Width, footprint.Height, depths],
        format: footprint.Format.0 as u32,
        row,
        rows,
        pitch: u64::from(footprint.RowPitch),
        before,
        after,
        held,
    };
    Ok(Shot { texture, layouts, sub, step: if volume { 0 } else { levels }, footprint: D3D12_SUBRESOURCE_FOOTPRINT { Depth: 1, ..footprint }, whole: depth, placed })
}

/// Records the copies of `shot`'s depths (a volume's) or slices, each to its place in `places`.
fn copy_shot(list: &ID3D12GraphicsCommandList, shot: &Shot, buffer: &ID3D12Resource, places: &[u64]) {
    use crate::barriers::{ACCESS_COPY_SOURCE, bracket_known, record_textures};
    let (there, back) = bracket_known(&shot.texture, &shot.layouts, ACCESS_COPY_SOURCE);
    record_textures(list, &there);
    let f = shot.footprint;
    for (z, &at) in places.iter().enumerate() {
        // SAFETY: an open list; locations that borrow live resources for the call; the box is one
        // depth of the subresource and its rows lie in the buffer (placed by `shot`).
        unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: at, Footprint: f } },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&shot.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: shot.sub + z as u32 * shot.step },
            };
            let z = if shot.step == 0 { z as u32 } else { 0 };
            let texels = D3D12_BOX { left: 0, top: 0, front: z, right: f.Width, bottom: f.Height, back: z + 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, (!shot.whole).then_some(&raw const texels));
        }
    }
    record_textures(list, &back);
}

/// Right before a captured draw, on its list: the read-back buffer for everything the draw asks
/// (`backs` after it, `writes` before and after, `images` before and, written, after) and the
/// copies before it; of a dispatch (`dispatch`) whose groups the card reads, its `arguments` too.
pub(super) fn open(list: &HostList, backs: &[Back], writes: &[Back], images: &[Image], dispatch: bool, arguments: Option<&Arguments>) -> Open {
    let mut end = 0u64;
    // (a view's range from the host copy the layer made the view on, found by its whole buffer as
    // `descriptor::host` finds it; else the copy holding its address)
    let found = |at: u64, len: u64, extent: Option<(u64, u64)>| -> Result<(Arc<Shadow>, u64, u64), String> {
        let by_view = extent.filter(|&(b, w)| at >= b && at - b < w.max(1)).and_then(|(b, w)| crate::shadow::find(b, w));
        let copy = by_view.or_else(|| crate::shadow::find(at, 1)).ok_or("no host buffer holds it")?;
        let from = copy.offset_in(at).ok_or("its host buffer does not hold it")?;
        let len = len.min(copy.left(at));
        if len == 0 {
            return Err("its host buffer ends at its address".to_owned());
        }
        Ok((copy, from, len))
    };
    let backs: Vec<_> = backs.iter().map(|b| found(b.at, b.len, b.extent)).collect();
    // (RECOMP-1, drawinputs.rs: a big read view is copied before the draw alone)
    let once: Vec<bool> = writes.iter().map(|w| super::drawinputs::before_only(&w.what)).collect();
    let writes: Vec<_> = writes.iter().map(|w| found(w.at, w.len, w.extent)).collect();
    let mut place = |len: u64| {
        let at = end;
        end += len.next_multiple_of(ALIGN);
        at
    };
    let backs: Vec<Result<(Arc<Shadow>, u64, u64, u64), String>> = backs.into_iter().map(|r| r.map(|(c, from, len)| (c, from, place(len), len))).collect();
    let writes: Vec<Result<(Arc<Shadow>, u64, u64, u64, u64), String>> = writes
        .into_iter()
        .zip(once)
        .map(|(r, once)| {
            r.map(|(c, from, len)| {
                let before = place(len);
                (c, from, before, if once { before } else { place(len) }, len)
            })
        })
        .collect();
    let counts = arguments.map(|a| (place(u64::from(a.records) * crate::indirect::PART_BYTES), a.records));
    let mut total = 0u64;
    let shots: Vec<Result<Shot, String>> = images.iter().map(|i| shot(list, i, &mut end, &mut total, dispatch)).collect();
    let buffer = if end == 0 { None } else { readback(end) };
    let Some(buffer) = buffer else {
        let why = if end == 0 { "nothing to copy" } else { "no read-back buffer could be made" };
        shots.iter().flatten().for_each(|s| super::drawinputs::release(s.placed.held));
        return Open {
            buffer: None,
            backs: backs.into_iter().map(|r| r.and_then(|_| Err(why.to_owned()))).collect(),
            writes: writes.into_iter().map(|r| r.and_then(|_| Err(why.to_owned()))).collect(),
            shots: shots.into_iter().map(|r| r.and_then(|_| Err(why.to_owned()))).collect(),
            arguments: None,
        };
    };
    if writes.iter().any(Result::is_ok) || counts.is_some() {
        crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
        if let (Some(a), Some((place, _))) = (arguments, counts) {
            // (each record's three dwords, not the bytes to the next: the last may end its buffer)
            for r in 0..u64::from(a.records) {
                let step = r * crate::indirect::PART_BYTES;
                // SAFETY: as below; the records lie in the buffer the dispatch reads them from.
                unsafe { list.list.CopyBufferRegion(&buffer, place + step, a.buffer, a.at + step, 12) };
            }
        }
        for (copy, from, before, _, len) in writes.iter().flatten() {
            // SAFETY: an open list; both ranges lie in live buffers (`found`); the read-back buffer
            // is the list's to keep, the host copies are held by it (`send_open`).
            unsafe { list.list.CopyBufferRegion(&buffer, *before, &copy.buffer, *from, *len) };
        }
        crate::barriers::wait(list, crate::barriers::Wait::BufferCopyAfter);
    }
    for s in shots.iter().flatten() {
        copy_shot(&list.list, s, &buffer, &s.placed.before);
        list.keep(&s.texture);
    }
    list.keep(&buffer);
    Open { buffer: Some(buffer), backs, writes, shots, arguments: counts }
}

/// Right after a captured draw whose copies before it are `open`: the copies after it (what it
/// wrote, the images it wrote, the card-written ranges it read), then as [`send`].
#[allow(clippy::too_many_arguments)]
pub(super) fn send_open(list: &HostList, name: String, draw: Draw, backs: Vec<Back>, writes: Vec<Back>, images: Vec<Image>, open: Open, frame: u64) {
    let Some(buffer) = open.buffer else {
        let mut draw = draw;
        let got = open.backs.into_iter().map(|r| r.map(|_| Vec::new())).collect();
        land(&mut draw, &backs, got);
        let wrote = open.writes.into_iter().map(|r| r.map(|_| (Vec::new(), Vec::new()))).collect();
        let shot = open.shots.into_iter().zip(&images).map(|(r, i)| Err((i.clone(), r.err().unwrap_or_default()))).collect();
        land_card(&mut draw, &writes, wrote, shot);
        if let Some(g) = super::global() {
            g.write(name, draw.text());
        }
        return;
    };
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
    for (copy, from, before, after, len) in open.writes.iter().flatten() {
        // (a range copied before the draw alone has its place after it there: drawinputs.rs)
        if after == before {
            continue;
        }
        // SAFETY: as in `open`.
        unsafe { list.list.CopyBufferRegion(&buffer, *after, &copy.buffer, *from, *len) };
    }
    for (copy, from, place, len) in open.backs.iter().flatten() {
        // SAFETY: as in `open`.
        unsafe { list.list.CopyBufferRegion(&buffer, *place, &copy.buffer, *from, *len) };
    }
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyAfter);
    for s in open.shots.iter().flatten().filter(|s| !s.placed.after.is_empty()) {
        copy_shot(&list.list, s, &buffer, &s.placed.after);
    }
    let places = open.backs.iter().map(|r| r.as_ref().map(|&(_, _, place, len)| (place, len)).map_err(Clone::clone)).collect();
    let write_places = open.writes.iter().map(|r| r.as_ref().map(|&(_, _, before, after, len)| (before, after, len)).map_err(Clone::clone)).collect();
    let shots = open.shots.iter().map(|r| r.as_ref().map(|s| s.placed.clone()).map_err(Clone::clone)).collect();
    for (copy, ..) in open.backs.into_iter().flatten() {
        list.hold(Box::new(copy));
    }
    for (copy, ..) in open.writes.into_iter().flatten() {
        list.hold(Box::new(copy));
    }
    let ordinal = Arc::new(AtomicU64::new(0));
    let noted = Arc::clone(&ordinal);
    list.defer_host(move || noted.store(crate::host::started().max(1), Ordering::Release));
    FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).push(Flight { name, draw, backs, places, buffer, ordinal, frame, writes, write_places, images, shots, arguments: open.arguments });
}

// SAFETY: D3D12 resources are free-threaded; the buffer is mapped only once its copies have run.
unsafe impl Send for Flight {}

static FLIGHTS: Mutex<Vec<Flight>> = Mutex::new(Vec::new());

/// A read-back buffer of `len` bytes.
fn readback(len: u64) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made) }.ok()?;
    made.inspect(|b| crate::hostmem::committed(crate::hostmem::Pool::ReadBack, &heap, b))
}

/// Records the copies of `backs` on `list`, right after the draw; `write` takes the draw's file
/// at once where nothing could be copied.
pub(super) fn send(list: &HostList, name: String, mut draw: Draw, backs: Vec<Back>, frame: u64, write: impl FnOnce(String, String)) {
    let mut end = 0u64;
    let mut copies = Vec::new();
    let places: Vec<Result<(u64, u64), String>> = backs
        .iter()
        .map(|b| {
            let copy = crate::shadow::find(b.at, 1).ok_or("no host buffer holds it")?;
            let from = copy.offset_in(b.at).ok_or("its host buffer does not hold it")?;
            let len = b.len.min(copy.left(b.at));
            if len == 0 {
                return Err("its host buffer ends at its address".to_owned());
            }
            let place = end;
            end += len.next_multiple_of(ALIGN);
            copies.push((copy, from, place, len));
            Ok((place, len))
        })
        .collect();
    let buffer = if copies.is_empty() { None } else { readback(end) };
    let Some(buffer) = buffer else {
        let why = if copies.is_empty() { None } else { Some("no read-back buffer could be made".to_owned()) };
        let got = places.into_iter().map(|p| Err(why.clone().unwrap_or_else(|| p.err().unwrap_or_default()))).collect();
        land(&mut draw, &backs, got);
        write(name, draw.text());
        return;
    };
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
    for (copy, from, place, len) in &copies {
        // SAFETY: an open list; both ranges lie in live buffers (checked above): the read-back
        // buffer is the list's to keep, the host copies are held by it below.
        list.noted(crate::emptylists::WORK);
        unsafe { list.list.CopyBufferRegion(&buffer, *place, &copy.buffer, *from, *len) };
    }
    crate::barriers::wait(list, crate::barriers::Wait::BufferCopyAfter);
    list.keep(&buffer);
    for (copy, ..) in copies {
        list.hold(Box::new(copy));
    }
    let ordinal = Arc::new(AtomicU64::new(0));
    let noted = Arc::clone(&ordinal);
    list.defer_host(move || noted.store(crate::host::started().max(1), Ordering::Release));
    FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).push(Flight {
        name,
        draw,
        backs,
        places,
        buffer,
        ordinal,
        frame,
        writes: Vec::new(),
        write_places: Vec::new(),
        images: Vec::new(),
        shots: Vec::new(),
        arguments: None,
    });
}

/// At frame `frames`: the draws whose copies have run (or waited [`FLIGHT_FRAMES`] in vain) get
/// their bytes and go to `write`.
pub(super) fn landed(frames: u64, mut write: impl FnMut(String, String)) {
    let finished = crate::host::finished();
    let ran = |f: &Flight| {
        let o = f.ordinal.load(Ordering::Acquire);
        o != 0 && o <= finished
    };
    let done: Vec<Flight> = {
        let mut flights = FLIGHTS.lock().unwrap_or_else(|e| e.into_inner());
        if flights.is_empty() {
            return;
        }
        let (done, left) = std::mem::take(&mut *flights).into_iter().partition(|f| ran(f) || frames.saturating_sub(f.frame) > FLIGHT_FRAMES);
        *flights = left;
        done
    };
    for f in done {
        let late = format!("the list holding the copies did not run within {FLIGHT_FRAMES} frames");
        let all = if ran(&f) { mapped(&f) } else { Err(late) };
        let mut draw = f.draw;
        let at = |place: u64, len: u64| -> Result<Vec<u8>, String> {
            let bytes = all.as_ref().map_err(Clone::clone)?;
            bytes.get(place as usize..(place + len) as usize).map(<[u8]>::to_vec).ok_or_else(|| "outside the read-back buffer".to_owned())
        };
        let got = f.places.iter().map(|p| p.clone().and_then(|(place, len)| at(place, len))).collect();
        land(&mut draw, &f.backs, got);
        if let Some((place, records)) = f.arguments {
            match at(place, u64::from(records) * crate::indirect::PART_BYTES).ok().and_then(|b| groups_of(&b, records)) {
                Some(dims) => {
                    draw.groups = Some(dims);
                    draw.notes.push(format!("groups: read back from the dispatch's arguments on the card ({records} record(s))"));
                }
                None => draw.notes.push("groups: the dispatch's arguments were not read back".to_owned()),
            }
        }
        f.shots.iter().flatten().for_each(|p| super::drawinputs::release(p.held));
        if !f.writes.is_empty() || !f.images.is_empty() {
            // (a range copied before the draw alone: its bytes once, drawinputs.rs)
            let wrote = f
                .write_places
                .iter()
                .map(|p| p.clone().and_then(|(before, after, len)| Ok((at(before, len)?, if after == before { Vec::new() } else { at(after, len)? }))))
                .collect();
            let texels = f
                .shots
                .iter()
                .zip(&f.images)
                .flat_map(|(s, i)| match s {
                    // (a further level that is not there: the replay says which it has)
                    Err(_) if i.more > 0 => Vec::new(),
                    Err(why) => vec![Err((i.clone(), why.clone()))],
                    Ok(p) => {
                        let one = |places: &[u64], after: bool| -> Result<Texels, (Image, String)> {
                            let mut bytes = Vec::with_capacity((p.row * u64::from(p.rows)) as usize * places.len());
                            for &depth in places {
                                for r in 0..u64::from(p.rows) {
                                    bytes.extend(at(depth + r * p.pitch, p.row).map_err(|why| (i.clone(), why))?);
                                }
                            }
                            let texel = if p.size[0] > 0 && p.row % u64::from(p.size[0]) == 0 && p.rows == p.size[1] { (p.row / u64::from(p.size[0])) as u32 } else { 0 };
                            let what = format!("{} image, rows of {} bytes, {} rows a depth", if i.written { "a written" } else { "a read" }, p.row, p.rows);
                            Ok(Texels { view: i.at, after, level: p.level, slice: p.slice, slices: p.slices, size: p.size, format: p.format, texel, bytes, what })
                        };
                        let mut v = vec![one(&p.before, false)];
                        if !p.after.is_empty() {
                            v.push(one(&p.after, true));
                        }
                        v
                    }
                })
                .collect();
            land_card(&mut draw, &f.writes, wrote, texels);
        }
        write(f.name, draw.text());
    }
}

/// The whole read-back buffer of a flight whose copies have run.
fn mapped(f: &Flight) -> Result<Vec<u8>, String> {
    // SAFETY: a live buffer.
    let total = unsafe { f.buffer.GetDesc() }.Width as usize;
    let mut data = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: 0, End: total };
    // SAFETY: the copies have run; the range is the buffer.
    if unsafe { f.buffer.Map(0, Some(&range), Some(&mut data)) }.is_err() || data.is_null() {
        return Err("the read-back buffer did not map".to_owned());
    }
    // SAFETY: mapped above, `total` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total) }.to_vec();
    // SAFETY: mapped above; nothing written.
    unsafe { f.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
    Ok(bytes)
}
