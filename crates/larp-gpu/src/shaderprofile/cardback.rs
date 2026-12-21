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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use larp_shader::profile::Draw;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Back, land};
use crate::host::HostList;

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
    FLIGHTS.lock().unwrap_or_else(|e| e.into_inner()).push(Flight { name, draw, backs, places, buffer, ordinal, frame });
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
        let got = if ran(&f) { read(&f) } else { places_failed(&f.places, &format!("the list holding the copies did not run within {FLIGHT_FRAMES} frames")) };
        let mut draw = f.draw;
        land(&mut draw, &f.backs, got);
        write(f.name, draw.text());
    }
}

/// Every range `why` short, or its own reason where it was not copied.
fn places_failed(places: &[Result<(u64, u64), String>], why: &str) -> Vec<Result<Vec<u8>, String>> {
    places.iter().map(|p| Err(p.as_ref().err().cloned().unwrap_or_else(|| why.to_owned()))).collect()
}

/// The ranges' bytes from a read-back buffer whose copies have run.
fn read(f: &Flight) -> Vec<Result<Vec<u8>, String>> {
    let total = f.places.iter().filter_map(|p| p.as_ref().ok()).map(|&(at, len)| at + len).max().unwrap_or(0);
    let mut data = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: 0, End: total as usize };
    // SAFETY: the copies have run; the range lies in the buffer.
    if unsafe { f.buffer.Map(0, Some(&range), Some(&mut data)) }.is_err() || data.is_null() {
        return places_failed(&f.places, "the read-back buffer did not map");
    }
    // SAFETY: mapped above, `total` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), total as usize) };
    let got = f.places.iter().map(|p| p.clone().map(|(at, len)| bytes[at as usize..(at + len) as usize].to_vec())).collect();
    // SAFETY: mapped above; nothing written.
    unsafe { f.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
    got
}
