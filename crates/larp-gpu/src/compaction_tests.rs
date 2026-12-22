//! The heap compaction on the card, through the production path: real submissions ([`Host::submit`])
//! of no lists, whose drains place, move and copy as the title's do. By hand and alone on the card, one
//! test a process (the switches are read once):
//!
//! `LARP_TEX_COMPACT=1 LARP_CHUNK_COMPACT=1 LARP_D3D12_DEBUG=1 <test exe> --ignored --exact --nocapture <name>`
//! (`heaps_are_emptied_whole...`: with `LARP_RAM_TEX_HEAP_COMPACT=1 LARP_RAM_TEX_HEAP_PACK=1` for the first two)
//!
//! With `LARP_D3D12_DEBUG=1` the debug layer must say no error in either.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64};

const MB: u64 = 1 << 20;

/// The errors the debug layer said so far; `None`: it is not on.
fn layer_said(host: &Host) -> Option<Vec<String>> {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    unsafe extern "system" fn say(
        _: D3D12_MESSAGE_CATEGORY,
        severity: D3D12_MESSAGE_SEVERITY,
        id: D3D12_MESSAGE_ID,
        text: windows::core::PCSTR,
        _: *mut std::ffi::c_void,
    ) {
        if matches!(severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION) {
            // SAFETY: the layer's own text, whole for the call.
            let text = unsafe { text.to_string() }.unwrap_or_default();
            SAID.lock().unwrap_or_else(|e| e.into_inner()).push(format!("{}: {text}", id.0));
        }
    }
    static ASKED: std::sync::Once = std::sync::Once::new();
    static ON: AtomicBool = AtomicBool::new(false);
    ASKED.call_once(|| {
        let Ok(queue) = host.device.cast::<ID3D12InfoQueue1>() else { return };
        let mut cookie = 0;
        // SAFETY: a function of ours that lives for the run.
        let asked = unsafe {
            queue.RegisterMessageCallback(Some(say), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie)
        };
        ON.store(asked.is_ok(), Ordering::Relaxed);
    });
    ON.load(Ordering::Relaxed).then(|| SAID.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

fn layer_is_silent(host: &Host) {
    match layer_said(host) {
        Some(said) => {
            assert!(said.is_empty(), "the debug layer: {said:#?}");
            println!("debug layer: on, no error");
        }
        None => println!("debug layer: NOT on (LARP_D3D12_DEBUG=1 asks for it)"),
    }
}

/// Between a look's placing and its copies, with every old and new piece live: the most bytes of the
/// texture heaps, of the pieces in them, and of the chunk heaps and the chunks in them, so far; and how
/// often.
static PEAK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The layer's budget falls to this many bytes there (0: it does not).
static DROP_TO: AtomicU64 = AtomicU64::new(0);

pub(crate) fn between_places() {
    let [all, taken] = crate::texheap::bytes().unwrap_or_default();
    let (free, size) = crate::heaps::tile_heaps().iter().fold((0, 0), |(f, s), h| (f + h.1, s + h.2));
    for (peak, now) in PEAK.iter().zip([all, taken, size, size - free]) {
        peak.fetch_max(now, Ordering::Relaxed);
    }
    PEAK[4].fetch_add(1, Ordering::Relaxed);
    let budget = DROP_TO.load(Ordering::Relaxed);
    if budget != 0 {
        crate::cardmem::ask(Some(budget));
    }
}

/// `n` submissions of no list, each waited for.
fn submissions(host: &Host, n: usize) {
    for _ in 0..n {
        drop(host.submit(&[], false, false, crate::queues::GRAPHICS, [0, 0], &mut Default::default()));
    }
}

/// A list of `record`'s on the graphics queue, waited for.
fn run(host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: objects made here, and a queue of the host's; the list is closed, sent and waited for.
    unsafe {
        let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        record(&list);
        list.Close().expect("close");
        let queue = &host.queues[crate::queues::GRAPHICS];
        queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal");
        fence.SetEventOnCompletion(1, Default::default()).expect("wait");
        host.device.GetDeviceRemovedReason().expect("the device stands");
    }
}

fn plain_buffer(host: &Host, kind: D3D12_HEAP_TYPE, size: u64) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COPY_DEST };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.expect("buffer");
    made.expect("buffer")
}

/// The words of `buffer` (mapped memory).
fn mapped(buffer: &ID3D12Resource, words: usize) -> &mut [u32] {
    let mut data = std::ptr::null_mut();
    // SAFETY: a buffer in the PC's memory of at least that size, mapped for its life.
    unsafe {
        buffer.Map(0, None, Some(&mut data)).expect("map");
        std::slice::from_raw_parts_mut(data.cast(), words)
    }
}

/// The hash of a texture's first level as the card holds it, in its resting state (copy source).
fn texture_hash(host: &Host, texture: &ID3D12Resource, size: u64) -> blake3::Hash {
    let back = plain_buffer(host, D3D12_HEAP_TYPE_READBACK, size + MB);
    run(host, |list| {
        // SAFETY: the list is open; the footprint is the device's for the texture.
        unsafe {
            let desc = texture.GetDesc();
            let mut print = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut print), None, None, None);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: print },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
    });
    let words = mapped(&back, (size / 4) as usize);
    // SAFETY: the same memory as bytes.
    blake3::hash(unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) })
}

/// 160 loaded textures of 4 MiB, each with bytes of its own, shown: their bytes and their handles.
fn loaded() -> (Vec<Vec<u32>>, Vec<u64>) {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9], desc[11]) = (3, 1024, 1024, 1 | (1 << 16), 28, 1, 1);
    let shape = crate::texevents::handle_shape(&crate::resource::placed_desc_key(&desc), 0).expect("a layout");
    let size = shape.layout().size;
    let memory: Vec<Vec<u32>> = (0..160u32)
        .map(|t| (0..(size / 4) as u32).map(|i| (i ^ (t << 20)).wrapping_mul(0x9E37_79B9)).collect())
        .collect();
    let handles: Vec<u64> = memory
        .iter()
        .map(|m| {
            crate::mips::hand_out_loaded(&crate::mips::Loaded {
                texture: m.as_ptr() as usize,
                desc,
                memory: m.as_ptr() as usize,
                size,
                row_prefix_len: 0,
            })
        })
        .collect();
    for &h in &handles {
        crate::mips::field_names(h, true);
    }
    (memory, handles)
}

/// Of the textures `handles` show, each heap keeps as many as `most` says of its place; the others are
/// let go. The handles kept.
fn keep(handles: &[u64], most: impl Fn(usize) -> usize) -> Vec<u64> {
    let shown = |h: u64| crate::mips::shown_for_test(h).expect("shown");
    let mut by_heap: std::collections::BTreeMap<u64, Vec<u64>> = Default::default();
    for &h in handles {
        by_heap.entry(crate::texheap::heap_of(&shown(h)).expect("in a pool's heap")).or_default().push(h);
    }
    println!("heaps: {:?}", by_heap.values().map(Vec::len).collect::<Vec<_>>());
    let mut kept = Vec::new();
    for (n, handles) in by_heap.values().enumerate() {
        let (stay, go) = handles.split_at(most(n).min(handles.len()));
        kept.extend(stay);
        for &h in go {
            crate::mips::field_names(h, false);
        }
    }
    kept
}

/// Loaded textures of 4 MiB fill heaps, most of some heaps is let go, and submissions go by: the
/// textures of the sparse heaps move into the others, every texture's bytes stay what they were, the
/// heaps they left go back, no heap is made for a move, the pieces hold no more than the moves' own
/// bound beside what they held, and a lower budget in the middle of it changes none of that. Then the
/// looks rest. The control: a new place with no copy does not hold the bytes.
#[test]
#[ignore = "by hand, alone on the card, with LARP_TEX_COMPACT=1"]
fn textures_move_and_keep_their_bytes() {
    assert!(crate::compact::textures() && !crate::compact::drain_on(), "LARP_TEX_COMPACT=1");
    let host = host().expect("a D3D12 device");
    let _ = layer_said(host);
    let (_memory, handles) = loaded();
    submissions(host, 3);
    let shown = |h: u64| crate::mips::shown_for_test(h).expect("shown");
    // By heap: the first three keep ten textures, the others three.
    let kept = keep(&handles, |heap| if heap < 3 { 10 } else { 3 });
    let before: Vec<_> = kept.iter().map(|&h| (h, texture_hash(host, &shown(h), 4 * MB))).collect();
    let at: std::collections::HashMap<u64, usize> = kept.iter().map(|&h| (h, shown(h).as_raw() as usize)).collect();
    let distinct: std::collections::HashSet<_> = before.iter().map(|(_, h)| *h).collect();
    assert_eq!(distinct.len(), before.len(), "each texture has bytes of its own");

    let [heaps0, pooled0, _] = crate::texheap::blocks().expect("heaps");
    // The budget falls while the first look's textures are between their two places.
    DROP_TO.store(600 * MB, Ordering::Relaxed);
    let taken0 = kept.len() as u64 * 4 * MB;
    for n in 0..60 {
        submissions(host, 1);
        let [all, taken] = crate::texheap::bytes().expect("heaps");
        let [moved, bytes, ..] = crate::mips::compacted();
        if n % 8 == 0 {
            println!("submission {n}: {moved} moved, {} MB; heaps {} MB, taken {} MB", bytes / MB, all / MB, taken / MB);
        }
    }
    assert_eq!(crate::cardmem::figures().map(|f| f.budget), Some(600 * MB), "the budget fell");
    crate::cardmem::ask(None);
    let [peak_heaps, peak_taken, _, _, times] = std::array::from_fn(|i| PEAK[i].load(Ordering::Relaxed));
    let [moved, bytes, _, refused] = crate::mips::compacted();
    let [heaps1, pooled1, _] = crate::texheap::blocks().expect("heaps");
    let (looks, ms) = crate::mips::compact_cost();
    println!(
        "{moved} textures ({} MB) moved, {refused} refused; heaps {heaps0} ({} MB) -> {heaps1} ({} MB), given back {}; \
         {looks} looks {ms:.2} ms; peak heaps {} MB, pieces {} MB between the places of {times} looks (held {} MB)",
        bytes / MB, pooled0 / MB, pooled1 / MB, crate::texheap::heaps_gone(), peak_heaps / MB, peak_taken / MB,
        taken0 / MB
    );
    assert!(moved >= 8, "textures moved");
    assert!(heaps1 < heaps0, "heaps went back");
    assert!(crate::texheap::heaps_gone() > 0);
    assert!(peak_heaps <= pooled0, "no heap was made for a move");
    assert!(times >= 2 && peak_taken > taken0, "both places were held at once");
    assert!(peak_taken <= taken0 + 36 * MB, "no more than one look's moves beside the pieces");
    let mut elsewhere = 0;
    for &(h, hash) in &before {
        let now = shown(h);
        elsewhere += usize::from(now.as_raw() as usize != at[&h]);
        assert_eq!(texture_hash(host, &now, 4 * MB), hash, "handle {h:#x} after the moves");
    }
    assert!(elsewhere >= 8, "{elsewhere} handles show a texture in another place");

    // The rest: a look that moves nothing is the last one for five seconds.
    submissions(host, 12);
    let rested = crate::mips::compact_cost().0;
    submissions(host, 200);
    assert!(crate::mips::compact_cost().0 <= rested + 1, "the looks rest");

    // The control: the same move with no copy.
    let (h, hash) = before[before.len() - 1];
    if let Some((bare, _)) = crate::texheap::relocate(host, &shown(h), u64::MAX) {
        run(host, |list| {
            // SAFETY: an open list and a live texture in the state it was made in.
            unsafe { list.ResourceBarrier(&[transition(&bare, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]) };
        });
        assert_ne!(texture_hash(host, &bare, 4 * MB), hash, "the control: no copy, no bytes");
        println!("control: without the copy the bytes differ");
    } else {
        println!("control: no room for a bare move");
    }
    layer_is_silent(host);
}

/// `LARP_RAM_TEX_HEAP_COMPACT=1`: heaps 9 to 11 sixteenths full, none of which the looks above would
/// take, are emptied whole until the pool has as many as its textures need, no step much longer than
/// its time, no heap made, every texture's bytes where they were.
#[test]
#[ignore = "by hand, alone on the card, with LARP_RAM_TEX_HEAP_COMPACT=1 LARP_RAM_TEX_HEAP_PACK=1"]
fn heaps_are_emptied_whole_and_the_textures_keep_their_bytes() {
    assert!(crate::compact::drain_on(), "LARP_RAM_TEX_HEAP_COMPACT=1");
    let host = host().expect("a D3D12 device");
    let _ = layer_said(host);
    let (_memory, handles) = loaded();
    submissions(host, 3);
    let shown = |h: u64| crate::mips::shown_for_test(h).expect("shown");
    let kept = keep(&handles, |heap| 9 + heap % 3);
    let before: Vec<_> = kept.iter().map(|&h| (h, texture_hash(host, &shown(h), 4 * MB))).collect();
    let [heaps0, pooled0, _] = crate::texheap::blocks().expect("heaps");
    let began = std::time::Instant::now();
    // (With no present a frame's time comes anew every 100 ms: `crate::compact`.)
    while began.elapsed() < std::time::Duration::from_secs(8) {
        submissions(host, 1);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let [heaps1, pooled1, _] = crate::texheap::blocks().expect("heaps");
    let text = crate::compact::drain_text();
    println!("heaps {heaps0} ({} MB) -> {heaps1} ({} MB); {text}", pooled0 / MB, pooled1 / MB);
    let needed = (kept.len() as u64 * 4 * MB * 1000).div_ceil(crate::texheap::block() * 970);
    assert!(heaps1 <= needed + 1, "{needed} heaps would do, and an empty one may stand: {heaps1}");
    assert!(heaps1 < heaps0 && crate::texheap::heaps_gone() > 0, "heaps went back");
    assert!(PEAK[0].load(Ordering::Relaxed) <= pooled0, "no heap was made for a move");
    for &(h, hash) in &before {
        assert_eq!(texture_hash(host, &shown(h), 4 * MB), hash, "handle {h:#x} after the moves");
    }
    layer_is_silent(host);
}

/// Chunks of streamed geometry (the test's own buffers: on a card of 14 GiB or more the title's are
/// committed whole) in chunk heaps of which most are let go: submissions move what is left into fewer
/// heaps, every chunk's words stay, the heaps go back, none is made for a move. With `copy` false the
/// moves' copies are left out, and the words must not be there.
fn chunks(copy: bool) {
    assert!(crate::compact::chunks(), "LARP_CHUNK_COMPACT=1");
    let host = host().expect("a D3D12 device");
    let _ = layer_said(host);
    const CHUNKS: u64 = 192;
    let make = || {
        crate::sparse::Sparse::tiled(64 * MB, MB, D3D12_RESOURCE_STATE_COMMON, crate::sparse::Class::Geometry)
            .expect("a reserved buffer")
    };
    let buffers = [make(), make(), make()];
    let place = |c: u64| (&buffers[(c / 64) as usize], c % 64 * MB);
    let mut spans: Vec<Option<crate::sparse::Span>> = (0..CHUNKS)
        .map(|c| {
            let (b, at) = place(c);
            Some(b.span(at, MB).expect("memory for a chunk"))
        })
        .collect();
    submissions(host, 1);
    let words = (MB / 4) as usize;
    let word = |c: u64, i: usize| (i as u32 ^ ((c as u32) << 20)).wrapping_mul(0x9E37_79B9);
    let up = plain_buffer(host, D3D12_HEAP_TYPE_UPLOAD, CHUNKS * MB);
    for (i, w) in mapped(&up, words * CHUNKS as usize).iter_mut().enumerate() {
        *w = word((i / words) as u64, i % words);
    }
    run(host, |list| {
        for c in 0..CHUNKS {
            let (b, at) = place(c);
            // SAFETY: an open list; both ranges lie in their buffers, the chunk is mapped.
            unsafe { list.CopyBufferRegion(b.resource(), at, &up, c * MB, MB) };
        }
    });
    let heaps0 = crate::heaps::tile_heaps().len();
    // Sixteen chunks a heap: the first four heaps keep 14, the others 4.
    for c in 0..CHUNKS {
        if c % 16 >= if c < 64 { 14 } else { 4 } {
            spans[c as usize] = None;
        }
    }
    crate::sparse::LEAVE_OUT_COPIES.store(!copy, Ordering::Relaxed);
    crate::sparse::hurry(true);
    submissions(host, 2);
    crate::sparse::hurry(false);
    let mut most = 0;
    for _ in 0..60 {
        submissions(host, 1);
        most = most.max(crate::heaps::tile_heaps().len());
    }
    let heaps1 = crate::heaps::tile_heaps().len();
    let [moved, bytes] = crate::sparse::moved();
    println!("{moved} chunks ({} MB) moved; chunk heaps {heaps0} -> {heaps1}, {} given back", bytes / MB, crate::heaps::tile_heaps_gone());
    let [size, taken] = [2, 3].map(|i: usize| PEAK[i].load(Ordering::Relaxed));
    println!("between the places: chunk heaps {} MB, chunks {} MB (88 held)", size / MB, taken / MB);
    assert!(size <= heaps0 as u64 * 16 * MB && taken > 88 * MB && taken <= (88 + 16) * MB);
    assert!(moved >= 8, "chunks moved");
    // 88 chunks fill five heaps and a half; one empty heap may stand as the spare.
    assert!(heaps1 <= 7, "{heaps1} heaps for 88 chunks");
    assert!(most <= heaps0 && heaps1 < heaps0, "heaps went back and none was made");
    let check = || {
        let back = plain_buffer(host, D3D12_HEAP_TYPE_READBACK, CHUNKS * MB);
        run(host, |list| {
            for c in (0..CHUNKS).filter(|&c| spans[c as usize].is_some()) {
                let (b, at) = place(c);
                // SAFETY: as above.
                unsafe { list.CopyBufferRegion(&back, c * MB, b.resource(), at, MB) };
            }
        });
        let got = mapped(&back, words * CHUNKS as usize);
        (0..CHUNKS)
            .filter(|&c| spans[c as usize].is_some())
            .filter(|&c| (0..words).any(|i| got[c as usize * words + i] != word(c, i)))
            .collect::<Vec<_>>()
    };
    let wrong = check();
    if copy {
        assert!(wrong.is_empty(), "chunks with other words after the moves: {wrong:?}");
        // What is written after a move lands where the chunk lies now.
        run(host, |list| {
            for c in (0..CHUNKS).filter(|&c| spans[c as usize].is_some()) {
                let (b, at) = place(c);
                // SAFETY: as above.
                unsafe { list.CopyBufferRegion(b.resource(), at, &up, (c + 1) % CHUNKS * MB, MB) };
            }
        });
        assert_eq!(check().len(), spans.iter().flatten().count(), "every chunk holds what was written last");
    } else {
        println!("control: {} chunks without their words", wrong.len());
        assert!(!wrong.is_empty(), "the control: no copy, no words");
    }
    layer_is_silent(host);
}

#[test]
#[ignore = "by hand, alone on the card, with LARP_CHUNK_COMPACT=1"]
fn chunks_move_and_keep_their_words() {
    chunks(true);
}

#[test]
#[ignore = "by hand, alone on the card, with LARP_CHUNK_COMPACT=1"]
fn chunks_moved_without_the_copy_lose_their_words() {
    chunks(false);
}

/// The debug layer is really asked: a planted error is said (a list that copies past a buffer's end).
#[test]
#[ignore = "by hand, alone on the card, with LARP_D3D12_DEBUG=1"]
fn the_debug_layer_says_a_planted_error() {
    let host = host().expect("a D3D12 device");
    if layer_said(host).is_none() {
        println!("debug layer: NOT on");
        return;
    }
    let (a, b) = (plain_buffer(host, D3D12_HEAP_TYPE_UPLOAD, 256), plain_buffer(host, D3D12_HEAP_TYPE_READBACK, 256));
    // SAFETY: recorded and never sent.
    unsafe {
        let alloc: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&b, 128, &a, 0, 256);
        let _ = list.Close();
    }
    assert!(!layer_said(host).expect("on").is_empty(), "the layer's silence shows nothing");
}
