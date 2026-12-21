//! UPSCALER-TIME-1 (`LARP_CARD_TIMES_UPSCALER=1`, off): the card's time in the answer to the
//! title's upscaler dispatch, split by whose work it is.
//!
//! `LARP_CARD_TIMES` has one name for it, "layer: DLSS upscaling", from just before NGX's
//! evaluation to behind it and the sharpening. What is recorded ahead of that (the guides made for
//! Ray Reconstruction, `crate::rr`'s conversion pass) was never in that sum: without a mark of its
//! own it counts to whatever the title dispatched last.
//!
//! On, a dispatch takes a timestamp of the card's clock at each [`Part`]'s start and one behind the
//! last, into a small heap of its own, read when the host list is reset after it has run
//! ([`crate::host::HostList::hold`]); nothing waits. Every ten seconds one log line has the mean
//! and the longest of each part, and the sums of ours and of NVIDIA's. A timestamp is written when
//! the work ahead of it is done, so the parts of a dispatch add up to the whole, and a part holds
//! what the card still had to finish for it.
//!
//! It needs no `LARP_CARD_TIMES`, whose timestamp at every change of pipeline costs time of its
//! own; with both on, the parts are names in its sums too. Off, nothing is made or recorded.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::host::HostList;

const SWITCH: &str = "LARP_CARD_TIMES_UPSCALER";

/// Whose work the card does from a mark to the next one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Part {
    /// Ours: the barriers owed to the list, and the title's textures made readable.
    Inputs,
    /// Ours: the guides for Ray Reconstruction, the pass as it always was.
    Guides,
    /// Ours: the same pass under `LARP_RR_LEAN` (`crate::rr`).
    GuidesLean,
    /// NVIDIA's: a feature made on the list.
    Making,
    /// NVIDIA's: Ray Reconstruction evaluated.
    RayReconstruction,
    /// NVIDIA's: the same on the host's compute queue (`LARP_RR_QUEUE`): how long the graphics
    /// queue stood for it, the crossings and the compute queue's earlier work with it.
    RayReconstructionAside,
    /// NVIDIA's: Super Resolution evaluated.
    SuperResolution,
    /// Ours: the sharpening pass, where it is on.
    Sharpening,
    /// Ours: frame generation's copies of depth and motion vectors, where it is on.
    FrameInputs,
}

const PARTS: [Part; 9] = [
    Part::Inputs,
    Part::Guides,
    Part::GuidesLean,
    Part::Making,
    Part::RayReconstruction,
    Part::RayReconstructionAside,
    Part::SuperResolution,
    Part::Sharpening,
    Part::FrameInputs,
];

impl Part {
    fn name(self) -> &'static str {
        match self {
            Part::Inputs => "inputs made readable",
            Part::Guides => "guides",
            Part::GuidesLean => "guides (LARP_RR_LEAN)",
            Part::Making => "feature made",
            Part::RayReconstruction => "Ray Reconstruction",
            Part::RayReconstructionAside => "Ray Reconstruction on the compute queue",
            Part::SuperResolution => "Super Resolution",
            Part::Sharpening => "sharpening",
            Part::FrameInputs => "frame generation's copies",
        }
    }

    fn ours(self) -> bool {
        !matches!(self, Part::Making | Part::RayReconstruction | Part::RayReconstructionAside | Part::SuperResolution)
    }

    /// Its name in `LARP_CARD_TIMES`' sums; none where `crate::dlss` and `crate::dlssfg` mark the
    /// work themselves.
    fn card_name(self) -> Option<&'static str> {
        match self {
            Part::Inputs => Some("layer: upscaler, inputs made readable"),
            Part::Guides => Some("layer: upscaler, guides for Ray Reconstruction"),
            Part::GuidesLean => Some("layer: upscaler, guides for Ray Reconstruction (LARP_RR_LEAN)"),
            Part::Making => Some("layer: upscaler, feature made"),
            Part::Sharpening => Some("layer: upscaler, sharpening"),
            Part::RayReconstruction | Part::RayReconstructionAside | Part::SuperResolution | Part::FrameInputs => None,
        }
    }
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on(SWITCH);
        if on {
            tracing::info!("{SWITCH}: the upscaler dispatch's card time is split by part, one line every {} s", EVERY.as_secs());
        }
        on
    })
}

/// Marks a dispatch takes at most: every part once, the guides again where Ray Reconstruction falls
/// back, and the end.
const MOST: usize = PARTS.len() + 4;
const EVERY: Duration = Duration::from_secs(10);

/// The timestamps of one dispatch and where they are read.
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *const u64,
    /// The first timestamp of the last run read: the same again is a list that did not run.
    last: u64,
}

// SAFETY: free-threaded D3D12 objects and a pointer into a mapped buffer the struct owns.
unsafe impl Send for Stamps {}

impl Stamps {
    fn new(device: &ID3D12Device) -> Option<Stamps> {
        let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: MOST as u64 * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let (mut heap, mut back) = (None::<ID3D12QueryHeap>, None::<ID3D12Resource>);
        let mut at = std::ptr::null_mut();
        // SAFETY: plain object creation; a read-back buffer may stay mapped.
        unsafe {
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: MOST as u32, NodeMask: 0 },
                    &mut heap,
                )
                .ok()?;
            device
                .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
                .ok()?;
            back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
        }
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
        crate::hostmem::query_heap(crate::hostmem::Pool::Diagnostics, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, MOST as u32, heap.as_ref()?);
        Some(Stamps { heap: heap?, back: back?, at: at.cast(), last: 0 })
    }
}

static SPARE: Mutex<Vec<Stamps>> = Mutex::new(Vec::new());

/// What one dispatch took: its marks, filled while it is recorded, read when the list is done.
struct Run {
    stamps: Stamps,
    parts: Vec<Part>,
    ended: bool,
    ticks_per_ms: f64,
    sizes: [u32; 4],
}

/// One dispatch being recorded (nothing with the switch off).
pub(crate) struct Split(Option<Arc<Mutex<Option<Run>>>>);

/// A run's share that its lists hold until they have run (two where the title's list was cut in the
/// middle of its dispatch, [`Split::goes_on`]): the last one reads it.
struct Landing(Arc<Mutex<Option<Run>>>);

impl Drop for Landing {
    fn drop(&mut self) {
        if Arc::strong_count(&self.0) > 1 {
            return;
        }
        let Some(mut run) = held(&self.0).take() else { return };
        if run.ended {
            // SAFETY: the mapped buffer has room for `MOST`, and its list has run or never will.
            let stamps = unsafe { std::slice::from_raw_parts(run.stamps.at, run.parts.len() + 1) }.to_vec();
            if stamps[0] != run.stamps.last {
                run.stamps.last = stamps[0];
                landed(&run.parts, &stamps, run.ticks_per_ms, run.sizes);
            }
        }
        let mut spare = held(&SPARE);
        if spare.len() < 8 {
            spare.push(run.stamps);
        }
    }
}

fn held<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

/// The ticks a millisecond of the host queue that runs `list`.
fn ticks(list: &HostList) -> Option<f64> {
    static CLOCKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let queue = if list.compute() { crate::queues::COMPUTE } else { crate::queues::GRAPHICS };
    let mut a_second = CLOCKS[queue].load(Relaxed);
    if a_second == 0 {
        a_second = crate::host::host()?.queue_clock(queue)?.1;
        CLOCKS[queue].store(a_second, Relaxed);
    }
    (a_second != 0).then(|| a_second as f64 / 1000.0)
}

/// The title's dispatch is answered on `list` from here on: [`Part::Inputs`]. `sizes`: the render
/// and the output size.
pub(crate) fn begin(list: &HostList, sizes: [u32; 4]) -> Split {
    if !on() {
        return Split(None);
    }
    let taken = held(&SPARE).pop();
    let run = (|| {
        let ticks_per_ms = ticks(list)?;
        let stamps = match taken {
            Some(stamps) => stamps,
            None => Stamps::new(&crate::host::host()?.device)?,
        };
        Some(Run { stamps, parts: Vec::with_capacity(MOST), ended: false, ticks_per_ms, sizes })
    })();
    let split = Split(run.map(|run| Arc::new(Mutex::new(Some(run)))));
    if let Some(run) = &split.0 {
        // (The heap must outlive the list whether or not the dispatch gets to its end.)
        list.hold(Box::new(Landing(run.clone())));
    }
    split.part(list, Part::Inputs);
    split
}

impl Split {
    /// The card's time from here on is `part`'s.
    pub(crate) fn part(&self, list: &HostList, part: Part) {
        let Some(run) = &self.0 else { return };
        if let Some(run) = held(run).as_mut() {
            mark(&list.list, run, part);
        }
        if let Some(name) = part.card_name() {
            crate::cardzones::own(list, name);
        }
    }

    /// The title's list was cut here and goes on in `list`.
    pub(crate) fn goes_on(&self, list: &HostList) {
        if let Some(run) = &self.0 {
            list.hold(Box::new(Landing(run.clone())));
        }
    }

    /// Behind the last part.
    pub(crate) fn end(&self, list: &HostList) {
        let Some(run) = &self.0 else { return };
        if let Some(run) = held(run).as_mut() {
            end(&list.list, run);
        }
    }
}

fn mark(list: &ID3D12GraphicsCommandList, run: &mut Run, part: Part) {
    if run.ended || run.parts.len() + 1 >= MOST {
        return;
    }
    // SAFETY: an open list and the run's heap, which has room for it.
    unsafe { list.EndQuery(&run.stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, run.parts.len() as u32) };
    run.parts.push(part);
}

fn end(list: &ID3D12GraphicsCommandList, run: &mut Run) {
    if run.ended || run.parts.is_empty() {
        return;
    }
    let count = run.parts.len() as u32;
    // SAFETY: an open list, the run's heap and its read-back buffer, a copy's destination.
    unsafe {
        list.EndQuery(&run.stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
        list.ResolveQueryData(&run.stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &run.stamps.back, 0);
    }
    run.ended = true;
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Sum {
    n: u64,
    ms: f64,
    most: f64,
}

#[derive(Clone, Default, Debug, PartialEq)]
struct Tally {
    dispatches: u64,
    /// Dispatches whose timestamps do not run on (a removed device): not in the sums.
    unread: u64,
    sizes: [u32; 4],
    parts: [Sum; PARTS.len()],
}

impl Tally {
    /// One dispatch: `stamps` has one more than `parts`.
    fn add(&mut self, parts: &[Part], stamps: &[u64], ticks_per_ms: f64, sizes: [u32; 4]) {
        if stamps.len() != parts.len() + 1 || stamps[0] == 0 || stamps.windows(2).any(|s| s[1] < s[0]) {
            self.unread += 1;
            return;
        }
        self.dispatches += 1;
        self.sizes = sizes;
        // (A part marked twice in one dispatch counts once, with both stretches.)
        let mut took = [None::<f64>; PARTS.len()];
        for (part, s) in parts.iter().zip(stamps.windows(2)) {
            *took[*part as usize].get_or_insert(0.0) += (s[1] - s[0]) as f64 / ticks_per_ms;
        }
        for (sum, ms) in self.parts.iter_mut().zip(took) {
            if let Some(ms) = ms {
                (sum.n, sum.ms, sum.most) = (sum.n + 1, sum.ms + ms, sum.most.max(ms));
            }
        }
    }

    fn text(&self, seconds: f64) -> String {
        let a_dispatch = |of: &dyn Fn(Part) -> bool| {
            PARTS.iter().filter(|p| of(**p)).map(|p| self.parts[*p as usize].ms).sum::<f64>() / self.dispatches.max(1) as f64
        };
        let list = |ours: bool| {
            let parts: Vec<String> = PARTS
                .iter()
                .filter(|p| p.ours() == ours && self.parts[**p as usize].n > 0)
                .map(|p| {
                    let s = self.parts[*p as usize];
                    let times = if s.n == self.dispatches { String::new() } else { format!(" in {} of them", s.n) };
                    format!("{} {:.3} (longest {:.3}){times}", p.name(), s.ms / s.n as f64, s.most)
                })
                .collect();
            if parts.is_empty() { "nothing".to_owned() } else { parts.join(", ") }
        };
        let [rw, rh, w, h] = self.sizes;
        let unread = if self.unread == 0 { String::new() } else { format!("; {} dispatches not read", self.unread) };
        format!(
            "the upscaler's card time by part ({SWITCH}), ms a dispatch over {} dispatches in {seconds:.1} s, {rw}x{rh} to {w}x{h}: \
             all {:.3} = ours {:.3} + NVIDIA's {:.3}; ours: {}; NVIDIA's: {}{unread}",
            self.dispatches,
            a_dispatch(&|_| true),
            a_dispatch(&Part::ours),
            a_dispatch(&|p| !p.ours()),
            list(true),
            list(false),
        )
    }
}

static TALLY: Mutex<Option<(Instant, Tally)>> = Mutex::new(None);

fn landed(parts: &[Part], stamps: &[u64], ticks_per_ms: f64, sizes: [u32; 4]) {
    let due = {
        let mut tally = held(&TALLY);
        let (since, sums) = tally.get_or_insert_with(|| (Instant::now(), Tally::default()));
        sums.add(parts, stamps, ticks_per_ms, sizes);
        let seconds = since.elapsed();
        if seconds >= EVERY { tally.take().map(|(_, sums)| (seconds.as_secs_f64(), sums)) } else { None }
    };
    if let Some((seconds, sums)) = due {
        tracing::info!("{}", sums.text(seconds));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [u32; 4] = [2288, 960, 3440, 1440];

    #[test]
    fn the_parts_are_in_the_order_of_their_places() {
        for (i, part) in PARTS.iter().enumerate() {
            assert_eq!(*part as usize, i);
        }
    }

    /// The parts of a dispatch add up to the whole, each under its own name; ours and NVIDIA's apart.
    #[test]
    fn parts_add_up_and_are_told_apart() {
        let mut t = Tally::default();
        let parts = [Part::Inputs, Part::Guides, Part::RayReconstruction, Part::Sharpening];
        // 1,000 ticks a millisecond: 0.1, 0.2, 3.0, 0.0 ms.
        t.add(&parts, &[1_000, 1_100, 1_300, 4_300, 4_300], 1_000.0, SIZES);
        t.add(&parts, &[9_000, 9_100, 9_500, 12_500, 12_500], 1_000.0, SIZES);
        let text = t.text(10.0);
        assert!(text.contains("over 2 dispatches in 10.0 s, 2288x960 to 3440x1440: all 3.400 = ours 0.400 + NVIDIA's 3.000"), "{text}");
        assert!(text.contains("guides 0.300 (longest 0.400)"), "{text}");
        assert!(text.contains("NVIDIA's: Ray Reconstruction 3.000 (longest 3.000)"), "{text}");
        assert!(!text.contains("LARP_RR_LEAN") && !text.contains("not read"), "{text}");
        // A part only some of them had says so, and its mean is over those.
        t.add(&[Part::Inputs, Part::GuidesLean, Part::RayReconstruction], &[1, 101, 201, 3_201], 1_000.0, SIZES);
        let text = t.text(10.0);
        assert!(text.contains("guides 0.300 (longest 0.400) in 2 of them, guides (LARP_RR_LEAN) 0.100 (longest 0.100) in 1 of them"), "{text}");
    }

    /// Timestamps that do not run on, or too few, are counted and not summed.
    #[test]
    fn a_dispatch_that_cannot_be_read_is_left_out() {
        let mut t = Tally::default();
        for stamps in [&[5u64, 4][..], &[0, 4], &[5]] {
            t.add(&[Part::Inputs], stamps, 1_000.0, SIZES);
        }
        assert_eq!((t.dispatches, t.unread), (0, 3));
        assert_eq!(t.parts, [Sum::default(); PARTS.len()]);
        assert!(t.text(1.0).ends_with("3 dispatches not read"));
    }
}
