//! `LARP_PICK_SEEN` (PICK-SEEN, diagnostic, off by default): which slots of the title's view heap
//! the listed draw programs pick at run time, and what lies there.
//!
//! The question it answers: does the geometry head of a frame read, through a slot number a program
//! computes, anything the frame before wrote in its tail? No record of a frame
//! (`LARP_FRAME_GRAPH`) can say: it names the views a draw is given, not those a program picks.
//! `larp_shader::pick_seen` has the switch, the list and the store each pick makes; here are the
//! map the stores go to and what is made of it:
//!
//! - The map: one dword a slot in [`PLANES`] planes (16 MB in the card's memory), a typed buffer
//!   view at one slot of every view heap, past the title's, never given out ([`show`]). It is made
//!   before the first program is translated ([`start`]); where it cannot be, nothing is recorded
//!   and no key changes.
//! - Every `LARP_PICK_SEEN_EVERY` presents (120) the present's own list copies the map to memory
//!   the CPU reads and clears it ([`present`]): no wait, no list more.
//! - When that list has run a thread of its own reads the copy and says of every slot seen which
//!   program picked it and what the title has there: `pickseen-NN.tsv` (the last [`KEPT`]
//!   intervals) and `pickseen-all.tsv` (all of them, written anew each time, so a killed game
//!   leaves it). Memory ranges are those of the frame records (`framegraph::key_of`), so
//!   `builds/frame-graph/seen.py` joins the two.
//! - A slot the title wrote again during an interval is a row for what it held before and one for
//!   what it holds after, both marked: which of them was read is not known.
//!
//! Costs when on: a store a pick a lane, late depth for pixel programs that wrote no memory, 20 MB
//! on the card and 32 MB beside it. The picture is the same. Off: one load at each present.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use larp_shader::pick_seen::{self, PLANES, SLOTS};
use windows::Win32::Graphics::Direct3D12::*;

use crate::hostmem::Pool;

const PLANE: u64 = SLOTS as u64 * 4;
const MAP: u64 = PLANE * PLANES as u64;
/// Interval files kept.
const KEPT: u64 = 8;
/// Copies under way at most.
const COPIES: usize = 2;

struct Map {
    map: ID3D12Resource,
    /// One plane of zeros.
    zero: ID3D12Resource,
    copies: [ID3D12Resource; COPIES],
    slot: u32,
    every: u64,
    to: mpsc::Sender<(usize, u64, u64)>,
    /// The copies free to be written.
    free: Mutex<Vec<usize>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Map {}
// SAFETY: as above.
unsafe impl Sync for Map {}

static MAPPED: OnceLock<Map> = OnceLock::new();
static ON: AtomicBool = AtomicBool::new(false);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Whether the map is there.
pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

/// The dynamic slots of a view heap that are never given out: `others` without the map, which is
/// the third.
pub(crate) fn fixed_slots(others: u32, on: bool) -> u32 {
    if on { others.max(3) } else { others }
}

/// The presents between two copies.
fn every(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(120)
}

/// Makes the map and lets the listed programs record, if the switch is set. Called once, when the
/// view heaps' limits are known and before any program is translated or its key made.
pub(crate) fn start(host: &'static crate::host::Host) {
    let list = match pick_seen::list() {
        Ok(None) => return,
        Ok(Some(list)) => list,
        Err(why) => return refused(why),
    };
    let slot = pick_seen::slot();
    if slot == 0 {
        return refused("the view heaps' limits are not known");
    }
    let made = || {
        let map = host.uav_buffer(Pool::Diagnostics, MAP)?;
        let zero = host.uav_buffer(Pool::Diagnostics, PLANE)?;
        let copies = [
            host.read_back_buffer(Pool::Diagnostics, MAP)?,
            host.read_back_buffer(Pool::Diagnostics, MAP)?,
        ];
        crate::host::name(&map, || "pick seen: the map".into());
        crate::host::name(&zero, || "pick seen: zeros".into());
        Some((map, zero, copies))
    };
    let Some((map, zero, copies)) = made() else {
        return refused("no memory for the map");
    };
    let every = every(std::env::var("LARP_PICK_SEEN_EVERY").ok().as_deref());
    let folder = folder();
    if let Err(e) = std::fs::create_dir_all(&folder) {
        return refused(&format!("{}: {e}", folder.display()));
    }
    let (to, from) = mpsc::channel();
    let rows = folder.clone();
    if let Err(e) = std::thread::Builder::new()
        .name("pick seen".into())
        .spawn(move || read_copies(&from, &rows))
    {
        return refused(&format!("no thread: {e}"));
    }
    if MAPPED
        .set(Map {
            map,
            zero,
            copies,
            slot,
            every,
            to,
            free: Mutex::new((0..COPIES).collect()),
        })
        .is_err()
    {
        return;
    }
    pick_seen::arm();
    ON.store(true, Relaxed);
    tracing::info!(
        "pick seen (LARP_PICK_SEEN): on, {} programs listed, map at view slot {slot}, a copy every {every} presents, rows to {}",
        list.len(),
        folder.display()
    );
}

fn refused(why: &str) {
    tracing::warn!("pick seen refused: {why}: nothing is recorded");
}

/// `LARP_PICK_SEEN_DIR`, else beside the frame records (`framegraph`'s folder), as `pickseen`.
fn folder() -> PathBuf {
    larp_core::config::env_path("LARP_PICK_SEEN_DIR")
        .or_else(|| {
            crate::capture::folder()
                .cloned()
                .map(|f| f.join("pickseen"))
        })
        .or_else(|| larp_core::config::env_path("LARP_DATA_DIR").map(|f| f.join("pickseen")))
        .unwrap_or_else(|| PathBuf::from("pickseen"))
}

/// Shows the map in view heap `heap`, whose first dynamic slot is `first_dynamic`, at the slot the
/// programs store through.
pub(crate) fn show(heap: &crate::descriptor::host::HostHeap, first_dynamic: u32) {
    let Some(m) = MAPPED.get() else { return };
    if first_dynamic + 2 != m.slot {
        tracing::warn!(
            first_dynamic,
            slot = m.slot,
            "pick seen: the map is not shown in a view heap whose slots lie elsewhere"
        );
        return;
    }
    heap.dword_uav_at(m.slot, &m.map, MAP);
}

/// A copy recorded by [`present`]: to be told the submission it went with.
pub(crate) struct Copied {
    map: &'static Map,
    copy: usize,
    present: u64,
}

impl Copied {
    /// The list went as submission `flown` (0: not known, the last one started).
    pub(crate) fn sent(self, flown: u64) {
        let flown = if flown == 0 {
            crate::host::submissions().0
        } else {
            flown
        };
        // (the reader lives as long as the run)
        let _ = self.map.to.send((self.copy, flown, self.present));
    }
}

/// At every present, in the present's own list: every `EVERY`th time copies the map out and clears
/// it. `None`: nothing recorded.
pub(crate) fn present(list: &ID3D12GraphicsCommandList) -> Option<Copied> {
    if !on() {
        return None;
    }
    let map = MAPPED.get()?;
    let present = PRESENTS.fetch_add(1, Relaxed) + 1;
    if !present.is_multiple_of(map.every) {
        return None;
    }
    // (both still under way: the map keeps what it has and the interval is the longer)
    let copy = map.free.lock().unwrap_or_else(|e| e.into_inner()).pop()?;
    let turn = |before, after| {
        [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed reference for the call, not counted: never dropped.
                    pResource: unsafe { std::mem::transmute_copy(&map.map) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }]
    };
    // SAFETY: an open graphics list and live buffers of these sizes. A buffer is in the common state
    // at a list's start and takes its first use's: the source of a copy. What the draws of the
    // submissions before stored is there, as each submission ends with its writes done.
    unsafe {
        list.CopyBufferRegion(&map.copies[copy], 0, &map.map, 0, MAP);
        list.ResourceBarrier(&turn(
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        for plane in 0..u64::from(PLANES) {
            list.CopyBufferRegion(&map.map, plane * PLANE, &map.zero, 0, PLANE);
        }
    }
    Some(Copied { map, copy, present })
}

/// What the title has at a slot of its view heap.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Held {
    /// `texture`, `buffer`, `null`, `gone` (the view's resource was released) or `other` (a slot past the
    /// title's).
    pub kind: &'static str,
    /// Its range of title memory, as a frame record names it.
    pub key: (u64, u64),
    /// Whether the view can be written through.
    pub written: bool,
    /// Format, size and levels of a texture.
    pub shape: String,
}

/// The slots seen in a copy of the map, each with the numbers of the programs that stored there.
fn seen_in(words: &[u32]) -> BTreeMap<u32, Vec<u32>> {
    let mut out: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (i, &n) in words.iter().enumerate().filter(|w| *w.1 != 0) {
        out.entry(i as u32 % SLOTS).or_default().push(n);
    }
    out
}

/// What a row says: the slot, the program, what is there, and whether the title wrote the slot
/// during the interval.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    slot: u32,
    program: String,
    held: Held,
    changed: bool,
}

const HEADER: &str = "interval\tslot\tprogram\tkind\tstart\tend\tview\tshape\tchanged\tintervals\n";

fn line(out: &mut String, interval: u64, r: &Row, intervals: u64) {
    let view = if r.held.written { "write" } else { "read" };
    let shape = if r.held.shape.is_empty() {
        "-"
    } else {
        &r.held.shape
    };
    let _ = writeln!(
        out,
        "{interval}\t{}\t{}\t{}\t{:#x}\t{:#x}\t{view}\t{shape}\t{}\t{intervals}",
        r.slot,
        r.program,
        r.held.kind,
        r.held.key.0,
        r.held.key.1,
        u8::from(r.changed)
    );
}

/// What the reader has made of the copies so far.
#[derive(Default)]
struct Book {
    interval: u64,
    /// The views the title's slots were made from when the last copy was read.
    made: Vec<u64>,
    /// Every row of the run: its first interval and how many had it.
    all: BTreeMap<Row, (u64, u64)>,
    slots: std::collections::BTreeSet<u32>,
}

/// An interval's counts, for its line.
#[derive(Debug, Default, PartialEq, Eq)]
struct Tally {
    slots: usize,
    textures: usize,
    buffers: usize,
    null: usize,
    gone: usize,
    other: usize,
    changed: usize,
    new: usize,
}

impl Book {
    /// Takes the copy `words`: `made` are the views the title's slots are made from now, `held`
    /// says what a view is, `program` a number's program.
    fn take(
        &mut self,
        words: &[u32],
        made: Vec<u64>,
        held: impl Fn(u64) -> Held,
        program: impl Fn(u32) -> String,
    ) -> (Vec<Row>, Tally) {
        self.interval += 1;
        let seen = seen_in(words);
        let mut t = Tally {
            slots: seen.len(),
            ..Default::default()
        };
        let mut rows = Vec::new();
        for (slot, numbers) in seen {
            let now = made.get(slot as usize).copied();
            // (before the first copy nothing is known of what was there)
            let was = self.made.get(slot as usize).copied().or(now);
            let other = || Held {
                kind: "other",
                ..Held::default()
            };
            let at_end = now.map_or_else(other, &held);
            let changed = was != now;
            match at_end.kind {
                "texture" => t.textures += 1,
                "buffer" => t.buffers += 1,
                "null" => t.null += 1,
                "gone" => t.gone += 1,
                _ => t.other += 1,
            }
            t.changed += usize::from(changed);
            t.new += usize::from(self.slots.insert(slot));
            let mut there = vec![at_end];
            if let Some(was) = was.filter(|_| changed) {
                there.push(held(was));
            }
            for n in numbers {
                let program = program(n);
                rows.extend(there.iter().map(|h| Row {
                    slot,
                    program: program.clone(),
                    held: h.clone(),
                    changed,
                }));
            }
        }
        self.made = made;
        for r in &rows {
            self.all.entry(r.clone()).or_insert((self.interval, 0)).1 += 1;
        }
        (rows, t)
    }

    /// Writes the interval's file, the run's, and lets an old one go.
    fn write(&self, folder: &Path, rows: &[Row]) -> std::io::Result<()> {
        let mut out = String::from(HEADER);
        for r in rows {
            line(&mut out, self.interval, r, 1);
        }
        std::fs::write(
            folder.join(format!("pickseen-{:02}.tsv", self.interval)),
            &out,
        )?;
        if self.interval > KEPT {
            let _ = std::fs::remove_file(
                folder.join(format!("pickseen-{:02}.tsv", self.interval - KEPT)),
            );
        }
        out.clear();
        out.push_str(HEADER);
        for (r, &(first, intervals)) in &self.all {
            line(&mut out, first, r, intervals);
        }
        // whole or not at all: the game may be closed while it is written
        let (new, all) = (
            folder.join("pickseen-all.new"),
            folder.join("pickseen-all.tsv"),
        );
        std::fs::write(&new, &out)?;
        std::fs::rename(new, all)
    }
}

/// The interval's line.
fn said(interval: u64, present: u64, listed: usize, c: &pick_seen::Counts, t: &Tally) -> String {
    format!(
        "pick seen: interval {interval} (present {present}): translations with the store {} of {listed} (made in this run {}: {} pixel, {} of them now late \
         depth, {} stores; {} pick nothing; {} compute programs not taken), slots seen {}: textures {}, buffers {}, null {}, gone {}, not the \
         title's {}; written again meanwhile {}; new since the last interval {}",
        c.asked,
        c.made,
        c.pixel,
        c.late,
        c.stores,
        c.none,
        c.compute,
        t.slots,
        t.textures,
        t.buffers,
        t.null,
        t.gone,
        t.other,
        t.changed,
        t.new
    )
}

/// The reader's thread: takes each copy when its list has run.
fn read_copies(from: &mpsc::Receiver<(usize, u64, u64)>, folder: &Path) {
    let mut book = Book::default();
    let listed = pick_seen::list()
        .as_ref()
        .ok()
        .and_then(|l| l.as_ref())
        .map_or(0, |l| l.len());
    let mut words = vec![0u32; (MAP / 4) as usize];
    while let Ok((copy, flown, present)) = from.recv() {
        let Some(map) = MAPPED.get() else { return };
        let asked = Instant::now();
        while crate::host::submissions().1 < flown {
            if asked.elapsed() > Duration::from_secs(30) {
                tracing::warn!(
                    present,
                    "pick seen: a copy of the map did not arrive in 30 s: nothing more is read"
                );
                return;
            }
            std::thread::sleep(Duration::from_millis(4));
        }
        let mut data = std::ptr::null_mut();
        let whole = D3D12_RANGE {
            Begin: 0,
            End: MAP as usize,
        };
        // SAFETY: a read-back buffer of MAP bytes whose copy has run; no list writes it until it is
        // given back below.
        let read = unsafe {
            map.copies[copy]
                .Map(0, Some(&whole), Some(&mut data))
                .map(|()| {
                    std::ptr::copy_nonoverlapping(
                        data.cast::<u32>(),
                        words.as_mut_ptr(),
                        words.len(),
                    );
                    map.copies[copy].Unmap(0, Some(&D3D12_RANGE::default()));
                })
        };
        map.free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(copy);
        if let Err(e) = read {
            tracing::warn!(error = %e, "pick seen: a copy of the map cannot be read");
            continue;
        }
        let made = crate::descriptor::title_views_made();
        let (rows, tally) = book.take(&words, made, crate::descriptor::held_by, |n| {
            pick_seen::program(n).unwrap_or_else(|| format!("number {n}"))
        });
        let wrote = book.write(folder, &rows);
        tracing::info!(
            "{}",
            said(book.interval, present, listed, &pick_seen::counts(), &tally)
        );
        match wrote {
            // (said at every interval: the last one is the run's)
            Ok(()) => tracing::info!(
                "pick seen: {} intervals, {} slots seen in all, rows in {}",
                book.interval,
                book.slots.len(),
                folder.join("pickseen-all.tsv").display()
            ),
            Err(e) => tracing::warn!(error = %e, "pick seen: the rows cannot be written"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off (the switch unset, as in this process): no map, no slot kept back, nothing at a present.
    #[test]
    fn pick_seen_off_keeps_nothing_back() {
        assert!(
            std::env::var_os("LARP_PICK_SEEN").is_none(),
            "this test is of the switch unset"
        );
        assert_eq!(pick_seen::list(), &Ok(None));
        assert!(!on() && MAPPED.get().is_none());
        assert_eq!(
            [1, 2].map(|n| fixed_slots(n, false)),
            [1, 2],
            "the slots given out are those of before"
        );
        assert_eq!(
            [1, 2].map(|n| fixed_slots(n, true)),
            [3, 3],
            "the map's is the third"
        );
        assert_eq!(
            (
                every(None),
                every(Some("30")),
                every(Some("0")),
                every(Some("x"))
            ),
            (120, 30, 120, 120)
        );
    }

    fn view(made: u64) -> Held {
        match made {
            0 => Held {
                kind: "null",
                ..Held::default()
            },
            9 => Held {
                kind: "gone",
                ..Held::default()
            },
            n if n % 2 == 0 => Held {
                kind: "buffer",
                key: (n << 16, (n << 16) + 64),
                ..Held::default()
            },
            n => Held {
                kind: "texture",
                key: (n << 16, (n << 16) + 4096),
                written: n == 5,
                shape: "R8 4x4x1 levels 1".into(),
            },
        }
    }

    fn words(at: &[(u32, u32)]) -> Vec<u32> {
        let mut w = vec![0; (SLOTS * PLANES) as usize];
        for &(slot, n) in at {
            w[(slot + n % PLANES * SLOTS) as usize] = n;
        }
        w
    }

    #[test]
    fn pick_seen_rows_of_two_intervals() {
        let name = |n: u32| format!("p{n}");
        let mut b = Book::default();
        // slots 0..6 of the title's; 1 and 2 program numbers that share slot 1; slot 70 is not the title's
        let made = vec![0, 3, 4, 5, 9, 0];
        let (rows, t) = b.take(
            &words(&[(0, 1), (1, 1), (1, 2), (2, 7), (4, 1), (70, 1)]),
            made.clone(),
            view,
            name,
        );
        assert_eq!(
            t,
            Tally {
                slots: 5,
                textures: 1,
                buffers: 1,
                null: 1,
                gone: 1,
                other: 1,
                changed: 0,
                new: 5
            }
        );
        assert_eq!(rows.len(), 6, "two programs at one slot are two rows");
        assert!(
            rows.iter().all(|r| !r.changed),
            "nothing is known of before the first copy"
        );
        // the title writes slot 1 again: what it held and what it holds, both marked
        let mut again = made;
        again[1] = 5;
        let (rows, t) = b.take(&words(&[(1, 1), (3, 1)]), again, view, name);
        assert_eq!((t.slots, t.textures, t.changed, t.new), (2, 2, 1, 1));
        let one: Vec<_> = rows
            .iter()
            .filter(|r| r.slot == 1)
            .map(|r| (r.held.key.0 >> 16, r.held.written, r.changed))
            .collect();
        assert_eq!(one, [(5, true, true), (3, false, true)]);
        assert_eq!((b.interval, b.slots.len()), (2, 6));
        // an empty map gives an interval with no slot: the launch proves nothing
        let (rows, t) = b.take(&words(&[]), Vec::new(), view, name);
        assert_eq!((rows.len(), t), (0, Tally::default()));
    }

    #[test]
    fn pick_seen_files_and_lines() {
        let dir = std::env::temp_dir().join(format!("larp-pickseen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut b = Book::default();
        for _ in 0..10 {
            let (rows, _) = b.take(&words(&[(1, 1)]), vec![0, 3], view, |_| {
                "d4f7cbbbf181e452".into()
            });
            b.write(&dir, &rows).unwrap();
        }
        let kept = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|f| f.file_name() != "pickseen-all.tsv")
            .count();
        assert_eq!(kept as u64, KEPT);
        let all = std::fs::read_to_string(dir.join("pickseen-all.tsv")).unwrap();
        assert_eq!(
            all,
            format!(
                "{HEADER}1\t1\td4f7cbbbf181e452\ttexture\t0x30000\t0x31000\tread\tR8 4x4x1 levels 1\t0\t10\n"
            )
        );
        std::fs::remove_dir_all(&dir).unwrap();
        // the line the bench reads (seen.py `LINE`)
        let c = pick_seen::Counts {
            asked: 12,
            made: 3,
            pixel: 2,
            late: 1,
            stores: 9,
            none: 4,
            compute: 5,
        };
        let t = Tally {
            slots: 7,
            textures: 4,
            buffers: 1,
            null: 1,
            gone: 0,
            other: 1,
            changed: 2,
            new: 6,
        };
        assert!(said(3, 360, 400, &c, &t).starts_with(
            "pick seen: interval 3 (present 360): translations with the store 12 of 400 (made in this run 3: 2 pixel, 1 of them now late depth, 9 stores; \
             4 pick nothing; 5 compute programs not taken), slots seen 7: textures 4, buffers 1, null 1, gone 0, not the title's 1; "
        ));
    }
}
