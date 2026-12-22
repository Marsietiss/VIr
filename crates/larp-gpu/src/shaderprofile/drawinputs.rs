//! `LARP_PROGRAM_CAPTURE_CARD` (RECOMP-1, TRAIN 21 Dec 20:36): a captured draw's inputs past the old caps,
//! so a replay reads the draw's own bytes where it made them up before (a mesh, vertex or pixel program is
//! PROVEN only where every input it reads is real).
//!
//! - A view the program only reads, larger than `RANGE_CAP` (up to [`BIG_CAP`]): copied WHOLE from the
//!   card right before the draw, like the read ranges `super::Mapped::take_writes` copies (no copy after
//!   it: the program does not write it), and kept as a file of its own in `<capture dir>\blobs\`, named by
//!   its address, size and the blake3 hash of its bytes: one file however many draws read the same bytes
//!   (compute-3: 1.7 GB of such views over the first records were 16 buffers, 394 MB). The draw's file
//!   names it in a note line `blob <address> <bytes> blobs\<file>`, which the replay takes as an area.
//!   At most [`BIG_DRAW_CAP`] a draw and [`BIG_FLIGHT_CAP`] waiting for the card at once. The files have
//!   half of `LARP_PROGRAM_CAPTURE_MB` of their own and count in the whole bound with the draws (compute-4,
//!   drive 3: counted against half of the bound WITH the draws' 2.2 GB, only 4 files of 230 programs were
//!   kept); a program's later captures stop at half the bound, so its first record still has room, and past
//!   it their big views are not kept either (compute-5: 16 of 26 files, 1.25 GB, were of records refused).
//! - A draw whose big view found no room in flight (compute-5: 13 of one frame's programs) is not its
//!   program's last word: the program takes another draw a gap later ([`cut`]), which counts as its first
//!   record for the bound; the cut one is kept once, and says so.
//! - A graphics draw's images it reads: read back before the draw as a dispatch's are (`super::before`;
//!   the copies change each image's layout there and back, as for a dispatch). One it writes stays out
//!   (its layout at a graphics draw is not the dispatch's), and the draw's file says so.
//! - A graphics draw the layer does not issue (its pipeline not ready: often a program's first sighting)
//!   still sends its copies ([`not_drawn`], `draw.rs`), rather than going to its file without them at the
//!   next draw ("the draw was not recorded where the capture reads back": compute-4, 12 of 16 pixel draws,
//!   7 vertex draws). A plain draw settles its captures after the layer's `prepare` (where the program is
//!   met), as a dispatch and a mesh draw do, and an indexed draw too (it had no copies before it).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_shader::profile::Draw;

use super::{Back, Image, RANGE_CAP};

/// A read view larger than this is not copied (its bytes stay the title's at the bind, or made up).
pub(crate) const BIG_CAP: u64 = 256 << 20;
/// Bytes of big read views one draw copies at most.
pub(crate) const BIG_DRAW_CAP: u64 = 256 << 20;
/// Bytes of big read views waiting in read-back buffers at once (system memory beside the game; 512 MiB
/// in drive 3 held three copies of one 182 MiB view, and two draws' fell back to the range cap).
pub(crate) const BIG_FLIGHT_CAP: u64 = 1 << 30;
/// What [`Back::what`] says of a big read view.
pub(crate) const BIG_READ: &str = "read by the program, past the range cap: copied whole from the card before the draw (drawinputs)";
/// The folder of the files in the capture folder.
pub(crate) const BLOBS: &str = "blobs";

static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
/// Bytes of the files written this run ([`keep`]).
static BLOB_BYTES: AtomicU64 = AtomicU64::new(0);
/// The files written this run (their names).
static WRITTEN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Draws a program takes again for want of room in flight, at most.
pub(crate) const AGAIN_CAP: u32 = 64;

/// Why [`big`] left a view cut: its address and bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Why {
    /// No room among the copies waiting for the card ([`BIG_FLIGHT_CAP`]): room comes.
    Flight(u64, u64),
    /// The files' half of the bound is gone: none comes.
    Files(u64, u64),
}

thread_local! {
    /// What [`big`] cut of the draw this thread takes ([`cut`]).
    static WHY: Cell<Option<Why>> = const { Cell::new(None) };
}

/// The programs with a draw cut for want of room in flight: how many, and whether one was taken whole since
/// (its record is still to be written: [`owed`]).
static AGAIN: Mutex<BTreeMap<String, (u32, bool)>> = Mutex::new(BTreeMap::new());

/// What becomes of a captured draw after `take_writes`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Taken {
    /// Its record is kept and counts.
    Whole,
    /// Its record is kept (the program has one at least), another draw is taken.
    Again,
    /// Its record is not kept, another draw is taken.
    Dropped,
}

/// After `take_writes` of a captured draw of `program`: what [`big`] cut goes into its `notes` with the
/// reason, and what becomes of the draw.
pub(crate) fn cut(program: &str, notes: &mut Vec<String>) -> Taken {
    let mut again = AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    match WHY.take() {
        None => {
            if let Some(a) = again.get_mut(program) {
                a.1 = true;
            }
            Taken::Whole
        }
        Some(Why::Files(at, len)) => {
            notes.push(format!("big read view {at:x}: {len:#x} bytes cut: the files of big views have no room left (half of the bound)"));
            Taken::Whole
        }
        Some(Why::Flight(at, len)) => {
            let a = again.entry(program.to_owned()).or_default();
            a.0 += 1;
            let last = a.0 > AGAIN_CAP;
            notes.push(format!(
                "big read view {at:x}: {len:#x} bytes cut: no room in flight ({} MB waiting at most){}",
                BIG_FLIGHT_CAP >> 20,
                if last { "" } else { "; another draw of the program is taken" }
            ));
            match a.0 {
                _ if last => Taken::Whole,
                1 => Taken::Again,
                _ => Taken::Dropped,
            }
        }
    }
}

/// The copies of a draw whose record is not kept are not made: the room they held in flight is free.
pub(crate) fn dropped(writes: &mut Vec<Back>) {
    for w in writes.drain(..) {
        release(held(&w));
    }
}

/// Whether `program`'s draw taken whole after a cut one still waits for its record, which counts as the
/// program's first for the bound; `write`: this is it.
pub(crate) fn owed(program: &str, write: bool) -> bool {
    let mut again = AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    let whole = again.get(program).is_some_and(|a| a.1);
    if whole && write {
        again.remove(program);
    }
    whole
}

/// For `take_writes`: a range the program only reads that `RANGE_CAP` cuts, to copy whole: `used` the
/// bytes of the draw's big ranges so far, `extent` its view's buffer as the layer finds its host copy.
/// `None`: the old way (cut to the cap), and [`cut`] says why where the view is within the caps.
pub(crate) fn big(at: u64, len: u64, used: &mut u64, extent: Option<(u64, u64)>) -> Option<Back> {
    if len <= RANGE_CAP || len > BIG_CAP || *used + len > BIG_DRAW_CAP {
        return None;
    }
    // (no copy from the card where the files have no room left, [`keep`]'s budget)
    if super::global().is_some_and(|g| BLOB_BYTES.load(Relaxed).saturating_add(len) > g.cfg.bytes / 2) {
        WHY.set(Some(Why::Files(at, len)));
        return None;
    }
    if IN_FLIGHT.fetch_update(Relaxed, Relaxed, |n| n.checked_add(len).filter(|&t| t <= BIG_FLIGHT_CAP)).is_err() {
        WHY.set(Some(Why::Flight(at, len)));
        return None;
    }
    *used += len;
    Some(Back { at, len, what: BIG_READ.to_owned(), extent })
}

/// Room among the copies waiting for the card ([`BIG_FLIGHT_CAP`]) for `len` bytes, held until [`release`].
pub(crate) fn reserve(len: u64) -> bool {
    IN_FLIGHT.fetch_update(Relaxed, Relaxed, |n| n.checked_add(len).filter(|&t| t <= BIG_FLIGHT_CAP)).is_ok()
}

/// The `len` bytes of a [`reserve`] are free again.
pub(crate) fn release(len: u64) {
    if len > 0 {
        IN_FLIGHT.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(len))).ok();
    }
}

/// Bytes of one range a program writes that a capture copies whole, before the draw and after it (compute-5:
/// 12 of 57 compute programs write past `RANGE_CAP`, up to 17 MB), and of all of a draw's past that cap.
pub(crate) const BIG_WRITE_CAP: u64 = 24 << 20;
const BIG_WRITES_CAP: u64 = 48 << 20;
/// What [`Back::what`] ends with for such a range.
const BIG_WRITTEN: &str = " (past the range cap: copied whole, drawinputs)";

/// For `take_writes`: a written range that `RANGE_CAP` cuts, to copy whole; `used` the bytes of the draw's
/// so far. `None`: the old way.
pub(crate) fn big_write(at: u64, len: u64, what: &str, used: &mut u64, extent: Option<(u64, u64)>) -> Option<Back> {
    if len <= RANGE_CAP || len > BIG_WRITE_CAP || *used + len > BIG_WRITES_CAP {
        return None;
    }
    if !reserve(2 * len) {
        WHY.set(Some(Why::Flight(at, len)));
        return None;
    }
    *used += len;
    Some(Back { at, len, what: format!("{what}{BIG_WRITTEN}"), extent })
}

/// What `w` holds in flight: a big read view once, a big written range twice.
fn held(w: &Back) -> u64 {
    if before_only(&w.what) {
        w.len
    } else if w.what.ends_with(BIG_WRITTEN) {
        2 * w.len
    } else {
        0
    }
}

/// `bytes` of a draw of `hash`, read at `at`, as a file of the capture ([`keep`]) where the draw's record is
/// still written: its name in the capture folder.
fn filed(hash: &str, bytes: &[u8], at: u64) -> Result<(String, bool), String> {
    let g = super::global().ok_or("no capture folder")?;
    let first = !g.drawn.lock().unwrap_or_else(|e| e.into_inner()).contains(hash) || owed(hash, false);
    if !recorded(g.written.load(Relaxed), bytes.len() as u64, first, g.cfg.bytes) {
        return Err("a later capture past half of the bound: its record is not written".to_owned());
    }
    keep(&g.cfg.out, bytes, at, &g.written, &BLOB_BYTES, g.cfg.bytes)
}

/// Where a big written range's copies land (`land_card`): two files, named in the notes `blob <address>
/// <bytes> <file>` (before the draw) and `blobafter ...` (after it), or why not. Whether `w` is one.
pub(crate) fn land_written(draw: &mut Draw, w: &Back, got: &Result<(Vec<u8>, Vec<u8>), String>) -> bool {
    if !w.what.ends_with(BIG_WRITTEN) {
        return false;
    }
    release(held(w));
    let one = |bytes: &[u8]| if bytes.is_empty() { Err("no bytes".to_owned()) } else { filed(&draw.hash, bytes, w.at) };
    match got.as_ref().map_err(Clone::clone).and_then(|(before, after)| Ok((one(before)?.0, one(after)?.0, before.len(), after.len()))) {
        Ok((before, after, n, m)) => {
            draw.notes.push(format!("blob {:x} {n:x} {BLOBS}/{before}", w.at));
            draw.notes.push(format!("blobafter {:x} {m:x} {BLOBS}/{after}", w.at));
            // (the counts tools/same/proof.py reads)
            draw.notes.push(format!("written memory (LARP_PROGRAM_CAPTURE_CARD): 1 range(s), {n} bytes, copied from the card right before the draw and right after it, whole, as files"));
        }
        Err(why) => {
            draw.notes.push(format!("written memory (LARP_PROGRAM_CAPTURE_CARD): 1 range(s) not copied: {why}"));
            draw.notes.push(format!("written range {:x}: {:#x} bytes, 0x0 copied before and after the draw: past them its input is made up", w.at, w.len));
        }
    }
    true
}

/// An image's texels past `cardback::TEXEL_IMAGE_CAP` go to a file, named in the note `texelblob <view>
/// <0 before, 1 after> <level> <bytes> <file>`; their record keeps no bytes. `Err`: why not.
pub(crate) fn land_texels(draw: &mut Draw, t: &mut larp_shader::profile::Texels) -> Result<(), String> {
    if t.bytes.len() as u64 <= super::cardback::TEXEL_IMAGE_CAP {
        return Ok(());
    }
    let (file, _) = filed(&draw.hash, &t.bytes, t.view)?;
    draw.notes.push(format!("texelblob {:x} {} {} {:x} {BLOBS}/{file}", t.view, u8::from(t.after), t.level, t.bytes.len()));
    t.bytes = Vec::new();
    Ok(())
}

/// What a captured draw's file says when the layer does not issue the draw ([`not_drawn`]).
pub(crate) const NOT_DRAWN: &str = "not drawn: the layer did not issue this draw (its pipeline not ready, or dropped); the copies around it are the card's at that point (its inputs as it would read them); its after records are not its output";

/// A graphics draw the layer does not issue: the thread's captured draws waiting for its copies are
/// marked ([`NOT_DRAWN`]) and their copies go on the list as after a draw (`super::after`).
pub(crate) fn not_drawn(list: &crate::host::HostList) {
    mark_not_drawn();
    super::after(list);
}

/// Marks the thread's captured draws waiting for a draw's copies; how many.
fn mark_not_drawn() -> usize {
    super::AWAITING.with_borrow_mut(|a| {
        a.iter_mut().for_each(|w| w.draw.notes.push(NOT_DRAWN.to_owned()));
        a.len()
    })
}

/// A range copied before the draw alone (its place after it is its place before).
pub(crate) fn before_only(what: &str) -> bool {
    what == BIG_READ
}

/// A graphics draw's images: the read ones stay to be read back before it, the written ones go; how
/// many went.
pub(crate) fn draw_images(images: &mut Vec<Image>) -> usize {
    let n = images.len();
    images.retain(|i| !i.written);
    n - images.len()
}

/// Where a big read view's copy lands (`land_card`): its file, or why not, in the draw's notes; the
/// bytes it held in flight are free again either way.
pub(crate) fn land(draw: &mut Draw, w: &Back, got: Result<(Vec<u8>, Vec<u8>), String>) {
    IN_FLIGHT.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(w.len))).ok();
    // (the bytes copied: the view's, or less where its host buffer ends)
    let (kept, n) = match got {
        Ok((bytes, _)) if !bytes.is_empty() => (
            match super::global() {
                Some(g) => {
                    let first = !g.drawn.lock().unwrap_or_else(|e| e.into_inner()).contains(&draw.hash) || owed(&draw.hash, false);
                    if recorded(g.written.load(Relaxed), bytes.len() as u64, first, g.cfg.bytes) {
                        keep(&g.cfg.out, &bytes, w.at, &g.written, &BLOB_BYTES, g.cfg.bytes)
                    } else {
                        Err("a later capture past half of the bound: its record is not written".to_owned())
                    }
                }
                None => Err("no capture folder".to_owned()),
            },
            bytes.len() as u64,
        ),
        Ok(_) => (Err("no bytes".to_owned()), 0),
        Err(why) => (Err(why), 0),
    };
    match kept {
        Ok((file, new)) => {
            draw.notes.push(format!("blob {:x} {n:x} {BLOBS}/{file}", w.at));
            draw.notes.push(format!(
                "big read view {:x}: {n:#x} of its {:#x} bytes copied from the card right before the draw (less where its host buffer ends), in {BLOBS}/{file} ({})",
                w.at,
                w.len,
                if new { "written now" } else { "the same bytes as an earlier draw's: that file" }
            ));
        }
        Err(why) => draw.notes.push(format!("big read view {:x}: {:#x} bytes not kept ({why}): its bytes are made up past the range cap", w.at, w.len)),
    }
}

/// Whether the record of a draw is still written once a view of `len` bytes of it is kept (`super::admitted`:
/// a program's later captures stop at half of `bound`): else its file would be of no record.
fn recorded(written: u64, len: u64, first: bool, bound: u64) -> bool {
    first || written.saturating_add(len) < bound / 2
}

/// Keeps `bytes` (read at console address `at`) in `<out>\blobs\`, once a run for the same bytes:
/// its file name and whether it was written now. A new file is counted in `blobs`, the files' bytes, at
/// most half of `bound`, and in `written`, the draws' and the files' bytes, at most `bound`.
pub(crate) fn keep(out: &Path, bytes: &[u8], at: u64, written: &AtomicU64, blobs: &AtomicU64, bound: u64) -> Result<(String, bool), String> {
    let hash = blake3::hash(bytes).to_hex();
    let file = format!("{at:x}-{:x}-{}.bin", bytes.len(), &hash.as_str()[..16]);
    let mut done = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if done.contains(&file) {
        return Ok((file, false));
    }
    let len = bytes.len() as u64;
    blobs
        .fetch_update(Relaxed, Relaxed, |w| w.checked_add(len).filter(|&n| n <= bound / 2))
        .map_err(|_| format!("the files of big views reached half of the bound ({} MB)", bound >> 20))?;
    if written.fetch_update(Relaxed, Relaxed, |w| w.checked_add(len).filter(|&n| n <= bound)).is_err() {
        blobs.fetch_sub(len, Relaxed);
        return Err(format!("the captures reached their bound ({} MB)", bound >> 20));
    }
    let dir = out.join(BLOBS);
    let wrote = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(dir.join(&file), bytes));
    if let Err(e) = wrote {
        written.fetch_sub(len, Relaxed);
        blobs.fetch_sub(len, Relaxed);
        return Err(format!("{}: {e}", dir.join(&file).display()));
    }
    done.insert(file.clone());
    Ok((file, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaderprofile::{Mapped, Title};
    use larp_shader::profile::ViewKind;

    /// The tests that move [`IN_FLIGHT`] one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Title memory that reads everywhere, nothing written by the card.
    struct Open;
    impl Title for Open {
        fn view(&self, _handle: u64) -> (ViewKind, bool) {
            (ViewKind::Unknown, false)
        }
        fn refusal(&self, _at: u64, _len: u64) -> Option<&'static str> {
            None
        }
        fn read(&self, _at: u64, to: &mut [u8]) -> bool {
            to.fill(7);
            true
        }
        fn is_final(&self, _at: u64, _len: u64) -> bool {
            false
        }
        fn extent(&self, _at: u64) -> Option<u64> {
            None
        }
    }

    #[test]
    fn a_capture_copies_a_big_read_view_whole_before_the_draw() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = IN_FLIGHT.load(Relaxed);
        let mut space = Mapped::new(&Open, [(0, 0); 2], true).with_card(true);
        space.keep_range(0x5643_0000, 182 << 20, "a view the lanes read in");
        space.keep_range(0x1000, 1 << 20, "a view the lanes read in");
        let (backs, notes) = space.take_writes();
        let whole: Vec<_> = backs.iter().filter(|b| before_only(&b.what)).map(|b| (b.at, b.len)).collect();
        assert_eq!(whole, [(0x5643_0000, 182 << 20)]);
        assert!(backs.iter().any(|b| (b.at, b.len) == (0x1000, 1 << 20) && !before_only(&b.what)));
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(IN_FLIGHT.load(Relaxed), before + (182 << 20));
        let mut d = Draw::default();
        for b in backs.iter().filter(|b| before_only(&b.what)) {
            land(&mut d, b, Err("a test".to_owned()));
        }
        assert_eq!(IN_FLIGHT.load(Relaxed), before);
        // (must fail: past BIG_CAP it is cut to the range cap, as before, and said)
        let mut space = Mapped::new(&Open, [(0, 0); 2], true).with_card(true);
        space.keep_range(0x5643_0000, BIG_CAP + 4096, "a view");
        let (backs, notes) = space.take_writes();
        assert_eq!(backs.iter().map(|b| (b.len, before_only(&b.what))).collect::<Vec<_>>(), [(RANGE_CAP, false)]);
        assert!(notes[0].contains("read range"), "{notes:?}");
        // (without the switch nothing is copied)
        let mut space = Mapped::new(&Open, [(0, 0); 2], true);
        space.keep_range(0x5643_0000, 182 << 20, "a view");
        assert!(space.take_writes().0.is_empty());
    }

    fn image(written: bool, handle: u64) -> Image {
        Image { at: 0x4000_0000 + handle * 32, handle, written, more: 0 }
    }

    #[test]
    fn a_big_read_range_is_taken_whole_within_the_caps() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let start = IN_FLIGHT.load(Relaxed);
        let mut used = 0;
        // (within the range cap: the old way)
        assert!(big(0x1000, RANGE_CAP, &mut used, None).is_none());
        // (past it: whole)
        let b = big(0x1000, 182 << 20, &mut used, None).expect("taken whole");
        assert_eq!((b.at, b.len), (0x1000, 182 << 20));
        assert!(before_only(&b.what));
        // (the draw's cap: 182 + 100 MB is past 256)
        assert!(big(0x9000_0000, 100 << 20, &mut used, None).is_none());
        assert!(big(0x9000_0000, 42 << 20, &mut used, None).is_some());
        // (past the view cap: never)
        assert!(big(0x1000, BIG_CAP + 1, &mut 0, None).is_none());
        // (the flight cap: what landed frees it)
        let mut d = Draw::default();
        land(&mut d, &b, Err("a test".to_owned()));
        land(&mut d, &Back { at: 0x9000_0000, len: 42 << 20, what: BIG_READ.to_owned(), extent: None }, Err("a test".to_owned()));
        assert_eq!(IN_FLIGHT.load(Relaxed), start);
        assert!(d.notes.iter().all(|n| n.contains("not kept (a test)")), "{:?}", d.notes);
        assert!(!before_only("read by the program"));
    }

    #[test]
    fn a_big_written_range_is_taken_whole_and_holds_both_copies() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let start = IN_FLIGHT.load(Relaxed);
        let mut used = 0;
        assert!(big_write(0x1000, RANGE_CAP, "stored to", &mut used, None).is_none(), "within the range cap: the old way");
        assert!(big_write(0x1000, BIG_WRITE_CAP + 1, "stored to", &mut used, None).is_none());
        let b = big_write(0x1000, 17 << 20, "stored to", &mut used, None).expect("taken whole");
        assert!(!before_only(&b.what) && b.len == 17 << 20);
        assert_eq!(IN_FLIGHT.load(Relaxed), start + (34 << 20));
        assert!(big_write(0x9000_0000, 24 << 20, "stored to", &mut used, None).is_some());
        assert!(big_write(0xa000_0000, 8 << 20, "stored to", &mut used, None).is_none(), "the draw's cap");
        // (what lands frees its room; no copy is said as the old ranges' are)
        let mut d = Draw::default();
        assert!(land_written(&mut d, &b, &Err("a test".to_owned())));
        assert_eq!(IN_FLIGHT.load(Relaxed), start + (48 << 20));
        assert!(d.notes[0].contains("1 range(s) not copied: a test"), "{:?}", d.notes);
        dropped(&mut vec![Back { at: 0x9000_0000, len: 24 << 20, ..b.clone() }]);
        assert_eq!(IN_FLIGHT.load(Relaxed), start);
        // (must fail for a range of the old way: not this function's)
        assert!(!land_written(&mut d, &Back { what: "stored to".to_owned(), ..b }, &Err("a test".to_owned())));
    }

    #[test]
    fn a_draw_cut_for_want_of_room_in_flight_is_taken_again() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let start = IN_FLIGHT.load(Relaxed);
        WHY.set(None);
        let mut used = [0; 8];
        // (five copies of the 182 MB view fill the flight, as compute-5's frame 65841)
        let mut held: Vec<Back> = used.iter_mut().take(5).map(|u| big(0x1000, 182 << 20, u, None).expect("room")).collect();
        let mut notes = Vec::new();
        assert_eq!(cut("five", &mut notes), Taken::Whole);
        assert!(notes.is_empty() && !owed("five", true));
        // must fail before the fix: the sixth is cut, silently, and is its program's only record
        assert!(big(0x1000, 182 << 20, &mut used[5], None).is_none());
        assert_eq!(cut("six", &mut notes), Taken::Again);
        assert!(notes[0].contains("no room in flight") && notes[0].contains("another draw"), "{notes:?}");
        assert!(!owed("six", false), "the cut draw's record is not the one owed");
        // (still no room: that draw is not kept, another is taken; its other copies are freed)
        assert!(big(0x1000, 182 << 20, &mut used[6], None).is_none());
        let mut others = vec![big(0x9000, 42 << 20, &mut used[6], None).expect("42 MB fit")];
        assert_eq!(cut("six", &mut notes), Taken::Dropped);
        dropped(&mut others);
        assert!(others.is_empty());
        assert_eq!(IN_FLIGHT.load(Relaxed), start + 5 * (182 << 20));
        // (room again: whole, and its record counts as the first, once)
        dropped(&mut held);
        assert_eq!(IN_FLIGHT.load(Relaxed), start);
        let mut whole = vec![big(0x1000, 182 << 20, &mut used[7], None).expect("room")];
        assert_eq!(cut("six", &mut notes), Taken::Whole);
        assert!(owed("six", false) && owed("six", true) && !owed("six", true));
        dropped(&mut whole);
        // (no end of tries: the last is kept as it is)
        for n in 1..=AGAIN_CAP + 1 {
            WHY.set(Some(Why::Flight(1, 2)));
            let want = if n == 1 { Taken::Again } else if n <= AGAIN_CAP { Taken::Dropped } else { Taken::Whole };
            assert_eq!(cut("never", &mut Vec::new()), want, "try {n}");
        }
        WHY.set(Some(Why::Files(1, 2)));
        let mut notes = Vec::new();
        assert_eq!(cut("files", &mut notes), Taken::Whole);
        assert!(notes[0].contains("no room left"), "{notes:?}");
    }

    #[test]
    fn a_later_capture_whose_record_is_refused_keeps_no_file() {
        // must fail: compute-5 kept 16 files (1.25 GB) of later draws whose records were refused at half
        assert!(!recorded(2000 << 20, 182 << 20, false, 4096 << 20));
        assert!(recorded(1000 << 20, 182 << 20, false, 4096 << 20));
        assert!(recorded(3000 << 20, 182 << 20, true, 4096 << 20), "a first record's: the files' half alone bounds it");
    }

    #[test]
    fn the_same_bytes_are_one_file_and_the_bound_holds() {
        let out = std::env::temp_dir().join(format!("larp-drawinputs-{}", std::process::id()));
        // (the draws' records past half the 1 MiB bound already: drive 3 kept no file from there on)
        let (records, blobs) = (600 << 10, AtomicU64::new(0));
        let written = AtomicU64::new(records);
        let a: Vec<u8> = (0..4096u32).flat_map(|i| i.to_le_bytes()).collect();
        let (f1, new1) = keep(&out, &a, 0x5643_0000, &written, &blobs, 1 << 20).unwrap();
        let (f2, new2) = keep(&out, &a, 0x5643_0000, &written, &blobs, 1 << 20).unwrap();
        assert!(new1 && !new2 && f1 == f2, "{f1} {f2}");
        assert_eq!(std::fs::read(out.join(BLOBS).join(&f1)).unwrap(), a);
        assert_eq!((written.load(Relaxed), blobs.load(Relaxed)), (records + a.len() as u64, a.len() as u64));
        // (other bytes at the same address: a file of their own)
        let mut b = a.clone();
        b[7] ^= 1;
        let (f3, new3) = keep(&out, &b, 0x5643_0000, &written, &blobs, 1 << 20).unwrap();
        assert!(new3 && f3 != f1);
        // (the files' half: 32 KiB of files, 600 KiB more is past 512 KiB; nothing counted)
        let big: Vec<u8> = vec![3; 600 << 10];
        let e = keep(&out, &big, 0x10, &written, &blobs, 1 << 20).unwrap_err();
        assert!(e.contains("half"), "{e}");
        assert_eq!((written.load(Relaxed), blobs.load(Relaxed)), (records + 2 * a.len() as u64, 2 * a.len() as u64));
        // (the whole bound with the draws: 1000 KiB written, 32 KiB more is past 1 MiB; nothing counted)
        let (full, none) = (AtomicU64::new(1000 << 10), AtomicU64::new(0));
        let mut c = a.clone();
        c[9] ^= 1;
        let e = keep(&out, &[c.clone(), c].concat(), 0x20, &full, &none, 1 << 20).unwrap_err();
        assert!(e.contains("their bound"), "{e}");
        assert_eq!((full.load(Relaxed), none.load(Relaxed)), (1000 << 10, 0));
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn a_draw_the_layer_does_not_issue_marks_the_draws_waiting_for_it() {
        let waiting = |n: &str| super::super::Awaiting { name: n.to_owned(), draw: Draw::default(), backs: Vec::new(), writes: Vec::new(), images: Vec::new(), open: None };
        super::super::AWAITING.with_borrow_mut(|a| a.extend([waiting("a.draw-0.txt"), waiting("b.draw-0.txt")]));
        assert_eq!(mark_not_drawn(), 2);
        let marked = super::super::AWAITING.with_borrow_mut(std::mem::take);
        assert!(marked.iter().all(|w| w.draw.notes == [NOT_DRAWN]), "{:?}", marked.iter().map(|w| &w.draw.notes).collect::<Vec<_>>());
        // (must fail: none waiting, none marked)
        assert_eq!(mark_not_drawn(), 0);
    }

    #[test]
    fn a_graphics_draw_keeps_the_images_it_reads() {
        let mut images = vec![image(false, 1), image(true, 2), image(false, 3)];
        assert_eq!(draw_images(&mut images), 1);
        assert_eq!(images.iter().map(|i| i.handle).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(draw_images(&mut images), 0);
    }
}
