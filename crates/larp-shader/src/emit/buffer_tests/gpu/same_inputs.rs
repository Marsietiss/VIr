//! Which inputs a program reads that its captured draw does not give (RECOMP-1, TRAIN 21 Dec 20:36: a mesh,
//! vertex or pixel program is PROVEN when lifted equals translated on a captured draw where EVERY input it reads
//! is real; one made-up input read keeps it same-only).
//!
//! The replay fills what the capture lacks from a seed (a view the capture does not hold, a texture's texels, a
//! captured view past its captured bytes, a root constant, the per-lane inputs). Filled again from another seed,
//! the captured bytes stay and every made-up value changes. So: one run with everything made up filled again
//! (and the run's seed moved too); outputs that stay say no made-up value is read. Where they move, each view is
//! filled again alone, then the run's seed alone (root constants the capture lacks, per-lane inputs): what moves
//! the outputs is read. A view whose contents no seed changes is captured whole: real.
//!
//! Outputs: the tap (every output of a mesh, vertex or pixel program) bit for bit, and the dwords of the views
//! the run writes (a dword counts where it is not what the view held before, on either run). A pixel program's
//! attributes and position come from the replay's own triangle, never the draw's: always made up and read.

use crate::profile::{Area, Draw};
use std::path::Path;

/// The files a capture keeps big read views in (note lines `blob <address> <bytes> <file>`, larp-gpu
/// `shaderprofile/drawinputs.rs`; `<file>` beside the draw's file): their bytes as areas, first (a replay
/// takes the first area that holds an address). Larger than `cap` bytes: left out and said (the replay's
/// views are of one size, the largest captured one's, unless big ones have their own: `same_sizes`). What it
/// did, to say. The same of a big written range's bytes after the draw (`blobafter ...`: an after record) and
/// of a big image's texels (`texelblob <view> <0 before, 1 after> <level> <bytes> <file>`: the bytes of their
/// `texels` record, any size).
pub(super) fn blobs(d: &mut Draw, dir: &Path, cap: u64) -> Vec<String> {
    let (mut said, mut areas) = (Vec::new(), Vec::new());
    let whole = |file: &str, len: u64| match std::fs::read(dir.join(file)) {
        Ok(bytes) if bytes.len() as u64 == len => Ok(bytes),
        Ok(bytes) => Err(format!("{file}: {} bytes, the note says {len:#x}: left out", bytes.len())),
        Err(e) => Err(format!("{file}: {e}: left out")),
    };
    for n in &d.notes {
        let f: Vec<&str> = n.split(' ').collect();
        let hex = |k: usize| f.get(k).and_then(|w| u64::from_str_radix(w, 16).ok());
        match f[..] {
            ["blobafter", _, _, file] => match (hex(1), hex(2)) {
                (Some(at), Some(len)) if len <= cap => match whole(file, len) {
                    Ok(bytes) => d.afters.push(Area { at, bytes, what: format!("blob {file}") }),
                    Err(why) => said.push(why),
                },
                _ => said.push(format!("bytes after the draw past the replay's {cap:#x} (LARP_SAME_BLOB_MB), or a note that does not read: {n}")),
            },
            ["texelblob", _, after, level, _, file] => {
                let got = hex(4).ok_or_else(|| format!("a note that does not read: {n}")).and_then(|len| whole(file, len));
                let of = d.texels.iter_mut().find(|t| Some(t.view) == hex(1) && u8::from(t.after).to_string() == after && t.level.to_string() == level && t.bytes.is_empty());
                match (got, of) {
                    (Ok(bytes), Some(t)) => t.bytes = bytes,
                    (Err(why), _) => said.push(why),
                    _ => said.push(format!("no texels record for {n}")),
                }
            }
            _ => {}
        }
        let f: Vec<&str> = n.splitn(4, ' ').collect();
        if f.len() != 4 || f[0] != "blob" {
            continue;
        }
        let (Ok(at), Ok(len)) = (u64::from_str_radix(f[1], 16), u64::from_str_radix(f[2], 16)) else {
            said.push(format!("a blob note that does not read: {n}"));
            continue;
        };
        if len > cap {
            said.push(format!("blob {at:x}: {len:#x} bytes, past the replay's {cap:#x} (LARP_SAME_BLOB_MB): left out, its bytes made up"));
            continue;
        }
        match std::fs::read(dir.join(f[3])) {
            Ok(bytes) if bytes.len() as u64 == len => areas.push(Area { at, bytes, what: format!("blob {}", f[3]) }),
            Ok(bytes) => said.push(format!("blob {at:x}: {} bytes in {}, the note says {len:#x}: left out", bytes.len(), f[3])),
            Err(e) => said.push(format!("blob {at:x}: {}: {e}: left out", f[3])),
        }
    }
    if !areas.is_empty() {
        said.push(format!("{} file(s) of big read views given as areas", areas.len()));
    }
    areas.append(&mut d.areas);
    d.areas = areas;
    said
}

/// A run of the translation on views `held` with seed `seed`: the views after it (the written ones), the tap.
pub(super) type Ran = (Vec<Option<Vec<u32>>>, Vec<u32>);

#[derive(Debug, Default, PartialEq)]
pub(super) struct Probed {
    /// Views captured whole (no seed changes them).
    pub real: Vec<String>,
    /// Made up and read: moving them moves the outputs.
    pub read: Vec<String>,
    /// Made up but not read (the outputs stay).
    pub unread: Vec<String>,
    /// What could not be probed, and why.
    pub failed: Vec<String>,
}

impl Probed {
    /// Every input the program reads is real (and the probe ran).
    pub(super) fn all_real(&self) -> bool {
        self.read.is_empty() && self.failed.is_empty()
    }

    /// The line bulk-same reads: `SAME-INPUTS <form> <read> <not read> <real> <not probed>` (`-` for none).
    pub(super) fn line(&self, name: &str) -> String {
        let j = |v: &[String]| if v.is_empty() { "-".to_owned() } else { v.join(", ") };
        format!("SAME-INPUTS\t{name}\t{}\t{}\t{}\t{}", j(&self.read), j(&self.unread), j(&self.real), j(&self.failed))
    }
}

/// What made up by the replay is not a view: root constants the capture lacks, the per-lane inputs.
pub(super) const SEEDED: &str = "root constants or per-lane inputs the replay makes up";
/// A pixel program's per-lane inputs.
pub(super) const PIXEL_LANES: &str = "a pixel's attributes and position (the replay's triangle, not the draw's)";

/// Probes the views `labels` names (in order of the bindings): `base` and `other` are what each holds made
/// up from `seed` and from `other_seed` (captured bytes the same in both).
pub(super) fn probe<F>(labels: &[String], base: &[Vec<u32>], other: &[Vec<u32>], seed: u32, other_seed: u32, pixel: bool, run: F) -> Probed
where
    F: Fn(&[Vec<u32>], u32) -> Result<Ran, String>,
{
    let mut p = Probed::default();
    if pixel {
        p.read.push(PIXEL_LANES.to_owned());
    }
    let first = match run(base, seed) {
        Ok(r) => r,
        Err(e) => {
            p.failed.push(format!("the first run: {e}"));
            return p;
        }
    };
    // (outputs that move on the same inputs, an order of lanes, would read as made-up values read)
    match run(base, seed) {
        Ok(again) if moved(&first, base, &again, base) => {
            p.failed.push("the outputs move on the same inputs (the order lanes come in): not probed".to_owned());
            return p;
        }
        Err(e) => {
            p.failed.push(format!("the second run: {e}"));
            return p;
        }
        Ok(_) => {}
    }
    let made: Vec<usize> = (0..labels.len()).filter(|&k| base.get(k) != other.get(k)).collect();
    for k in (0..labels.len()).filter(|k| !made.contains(k)) {
        p.real.push(labels[k].clone());
    }
    // (all at once first: most programs read nothing made up, or the probe ends here)
    let mut all = base.to_vec();
    for &k in &made {
        all[k] = other[k].clone();
    }
    match run(&all, other_seed) {
        Ok(r) if !moved(&first, base, &r, &all) => {
            p.unread.extend(made.iter().map(|&k| labels[k].clone()));
            p.unread.push(SEEDED.to_owned());
            return p;
        }
        Err(e) => {
            p.failed.push(format!("everything made up moved at once: {e}"));
            return p;
        }
        Ok(_) => {}
    }
    for &k in &made {
        let mut held = base.to_vec();
        held[k] = other[k].clone();
        match run(&held, seed) {
            Ok(r) if moved(&first, base, &r, &held) => p.read.push(labels[k].clone()),
            Ok(_) => p.unread.push(labels[k].clone()),
            Err(e) => p.failed.push(format!("{}: {e}", labels[k])),
        }
    }
    match run(base, other_seed) {
        Ok(r) if moved(&first, base, &r, base) => p.read.push(SEEDED.to_owned()),
        Ok(_) => p.unread.push(SEEDED.to_owned()),
        Err(e) => p.failed.push(format!("{SEEDED}: {e}")),
    }
    p
}

/// The views (by `labels`) whose buffer in the draw (`lens`, bytes; `None`: not a buffer the capture
/// names) is longer than the replay's view (`replay`, bytes, each): a read past the replay's view gives 0
/// on every seed, so the probe does not see it; said as not probed.
pub(super) fn short(labels: &[String], lens: &[Option<u64>], replay: &[u64]) -> Vec<String> {
    labels
        .iter()
        .zip(lens)
        .zip(replay)
        .filter_map(|((l, len), &r)| len.filter(|&n| n > r).map(|n| format!("{l}: {n:#x} bytes in the draw, {r:#x} in the replay (reads past them are not seen)")))
        .collect()
}

/// The outputs of two runs part: the tap anywhere, or a dword a run wrote (not what its view held before).
pub(super) fn moved(a: &Ran, a_held: &[Vec<u32>], b: &Ran, b_held: &[Vec<u32>]) -> bool {
    if a.1 != b.1 {
        return true;
    }
    for (k, (x, y)) in a.0.iter().zip(&b.0).enumerate() {
        match (x, y) {
            (Some(x), Some(y)) => {
                for i in 0..x.len().max(y.len()) {
                    let (xi, yi) = (x.get(i), y.get(i));
                    let wrote = a_held.get(k).and_then(|h| h.get(i)) != xi || b_held.get(k).and_then(|h| h.get(i)) != yi;
                    if wrote && xi != yi {
                        return true;
                    }
                }
            }
            (None, None) => {}
            _ => return true,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(n: usize) -> Vec<String> {
        (0..n).map(|k| format!("view {k}")).collect()
    }

    /// Views of 8 dwords: view 0 captured whole, views 1 and 2 made up (dword i from the seed).
    fn filled(seed: u32) -> Vec<Vec<u32>> {
        vec![(0..8).collect(), (0..8).map(|i| seed * 100 + i).collect(), (0..8).map(|i| seed * 1000 + i).collect()]
    }

    #[test]
    fn a_made_up_view_read_is_named_and_one_not_read_is_not() {
        // (the program's tap: view 0's dword 3 and view 2's dword 5; it reads view 1 not at all)
        let run = |held: &[Vec<u32>], _seed: u32| -> Result<Ran, String> { Ok((vec![None, None, None], vec![held[0][3], held[2][5]])) };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, false, run);
        assert_eq!(p.real, vec!["view 0"]);
        assert_eq!(p.read, vec!["view 2"]);
        assert_eq!(p.unread, vec!["view 1".to_owned(), SEEDED.to_owned()]);
        assert!(!p.all_real());
        // (must fail: reading only the captured view leaves every input real)
        let run = |held: &[Vec<u32>], _seed: u32| -> Result<Ran, String> { Ok((vec![None, None, None], vec![held[0][3]])) };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, false, run);
        assert!(p.all_real(), "{p:?}");
        assert_eq!(p.unread, vec!["view 1".to_owned(), "view 2".to_owned(), SEEDED.to_owned()]);
    }

    #[test]
    fn the_runs_seed_alone_is_the_made_up_root_constants() {
        let run = |held: &[Vec<u32>], seed: u32| -> Result<Ran, String> { Ok((vec![None, None, None], vec![held[0][0], seed])) };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, false, run);
        assert_eq!(p.read, vec![SEEDED]);
        assert_eq!(p.unread, vec!["view 1", "view 2"]);
    }

    #[test]
    fn a_written_view_counts_only_where_the_run_wrote() {
        // (view 1 is written at dword 0 with a value of view 0; its other dwords keep their made-up values)
        let run = |held: &[Vec<u32>], _seed: u32| -> Result<Ran, String> {
            let mut w = held[1].clone();
            w[0] = held[0][2];
            Ok((vec![None, Some(w), None], Vec::new()))
        };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, false, run);
        assert!(p.all_real(), "{p:?}");
        // (must fail: the written value taken from made-up view 2)
        let run = |held: &[Vec<u32>], _seed: u32| -> Result<Ran, String> {
            let mut w = held[1].clone();
            w[0] = held[2][2];
            Ok((vec![None, Some(w), None], Vec::new()))
        };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, false, run);
        assert_eq!(p.read, vec!["view 2"]);
    }

    #[test]
    fn a_capture_s_blob_is_an_area_of_the_draw() {
        let dir = std::env::temp_dir().join(format!("larp-same-blobs-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blobs").join("a.bin"), [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let mut d = Draw { notes: vec!["blob 5643 8 blobs/a.bin".to_owned(), "blob 9000 100000 blobs/b.bin".to_owned(), "bytes are the title's".to_owned()], ..Draw::default() };
        d.areas.push(Area { at: 0x5643, bytes: vec![9; 8], what: "older".to_owned() });
        let said = blobs(&mut d, &dir, 0x1000);
        assert_eq!((d.areas[0].at, d.areas[0].bytes.clone()), (0x5643, vec![1, 2, 3, 4, 5, 6, 7, 8]), "the blob first");
        assert_eq!(d.areas.len(), 2);
        assert!(said.iter().any(|s| s.contains("past the replay's")), "{said:?}");
        // (must fail: a file that is not there, or of another size, is left out and said)
        let mut d = Draw { notes: vec!["blob 10 4 blobs/none.bin".to_owned(), "blob 20 4 blobs/a.bin".to_owned()], ..Draw::default() };
        let said = blobs(&mut d, &dir, 0x1000);
        assert!(d.areas.is_empty() && said.len() == 2, "{said:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_capture_s_files_after_the_draw_and_of_texels_are_read_back() {
        let dir = std::env::temp_dir().join(format!("larp-same-after-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blobs").join("a.bin"), [1u8, 2, 3, 4]).unwrap();
        let t = larp_texels(0x40, false);
        let notes = ["blobafter 5643 4 blobs/a.bin", "texelblob 40 1 0 4 blobs/a.bin", "texelblob 40 0 0 8 blobs/a.bin", "texelblob 60 0 0 4 blobs/a.bin"];
        let mut d = Draw { notes: notes.map(str::to_owned).to_vec(), texels: vec![t.clone(), larp_texels(0x40, true)], ..Draw::default() };
        let said = blobs(&mut d, &dir, 0x1000);
        assert_eq!((d.afters.len(), d.afters[0].at, d.afters[0].bytes.clone()), (1, 0x5643, vec![1, 2, 3, 4]));
        assert!(d.areas.is_empty());
        assert_eq!(d.texels[1].bytes, vec![1, 2, 3, 4], "the record after the draw");
        // (must fail: a file of another size, and one no record asks for)
        assert!(d.texels[0].bytes.is_empty() && said.len() == 2, "{said:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn larp_texels(view: u64, after: bool) -> crate::profile::Texels {
        crate::profile::Texels { view, after, slices: 1, size: [1, 1, 1], format: 28, texel: 4, ..Default::default() }
    }

    #[test]
    fn a_view_longer_in_the_draw_than_in_the_replay_is_not_probed() {
        let got = short(&labels(3), &[Some(0x1000), Some(0xb6_0000), None], &[0x30_0000; 3]);
        assert_eq!(got.len(), 1, "{got:?}");
        assert!(got[0].starts_with("view 1: 0xb60000 bytes in the draw"), "{got:?}");
        // (must fail: within the replay's views, or no buffer of the draw: nothing said)
        assert!(short(&labels(2), &[Some(0x30_0000), None], &[0x30_0000; 2]).is_empty());
        assert!(short(&labels(2), &[Some(0xb6_0000), None], &[0xb6_0000, 0x30_0000]).is_empty(), "a view of its own size, as long");
    }

    #[test]
    fn a_pixel_program_and_moving_outputs_are_never_all_real() {
        let run = |held: &[Vec<u32>], _seed: u32| -> Result<Ran, String> { Ok((vec![None, None, None], vec![held[0][3]])) };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, true, run);
        assert_eq!(p.read, vec![PIXEL_LANES]);
        assert!(!p.all_real());
        let n = std::cell::Cell::new(0u32);
        let run = |_held: &[Vec<u32>], _seed: u32| -> Result<Ran, String> {
            n.set(n.get() + 1);
            Ok((vec![None, None, None], vec![n.get()]))
        };
        let p = probe(&labels(3), &filled(1), &filled(2), 1, 2, false, run);
        assert!(!p.all_real());
        assert_eq!(p.failed.len(), 1, "{p:?}");
        assert!(p.line("x.mesh").starts_with("SAME-INPUTS\tx.mesh\t-\t-\t"), "{}", p.line("x.mesh"));
    }
}
