//! `LARP_DIRTY_SPANS` (launch; on by default since 21 Dec, `0` turns it off): port of larpcity #3900
//! (vfrcp's fork, GPL-3.0), "upload only dirty spans for updated buffer objects".
//!
//! When the title closes a write lock on a buffer object (`crate::bufobj`), the whole object goes
//! up from title memory to its card copy (`shadow::object_written`). With the switch, an object
//! of the class between 256 B and 8 MiB keeps a mirror of what last went up (budget 64 MiB for
//! all); the next close compares title memory with it in 256-byte blocks and sends only the
//! blocks that differ (neighbours within a block joined; more than 32 pieces, or 3/4 of the
//! object or more, as one piece from the first to the last). Nothing differs: nothing goes up.
//!
//! Exactness: the card copy of an object of the class holds what last went up and nothing else.
//! Every GPU write to it takes the object out of the class first (`Leave::ShaderWrites` in
//! `Shadow::gpu_writes`, `Leave::CopyDest` / `LayerWrite` in `bufobj::leave_over`), and an object
//! out of the class is never sent by pieces again (its mirror is dropped). A whole upload of the
//! copy (its first, a readback) drops the mirror too. The pieces go up in the order of the
//! sends, so a later piece lands after an earlier whole. A page the title cannot read goes up
//! as zeros, whole, as before.
//!
//! The fork's own number: none (EXA).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::shadow::Shadow;

const MIN: u64 = 256;
const MAX: u64 = 8 << 20;
const BUDGET: u64 = 64 << 20;
const BLOCK: usize = 256;
const MOST_SPANS: usize = 32;

static MIRROR_BYTES: AtomicU64 = AtomicU64::new(0);
/// Uploads by pieces, bytes sent by them, bytes they did not send.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_unless_off("LARP_DIRTY_SPANS");
        if on {
            tracing::info!("LARP_DIRTY_SPANS: buffer objects of the class send only what changed since their last upload (#3900)");
        }
        on
    })
}

fn reserve_in(counter: &AtomicU64, budget: u64, bytes: u64) -> bool {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            let next = cur.checked_add(bytes)?;
            (next <= budget).then_some(next)
        })
        .is_ok()
}

/// Gives back a mirror's bytes to the budget.
pub(crate) fn release(bytes: u64) {
    MIRROR_BYTES.fetch_sub(bytes, Ordering::Relaxed);
}

/// Drops `shadow`'s mirror (a whole upload, or the object left the class).
pub(crate) fn forget(shadow: &Shadow) {
    if let Some(old) = shadow.dirty_mirror().take() {
        release(old.len() as u64);
    }
}

/// The pieces of `cur` that differ from `prev` (same length), as `[start, end)` byte ranges.
/// Pure, for testing.
pub(crate) fn spans(prev: &[u8], cur: &[u8], out: &mut Vec<(usize, usize)>) {
    assert_eq!(prev.len(), cur.len());
    out.clear();
    if prev == cur {
        return;
    }
    let len = cur.len();
    let mut pos = 0usize;
    while pos < len {
        let end = (pos + BLOCK).min(len);
        if prev[pos..end] != cur[pos..end] {
            match out.last_mut() {
                Some(last) if pos <= last.1 + BLOCK => last.1 = end,
                _ => out.push((pos, end)),
            }
        }
        pos = end;
    }
    if out.len() > 1 {
        let dirty: usize = out.iter().map(|&(a, b)| b - a).sum();
        if out.len() > MOST_SPANS || dirty.saturating_mul(4) >= len.saturating_mul(3) {
            let (first, last) = (out[0].0, out[out.len() - 1].1);
            out.clear();
            out.push((first, last));
        }
    }
}

/// Sends `shadow`'s changed pieces (a buffer object of the class, closed by a write lock).
/// False: not taken here (the caller sends the whole, as before).
pub(crate) fn upload(shadow: &Arc<Shadow>) -> bool {
    let Some(object) = shadow.object() else {
        return false;
    };
    let (start, len) = shadow.start_len();
    if !object.in_class() || !(MIN..=MAX).contains(&len) {
        forget(shadow);
        return false;
    }
    let len = len as usize;
    let mut cur = vec![0u8; len];
    if !crate::host::read_title(start as *const u8, &mut cur) {
        // A page not readable: the whole goes up as zeros (the caller's path).
        forget(shadow);
        return false;
    }
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = crate::shadow::owned_sends_lock();
        let mut mirror = shadow.dirty_mirror();
        match mirror.as_deref() {
            Some(prev) if prev.len() == len => spans(prev, &cur, &mut pieces),
            _ => {
                pieces.clear();
                pieces.push((0, len));
            }
        }
        if pieces.is_empty() {
            // Nothing changed since the last upload: the copy holds these bytes.
            crate::bufobj::sent(object, crate::bufobj::Sent::Close, &cur);
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
            COUNTS[2].fetch_add(len as u64, Ordering::Relaxed);
            return true;
        }
        let dirty: usize = pieces.iter().map(|&(a, b)| b - a).sum();
        let piece = match crate::shadow::cut_piece(&mut sends, dirty as u64, &mut made) {
            Ok(piece) => piece,
            Err(want) => {
                drop(mirror);
                drop(sends);
                drop(made.take());
                match want.make() {
                    Some(m) => {
                        made = Some(m);
                        continue;
                    }
                    None => {
                        forget(shadow);
                        crate::shadow::dirty_no_upload(shadow);
                        return true;
                    }
                }
            }
        };
        let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
        // SAFETY: the upload memory's mapping, `dirty` bytes at least.
        let into = unsafe { std::slice::from_raw_parts_mut(data, dirty) };
        let mut parts = Vec::with_capacity(pieces.len());
        let mut at = 0usize;
        for &(a, b) in &pieces {
            into[at..at + (b - a)].copy_from_slice(&cur[a..b]);
            parts.push((a as u64, offset + at as u64, (b - a) as u64));
            at += b - a;
        }
        // The mirror is what the copy holds once these go up.
        match mirror.as_deref_mut() {
            Some(prev) if prev.len() == len => {
                for &(a, b) in &pieces {
                    prev[a..b].copy_from_slice(&cur[a..b]);
                }
            }
            _ => {
                if let Some(old) = mirror.take() {
                    release(old.len() as u64);
                }
                if reserve_in(&MIRROR_BYTES, BUDGET, len as u64) {
                    *mirror = Some(cur.clone());
                }
            }
        }
        drop(mirror);
        crate::bufobj::sent(object, crate::bufobj::Sent::Close, &cur);
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        COUNTS[1].fetch_add(dirty as u64, Ordering::Relaxed);
        COUNTS[2].fetch_add((len - dirty) as u64, Ordering::Relaxed);
        let n = COUNTS[0].load(Ordering::Relaxed);
        if n == 1 || n.is_power_of_two() && n >= 1024 {
            tracing::info!(
                uploads = n,
                sent = COUNTS[1].load(Ordering::Relaxed),
                not_sent = COUNTS[2].load(Ordering::Relaxed),
                "LARP_DIRTY_SPANS: buffer object uploads by pieces (running total)"
            );
        }
        crate::shadow::push_dirty_send(&mut sends, shadow, upload, parts.into_boxed_slice(), arena);
        drop(sends);
        drop(made);
        return true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces cover every byte that differs and only whole blocks around them; applying them
    /// to the old bytes gives the new. Must fail: a planted rule that drops the last partial
    /// block (end not clamped to the length) is caught by the apply check.
    #[test]
    fn dirty_spans_cover_every_changed_byte_and_rebuild_the_new_bytes() {
        let mut out = Vec::new();
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in [256usize, 257, 1000, 4096, 65_536 + 13] {
            for changes in [0usize, 1, 2, 5, 40, 400] {
                let prev: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
                let mut cur = prev.clone();
                for _ in 0..changes {
                    let at = rnd() as usize % len;
                    cur[at] = cur[at].wrapping_add(1 + (rnd() % 255) as u8);
                }
                spans(&prev, &cur, &mut out);
                if prev == cur {
                    assert!(out.is_empty());
                    continue;
                }
                assert!(out.len() <= MOST_SPANS);
                let mut rebuilt = prev.clone();
                for &(a, b) in &out {
                    assert!(a < b && b <= len);
                    rebuilt[a..b].copy_from_slice(&cur[a..b]);
                }
                assert_eq!(rebuilt, cur, "len {len} changes {changes}");
                // Planted: pieces cut at whole blocks only (the tail block dropped).
                let planted: Vec<(usize, usize)> = out.iter().map(|&(a, b)| (a, b - b % BLOCK)).collect();
                let mut wrong = prev.clone();
                for &(a, b) in &planted {
                    if a < b {
                        wrong[a..b].copy_from_slice(&cur[a..b]);
                    }
                }
                if len % BLOCK != 0 && cur[len - len % BLOCK..] != prev[len - len % BLOCK..] {
                    assert_ne!(wrong, cur, "the planted cut is caught");
                }
            }
        }
    }

    #[test]
    fn dirty_spans_budget_holds() {
        let used = AtomicU64::new(0);
        assert!(reserve_in(&used, 1024, 600));
        assert!(!reserve_in(&used, 1024, 425));
        assert!(reserve_in(&used, 1024, 424));
        assert!(!reserve_in(&used, 1024, 1));
        assert!(!reserve_in(&used, 1024, u64::MAX));
    }

    #[test]
    fn dirty_spans_on_by_default() {
        if std::env::var_os("LARP_DIRTY_SPANS").is_none() {
            assert!(on());
        }
    }
}
