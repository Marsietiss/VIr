//! Upload memory the RAM switches let go (`LARP_RAM_STAGING_SHARE_MB`,
//! `crate::staging`; `LARP_RAM_PIECES_LET_GO`, `crate::pieces`), released on
//! a thread of its own: the host's release of a buffer, and of the heap its
//! piece was the last of, are driver calls no thread of the frame should
//! make. Nothing here decides what may go: a holder hands over only buffers
//! no submission still reads (each says how it knows).
//!
//! The thread starts with the first buffer handed over: with both switches
//! off there is none. It takes no lock a frame's thread waits for but the
//! placed heaps' table (`crate::heaps`), for as long as any buffer's release
//! does.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// Whose memory it was, for the counts.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Holder {
    Staging = 0,
    Pieces = 1,
}

/// Buffers let go since the start and their bytes, by [`Holder`].
static GONE: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// Empty PC heaps given back behind them, and their bytes.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the RAM count's line and the log: buffers and bytes by holder, then
/// heaps and their bytes.
pub(crate) fn counts() -> [[u64; 2]; 3] {
    [&GONE[0], &GONE[1], &HEAPS].map(|c| [c[0].load(Relaxed), c[1].load(Relaxed)])
}

/// A buffer let go, behind its place in the pieces' census where it has one
/// (`crate::piece_inventory`): let go first, as everywhere, but only here,
/// so the census counts the buffer until it goes.
pub(crate) type Gone = (Option<crate::piece_inventory::Lease>, ID3D12Resource);

struct Batch {
    buffers: Vec<Gone>,
}

// SAFETY: D3D12 resources are free-threaded; the thread only releases them.
unsafe impl Send for Batch {}

/// Releases `buffers` (`bytes` in all), which no submission reads any more,
/// on the thread of this module.
pub(crate) fn let_go(holder: Holder, bytes: u64, buffers: Vec<Gone>) {
    if buffers.is_empty() {
        return;
    }
    let gone = &GONE[holder as usize];
    gone[0].fetch_add(buffers.len() as u64, Relaxed);
    gone[1].fetch_add(bytes, Relaxed);
    static TX: OnceLock<Option<Sender<Batch>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = channel::<Batch>();
        match std::thread::Builder::new().name("larp-ram-let-go".into()).spawn(move || worker(&rx)) {
            Ok(_) => Some(tx),
            Err(e) => {
                tracing::warn!(error = %e, "upload memory let go: no thread for it; released where it is found idle");
                None
            }
        }
    });
    if let Some(tx) = tx {
        // (A thread that ended hands the batch back: released here.)
        let _ = tx.send(Batch { buffers });
    }
}

/// How often the heaps are looked at behind a batch: an empty one goes once
/// it stood unused for `crate::heaps`' idle time, so for some looks after.
const LOOK: Duration = Duration::from_secs(1);
const LOOKS: u32 = 6;
/// The log's line comes when the batches pause, or this long after the last
/// line where they do not.
const SAY: Duration = Duration::from_secs(5);
/// Empty heaps that stay of each PC kind: the next buffers' room.
const HEAPS_KEPT: usize = 1;

fn worker(rx: &std::sync::mpsc::Receiver<Batch>) {
    larp_tracy::thread_name("larp-ram-let-go");
    let mut looks = 0u32;
    let mut said = Instant::now();
    let mut unsaid = false;
    loop {
        // Nothing owed: sleeps until the next batch.
        let got = if looks == 0 { rx.recv().map_err(|_| RecvTimeoutError::Disconnected) } else { rx.recv_timeout(LOOK) };
        let paused = match got {
            Ok(batch) => {
                drop(batch.buffers);
                looks = LOOKS;
                unsaid = true;
                false
            }
            Err(RecvTimeoutError::Timeout) => {
                looks -= 1;
                let (heaps, bytes) = crate::heaps::give_back_play(HEAPS_KEPT);
                HEAPS[0].fetch_add(heaps, Relaxed);
                HEAPS[1].fetch_add(bytes, Relaxed);
                unsaid |= heaps != 0;
                looks == 0
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if unsaid && (paused || said.elapsed() >= SAY) {
            (unsaid, said) = (false, Instant::now());
            let [staging, pieces, heaps] = counts();
            let up = crate::heaps::by_kind()[crate::heaps::Kind::Upload as usize];
            tracing::info!(
                staging_buffers = staging[0],
                staging_mb = staging[1] >> 20,
                pieces_buffers = pieces[0],
                pieces_mb = pieces[1] >> 20,
                heaps = heaps[0],
                heaps_mb = heaps[1] >> 20,
                upload_heaps_mb_now = up[1] >> 20,
                upload_taken_mb_now = up[2] >> 20,
                "RAMHOLD upload memory let go since the start (LARP_RAM_STAGING_SHARE_MB, LARP_RAM_PIECES_LET_GO), off the frame's threads"
            );
        }
    }
}
