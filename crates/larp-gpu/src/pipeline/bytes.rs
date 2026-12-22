//! MEM-PRO2 round 3, `LARP_RAM_SHADER_CONTAINERS=1` (opt-in, read once; off unset, `0` or `off`):
//! the console containers of the shader table (`super::Shader::container`) are shared between a
//! program and its variants (the rounded, spec, 64-bit-declaration and split forms made from it),
//! and after the hold the bytes of a container read from the pipeline book
//! (`created-shaders.bin`) and not read for [`COLD`] are let go; a reader that finds them gone
//! reads them again from the book (the record's place, checked by its BLAKE3).
//!
//! Why: every container of the book stayed in memory for the run: pc5-heap's live heap rows
//! `spec_from_iter` < `try_process` < `created::read_listed` (130 MB + 91 MB): the containers the
//! warm-up resolves for every listed pipeline (`created::ListedShaders::resolve`), with a copy of
//! the bytes in each variant made from them. They are read to translate (once a form, then the
//! shader cache), to make a translation's host code again (`LARP_SHADER_DXIL_EVICT`), and to name
//! a program in some lines; never at a draw.
//!
//! What it does: [`ShaderBytes`] holds the bytes as an `Arc` behind a lock; [`ShaderBytes::get`]
//! hands out a reference of its own (a reader keeps its bytes alive whatever the sweep does) and
//! notes the time. A container made from the title's bytes (not the book's) is never let go: its
//! bytes are nowhere else this run can read them from.
//!
//! Off: a container is one `Arc` made from the bytes as the `Vec` was (a variant copies it, as
//! before), `get` is one lock and a reference count, nothing is let go or read again.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How often the sweep looks.
pub(crate) const SWEEP: Duration = Duration::from_secs(10);
/// How long unread before the bytes go.
pub(crate) const COLD: Duration = Duration::from_secs(60);

static EVICTED: AtomicU64 = AtomicU64::new(0);
static EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static SHARED: AtomicU64 = AtomicU64::new(0);
static SHARED_BYTES: AtomicU64 = AtomicU64::new(0);
static RELOADS: AtomicU64 = AtomicU64::new(0);
static RELOAD_US: AtomicU64 = AtomicU64::new(0);
static RELOAD_MAX_US: AtomicU64 = AtomicU64::new(0);
static RELOAD_FAILED: AtomicU64 = AtomicU64::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);

/// Whether the value of `LARP_RAM_SHADER_CONTAINERS` turns it on: unset (the code's default since
/// 21 Dec, RAM.md int70: 145 MB let go, 0 reloads), `1` or `on`.
pub(crate) fn on_of(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), None | Some("1" | "on"))
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_of(std::env::var("LARP_RAM_SHADER_CONTAINERS").ok().as_deref());
        if on {
            tracing::info!(
                cold_s = COLD.as_secs(),
                "MEM-PRO2 LARP_RAM_SHADER_CONTAINERS on: shader containers shared with their variants; after the hold the \
                 book's containers not read for cold_s are let go and read again from created-shaders.bin"
            );
        }
        on
    })
}

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

fn now_s() -> u32 {
    u32::try_from(epoch().elapsed().as_secs()).unwrap_or(u32::MAX)
}

/// Where a container's bytes can be read again: the book's path and the record's first byte.
#[derive(Clone)]
pub(crate) struct Place {
    pub(crate) file: Arc<Path>,
    pub(crate) at: u64,
}

/// The bytes of a shader container, there or let go.
pub(crate) struct ShaderBytes {
    bytes: Mutex<Option<Arc<[u8]>>>,
    len: usize,
    last: AtomicU32,
    /// The book's record, for a container read from it (only kept with the switch on).
    place: Option<Place>,
    /// Its BLAKE3, to check what is read again (only with a place).
    full: [u8; 32],
    /// [`ShaderBytes::hash`], once asked for.
    hash: OnceLock<[u8; 32]>,
}

impl Default for ShaderBytes {
    fn default() -> Self {
        Self::from_vec(Vec::new())
    }
}

impl ShaderBytes {
    /// Bytes nothing else holds (the title's, a test's): never let go.
    pub(crate) fn from_vec(bytes: Vec<u8>) -> Self {
        Self::new(bytes.into(), None, [0; 32])
    }

    /// Bytes copied from `bytes`; with the switch on and a `place` in the book (checked by `full`,
    /// their BLAKE3), they may be let go after the hold.
    pub(crate) fn stored(bytes: &[u8], place: Option<Place>, full: [u8; 32]) -> Self {
        Self::new(bytes.into(), place.filter(|_| on()), full)
    }

    fn new(bytes: Arc<[u8]>, place: Option<Place>, full: [u8; 32]) -> Self {
        Self { len: bytes.len(), bytes: Mutex::new(Some(bytes)), last: AtomicU32::new(now_s()), place, full, hash: OnceLock::new() }
    }

    /// The bytes of a variant made from this container: with the switch on the same bytes (and
    /// place), off a copy of their own as before.
    pub(crate) fn derived(&self) -> Self {
        if on() {
            SHARED.fetch_add(1, Relaxed);
            SHARED_BYTES.fetch_add(self.len as u64, Relaxed);
            // (FIRSTDRAW-1: bytes let go stay so, not read back only to be handed on.)
            let bytes = Mutex::new(self.bytes.lock().unwrap_or_else(|e| e.into_inner()).clone());
            Self { len: self.len, bytes, last: AtomicU32::new(now_s()), place: self.place.clone(), full: self.full, hash: self.hash.clone() }
        } else {
            Self::new(Arc::from(&self.get()[..]), None, self.full)
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The BLAKE3 of the bytes, without reading back bytes that were let go (FIRSTDRAW-1: a
    /// pipeline made again asked for the bytes only to look its rounded form up by this, and read
    /// them from the pipeline book on the drawing thread, up to 0.9 s while the disk stood still).
    pub(crate) fn hash(&self) -> [u8; 32] {
        *self.hash.get_or_init(|| if self.place.is_some() { self.full } else { *blake3::hash(&self.get()).as_bytes() })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes, read again from the book if they were let go.
    pub(crate) fn get(&self) -> Arc<[u8]> {
        self.last.store(now_s(), Relaxed);
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = bytes.as_ref() {
            return b.clone();
        }
        let began = Instant::now();
        let made: Arc<[u8]> = match self.place.as_ref().and_then(|p| read_back(p, self.len, &self.full)) {
            Some(v) => v.into(),
            None => {
                RELOAD_FAILED.fetch_add(1, Relaxed);
                tracing::error!(
                    len = self.len,
                    "shaders (LARP_RAM_SHADER_CONTAINERS): a container let go could not be read again from the book; \
                     its translation fails"
                );
                Arc::from(Vec::new())
            }
        };
        let us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
        RELOADS.fetch_add(1, Relaxed);
        RELOAD_US.fetch_add(us, Relaxed);
        RELOAD_MAX_US.fetch_max(us, Relaxed);
        *bytes = Some(made.clone());
        made
    }

    /// Lets the bytes go if they have a place in the book and were unread since `cold_before`
    /// (seconds since start). Their size if so.
    pub(crate) fn evict_if_cold(&self, cold_before: u32) -> usize {
        if self.place.is_none() || self.len == 0 || self.last.load(Relaxed) >= cold_before {
            return 0;
        }
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if self.last.load(Relaxed) >= cold_before || bytes.is_none() {
            return 0;
        }
        *bytes = None;
        EVICTED.fetch_add(1, Relaxed);
        EVICTED_BYTES.fetch_add(self.len as u64, Relaxed);
        self.len
    }

    fn resident(&self) -> usize {
        if self.bytes.lock().unwrap_or_else(|e| e.into_inner()).is_some() { self.len } else { 0 }
    }
}

/// The record at `place`: `len` bytes after its 4-byte length, if they read and hash to `full`.
fn read_back(place: &Place, len: usize, full: &[u8; 32]) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(&place.file).ok()?;
    file.seek(SeekFrom::Start(place.at)).ok()?;
    let mut head = [0u8; 4];
    file.read_exact(&mut head).ok()?;
    if u32::from_le_bytes(head) as usize != len {
        return None;
    }
    let mut bytes = vec![0u8; len];
    file.read_exact(&mut bytes).ok()?;
    (blake3::hash(&bytes).as_bytes() == full).then_some(bytes)
}

/// Starts the sweep (once; off: nothing). `visit` calls its argument on every container of the
/// shader table and its variants.
pub(crate) fn start(visit: fn(&mut dyn FnMut(&ShaderBytes))) {
    if !on() || STARTED.swap(true, Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-container-evict".into()).spawn(move || {
        let mut said = Instant::now();
        loop {
            std::thread::sleep(SWEEP);
            let cold_before = now_s().saturating_sub(COLD.as_secs() as u32);
            let (mut resident, mut freed) = (0usize, 0usize);
            visit(&mut |b: &ShaderBytes| {
                freed += b.evict_if_cold(cold_before);
                resident += b.resident();
            });
            if freed > 0 || said.elapsed() >= Duration::from_secs(60) {
                said = Instant::now();
                tracing::info!(
                    resident_mb = resident >> 20,
                    freed_now_mb = freed >> 20,
                    evicted = EVICTED.load(Relaxed),
                    evicted_mb = EVICTED_BYTES.load(Relaxed) >> 20,
                    variants_sharing = SHARED.load(Relaxed),
                    shared_mb = SHARED_BYTES.load(Relaxed) >> 20,
                    reloads = RELOADS.load(Relaxed),
                    reload_ms = RELOAD_US.load(Relaxed) / 1000,
                    reload_max_ms = RELOAD_MAX_US.load(Relaxed) / 1000,
                    reload_failed = RELOAD_FAILED.load(Relaxed),
                    "shaders (LARP_RAM_SHADER_CONTAINERS): sweep (resident_mb counts shared bytes once per holder)"
                );
            }
        }
    });
    if let Err(error) = spawned {
        tracing::warn!(%error, "shaders (LARP_RAM_SHADER_CONTAINERS): sweep thread not started");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert!(on_of(None), "unset: the default since 21 Dec");
        assert!(!on_of(Some("0")));
        assert!(!on_of(Some("off")));
        assert!(on_of(Some("1")));
        assert!(on_of(Some("on")));
    }

    #[test]
    fn bytes_without_a_place_are_never_let_go() {
        let b = ShaderBytes::from_vec(vec![1, 2, 3]);
        assert_eq!(b.evict_if_cold(u32::MAX), 0);
        assert_eq!(&b.get()[..], &[1, 2, 3]);
    }

    #[test]
    fn the_hash_of_bytes_let_go_is_known_without_reading_them() {
        let body = b"a container";
        let full = *blake3::hash(body).as_bytes();
        // a book that is not there: reading it back would fail
        let place = Place { file: Arc::from(Path::new("no-such-dir/no-such-book.bin")), at: 8 };
        let b = ShaderBytes::new(Arc::from(&body[..]), Some(place), full);
        assert_eq!(b.evict_if_cold(u32::MAX), body.len());
        assert_eq!(b.hash(), full);
        assert_eq!(b.resident(), 0, "still let go");
        assert_eq!(ShaderBytes::from_vec(body.to_vec()).hash(), full, "without a place: worked out");
    }

    #[test]
    fn bytes_read_back_from_their_record_and_a_changed_record_is_refused() {
        let dir = std::env::temp_dir().join(format!("larp-shader-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("book.bin");
        let body = b"container body".to_vec();
        let mut file = b"TAG12345".to_vec();
        let at = file.len() as u64;
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);
        std::fs::write(&path, &file).unwrap();
        let full = *blake3::hash(&body).as_bytes();
        let place = Place { file: Arc::from(path.as_path()), at };
        assert_eq!(read_back(&place, body.len(), &full).as_deref(), Some(&body[..]));
        // Another hash (a book that changed): refused, never other bytes.
        assert_eq!(read_back(&place, body.len(), &[0; 32]), None);
        // Another length: refused.
        assert_eq!(read_back(&place, body.len() + 1, &full), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
