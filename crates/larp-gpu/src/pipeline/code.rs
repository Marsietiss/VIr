//! MEMORY-1, `LARP_SHADER_DXIL_EVICT` (opt-in, read once; off unset, `0` or `off`): the host
//! code (DXIL) of a translation no pipeline has asked for in a while is let go, and read again
//! from the shader cache when one does.
//!
//! Why: every translation's DXIL stayed in memory for the whole session (`super::Shader`'s
//! cells are `OnceLock`s): mem1-diag2 counted 862 MB (base) + 287 MB (quad mask variants) live
//! in our heap at its end. The bytes are read only to make a pipeline (`HostPipeline::new`,
//! the quad mask stage, the pipeline's identity, the mesh census) and never at a draw; every
//! one of them was made through the shader cache on disk.
//!
//! What it does: with the switch on, a translation of a container in the shader table
//! (`super::SHADERS`, default export rounding) keeps its DXIL in a [`Code`] instead of its
//! `HostShader`. Every reader takes it through [`super::Translated::dxil`], which notes the
//! time. After the hold, a sweep every [`SWEEP`] lets go of the bytes of each one not read for
//! [`COLD`]. A reader that finds them gone makes them again exactly as they were made
//! ([`How`]: the same `translate` call through the shader cache, then the replacement), counts
//! the reload and its time. A reader holding them keeps them alive (`Arc`). Translations
//! outside the table (rounded forms, mesh variants, quad mask stages, tests) keep their bytes
//! where they were: never let go.
//!
//! Off: no translation changes, one load per translation made.
//!
//! FIRSTDRAW-1 (22 Dec), `LARP_SHADER_CODE_DIRECT` (on unless `0`): bytes let go are read again
//! straight from where the shader cache keeps them ([`Source::Kept`]), one file checked by its
//! hash. Before, a reload was the whole `translate` call: the console container read back from the
//! pipeline book, its program decoded twice (once for the cache's key, once for the resource use
//! and the store flags, which a reload throws away), and two or more files opened. A cold start
//! (r062-cold) reloaded 1,478 times at 13 ms on average, 19.3 s on drawing threads. A
//! replacement's code is not copied at all: the replacement's own bytes stay for the run
//! ([`Source::Replacement`]). Whatever does not read back whole is made again the old way.

use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How often the sweep looks.
pub(crate) const SWEEP: Duration = Duration::from_secs(10);
/// How long unread before the bytes go.
pub(crate) const COLD: Duration = Duration::from_secs(60);

static EVICTED: AtomicU64 = AtomicU64::new(0);
static EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static RELOADS: AtomicU64 = AtomicU64::new(0);
static RELOAD_US: AtomicU64 = AtomicU64::new(0);
static RELOAD_MAX_US: AtomicU64 = AtomicU64::new(0);
static RELOAD_FAILED: AtomicU64 = AtomicU64::new(0);
/// MEM-PRO2 round 4: of [`EVICTED`], the rounded forms' ([`rounded_on`]), and their bytes.
static ROUNDED_EVICTED: AtomicU64 = AtomicU64::new(0);
static ROUNDED_EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);
/// FIRSTDRAW-1: of [`RELOADS`], those read straight from the shader cache's file.
static DIRECT: AtomicU64 = AtomicU64::new(0);
/// Translations whose file did not give their code back (made the old way from then on).
static DIRECT_FAILED: AtomicU64 = AtomicU64::new(0);

/// `LARP_SHADER_CODE_DIRECT`: on unless `0` or `off`.
pub(crate) fn direct_of(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

pub(crate) fn direct_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = direct_of(std::env::var("LARP_SHADER_CODE_DIRECT").ok().as_deref());
        tracing::info!(on, "shaders (LARP_SHADER_CODE_DIRECT): host code let go is read again straight from its cache file");
        on
    })
}

/// Where a translation's host code is besides its [`Code`] (FIRSTDRAW-1).
pub(crate) enum Source {
    /// Not known: made again by the `translate` call.
    Translate,
    /// The shader cache's file with it, the code's own BLAKE3, and whether a read of it failed
    /// once (then the `translate` call makes it from then on, without the read before it).
    Kept(larp_pipeline::Place, [u8; 32], AtomicBool),
    /// A replacement's bytes, which stay for the run: never copied, never let go.
    Replacement(&'static [u8]),
}

impl Source {
    /// The cache entry at `place` holds `code`.
    pub(crate) fn kept(place: larp_pipeline::Place, code: &[u8]) -> Self {
        Self::Kept(place, *blake3::hash(code).as_bytes(), AtomicBool::new(false))
    }

    /// The code read again, if it is whole and the same as it was.
    fn read(&self) -> Option<Vec<u8>> {
        let (place, hash, failed) = match self {
            Self::Translate => return None,
            Self::Replacement(bytes) => return Some(bytes.to_vec()),
            Self::Kept(place, hash, failed) => (place, hash, failed),
        };
        if failed.load(Relaxed) {
            return None;
        }
        let read = place.read().and_then(|entry| {
            let code = crate::shader_cache::code_in_entry(&entry)?;
            (blake3::hash(code).as_bytes() == hash).then(|| code.to_vec())
        });
        if read.is_none() {
            failed.store(true, Relaxed);
            DIRECT_FAILED.fetch_add(1, Relaxed);
        }
        read
    }
}

/// Which translation of its container a [`Code`] holds, to make it again the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum How {
    Base,
    Quad,
    Lists,
    Unreplaced,
}

/// Whether the value of `LARP_SHADER_DXIL_EVICT` turns it on: unset (on by default since
/// 21 Dec), `1` or `on`; anything else set (`0`) is off.
pub(crate) fn on_of(value: Option<&str>) -> bool {
    value.map_or(true, |v| matches!(v.trim(), "1" | "on"))
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_SHADER_DXIL_EVICT").ok();
        let on = on_of(raw.as_deref());
        if raw.is_some() {
            tracing::info!(
                on,
                cold_s = COLD.as_secs(),
                "shaders (LARP_SHADER_DXIL_EVICT): host code of translations not read for a while is let go after the hold, read again from the shader cache"
            );
        }
        on
    })
}

/// MEM-PRO2 round 3, `LARP_RAM_DXIL_EVICT_ROUNDED=1` (opt-in, read once; needs
/// `LARP_SHADER_DXIL_EVICT`): the translations of the rounded forms of pixel programs
/// (`LARP_EXPORT_HALF`, `super::rounded_shader`) keep their host code in a [`Code`] too, made again
/// through their own table (`super::ROUNDED_SHADERS`) by their rounding. Off they never let go: with
/// `LARP_EXPORT_HALF=1` most pixel programs are drawn in a rounded form, and pc5-heap's translation
/// rows (`shader_cache::decode` < `host_shader` 58 MB, < `host_shader_quad_masked` 37 MB) stayed live.
pub(crate) fn rounded_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && on_of(std::env::var("LARP_RAM_DXIL_EVICT_ROUNDED").ok().as_deref());
        if on {
            tracing::info!("MEM-PRO2 LARP_RAM_DXIL_EVICT_ROUNDED on: rounded forms' host code is let go when cold as well");
        }
        on
    })
}

/// MEM-PRO2 round 3, `LARP_RAM_DXIL_COLD_S=<s>` (unset, 0 or not a number: [`COLD`]; at least 5):
/// how long a translation's host code stays unread before the sweep lets it go. The bytes are read
/// only to make a pipeline; a pipeline made again (`LARP_RAM_PIPELINE_IDLE`) reads them again.
pub(crate) fn cold_of(value: Option<&str>) -> Duration {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s != 0)
        .map_or(COLD, |s| Duration::from_secs(s.max(5)))
}

pub(crate) fn cold() -> Duration {
    static COLD_NOW: OnceLock<Duration> = OnceLock::new();
    *COLD_NOW.get_or_init(|| {
        let raw = std::env::var("LARP_RAM_DXIL_COLD_S").ok();
        let cold = cold_of(raw.as_deref());
        if cold != COLD {
            tracing::info!(cold_s = cold.as_secs(), was_s = COLD.as_secs(), "MEM-PRO2 LARP_RAM_DXIL_COLD_S on: host code unread for cold_s is let go");
        }
        cold
    })
}

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

fn now_s() -> u32 {
    u32::try_from(epoch().elapsed().as_secs()).unwrap_or(u32::MAX)
}

/// The DXIL of one translation, there or let go.
pub(crate) struct Code {
    bytes: Mutex<Option<Arc<[u8]>>>,
    len: usize,
    last: AtomicU32,
    how: How,
    full: [u8; 32],
    /// The rounding of the form it belongs to (`LARP_RAM_DXIL_EVICT_ROUNDED`; default otherwise).
    rounding: larp_shader::emit::ports::ExportRounding,
    source: Source,
}

impl Code {
    pub(crate) fn new(dxil: Vec<u8>, how: How, full: [u8; 32]) -> Self {
        Self {
            len: dxil.len(),
            bytes: Mutex::new(Some(dxil.into())),
            last: AtomicU32::new(now_s()),
            how,
            full,
            rounding: Default::default(),
            source: Source::Translate,
        }
    }

    /// The same, its bytes also to be had from `source` (FIRSTDRAW-1).
    pub(crate) fn with_source(self, source: Source) -> Self {
        if let Source::Replacement(_) = source {
            *self.bytes.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        Self { source, ..self }
    }

    /// A replacement's bytes (FIRSTDRAW-1), read with no lock and no copy.
    pub(crate) fn replacement(&self) -> Option<&'static [u8]> {
        match self.source {
            Source::Replacement(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Whether its cache file is known.
    #[cfg(test)]
    pub(crate) fn is_direct(&self) -> bool {
        matches!(self.source, Source::Kept(..))
    }

    /// [`Code::new`] for a rounded form's translation ([`rounded_on`]).
    pub(crate) fn rounded(dxil: Vec<u8>, how: How, full: [u8; 32], rounding: larp_shader::emit::ports::ExportRounding) -> Self {
        Self { rounding, ..Self::new(dxil, how, full) }
    }

    /// The rounding of its form (default but for [`Code::rounded`]).
    pub(crate) fn rounding(&self) -> larp_shader::emit::ports::ExportRounding {
        self.rounding
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The bytes, made again if they were let go (`reload`: the container's table key and how).
    /// Readers at the same time share one reload: it runs under the bytes' lock. One that failed
    /// is not kept, so the next reader tries again (upstream #470).
    pub(crate) fn get(&self, reload: impl FnOnce([u8; 32], How) -> Option<Vec<u8>>) -> Arc<[u8]> {
        self.last.store(now_s(), Relaxed);
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = bytes.as_ref() {
            return b.clone();
        }
        let began = Instant::now();
        let direct = self.source.read();
        DIRECT.fetch_add(u64::from(direct.is_some()), Relaxed);
        let again = direct.or_else(|| reload(self.full, self.how));
        let whole = again.is_some();
        let made: Arc<[u8]> = match again {
            Some(v) => {
                if v.len() != self.len {
                    tracing::warn!(how = ?self.how, was = self.len, now = v.len(), "shaders (LARP_SHADER_DXIL_EVICT): host code read again differs in size");
                }
                v.into()
            }
            None => {
                RELOAD_FAILED.fetch_add(1, Relaxed);
                tracing::warn!(how = ?self.how, "shaders (LARP_SHADER_DXIL_EVICT): host code could not be read again");
                Arc::from(Vec::new())
            }
        };
        let us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
        RELOADS.fetch_add(1, Relaxed);
        RELOAD_US.fetch_add(us, Relaxed);
        RELOAD_MAX_US.fetch_max(us, Relaxed);
        if whole {
            *bytes = Some(made.clone());
        }
        made
    }

    /// Whether the bytes are there now (the mesh census reads only those).
    pub(crate) fn resident(&self) -> Option<Arc<[u8]>> {
        if let Some(bytes) = self.replacement() {
            return Some(bytes.into());
        }
        self.bytes.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Lets the bytes go if unread since `cold_before` (seconds since start). Their size if so.
    pub(crate) fn evict_if_cold(&self, cold_before: u32) -> usize {
        if self.last.load(Relaxed) >= cold_before {
            return 0;
        }
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if self.last.load(Relaxed) >= cold_before || bytes.is_none() {
            return 0;
        }
        *bytes = None;
        EVICTED.fetch_add(1, Relaxed);
        EVICTED_BYTES.fetch_add(self.len as u64, Relaxed);
        if !self.rounding.is_none() {
            ROUNDED_EVICTED.fetch_add(1, Relaxed);
            ROUNDED_EVICTED_BYTES.fetch_add(self.len as u64, Relaxed);
        }
        self.len
    }
}

/// A translation's DXIL as a reader holds it: borrowed where it never goes, shared where it can.
pub(crate) enum CodeRef<'a> {
    Borrowed(&'a [u8]),
    Shared(Arc<[u8]>),
}

impl Deref for CodeRef<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            CodeRef::Borrowed(b) => b,
            CodeRef::Shared(a) => a,
        }
    }
}

/// Starts the sweep (once; off: nothing). `visit` calls its argument on every [`Code`] of the
/// shader table.
pub(crate) fn start(visit: fn(&mut dyn FnMut(&Code))) {
    if !on() || STARTED.swap(true, Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-dxil-evict".into()).spawn(move || {
        let mut said = Instant::now();
        loop {
            std::thread::sleep(SWEEP);
            let cold_before = now_s().saturating_sub(cold().as_secs() as u32);
            let (mut resident, mut freed) = (0usize, 0usize);
            visit(&mut |c: &Code| {
                freed += c.evict_if_cold(cold_before);
                if c.bytes.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                    resident += c.len();
                }
            });
            if freed > 0 || said.elapsed() >= Duration::from_secs(60) {
                said = Instant::now();
                tracing::info!(
                    resident_mb = resident >> 20,
                    freed_now_mb = freed >> 20,
                    evicted = EVICTED.load(Relaxed),
                    evicted_mb = EVICTED_BYTES.load(Relaxed) >> 20,
                    reloads = RELOADS.load(Relaxed),
                    reloads_direct = DIRECT.load(Relaxed),
                    direct_failed = DIRECT_FAILED.load(Relaxed),
                    reload_ms = RELOAD_US.load(Relaxed) / 1000,
                    reload_max_ms = RELOAD_MAX_US.load(Relaxed) / 1000,
                    reload_failed = RELOAD_FAILED.load(Relaxed),
                    "shaders (LARP_SHADER_DXIL_EVICT): sweep"
                );
                // MEM-PRO2 round 4: what `LARP_RAM_DXIL_EVICT_ROUNDED` adds, apart. Off: nothing.
                if rounded_on() {
                    tracing::info!(
                        rounded_evicted = ROUNDED_EVICTED.load(Relaxed),
                        rounded_evicted_mb = ROUNDED_EVICTED_BYTES.load(Relaxed) >> 20,
                        cold_s = cold().as_secs(),
                        "shaders (LARP_RAM_DXIL_EVICT_ROUNDED): rounded forms' host code let go (part of the sweep's evicted)"
                    );
                }
            }
        }
    });
    if let Err(error) = spawned {
        tracing::warn!(%error, "shaders (LARP_SHADER_DXIL_EVICT): sweep thread not started");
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
    fn evicted_bytes_come_back_the_same_and_a_hot_one_stays() {
        let c = Code::new(vec![1, 2, 3], How::Quad, [7; 32]);
        // Read just now: not cold (negative control).
        assert_eq!(c.evict_if_cold(0), 0);
        assert!(c.resident().is_some());
        // Cold: let go (positive control), then read again through the same key and how.
        assert_eq!(c.evict_if_cold(u32::MAX), 3);
        assert!(c.resident().is_none());
        let got = c.get(|full, how| {
            assert_eq!((full, how), ([7; 32], How::Quad));
            Some(vec![1, 2, 3])
        });
        assert_eq!(&got[..], &[1, 2, 3]);
        // There again: no second reload.
        let again = c.get(|_, _| panic!("reloaded twice"));
        assert_eq!(&again[..], &[1, 2, 3]);
    }

    #[test]
    fn concurrent_readers_share_the_reload_after_eviction() {
        let c = Code::new(vec![7; 64], How::Base, [0; 32]);
        assert_eq!(c.evict_if_cold(u32::MAX), 64);
        let readers = std::sync::Barrier::new(8);
        let calls = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    readers.wait();
                    let bytes = c.get(|_, _| {
                        calls.fetch_add(1, Relaxed);
                        Some(vec![7; 64])
                    });
                    assert_eq!(&bytes[..], &[7; 64]);
                });
            }
        });
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn a_failed_reload_is_tried_again_by_the_next_reader() {
        let c = Code::new(vec![7; 64], How::Base, [0; 32]);
        assert_eq!(c.evict_if_cold(u32::MAX), 64);
        assert!(c.get(|_, _| None).is_empty());
        assert!(c.resident().is_none());
        assert_eq!(&c.get(|_, _| Some(vec![7; 64]))[..], &[7; 64]);
        assert_eq!(&c.get(|_, _| panic!("reloaded twice"))[..], &[7; 64]);
    }

    /// FIRSTDRAW-1: code let go comes back from the cache's file, without the translation, and only
    /// if it is the same; with the file changed or gone, and without a place, by the translation.
    #[test]
    fn code_let_go_is_read_from_its_cache_file_or_made_again() {
        let dir = std::env::temp_dir().join(format!("larp-code-direct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        struct Entry(Vec<u8>);
        impl larp_pipeline::Converter for Entry {
            fn id(&self) -> &'static str {
                "code-direct-test"
            }
            fn version(&self) -> u32 {
                1
            }
            fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
                Ok(self.0.clone())
            }
        }
        let dxil: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        let shader = larp_shader::emit::HostShader { dxil: dxil.clone(), ..larp_shader::emit::host::stub_ps() };
        let cache = larp_pipeline::Cache::open(dir.clone()).unwrap().with_records(true);
        let _ = larp_pipeline::take_place();
        cache.output(&Entry(crate::shader_cache::to_bytes(&shader)), b"program").unwrap();
        let place = larp_pipeline::take_place().expect("a place");
        let made = |source| Code::new(dxil.clone(), How::Base, [0; 32]).with_source(source);

        let c = made(Source::kept(place.clone(), &dxil));
        assert_eq!(c.evict_if_cold(u32::MAX), dxil.len());
        assert_eq!(&c.get(|_, _| panic!("the file has it"))[..], &dxil[..]);
        // no place: made again (the way before)
        let old = made(Source::Translate);
        old.evict_if_cold(u32::MAX);
        assert_eq!(&old.get(|_, _| Some(vec![9; dxil.len()]))[..], &vec![9; dxil.len()][..]);
        // another code than the entry's: never served
        let other = made(Source::kept(place.clone(), b"another code"));
        other.evict_if_cold(u32::MAX);
        assert_eq!(&other.get(|_, _| Some(dxil.clone()))[..], &dxil[..]);
        // the files gone: made again, then and after
        std::fs::remove_dir_all(&dir).unwrap();
        for _ in 0..2 {
            c.evict_if_cold(u32::MAX);
            let mut asked = false;
            assert_eq!(&c.get(|_, _| { asked = true; Some(dxil.clone()) })[..], &dxil[..]);
            assert!(asked);
        }
    }

    #[test]
    fn direct_is_on_unless_turned_off() {
        for on in [None, Some("1"), Some("on"), Some("")] {
            assert!(direct_of(on), "{on:?}");
        }
        assert!(!direct_of(Some("0")));
        assert!(!direct_of(Some(" off ")));
    }

    #[test]
    fn a_replacements_bytes_are_neither_copied_nor_let_go() {
        static BYTES: [u8; 4] = [4, 3, 2, 1];
        let c = Code::new(BYTES.to_vec(), How::Base, [0; 32]).with_source(Source::Replacement(&BYTES));
        assert_eq!(c.evict_if_cold(u32::MAX), 0, "nothing of its own to let go");
        assert!(std::ptr::eq(c.replacement().unwrap(), &BYTES[..]));
        assert_eq!(c.resident().as_deref(), Some(&BYTES[..]));
        assert_eq!(c.len(), 4);
    }

    #[test]
    fn a_holder_keeps_its_bytes_while_the_cell_lets_go() {
        let c = Code::new(vec![9; 16], How::Base, [0; 32]);
        let held = c.get(|_, _| None);
        assert_eq!(c.evict_if_cold(u32::MAX), 16);
        assert_eq!(held.len(), 16);
    }
}
