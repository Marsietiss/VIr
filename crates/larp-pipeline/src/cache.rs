use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    /// The key of `input`'s record ([`Cache::get_or_convert_shared`]): never that of an entry
    /// that holds the output itself.
    fn record(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(RECORD_MAGIC);
        h.update(CacheKey::new(converter, input).0.as_bytes());
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    /// Entries are records ([`Cache::with_records`]).
    records: bool,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root, records: false })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        // PIPELINE-SPEED-1: off (the default), nothing is timed.
        let _whole = stage::Span::new(&stage::LOOKUP);
        let looking = larp_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let found = is_usable(&path);
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if is_usable(&path) {
            return Ok(path.clone());
        }
        // A zero-length entry can only be torn: converter output is renamed
        // into place after a full write, and is never empty. Drop it so the
        // rename below publishes fresh output instead of the empty file
        // serving as a hit forever.
        if is_empty_file(&path) {
            let _ = std::fs::remove_file(&path);
        }
        let converting = stage::Span::new(&stage::CONVERT);
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        drop(converting);
        let _storing = stage::Span::new(&stage::STORE);
        stage::stored(output.len());
        let _zone = larp_tracy::zone!("cache: write");
        publish(&path, &output)?;
        Ok(path.clone())
    }

    /// The same store, its entries ([`Cache::entry`], [`Cache::find`], [`Cache::output`]) kept as
    /// records or not: the two never read each other's.
    pub fn with_records(self, records: bool) -> Self {
        Cache { records, ..self }
    }

    pub fn records(&self) -> bool {
        self.records
    }

    /// The file under `input`'s key: its record, or the output itself.
    pub fn entry(&self, converter: &dyn Converter, input: &[u8]) -> PathBuf {
        self.path_for(&if self.records { CacheKey::record(converter, input) } else { CacheKey::new(converter, input) })
    }

    /// The output kept for `input`, if there is one; nothing is converted.
    pub fn find(&self, converter: &dyn Converter, input: &[u8]) -> Option<Vec<u8>> {
        if self.records {
            return self.recorded(&CacheKey::record(converter, input));
        }
        std::fs::read(self.entry(converter, input)).ok().filter(|b| !b.is_empty())
    }

    /// The output for `input`, converted if none is kept, and with records how it was come by.
    /// Without records an entry that cannot be read is `None`.
    pub fn output(&self, converter: &dyn Converter, input: &[u8]) -> Result<(Option<Vec<u8>>, Option<Shared>)> {
        if self.records {
            return self.get_or_convert_shared(converter, input).map(|(bytes, how)| (Some(bytes), Some(how)));
        }
        let path = self.get_or_convert(converter, input)?;
        Ok((std::fs::read(path).ok(), None))
    }

    /// The output for `input` by way of a record: the entry under `input`'s key is a few bytes
    /// that name the output by its content, and equal outputs of any inputs are one file
    /// (`objects`). A converter that changed and still makes the same output of most inputs
    /// writes their records and no second copy.
    ///
    /// An output is given only where its record names this very key and its bytes have the
    /// length and the hash the record says; anything else is a miss, converted again.
    fn get_or_convert_shared(&self, converter: &dyn Converter, input: &[u8]) -> Result<(Vec<u8>, Shared)> {
        let _whole = stage::Span::new(&stage::LOOKUP);
        let key = CacheKey::record(converter, input);
        if let Some(bytes) = self.recorded(&key) {
            return Ok((bytes, Shared::Found));
        }
        let path = self.path_for(&key);
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = self.recorded(&key) {
            return Ok((bytes, Shared::Found));
        }
        let converting = stage::Span::new(&stage::CONVERT);
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        drop(converting);
        let _storing = stage::Span::new(&stage::STORE);
        let content = blake3::hash(&output);
        let object = self.object(&content);
        // (an object whose bytes are not its name's is written over: only a whole one is shared)
        let kept = std::fs::read(&object).ok();
        let whole = kept.as_deref().is_some_and(|b| blake3::hash(b) == content);
        if !whole {
            stage::stored(output.len());
            // (only a damaged one is taken away: an absent one another thread may be writing now)
            if kept.is_some() {
                let _ = std::fs::remove_file(&object);
            }
            publish(&object, &output)?;
        }
        let _ = std::fs::remove_file(&path);
        publish(&path, &record_of(&key, &content, output.len()))?;
        PLACE.set(Some(Place { file: object, content, len: output.len() as u64 }));
        Ok((output, if whole { Shared::Same } else { Shared::New }))
    }

    /// The output the record under `key` names, if both are whole.
    fn recorded(&self, key: &CacheKey) -> Option<Vec<u8>> {
        let record = std::fs::read(self.path_for(key)).ok()?;
        let (content, len) = read_record(key, &record)?;
        let place = Place { file: self.object(&content), content, len };
        let bytes = place.read()?;
        PLACE.set(Some(place));
        Some(bytes)
    }

    /// Drops `input`'s entry (its output did not read back).
    pub fn forget(&self, converter: &dyn Converter, input: &[u8]) {
        let _ = std::fs::remove_file(self.entry(converter, input));
    }

    /// Where the output of content `hash` is kept.
    fn object(&self, hash: &blake3::Hash) -> PathBuf {
        let hex = hash.to_hex();
        self.root.join("objects").join(&hex[..2]).join(&hex[2..])
    }
}

/// Where an output is kept, to read those bytes again without the input or its key
/// (FIRSTDRAW-1): the file of its content, checked by that content's hash and length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    file: PathBuf,
    content: blake3::Hash,
    len: u64,
}

impl Place {
    /// The output's bytes; `None` if the file is gone or does not hold them any more.
    pub fn read(&self) -> Option<Vec<u8>> {
        let bytes = std::fs::read(&self.file).ok()?;
        (bytes.len() as u64 == self.len && blake3::hash(&bytes) == self.content).then_some(bytes)
    }
}

thread_local! {
    /// The place of the last output this thread got through a record ([`take_place`]).
    static PLACE: std::cell::RefCell<Option<Place>> = const { std::cell::RefCell::new(None) };
}

/// The place of the last output this thread found or stored through a record
/// ([`Cache::with_records`]), taken; `None` if there was none since the last call.
pub fn take_place() -> Option<Place> {
    PLACE.take()
}

/// How [`Cache::get_or_convert_shared`] came by an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shared {
    /// Its record was there.
    Found,
    /// Converted, and the same bytes were kept already: only a record was written.
    Same,
    /// Converted and written.
    New,
}

/// What a record starts with.
const RECORD_MAGIC: &[u8; 8] = b"LARPREC1";

/// A record: the magic, the key it stands under, the output's hash and its length.
fn record_of(key: &CacheKey, content: &blake3::Hash, len: usize) -> Vec<u8> {
    [&RECORD_MAGIC[..], key.0.as_bytes(), content.as_bytes(), &(len as u64).to_le_bytes()].concat()
}

/// The output's hash and length of the record `bytes` found under `key`.
fn read_record(key: &CacheKey, bytes: &[u8]) -> Option<(blake3::Hash, u64)> {
    let rest = bytes.strip_prefix(&RECORD_MAGIC[..])?.strip_prefix(&key.0.as_bytes()[..])?;
    let (content, len) = rest.split_first_chunk::<32>()?;
    Some((blake3::Hash::from_bytes(*content), u64::from_le_bytes(len.try_into().ok()?)))
}

/// Writes `output` to `path` whole: to a file of its own beside it, flushed, then renamed.
fn publish(path: &Path, output: &[u8]) -> Result<()> {
    let dir = path.parent().expect("hashed path has a parent");
    std::fs::create_dir_all(dir)?;
    // Write-then-rename so readers never see partial output. A stale
    // `.tmp-*` leftover from a previously crashed process must not
    // poison the conversion: retry with a fresh name on AlreadyExists.
    let tmp;
    let mut file = loop {
        let candidate = tempfile_in(dir);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                tmp = candidate;
                break file;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    // Sync before publishing so a crash cannot leave a renamed entry
    // whose contents never reached disk.
    let written = file.write_all(output).and_then(|()| file.sync_all());
    drop(file);
    let published = written.and_then(|()| std::fs::rename(&tmp, path));
    if published.is_err() {
        let _ = std::fs::remove_file(&tmp);
        // A concurrent process may have published the same key while we
        // converted. If the destination now exists, treat it as a hit.
        if is_usable(path) {
            return Ok(());
        }
    }
    published?;
    Ok(())
}

/// PIPELINE-SPEED-1: where [`Cache::get_or_convert`]'s time goes, for a caller that asks
/// ([`stage::enable`]; `larp-gpu` does with `LARP_PIPELINE_STAGE_TIMES=1`). Not asked (the
/// default), no clock is read and nothing is counted.
pub mod stage {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    static ON: AtomicBool = AtomicBool::new(false);

    /// One stage: how many times, and their time in ns, summed over every thread.
    pub struct Stage([AtomicU64; 2]);

    impl Stage {
        const fn new() -> Stage {
            Stage([const { AtomicU64::new(0) }; 2])
        }

        /// (times, ns).
        pub fn read(&self) -> (u64, u64) {
            (self.0[0].load(Relaxed), self.0[1].load(Relaxed))
        }
    }

    /// Every call of `get_or_convert`, whole: the look-up, and on a miss the wait for
    /// another thread converting the same input, the conversion and the store.
    pub static LOOKUP: Stage = Stage::new();
    /// The conversions (a miss's converter call).
    pub static CONVERT: Stage = Stage::new();
    /// The stores after a conversion: the folder, the temporary file, its write, its
    /// flush to disk and its rename into place.
    pub static STORE: Stage = Stage::new();
    /// The bytes of the outputs stored.
    pub static STORED_BYTES: AtomicU64 = AtomicU64::new(0);

    /// From now on the stages are timed.
    pub fn enable() {
        ON.store(true, Relaxed);
    }

    pub(super) fn stored(bytes: usize) {
        if ON.load(Relaxed) {
            STORED_BYTES.fetch_add(bytes as u64, Relaxed);
        }
    }

    /// The time from its making to its drop, added to its stage; nothing when not asked.
    pub(super) struct Span(Option<(&'static Stage, Instant)>);

    impl Span {
        pub(super) fn new(stage: &'static Stage) -> Span {
            Span(ON.load(Relaxed).then(|| (stage, Instant::now())))
        }
    }

    impl Drop for Span {
        fn drop(&mut self) {
            if let Some((stage, began)) = self.0.take() {
                stage.0[0].fetch_add(1, Relaxed);
                stage.0[1].fetch_add(u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX), Relaxed);
            }
        }
    }
}

/// Whether `path` holds usable cache output: an existing non-empty file.
/// A zero-length file is torn output (entries are published by renaming a
/// fully written temp file, and converter output is never empty), so it
/// must not satisfy a hit.
fn is_usable(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn is_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == 0)
}

type FlightMap = HashMap<PathBuf, Arc<Mutex<()>>>;

fn flights() -> &'static Mutex<FlightMap> {
    static FLIGHTS: OnceLock<Mutex<FlightMap>> = OnceLock::new();
    FLIGHTS.get_or_init(Mutex::default)
}

struct Flight<'a> {
    path: &'a Path,
    lock: Option<Arc<Mutex<()>>>,
}

impl<'a> Flight<'a> {
    fn new(path: &'a Path) -> Self {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        let lock = match active.get(path) {
            Some(lock) => Arc::clone(lock),
            None => Arc::clone(active.entry(path.to_path_buf()).or_default()),
        };
        Self {
            path,
            lock: Some(lock),
        }
    }

    fn lock(&self) -> &Mutex<()> {
        self.lock.as_deref().expect("live flight")
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        // Release our Arc under the registry lock, otherwise two departing callers
        // could both see a remaining caller and neither remove the entry.
        drop(self.lock.take());
        if active
            .get(self.path)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            active.remove(self.path);
        }
    }
}

static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::Ordering;
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, Condvar};
    use std::time::Duration;

    struct TestDir(Cache);

    impl TestDir {
        fn new() -> Self {
            let root = tempfile_in(&std::env::temp_dir());
            std::fs::create_dir(&root).unwrap();
            Self(Cache { root, records: false })
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.root);
        }
    }

    struct TestConverter<F>(F);

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for TestConverter<F> {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.0)(input)
        }
    }

    /// PIPELINE-SPEED-1: not asked, a miss and a hit count nothing (no other test asks, so
    /// the counts stand still whatever runs beside this); asked, the miss counts a look-up, a
    /// conversion and a store with its bytes, and the hit a look-up only.
    #[test]
    fn stages_are_timed_only_when_asked() {
        let dir = TestDir::new();
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let read = || (stage::LOOKUP.read().0, stage::CONVERT.read().0, stage::STORE.read().0);
        let before = read();
        dir.0.get_or_convert(&converter, b"off: a miss").unwrap();
        dir.0.get_or_convert(&converter, b"off: a miss").unwrap();
        assert_eq!(read(), before, "counted without being asked");
        assert_eq!(stage::STORED_BYTES.load(Ordering::Relaxed), 0);
        stage::enable();
        dir.0.get_or_convert(&converter, b"on: a miss").unwrap();
        let (lookups, converts, stores) = read();
        assert!(lookups > before.0 && converts > before.1 && stores > before.2, "a miss was not counted");
        assert!(stage::STORED_BYTES.load(Ordering::Relaxed) >= b"on: a miss".len() as u64);
        // (other tests may convert beside this one from here on: only the look-ups are compared)
        let lookups = stage::LOOKUP.read().0;
        dir.0.get_or_convert(&converter, b"on: a miss").unwrap();
        assert!(stage::LOOKUP.read().0 > lookups, "a hit's look-up was not counted");
        assert!(stage::LOOKUP.read().1 >= stage::CONVERT.read().1, "a look-up holds its conversion");
    }

    #[test]
    fn one_cold_conversion_for_concurrent_requests() {
        const WORKERS: usize = 16;
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(WORKERS);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            Ok(input.iter().rev().copied().collect())
        });
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"test").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"tset");
                });
            }
        });
        let warm = cache.get_or_convert(&converter, b"test").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"tset");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!flights().lock().unwrap().contains_key(&warm));
    }

    #[test]
    fn different_keys_can_convert_in_parallel() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let entered = (Mutex::new(0usize), Condvar::new());
        let converter = TestConverter(|input: &[u8]| {
            let (count, ready) = &entered;
            let mut count = count.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (_count, deadline) = ready
                .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                .unwrap();
            assert!(!deadline.timed_out(), "independent keys were serialized");
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            for input in [b"one", b"two"] {
                let converter = &converter;
                scope.spawn(move || {
                    let path = cache.get_or_convert(converter, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    struct KeyHelper;

    impl Converter for KeyHelper {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _input: &[u8]) -> Result<Vec<u8>> {
            unreachable!("KeyHelper only computes cache keys")
        }
    }

    #[test]
    fn concurrent_publisher_final_file_is_accepted() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let published = b"published-by-concurrent-process".to_vec();
        let published_for_closure = published.clone();
        // Stands in for a concurrent process that published the same key and
        // still holds the file open without sharing, so our rename cannot
        // replace it and fails even though the destination exists.
        let holder: Arc<Mutex<Option<std::fs::File>>> = Arc::new(Mutex::new(None));
        #[cfg(windows)]
        let holder_for_closure = Arc::clone(&holder);
        let converter = TestConverter(move |input: &[u8]| {
            let key = CacheKey::new(&KeyHelper, input);
            let dest = cache.path_for(&key);
            std::fs::create_dir_all(dest.parent().expect("hashed path has a parent")).unwrap();
            std::fs::write(&dest, &published_for_closure).unwrap();
            // Compile-time gate: `std::os::windows` does not exist on other
            // targets, so a runtime `cfg!(windows)` would not compile there.
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .share_mode(0)
                    .open(&dest)
                    .unwrap();
                *holder_for_closure.lock().unwrap() = Some(file);
            }
            Ok(published_for_closure.clone())
        });
        let path = cache.get_or_convert(&converter, b"race").unwrap();
        drop(holder.lock().unwrap().take());
        assert_eq!(std::fs::read(&path).unwrap(), published);
    }

    #[test]
    fn stale_tmp_file_does_not_poison_conversion() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let converter = TestConverter(|input: &[u8]| Ok(input.to_vec()));
        let key = CacheKey::new(&converter, b"stale-tmp");
        let path = cache.path_for(&key);
        let out_dir = path.parent().unwrap();
        std::fs::create_dir_all(out_dir).unwrap();
        // Occupy the next batch of temp names this process would generate so
        // the write path is guaranteed to hit a stale `.tmp-*` file.
        let base = TMP_COUNTER.load(Ordering::Relaxed);
        for i in base..base + 64 {
            let stale = out_dir.join(format!(".tmp-{}-{i}", std::process::id()));
            std::fs::write(&stale, b"junk").unwrap();
        }
        let published = cache
            .get_or_convert(&converter, b"stale-tmp")
            .expect("stale .tmp file must not fail the conversion");
        assert_eq!(std::fs::read(&published).unwrap(), b"stale-tmp");
    }

    #[test]
    fn failed_conversion_can_be_retried() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            anyhow::ensure!(calls.fetch_add(1, Ordering::Relaxed) != 0, "first attempt");
            Ok(input.to_vec())
        });
        assert!(dir.0.get_or_convert(&converter, b"retry").is_err());
        let path = dir.0.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"retry");
        assert!(!flights().lock().unwrap().contains_key(&path));
    }

    #[test]
    fn zero_length_entry_is_reconverted() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.iter().rev().copied().collect())
        });
        let key = CacheKey::new(&converter, b"torn");
        let path = cache.path_for(&key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();
        let published = cache.get_or_convert(&converter, b"torn").unwrap();
        assert_eq!(std::fs::read(&published).unwrap(), b"nrot");
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "empty entry must reconvert"
        );
        // The repaired entry now hits without reconverting again.
        let warm = cache.get_or_convert(&converter, b"torn").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"nrot");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    /// Two converters of one output: one object, two records; the second is told it was kept.
    #[test]
    fn equal_outputs_are_kept_once_under_their_records() {
        let dir = TestDir::new();
        let cache = dir.0.clone().with_records(true);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input[1..].to_vec())
        });
        let get = |input: &[u8]| cache.get_or_convert_shared(&converter, input).unwrap();
        assert_eq!(cache.find(&converter, b"1same"), None);
        assert_eq!(get(b"1same"), (b"same".to_vec(), Shared::New));
        assert_eq!(get(b"2same"), (b"same".to_vec(), Shared::Same));
        assert_eq!(get(b"2other"), (b"other".to_vec(), Shared::New));
        for (input, out) in [(&b"1same"[..], &b"same"[..]), (b"2same", b"same"), (b"2other", b"other")] {
            assert_eq!(get(input), (out.to_vec(), Shared::Found));
        }
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        let count = |at: &Path| std::fs::read_dir(at).unwrap().map(|d| std::fs::read_dir(d.unwrap().path()).unwrap().count()).sum::<usize>();
        assert_eq!(count(&dir.0.root.join("objects")), 2, "equal outputs are one file");
        assert_eq!(cache.find(&converter, b"1same").as_deref(), Some(&b"same"[..]));
        // the entries that hold their output themselves are others
        assert_eq!(dir.0.find(&converter, b"1same"), None);
        let path = dir.0.get_or_convert(&converter, b"1same").unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"same");
        assert_eq!(calls.load(Ordering::Relaxed), 4);
        // forgotten: converted again, the object still there
        cache.forget(&converter, b"1same");
        assert_eq!(get(b"1same").1, Shared::Same);
    }

    /// FIRSTDRAW-1: an output's place gives the same bytes again, whether it was stored or found,
    /// and nothing once the file holds other bytes, is short or is gone.
    #[test]
    fn a_place_reads_its_output_again_and_never_other_bytes() {
        let dir = TestDir::new();
        let cache = dir.0.clone().with_records(true);
        let converter = TestConverter(|input: &[u8]| Ok(input.iter().rev().copied().collect()));
        let _ = take_place();
        cache.output(&converter, b"abc").unwrap();
        let stored = take_place().expect("stored: a place");
        assert_eq!(take_place(), None, "taken once");
        assert_eq!(cache.find(&converter, b"abc").as_deref(), Some(&b"cba"[..]));
        assert_eq!(take_place().as_ref(), Some(&stored), "found: the same place");
        assert_eq!(stored.read().as_deref(), Some(&b"cba"[..]));
        for harm in [&b"cbA"[..], b"cb", b""] {
            std::fs::write(&stored.file, harm).unwrap();
            assert_eq!(stored.read(), None, "{harm:?}: served");
        }
        std::fs::remove_file(&stored.file).unwrap();
        assert_eq!(stored.read(), None, "gone: served");
        // without records an entry has no place
        dir.0.output(&converter, b"abc").unwrap();
        assert_eq!(take_place(), None);
    }

    /// Must fail to serve: a record of another key, a record cut short or changed, an object
    /// with a byte changed, cut short or gone. Each is converted again and whole afterwards.
    #[test]
    fn a_record_or_an_output_that_is_not_whole_is_never_served() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.iter().rev().copied().collect())
        });
        let get = |input: &[u8]| dir.0.get_or_convert_shared(&converter, input).unwrap();
        let record = |input: &[u8]| dir.0.path_for(&CacheKey::record(&converter, input));
        let object = |out: &[u8]| dir.0.object(&blake3::hash(out));
        get(b"abc");
        get(b"xyz");
        let good = std::fs::read(record(b"abc")).unwrap();
        let damage: [(&str, &dyn Fn()); 7] = [
            ("another key's record", &|| {
                std::fs::copy(record(b"xyz"), record(b"abc")).unwrap();
            }),
            ("a record cut short", &|| std::fs::write(record(b"abc"), &good[..good.len() - 1]).unwrap()),
            ("an empty record", &|| std::fs::write(record(b"abc"), b"").unwrap()),
            ("a changed hash", &|| {
                let mut r = good.clone();
                r[8 + 32] ^= 1;
                std::fs::write(record(b"abc"), r).unwrap();
            }),
            ("a changed output", &|| std::fs::write(object(b"cba"), b"cbA").unwrap()),
            ("an output cut short", &|| std::fs::write(object(b"cba"), b"cb").unwrap()),
            ("an output gone", &|| std::fs::remove_file(object(b"cba")).unwrap()),
        ];
        for (what, harm) in damage {
            harm();
            let before = calls.load(Ordering::Relaxed);
            let (bytes, how) = get(b"abc");
            assert_eq!(bytes, b"cba", "{what}");
            assert!(how != Shared::Found && calls.load(Ordering::Relaxed) == before + 1, "{what}: served");
            assert_eq!(get(b"abc"), (b"cba".to_vec(), Shared::Found), "{what}: not whole again");
            assert_eq!(std::fs::read(object(b"cba")).unwrap(), b"cba", "{what}");
        }
    }
}
