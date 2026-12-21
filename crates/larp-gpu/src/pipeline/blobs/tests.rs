use std::cell::RefCell;
use std::fs;

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::*;

const PSO: &str = "0123456789abcdef0123456789abcdef";
const A: WindowsIdentity = WindowsIdentity {
    adapter: [0xA1; 32],
    driver: 10,
    pix: false,
};
const BLOB_A: &[u8] = b"driver blob made by A";
const BLOB_B: &[u8] = b"driver blob made by B";

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        // The clock alone is not enough: tests that start on other threads
        // in the same tick got one folder, and the first to end deleted it
        // under the others (a blob read back as compiled). The count makes
        // each name this process's own.
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("larp-pso-test-{}-{nonce}-{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Tests run on many threads, and each `Scratch` has to be its own: two
/// tests that start in the same clock tick must not share (and then delete)
/// one folder.
#[test]
fn scratch_folders_made_at_once_on_many_threads_are_all_different() {
    const THREADS: usize = 16;
    for _ in 0..50 {
        let start = std::sync::Barrier::new(THREADS);
        let paths: Vec<PathBuf> = std::thread::scope(|s| {
            let made: Vec<_> = (0..THREADS)
                .map(|_| {
                    s.spawn(|| {
                        start.wait();
                        let scratch = Scratch::new();
                        let path = scratch.0.clone();
                        std::mem::forget(scratch);
                        path
                    })
                })
                .collect();
            made.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let mut unique = paths.clone();
        unique.sort();
        unique.dedup();
        for path in &unique {
            let _ = fs::remove_dir_all(path);
        }
        assert_eq!(unique.len(), paths.len(), "two scratch folders got one name");
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Call<T> {
    Accepted(T),
    Rejected(T),
    Compiled,
}

#[derive(Default)]
struct Driver(RefCell<Vec<Call<Vec<u8>>>>);

impl Driver {
    fn request(&self, store: &Store, own: &[u8], warmup: bool) -> bool {
        let (result, skipped) = unless_on_disk(warmup, || {
            pipeline_in(
                Some(store),
                PSO,
                "graphics",
                |cached| {
                    let mut calls = self.0.borrow_mut();
                    match cached {
                        Some(cached) if cached == own => {
                            calls.push(Call::Accepted(cached.to_vec()))
                        }
                        Some(cached) => {
                            calls.push(Call::Rejected(cached.to_vec()));
                            return Err(E_INVALIDARG.into());
                        }
                        None => calls.push(Call::Compiled),
                    }
                    Ok(Arc::<[u8]>::from(own))
                },
                |pso| Ok(pso.clone()),
            )
        });
        if skipped {
            assert_eq!(result.unwrap_err().code(), E_ABORT);
        } else {
            assert_eq!(&*result.unwrap(), own);
        }
        skipped
    }

    fn assert_calls(&self, expected: &[Call<&[u8]>]) {
        let calls = self.0.take();
        let actual: Vec<_> = calls
            .iter()
            .map(|call| match call {
                Call::Accepted(blob) => Call::Accepted(blob.as_slice()),
                Call::Rejected(blob) => Call::Rejected(blob.as_slice()),
                Call::Compiled => Call::Compiled,
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

/// The in-process retention cap tests give their stores: the default's,
/// whatever `LARP_PIPELINE_BLOBS_MEMORY_MB` says in the environment.
const CAP: u64 = RETAINED_MB_DEFAULT << 20;

fn disk(root: &Path, identity: WindowsIdentity) -> Store {
    Store::new(root, Scope::NativeWindows(Some(identity)), CAP)
}

fn entry(store: &Store) -> PathBuf {
    path_of(store.entries.as_deref().unwrap(), PSO)
}

/// How long the writer may take to finish a store's entries before the
/// test calls it hung. Only a guard against a hang: the writer is one
/// thread below normal priority behind every test's entries, which a
/// loaded runner has taken more than 5 s to reach, so no test asserts how
/// soon an entry is written.
const HANG_GUARD: Duration = Duration::from_secs(120);

/// Waits until the writer has finished with every entry `store` gave it
/// (it takes each off `store.pending` once written, or once its write
/// failed), then asserts that the entry on disk is `blob`.
fn await_persistence(store: &Store, blob: &[u8]) {
    let path = entry(store);
    let began = Instant::now();
    while !store.pending.lock().unwrap().is_empty() {
        assert!(
            began.elapsed() < HANG_GUARD,
            "the writer still had {path:?} after {HANG_GUARD:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let bytes = [header(blob).as_slice(), blob].concat();
    assert!(
        fs::read(&path).is_ok_and(|actual| actual == bytes),
        "entry did not reach disk: {path:?}"
    );
}

#[test]
fn resident_warmup_materializes_a_graphics_blob_that_default_warmup_skips() {
    use super::super::make::Pending;

    let scratch = Scratch::new();
    let driver = Driver::default();
    let first_run = disk(&scratch.0, A);
    assert!(!driver.request(&first_run, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&first_run, BLOB_A);
    drop(first_run);

    let store = disk(&scratch.0, A);
    let default = Pending::new(Vec::new(), None);
    assert!(driver.request(&store, BLOB_A, default.needs_blob_only(false)));
    driver.assert_calls(&[]);
    assert!(default.release_if_unasked(false));

    let resident = Pending::new(Vec::new(), None);
    assert!(!driver.request(&store, BLOB_A, resident.needs_blob_only(true)));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    assert!(!resident.release_if_unasked(true));
}

fn a_b_a(identity_b: WindowsIdentity) {
    let scratch = Scratch::new();
    let driver = Driver::default();

    let a = disk(&scratch.0, A);
    assert!(
        !driver.request(&a, BLOB_A, true),
        "A's initial warmup must miss"
    );
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let b = disk(&scratch.0, identity_b);
    assert!(
        !b.on_disk(PSO),
        "A's on-disk blob must not be a warmup hit for B"
    );
    assert!(!driver.request(&b, BLOB_B, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&b, BLOB_B);
    drop(b);

    // Reopen with empty in-memory queues. Both entries must survive on disk.
    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    for (store, blob) in [(&a, BLOB_A), (&b, BLOB_B)] {
        assert!(
            driver.request(store, blob, true),
            "warmup must find this configuration's file"
        );
        driver.assert_calls(&[]);
        assert!(!driver.request(store, blob, false));
        driver.assert_calls(&[Call::Accepted(blob)]);
    }
}

/// `LARP_PSO_IDENTITY`'s word for how the driver made a pipeline: compiled with no entry, from
/// its blob, compiled after the driver refused its blob; taken once (a second take, with nothing
/// made since, says nothing). Must fail: the refused blob read as made from its blob.
#[test]
fn the_last_outcome_says_compiled_from_its_blob_or_refused() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let store = disk(&scratch.0, A);
    let _ = take_last_outcome();
    assert!(!driver.request(&store, BLOB_A, false));
    assert_eq!(take_last_outcome(), Outcome::Compiled);
    assert_eq!(take_last_outcome(), Outcome::Unknown);
    await_persistence(&store, BLOB_A);
    assert!(!driver.request(&store, BLOB_A, false));
    assert_eq!(take_last_outcome(), Outcome::Blob);
    // Another driver's blob: refused, made without it (a cold create), its entry replaced.
    assert!(!driver.request(&store, BLOB_B, false));
    let refused = take_last_outcome();
    assert_ne!(refused, Outcome::Blob);
    assert_eq!(refused, Outcome::BlobRefused);
    driver.assert_calls(&[Call::Compiled, Call::Accepted(BLOB_A), Call::Rejected(BLOB_A), Call::Compiled]);
    await_persistence(&store, BLOB_B);
}

#[test]
fn adapter_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity {
        adapter: [0xB2; 32],
        ..A
    });
}

#[test]
fn driver_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { driver: 20, ..A });
}

#[test]
fn pix_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { pix: true, ..A });
}

#[test]
fn legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let legacy_blobs = [
        ("blobs", b"legacy default blob".as_slice()),
        ("blobs-pix", b"legacy PIX blob".as_slice()),
    ];
    for (folder, blob) in legacy_blobs {
        write(&scratch.0.join(folder), PSO, blob, false);
    }

    let memory = Store::new(&scratch.0, Scope::NativeWindows(None), CAP);
    assert!(memory.entries.is_none());
    assert!(!driver.request(&memory, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    assert!(driver.request(&memory, BLOB_A, true));
    assert!(!driver.request(&memory, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    drop(memory);

    let next_process = Store::new(&scratch.0, Scope::NativeWindows(None), CAP);
    assert!(!next_process.on_disk(PSO));
    assert_eq!(
        fs::read_dir(&scratch.0).unwrap().count(),
        legacy_blobs.len()
    );
    assert!(!driver.request(&next_process, BLOB_B, false));
    driver.assert_calls(&[Call::Compiled]);

    for pix in [false, true] {
        let store = disk(&scratch.0, WindowsIdentity { pix, ..A });
        assert!(!driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, BLOB_A);
    }
    for (folder, blob) in legacy_blobs {
        assert_eq!(
            fs::read(path_of(&scratch.0.join(folder), PSO)).unwrap(),
            [header(blob).as_slice(), blob].concat()
        );
    }
}

#[test]
fn creation_failure_preserves_healthy_errors_and_recognizes_confirmed_removal() {
    use windows::Win32::Foundation::E_FAIL;

    let healthy = creation_failure(E_INVALIDARG.into(), || Ok(()));
    assert_eq!(healthy.code(), E_INVALIDARG);
    assert!(!device_lost(healthy.code()));

    let hung = creation_failure(E_FAIL.into(), || Err(DXGI_ERROR_DEVICE_HUNG.into()));
    assert_eq!(hung.code(), DXGI_ERROR_DEVICE_HUNG);

    let generic = creation_failure(E_INVALIDARG.into(), || Err(E_FAIL.into()));
    assert_eq!(generic.code(), E_INVALIDARG);
    assert!(!device_lost(generic.code()));

    let removed = creation_failure(DXGI_ERROR_DEVICE_REMOVED.into(), || {
        panic!("explicit device removal needs no follow-up query")
    });
    assert_eq!(removed.code(), DXGI_ERROR_DEVICE_REMOVED);
}

#[test]
fn device_loss_does_not_retry_a_cached_pso() {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    write(store.entries.as_deref().unwrap(), PSO, BLOB_A, false);
    let bytes = fs::read(entry(&store)).unwrap();
    for code in [
        DXGI_ERROR_DEVICE_REMOVED,
        DXGI_ERROR_DEVICE_RESET,
        DXGI_ERROR_DEVICE_HUNG,
        DXGI_ERROR_DRIVER_INTERNAL_ERROR,
    ] {
        let calls = RefCell::new(Vec::new());
        let result = pipeline_in(
            Some(&store),
            PSO,
            "graphics",
            |cached| -> windows::core::Result<()> {
                calls.borrow_mut().push(cached.is_some());
                Err(code.into())
            },
            |_| panic!("a failed PSO has no blob to persist"),
        );
        assert_eq!(result.unwrap_err().code(), code);
        assert_eq!(fs::read(entry(&store)).unwrap(), bytes);
        assert_eq!(calls.into_inner(), [true], "cached vs fresh attempts for {code:?}");
    }
}

pub(in crate::pipeline) fn reset_after_cached_creation() -> windows::core::Result<()> {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    write(store.entries.as_deref().unwrap(), PSO, BLOB_A, false);
    let bytes = fs::read(entry(&store)).unwrap();
    let result = pipeline_in(
        Some(&store),
        PSO,
        "graphics",
        |cached| -> windows::core::Result<()> {
            assert_eq!(cached, Some(BLOB_A), "must not retry on the reset device");
            Err(creation_failure(E_INVALIDARG.into(), || Err(DXGI_ERROR_DEVICE_RESET.into())))
        },
        |_| panic!("a failed PSO has no blob to persist"),
    );
    assert_eq!(fs::read(entry(&store)).unwrap(), bytes);
    result
}

#[test]
fn cached_oom_on_a_healthy_device_retries_without_the_blob() {
    use windows::Win32::Foundation::E_OUTOFMEMORY;

    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    write(store.entries.as_deref().unwrap(), PSO, BLOB_A, false);
    let calls = RefCell::new(Vec::new());
    let result = pipeline_in(
        Some(&store),
        PSO,
        "graphics",
        |cached| {
            calls.borrow_mut().push(cached.is_some());
            if cached.is_some() {
                return Err(creation_failure(E_OUTOFMEMORY.into(), || Ok(())));
            }
            Ok(7)
        },
        |_| Ok(Arc::from(BLOB_B)),
    );
    assert_eq!(calls.into_inner(), [true, false]);
    assert_eq!(result.unwrap(), 7);
    await_persistence(&store, BLOB_B);
}

#[test]
fn verified_saves_exclude_other_savers_but_allow_warmup_during_publish() {
    let scratch = Scratch::new();
    let store = Arc::new(disk(&scratch.0, A));
    let dir = store.entries.as_deref().unwrap();
    write(dir, PSO, BLOB_A, false);
    assert!(store.on_disk(PSO));

    const SECOND: &str = "99999999999999999999999999999999";
    write(dir, SECOND, BLOB_B, false);
    let (ready, updated) = channel();
    let (done, saved) = channel();
    let other = store.clone();
    store.save_verified_with(|path, bytes| {
        std::thread::spawn(move || {
            assert!(matches!(other.save_lock.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
            assert!(other.on_disk(SECOND));
            ready.send(()).unwrap();
            done.send(other.save_verified()).unwrap();
        });
        updated.recv_timeout(HANG_GUARD).unwrap();
        super::super::manifest::write_whole(path, bytes)
    }).unwrap();
    saved.recv_timeout(HANG_GUARD).unwrap().unwrap();
    let latest = Verified::load(dir);
    assert_eq!(latest.entries.len(), 2);
    assert!(latest.entries.contains_key(&[0x99; 16]));
}

#[test]
fn verified_index_preserves_the_last_readable_snapshot_on_overflow() {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    let dir = store.entries.as_deref().unwrap();
    fs::create_dir_all(dir).unwrap();
    // 16 MiB holds 524,288 32-byte blocks, including the final digest.
    const LIMIT: u128 = 524_287;
    let index = store.verified.get_or_init(|| Mutex::new(Verified {
        entries: (0..LIMIT).map(|key| (key.to_le_bytes(), [7; 16])).collect(),
        dirty: true,
    }));
    store.save_verified().unwrap();
    let path = dir.join(VERIFIED_FILE);
    assert_eq!(fs::metadata(&path).unwrap().len(), 16 << 20);
    assert_eq!(Verified::load(dir).entries.len(), LIMIT as usize);

    {
        let mut verified = index.lock().unwrap();
        verified.entries.insert(LIMIT.to_le_bytes(), [8; 16]);
        verified.dirty = true;
    }
    store.save_verified().unwrap();
    assert_eq!(fs::metadata(path).unwrap().len(), 16 << 20);
    let saved = Verified::load(dir);
    assert_eq!(saved.entries.len(), LIMIT as usize);
    assert!(!saved.entries.contains_key(&LIMIT.to_le_bytes()));
}

/// `LARP_BLOB_VERIFY` off: a look at the length, no read and no index.
#[test]
fn without_the_switch_the_warmup_only_looks_at_the_length() {
    let scratch = Scratch::new();
    let mut store = disk(&scratch.0, A);
    store.verify = false;
    let dir = store.entries.clone().unwrap();
    write(&dir, PSO, BLOB_A, false);
    let path = entry(&store);
    let mut broken = fs::read(&path).unwrap();
    broken[HEADER] ^= 1;
    fs::write(&path, broken).unwrap();
    assert!(store.on_disk(PSO));
    assert!(store.verified.get().is_none());
    store.save_verified().unwrap();
    assert!(!dir.join(VERIFIED_FILE).exists());
}

#[test]
fn verified_index_rebuilds_after_checksum_damage() {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    let dir = store.entries.as_deref().unwrap();
    write(dir, PSO, BLOB_A, false);
    assert!(store.on_disk(PSO));
    store.save_verified().unwrap();
    let path = dir.join(VERIFIED_FILE);
    let original = fs::read(&path).unwrap();
    let mut broken = original.clone();
    *broken.last_mut().unwrap() ^= 1;
    fs::write(&path, broken).unwrap();

    let rebuilding = disk(&scratch.0, A);
    assert!(rebuilding.on_disk(PSO));
    assert!(rebuilding.verified.get().unwrap().lock().unwrap().dirty);
    rebuilding.save_verified().unwrap();
    assert_eq!(fs::read(path).unwrap(), original);
    let reopened = disk(&scratch.0, A);
    assert!(reopened.on_disk(PSO));
    assert!(!reopened.verified.get().unwrap().lock().unwrap().dirty);
}

#[test]
fn warm_verification_index_is_scoped_and_torn_data_is_ignored() {
    let scratch = Scratch::new();
    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, WindowsIdentity { driver: 20, ..A });
    let dir = a.entries.as_deref().unwrap();
    write(dir, PSO, BLOB_A, false);
    assert!(a.on_disk(PSO));
    a.save_verified().unwrap();
    assert_eq!(Verified::load(dir).entries.len(), 1);
    assert!(Verified::load(b.entries.as_deref().unwrap()).entries.is_empty());
    assert!(!b.on_disk(PSO));
    let reopened = disk(&scratch.0, A);
    assert!(reopened.on_disk(PSO));
    assert!(!reopened.verified.get().unwrap().lock().unwrap().dirty);
    fs::write(dir.join(VERIFIED_FILE), b"torn").unwrap();
    assert!(Verified::load(dir).entries.is_empty());
    let reopened = disk(&scratch.0, A);
    assert!(reopened.on_disk(PSO));
    assert!(reopened.verified.get().unwrap().lock().unwrap().dirty);
    fs::write(entry(&reopened), b"damaged entry with a different length and no valid header").unwrap();
    assert!(!reopened.on_disk(PSO));
}

#[test]
fn corrupt_or_refused_blob_is_repaired_once_and_other_scope_stays_warm() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let identity_b = WindowsIdentity { driver: 20, ..A };
    for (identity, blob) in [(A, BLOB_A), (identity_b, BLOB_B)] {
        let store = disk(&scratch.0, identity);
        driver.request(&store, blob, false);
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, blob);
    }

    let a = disk(&scratch.0, A);
    let path = entry(&a);
    let mut broken = fs::read(&path).unwrap();
    broken[HEADER] ^= 1;
    fs::write(&path, broken).unwrap();
    assert!(
        !a.on_disk(PSO),
        "warmup must reject same-length damage before the first draw"
    );
    assert!(!driver.request(&a, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]); // The failed checksum stopped the driver call.
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);

    let incompatible = b"intact blob the test driver will reject";
    write(a.entries.as_deref().unwrap(), PSO, incompatible, true);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Rejected(incompatible), Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    driver.request(&a, BLOB_A, false);
    driver.request(&b, BLOB_B, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A), Call::Accepted(BLOB_B)]);
}

#[test]
fn wine_preserves_existing_blob_paths_and_reads() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let build = "0123456789abcdef";
    for (pix, vkd3d, folder) in [
        (false, None, "blobs"),
        (false, Some(build), "blobs-0123456789abcdef"),
        (true, Some(build), "blobs-pix"),
    ] {
        let legacy = scratch.0.join(folder);
        write(&legacy, PSO, BLOB_A, false);
        let store = Store::new(&scratch.0, Scope::Wine { pix, vkd3d }, CAP);
        assert_eq!(store.entries.as_deref(), Some(legacy.as_path()));
        assert!(driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[]);
        driver.request(&store, BLOB_A, false);
        driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    }
}

fn retained_names(retained: &Retained) -> Vec<&str> {
    retained.order.iter().map(|(name, _)| name.as_str()).collect()
}

/// The ledger matches the map: the same names, and bytes the sum of both.
fn assert_ledger(map: &HashMap<String, Arc<[u8]>>, retained: &Retained) {
    let mut names = retained_names(retained);
    names.sort_unstable();
    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(names, keys);
    let ledger: u64 = retained.order.iter().map(|(_, len)| *len as u64).sum();
    let held: u64 = map.values().map(|blob| blob.len() as u64).sum();
    assert_eq!(retained.bytes, ledger);
    assert_eq!(retained.bytes, held);
}

fn blob(len: usize) -> Arc<[u8]> {
    vec![0xAB; len].into()
}

#[test]
fn retained_blobs_evict_oldest_first_within_the_cap() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 10);
    retain(&mut map, &mut retained, "b", blob(4), 10);
    assert_eq!(retained_names(&retained), ["a", "b"]);
    assert_eq!(retained.bytes, 8);
    retain(&mut map, &mut retained, "c", blob(4), 10);
    assert_eq!(retained_names(&retained), ["b", "c"]);
    assert!(!map.contains_key("a"));
    assert_ledger(&map, &retained);
    // Exactly at the cap stays.
    retain(&mut map, &mut retained, "d", blob(2), 10);
    assert_eq!(retained_names(&retained), ["b", "c", "d"]);
    assert_eq!(retained.bytes, 10);
    // One that needs two evicted.
    retain(&mut map, &mut retained, "e", blob(7), 10);
    assert_eq!(retained_names(&retained), ["d", "e"]);
    assert_eq!(retained.bytes, 9);
    assert_ledger(&map, &retained);
}

#[test]
fn a_retained_blob_replaced_is_counted_once_and_as_the_newest() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 10);
    retain(&mut map, &mut retained, "b", blob(4), 10);
    let replacement = blob(3);
    retain(&mut map, &mut retained, "a", replacement.clone(), 10);
    assert_eq!(retained_names(&retained), ["b", "a"]);
    assert_eq!(retained.bytes, 7);
    assert!(Arc::ptr_eq(&map["a"], &replacement));
    assert_ledger(&map, &retained);
    // The oldest is now "b", not the replaced "a".
    retain(&mut map, &mut retained, "c", blob(4), 10);
    assert_eq!(retained_names(&retained), ["a", "c"]);
    assert_ledger(&map, &retained);
    // The same name again and again never drifts.
    for len in [1, 5, 2, 6] {
        retain(&mut map, &mut retained, "c", blob(len), 10);
        assert_ledger(&map, &retained);
    }
    assert_eq!(retained_names(&retained), ["a", "c"]);
    assert_eq!(retained.bytes, 9);
}

#[test]
fn a_blob_over_the_cap_is_not_retained_and_drops_the_one_it_replaces() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 10);
    retain(&mut map, &mut retained, "big", blob(11), 10);
    assert_eq!(retained_names(&retained), ["a"]);
    assert!(!map.contains_key("big"));
    // A refused blob's replacement too large: the refused one goes as well.
    retain(&mut map, &mut retained, "a", blob(11), 10);
    assert!(map.is_empty());
    assert_eq!(retained.bytes, 0);
    assert_ledger(&map, &retained);
}

#[test]
fn a_cap_of_zero_retains_nothing() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 0);
    retain(&mut map, &mut retained, "empty", blob(0), 0);
    assert!(map.is_empty());
    assert!(retained.order.is_empty());
    assert_eq!(retained.bytes, 0);
}

/// The cap a store is given is the one it keeps to, whatever the
/// environment says (`retained_cap_now` is read only for the run's store):
/// with 0, a store without a folder reuses nothing, and with room, the same
/// store reuses its blob.
#[test]
fn a_process_store_keeps_to_the_cap_it_is_given() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let none = Store::new(&scratch.0, Scope::NativeWindows(None), 0);
    assert!(none.entries.is_none());
    for _ in 0..2 {
        assert!(!driver.request(&none, BLOB_A, true), "nothing retained to pass over for");
        driver.assert_calls(&[Call::Compiled]);
        assert!(!none.on_disk(PSO));
    }
    assert!(none.pending.lock().unwrap().is_empty());

    let room = Store::new(&scratch.0, Scope::NativeWindows(None), BLOB_A.len() as u64);
    assert!(!driver.request(&room, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    assert!(room.on_disk(PSO));
    assert!(driver.request(&room, BLOB_A, true), "retained: passed over");
    assert!(!driver.request(&room, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
}

#[test]
fn retained_cap_reads_megabytes_with_a_default() {
    assert_eq!(retained_cap(None), RETAINED_MB_DEFAULT << 20);
    assert_eq!(retained_cap(Some("not a number")), RETAINED_MB_DEFAULT << 20);
    assert_eq!(retained_cap(Some(" 16 ")), 16 << 20);
    assert_eq!(retained_cap(Some("0")), 0);
    assert_eq!(retained_cap(Some(&u64::MAX.to_string())), u64::MAX);
}

#[test]
fn pipeline_blobs_switch_turns_off_only_on_zero_or_off() {
    assert!(blobs_switch(None));
    assert!(blobs_switch(Some("1")));
    assert!(blobs_switch(Some("")));
    assert!(!blobs_switch(Some("0")));
    assert!(!blobs_switch(Some(" 0 ")));
    assert!(!blobs_switch(Some("OFF")));
}

#[test]
fn raw_blob_bytes_handles_null_empty_oversize_and_valid_slices() {
    let payload = b"vkd3d-cached-pso";
    // SAFETY: null, zero and oversize inputs return `&[]` without dereferencing `ptr`; the
    // last call reads `payload`, a static of `payload.len()` bytes.
    unsafe {
        assert!(raw_blob_bytes(std::ptr::null(), 0).is_empty());
        assert!(raw_blob_bytes(std::ptr::null(), 64).is_empty());
        assert!(raw_blob_bytes(payload.as_ptr(), 0).is_empty());
        assert!(raw_blob_bytes(payload.as_ptr(), usize::MAX).is_empty());
        // The first length over the bound: the bound is `isize::MAX`, not anything above it.
        assert!(raw_blob_bytes(payload.as_ptr(), isize::MAX as usize + 1).is_empty());
        assert_eq!(raw_blob_bytes(payload.as_ptr(), payload.len()), payload);
    }
}

#[test]
fn prepare_host_skips_vkd3d_app_cache_when_blobs_are_off() {
    assert_eq!(vkd3d_app_cache_config(true, true, false, ""), None);
    assert_eq!(vkd3d_app_cache_config(true, true, false, "no_descriptor_heap"), None);
    assert_eq!(vkd3d_app_cache_config(false, true, true, ""), None);
    assert_eq!(vkd3d_app_cache_config(true, false, true, ""), None);
    assert_eq!(vkd3d_app_cache_config(true, true, true, ""), Some(APP_CACHE.to_owned()));
    assert_eq!(
        vkd3d_app_cache_config(true, true, true, "no_descriptor_heap"),
        Some(format!("no_descriptor_heap,{APP_CACHE}"))
    );
    assert_eq!(vkd3d_app_cache_config(true, true, true, "no_descriptor_heap,pipeline_library_app_cache"), None);
}

/// The only user of [`in_play`] among the tests, so no other test writes
/// these counters.
#[test]
fn in_play_splits_creations_from_their_blob_and_compiled() {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    let driver = Driver::default();
    let (before_from_blob, before_compiled) = in_play_counts();

    // No entry yet: compiled without one, its blob kept for the next.
    in_play(|| driver.request(&store, BLOB_A, false));
    // The kept blob: created from it.
    in_play(|| driver.request(&store, BLOB_A, false));
    driver.assert_calls(&[Call::Compiled, Call::Accepted(BLOB_A)]);

    let (from_blob, compiled) = in_play_counts();
    assert_eq!(compiled.n, before_compiled.n + 1);
    assert_eq!(from_blob.n, before_from_blob.n + 1);
    assert!(compiled.total_ms >= before_compiled.total_ms);
    assert!(from_blob.total_ms >= before_from_blob.total_ms);

    // Outside `in_play` a creation is not counted.
    driver.request(&store, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    assert_eq!(in_play_counts(), (from_blob, compiled));
}
/// LARP-CACHE-KEY-2: a blob's file is keyed by what decides the blob and by nothing of the
/// executable: its name by the kind, the root signature, the translated code (the DXIL)
/// and the state (the static samplers' places with their generation, #2206, are in it),
/// its folder by the adapter, the driver and PIX. Two builds that make the same DXIL,
/// root signature and state on one adapter and driver share it; must fail: one byte of
/// any of them changed is another file.
#[test]
fn a_blob_is_keyed_by_what_decides_it_not_by_the_executable() {
    let root_sig: &[u8] = b"root signature";
    let vs: &[u8] = b"DXIL vs";
    let ps: &[u8] = b"DXIL ps";
    let state = "graphics state; sampler places gen 1";
    let base = name("graphics", root_sig, &[vs, ps], state);
    assert_eq!(base, name("graphics", root_sig, &[vs, ps], state), "the same inputs, the same name");
    for (what, other) in [
        ("kind", name("mesh triangles", root_sig, &[vs, ps], state)),
        ("root signature", name("graphics", b"root signaturf", &[vs, ps], state)),
        ("DXIL", name("graphics", root_sig, &[vs, b"DXIL pt"], state)),
        ("state", name("graphics", root_sig, &[vs, ps], "graphics state; sampler places gen 2")),
        ("a byte moved between parts", name("graphics", root_sig, &[b"DXIL vsD", b"XIL ps"], state)),
    ] {
        assert_ne!(other, base, "{what} did not change the blob's name");
    }
    let scratch = Scratch::new();
    let folder = |identity| disk(&scratch.0, identity).entries.unwrap();
    let a = folder(A);
    assert_eq!(a, folder(A), "the same adapter and driver, the same folder");
    assert_ne!(a, folder(WindowsIdentity { driver: 11, ..A }), "the driver did not change the folder");
    assert_ne!(a, folder(WindowsIdentity { adapter: [0xA2; 32], ..A }), "the adapter did not change the folder");
    assert_ne!(a, folder(WindowsIdentity { pix: true, ..A }), "PIX did not change the folder");
    // Nothing of the executable: the folder's name holds the adapter, the driver and the
    // mode only.
    let leaf = a.file_name().unwrap().to_string_lossy().into_owned();
    let exe = std::env::current_exe().unwrap();
    let exe_name = exe.file_stem().unwrap().to_string_lossy();
    assert!(!leaf.contains(&*exe_name), "{leaf}");
    assert_eq!(leaf, format!("blobs-windows-v1-{}-{:016x}-plain", blake3::Hash::from_bytes(A.adapter), A.driver));
}
