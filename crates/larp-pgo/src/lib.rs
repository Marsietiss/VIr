//! PGO-1: what an LLVM PGO training build (`-Cprofile-generate`) needs at
//! run time, and the canary its optimized build (`-Cprofile-use`) is checked
//! by. `tools/pgo/build-pgo.py` builds both and says how to train.
//!
//! Origin: Vodka v0.7.7's opt-in `pgo-flush` feature (GPL-3.0-or-later;
//! fever308/the-penumbra-job commit 1e913fe4, `apps/larp/src/run.rs`
//! `start_pgo_flusher`): a thread that calls `__llvm_profile_write_file`
//! every 30 s, because runs end in TerminateProcess and the runtime's exit
//! write never happens.
//!
//! What differs here, and why:
//! - Built in by `--cfg larp_pgo_gen` in the rust flags (the build script
//!   passes it beside `-Cprofile-generate`), not by a Cargo feature. Cargo
//!   mixes a crate's features into its `-C metadata`, which is part of every
//!   symbol name, and LLVM finds a function's profile by that name: the
//!   optimized build cannot turn such a feature on (it has no profiler
//!   runtime to link), so the whole crate would lose its profile. Rust flags
//!   are not part of `-C metadata` (cargo 1.85 and later); `build-pgo.py
//!   selftest` proves that on this toolchain.
//! - The code that differs between the two builds lives in this crate, so the
//!   app crate's source, and with it its code-unit split and the profile
//!   names of its local functions, is the same in both.
//! - Writes alternate between two files per process, `vir-<pid>-0.profraw`
//!   and `vir-<pid>-1.profraw`, and never merge on disk (`%m`): each write
//!   holds every count since the start (or the last reset), so merging a
//!   second write into the first would count everything twice, and a kill
//!   during a write leaves the other file whole. `build-pgo.py merge` takes
//!   the newest whole file of each process.
//! - `LARP_PGO_RESET_SECS` and a `reset` file zero the counts, so a load or a
//!   fill can be left out of the profile.
//!
//! Switches (read once at start, training builds only):
//! - `LARP_PGO_DIR`: folder for the files (default: the folder the build was
//!   made for, `LARP_PGO_GEN_DIR` at build time; else `%TEMP%\larp-pgo`;
//!   never the game's folder).
//! - `LARP_PGO_FLUSH_SECS`: seconds between writes (default 30; 0 = only the
//!   first write and the exit write).
//! - `LARP_PGO_RESET_SECS`: zero the counts once, this many seconds after the
//!   start (default off).
//! - `<LARP_PGO_DIR>\reset`: zero the counts each time this file's modified
//!   time changes (touch it when the part of a drive that should count begins).
//!
//! Without `larp_pgo` and `larp_pgo_gen` (every normal build), `start` is
//! empty.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Seconds between writes when `LARP_PGO_FLUSH_SECS` is unset (Vodka's 30).
pub const DEFAULT_FLUSH_SECS: u64 = 30;

/// The first eight bytes of a raw profile (`INSTR_PROF_RAW_MAGIC_64`,
/// little-endian).
pub const RAW_MAGIC: [u8; 8] = [0x81, b'r', b'f', b'o', b'r', b'p', b'l', 0xff];

/// Called once from `main` after logging is up. Empty unless built for PGO.
pub fn start() {
    #[cfg(larp_pgo)]
    let _ = std::hint::black_box(pgo_canary(std::hint::black_box(std::process::id())));
    #[cfg(larp_pgo_gen)]
    generate::start();
}

/// A function whose branches differ between the training build and the
/// optimized one. The optimized build must report exactly this function as
/// changed ("hash mismatch"): `build-pgo.py use` takes that warning as proof
/// that the profile reached the compiler and that its names match this source.
#[inline(never)]
pub fn pgo_canary(x: u32) -> u32 {
    #[cfg(larp_pgo_gen)]
    {
        if x == 0x5047_4f31 {
            return x.rotate_left(7);
        }
    }
    x.wrapping_mul(3)
}

/// Writes from `LARP_PGO_FLUSH_SECS`: unset, empty or unreadable gives the
/// default; 0 gives `None` (no periodic writes).
pub fn flush_every(value: Option<&str>) -> Option<Duration> {
    let secs = match value.map(str::trim) {
        Some(v) if !v.is_empty() => v.parse().unwrap_or(DEFAULT_FLUSH_SECS),
        _ => DEFAULT_FLUSH_SECS,
    };
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// `LARP_PGO_RESET_SECS`: `None` unless a whole number of seconds above 0.
pub fn reset_after(value: Option<&str>) -> Option<Duration> {
    value?.trim().parse::<u64>().ok().filter(|&s| s > 0).map(Duration::from_secs)
}

/// The folder: `LARP_PGO_DIR`, else the folder the build was made for, else
/// `<temp>\larp-pgo`.
pub fn out_dir(env: Option<&OsStr>, built: Option<&str>) -> PathBuf {
    if let Some(dir) = env.filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    match built.filter(|b| !b.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => std::env::temp_dir().join("larp-pgo"),
    }
}

/// One of the two files of process `pid`, written in turn.
pub fn slot_path(dir: &Path, pid: u32, slot: usize) -> PathBuf {
    dir.join(format!("vir-{pid}-{slot}.profraw"))
}

/// Watches the reset file: fires once each time its modified time changes
/// after `new` (a file left from an earlier run does not fire).
pub struct Trigger {
    path: PathBuf,
    seen: Option<SystemTime>,
}

impl Trigger {
    pub fn new(path: PathBuf) -> Self {
        let seen = modified(&path);
        Self { path, seen }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn fired(&mut self) -> bool {
        let now = modified(&self.path);
        if now.is_some() && now != self.seen {
            self.seen = now;
            return true;
        }
        false
    }
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

#[cfg(larp_pgo_gen)]
mod generate {
    use super::{Path, Trigger, flush_every, out_dir, reset_after, slot_path};
    use std::ffi::{CStr, CString, c_char, c_int};
    use std::time::{Duration, Instant};

    // The profiler runtime (compiler-rt `InstrProfilingFile.c`,
    // `InstrProfiling.c`), which rustc links whenever `-Cprofile-generate`
    // is on; `--cfg larp_pgo_gen` without it fails to link, on purpose.
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> c_int;
        fn __llvm_profile_set_filename(name: *const c_char);
        fn __llvm_profile_reset_counters();
    }

    /// Writes the counts into the two files of this process in turn.
    pub(crate) struct Writer {
        slots: [&'static CStr; 2],
        next: usize,
    }

    impl Writer {
        /// `None` when the folder is not a plain path the runtime can open
        /// (it opens files with `fopen`).
        pub(crate) fn new(dir: &Path, pid: u32) -> Option<Self> {
            let slot = |i: usize| -> Option<&'static CStr> {
                let path = slot_path(dir, pid, i);
                let name = CString::new(path.to_str()?).ok()?;
                // Kept for the whole process: the exit write uses the last name.
                Some(Box::leak(name.into_boxed_c_str()))
            };
            Some(Self { slots: [slot(0)?, slot(1)?], next: 0 })
        }

        /// One full write into the next file; the runtime's code (0 = written).
        pub(crate) fn write(&mut self) -> c_int {
            let name = self.slots[self.next];
            let began = Instant::now();
            // SAFETY: `name` is NUL-terminated and never freed. The runtime
            // copies the name, then reads the counters while other threads
            // keep raising them: a write is a snapshot, nothing waits.
            let rc = unsafe {
                __llvm_profile_set_filename(name.as_ptr());
                __llvm_profile_write_file()
            };
            let path = name.to_string_lossy();
            let kb = std::fs::metadata(&*path).map_or(0, |m| m.len() / 1024);
            tracing::info!("pgo: wrote {path} rc={rc} {kb} KB in {} ms", began.elapsed().as_millis());
            self.next ^= 1;
            rc
        }
    }

    pub(crate) fn reset(why: &str) {
        // SAFETY: zeroes the counters in place; an increment racing it on
        // another thread only keeps or loses one count.
        unsafe { __llvm_profile_reset_counters() };
        tracing::info!("pgo: counts reset ({why})");
    }

    pub(super) fn start() {
        let dir = out_dir(std::env::var_os("LARP_PGO_DIR").as_deref(), option_env!("LARP_PGO_GEN_DIR"));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!("pgo: cannot make {}: {e}", dir.display());
        }
        let Some(mut writer) = Writer::new(&dir, std::process::id()) else {
            tracing::warn!("pgo: {} is not a plain path; only the runtime's own exit write remains", dir.display());
            return;
        };
        // The first write now: the file exists before the title starts, and
        // the runtime's exit write (when there is one) goes to this name.
        writer.write();
        let every = flush_every(std::env::var("LARP_PGO_FLUSH_SECS").ok().as_deref());
        let reset_at = reset_after(std::env::var("LARP_PGO_RESET_SECS").ok().as_deref());
        let mut trigger = Trigger::new(dir.join("reset"));
        tracing::info!(
            "pgo: training build, profile in {} every {every:?}, reset after {reset_at:?} or when {} changes",
            dir.display(),
            trigger.path().display()
        );
        let spawned = std::thread::Builder::new().name("larp-pgo".into()).spawn(move || {
            let began = Instant::now();
            let mut last = Instant::now();
            let mut reset_at = reset_at;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if reset_at.is_some_and(|d| began.elapsed() >= d) {
                    reset_at = None;
                    reset("LARP_PGO_RESET_SECS");
                }
                if trigger.fired() {
                    reset("reset file");
                }
                if every.is_some_and(|d| last.elapsed() >= d) {
                    writer.write();
                    last = Instant::now();
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!("pgo: no write thread ({e}); only the first and the exit write remain");
        }
    }

    #[cfg(test)]
    mod tests {
        use super::super::{RAW_MAGIC, pgo_canary};
        use super::{Writer, reset};
        use std::io::Read;

        fn magic(path: &std::path::Path) -> [u8; 8] {
            let mut head = [0u8; 8];
            std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).unwrap();
            head
        }

        /// The real runtime: two writes land in the two files of this
        /// process, both whole raw profiles, and a reset leaves the runtime
        /// able to write. One test on purpose: the file name is global.
        /// `LARP_PGO_TEST_DIR` picks the folder (`build-pgo.py selftest` merges it).
        #[test]
        fn writes_alternate_and_survive_a_reset() {
            assert_eq!(pgo_canary(0x5047_4f31), 0x5047_4f31u32.rotate_left(7));
            let dir = std::env::var_os("LARP_PGO_TEST_DIR").map_or_else(
                || std::env::temp_dir().join(format!("larp-pgo-test-{}", std::process::id())),
                std::path::PathBuf::from,
            );
            std::fs::create_dir_all(&dir).unwrap();
            let pid = std::process::id();
            let mut writer = Writer::new(&dir, pid).unwrap();
            assert_eq!(writer.write(), 0);
            assert_eq!(writer.write(), 0);
            for slot in 0..2 {
                assert_eq!(magic(&super::slot_path(&dir, pid, slot)), RAW_MAGIC);
            }
            reset("test");
            assert_eq!(pgo_canary(0x5047_4f31), 0x5047_4f31u32.rotate_left(7));
            assert_eq!(writer.write(), 0);
            // Kept: the runtime's exit write goes to the last name (slot 0).
            assert_eq!(magic(&super::slot_path(&dir, pid, 0)), RAW_MAGIC);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flush_interval() {
        let d = |s| Some(Duration::from_secs(s));
        assert_eq!(flush_every(None), d(DEFAULT_FLUSH_SECS));
        assert_eq!(flush_every(Some("")), d(DEFAULT_FLUSH_SECS));
        assert_eq!(flush_every(Some(" 5 ")), d(5));
        assert_eq!(flush_every(Some("x")), d(DEFAULT_FLUSH_SECS));
        assert_eq!(flush_every(Some("0")), None);
    }

    #[test]
    fn reset_delay() {
        assert_eq!(reset_after(None), None);
        assert_eq!(reset_after(Some("0")), None);
        assert_eq!(reset_after(Some("-3")), None);
        assert_eq!(reset_after(Some("90")), Some(Duration::from_secs(90)));
    }

    #[test]
    fn folder_order() {
        assert_eq!(out_dir(Some(OsStr::new(r"D:\p")), Some(r"C:\b")), PathBuf::from(r"D:\p"));
        assert_eq!(out_dir(Some(OsStr::new("")), Some(r"C:\b")), PathBuf::from(r"C:\b"));
        assert_eq!(out_dir(None, None), std::env::temp_dir().join("larp-pgo"));
        assert_eq!(slot_path(Path::new(r"C:\b"), 42, 1), PathBuf::from(r"C:\b\vir-42-1.profraw"));
    }

    #[test]
    fn trigger_fires_on_change_only() {
        let path = std::env::temp_dir().join(format!("larp-pgo-trigger-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut trigger = Trigger::new(path.clone());
        assert!(!trigger.fired());
        let file = std::fs::File::create(&path).unwrap();
        assert!(trigger.fired());
        assert!(!trigger.fired());
        file.set_modified(SystemTime::now() + Duration::from_secs(60)).unwrap();
        assert!(trigger.fired());
        drop(file);
        // A file that already exists when watching starts does not fire.
        assert!(!Trigger::new(path.clone()).fired());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn canary_and_start() {
        // Off in a normal build: the plain path, and `start` does nothing.
        #[cfg(not(larp_pgo_gen))]
        assert_eq!(pgo_canary(0x5047_4f31), 0x5047_4f31u32.wrapping_mul(3));
        assert_eq!(pgo_canary(2), 6);
        #[cfg(not(larp_pgo_gen))]
        start();
    }
}
