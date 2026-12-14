#[path = "../build_support/shader_sources.rs"]
mod shader_sources;

#[test]
fn missing_replacement_sources_are_an_error() {
    let root = std::env::temp_dir().join(format!(
        "larp-build-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after Unix epoch")
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).expect("temporary test directory");
    let missing = root.join("missing-replacement-sources");
    let error = shader_sources::source_files(&missing).unwrap_err();
    let _ = std::fs::remove_dir_all(&root);
    assert!(error.contains("cannot read replacement shader sources"));
    assert!(error.contains(&*missing.to_string_lossy()));
}

#[test]
fn an_error_while_listing_is_an_error() {
    let sources = std::path::Path::new("shaders/replace");
    let entries = vec![
        Ok(sources.join("0123456789abcdef.compute.views")),
        Err(std::io::Error::other("injected read error")),
        Ok(sources.join("fedcba9876543210.pixel.hlsl")),
    ];
    let error = shader_sources::collect_paths(sources, entries.into_iter()).unwrap_err();
    assert!(error.contains("cannot enumerate replacement shader sources"));
    assert!(error.contains("injected read error"));
}

#[test]
fn a_full_listing_keeps_every_path() {
    let sources = std::path::Path::new("shaders/replace");
    let paths = vec![
        sources.join("0123456789abcdef.compute.views"),
        sources.join("fedcba9876543210.pixel.hlsl"),
    ];
    let listed = shader_sources::collect_paths(sources, paths.clone().into_iter().map(Ok)).unwrap();
    assert_eq!(listed, paths);
}

#[test]
fn a_define_is_found_through_quoted_includes_and_nowhere_else() {
    use std::path::{Path, PathBuf};
    let dir = Path::new("shaders/replace");
    let files = [
        (dir.join("counts.hlsli"), "#ifdef LARP_RT_COUNTS\nRWByteAddressBuffer c : register(u252, space1);\n#endif\n"),
        (dir.join("outer.hlsli"), "  #include \"counts.hlsli\"\n"),
        (dir.join("loop.hlsli"), "#include \"loop.hlsli\"\n"),
        (dir.join("plain.hlsli"), "float f;\n"),
    ];
    let reads: std::cell::RefCell<Vec<PathBuf>> = std::cell::RefCell::default();
    let mut read = |path: &Path| {
        reads.borrow_mut().push(path.to_owned());
        files.iter().find(|(p, _)| p == path).map(|(_, text)| (*text).to_owned())
    };
    let needle = "LARP_RT_COUNTS";
    assert!(shader_sources::mentions("#ifdef LARP_RT_COUNTS\n#endif\n", dir, needle, &mut read));
    assert!(shader_sources::mentions("#include \"counts.hlsli\"\nvoid main() {}\n", dir, needle, &mut read));
    // Two levels down.
    assert!(shader_sources::mentions("#include \"outer.hlsli\"\n", dir, needle, &mut read));
    // An include of itself is read once, and a file that does not read holds nothing.
    reads.borrow_mut().clear();
    assert!(!shader_sources::mentions(
        "#include \"loop.hlsli\"\n#include \"missing.hlsli\"\n#include \"plain.hlsli\"\n",
        dir,
        needle,
        &mut read
    ));
    assert_eq!(*reads.borrow(), vec![dir.join("loop.hlsli"), dir.join("missing.hlsli"), dir.join("plain.hlsli")]);
    // A system include (<...>) is not one of ours.
    assert!(!shader_sources::mentions("#include <counts.hlsli>\n", dir, needle, &mut read));
}

#[test]
fn collect_shader_inputs_tracks_subdirectories_files_and_includes() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-shader-inputs-{}-{nonce}", std::process::id()));
    let replace = root.join("replace");
    std::fs::create_dir_all(&replace).unwrap();
    let header = root.join("common.hlsli");
    let header_h = root.join("defs.h");
    let hlsl = replace.join("0123456789abcdef.compute.hlsl");
    let views = replace.join("0123456789abcdef.compute.views");
    let iface = replace.join("0123456789abcdef.compute.interface");
    let decoy = replace.join("notes.txt");
    for p in [&header, &header_h, &hlsl, &views, &iface, &decoy] {
        std::fs::write(p, b"test").unwrap();
    }

    let got = shader_sources::collect_shader_inputs(&root).unwrap();
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(got.dirs, vec![root, replace]);
    assert!(got.files.contains(&header));
    assert!(got.files.contains(&header_h));
    assert!(got.files.contains(&hlsl));
    assert!(got.files.contains(&views));
    assert!(got.files.contains(&iface));
    assert!(!got.files.contains(&decoy));
    assert_eq!(got.includes, vec![header, header_h]);
}

#[test]
fn sync_sidecar_updates_changed_bytes_even_when_destination_is_newer() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-sidecar-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let src = root.join("e4a9f58e3acfcf7b.compute.interface");
    let dst = root.join("out.interface");
    std::fs::write(&src, b"new-interface-bytes").unwrap();

    // Copies missing destination and leaves no leftover temp dir or files.
    assert!(shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"new-interface-bytes");
    assert!(!root.join(".sync-tmp").exists());

    // Matching bytes keep the destination untouched (including its mtime).
    let older = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(older).unwrap();
    assert!(!shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::metadata(&dst).unwrap().modified().unwrap(), older);

    // Blind spot: stale destination with a NEWER mtime than source must still update when bytes differ.
    let newer = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_005_000);
    std::fs::write(&dst, b"stale-interface-bytes").unwrap();
    std::fs::OpenOptions::new().write(true).open(&src).unwrap().set_modified(older).unwrap();
    std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(newer).unwrap();
    assert!(shader_sources::sync_sidecar(&src, &dst).unwrap());
    assert_eq!(std::fs::read(&dst).unwrap(), b"new-interface-bytes");
    assert!(!root.join(".sync-tmp").exists());

    // Missing source returns an error instead of touching destination or leaving temp files.
    let missing = root.join("missing.views");
    assert!(shader_sources::sync_sidecar(&missing, &dst).is_err());
    assert!(!root.join(".sync-tmp").exists());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sync_sidecar_handles_concurrent_writers() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-concurrent-{}-{nonce}", std::process::id()));
    let out_dir = root.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let src = root.join("e4a9f58e3acfcf7b.compute.interface");
    let dst = out_dir.join("e4a9f58e3acfcf7b.compute.interface");
    let expected = b"concurrent-interface-payload-v1";
    std::fs::write(&src, expected).unwrap();

    const WORKERS: usize = 8;
    for case in ["missing_dst", "stale_newer_dst"] {
        if case == "stale_newer_dst" {
            std::fs::write(&dst, b"stale").unwrap();
            let future = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
            std::fs::OpenOptions::new().write(true).open(&dst).unwrap().set_modified(future).unwrap();
        }
        let barrier = std::sync::Barrier::new(WORKERS);
        let outcomes: Vec<Result<bool, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        shader_sources::sync_sidecar(&src, &dst)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for outcome in outcomes {
            outcome.unwrap_or_else(|e| panic!("{case}: concurrent sync_sidecar failed: {e}"));
        }
        assert_eq!(std::fs::read(&dst).unwrap(), expected, "{case}");
        let entries: Vec<_> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("e4a9f58e3acfcf7b.compute.interface")], "{case}: stray files left");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sync_sidecar_handles_concurrent_multi_file_batches() {
    use std::time::{Duration, SystemTime};

    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let root = std::env::temp_dir().join(format!("larp-sync-batch-{}-{nonce}", std::process::id()));
    let src_dir = root.join("src");
    let out_dir = root.join("out");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    const FILES: usize = 64;
    const WORKERS: usize = 4;
    let sources: Vec<(std::path::PathBuf, std::path::PathBuf, Vec<u8>)> = (0..FILES)
        .map(|i| {
            let name = format!("{i:016x}.compute.views");
            let src = src_dir.join(&name);
            let dst = out_dir.join(&name);
            let payload = format!("sidecar-batch-{i}").into_bytes();
            std::fs::write(&src, &payload).unwrap();
            (src, dst, payload)
        })
        .collect();

    for pass in ["initial_create", "overwrite_stale"] {
        if pass == "overwrite_stale" {
            let future = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
            for (_, dst, _) in &sources {
                std::fs::write(dst, b"stale").unwrap();
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(dst)
                    .unwrap()
                    .set_modified(future)
                    .unwrap();
            }
        }
        let barrier = std::sync::Barrier::new(WORKERS);
        let outcomes: Vec<Result<(), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..WORKERS)
                .map(|_| {
                    s.spawn(|| {
                        barrier.wait();
                        for (src, dst, _) in &sources {
                            shader_sources::sync_sidecar(src, dst)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for outcome in outcomes {
            outcome.unwrap_or_else(|e| panic!("{pass}: concurrent batch failed: {e}"));
        }
        for (_, dst, expected) in &sources {
            assert_eq!(std::fs::read(dst).unwrap(), *expected, "{pass}");
        }
        let mut names: Vec<_> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        let expected_names: Vec<_> = (0..FILES).map(|i| format!("{i:016x}.compute.views")).collect();
        assert_eq!(names, expected_names, "{pass}: stray entries left in out_dir");
    }

    let _ = std::fs::remove_dir_all(&root);
}
