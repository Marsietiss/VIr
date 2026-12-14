//! PIPELINE-SPEED-1: an offline measurement on the card of how fast the driver makes mesh and
//! pixel pipelines it has never seen, by threads and by processes. Not part of any run: one
//! ignored test, started by name with its environment.
//!
//! `LARP_OFFLINE_DIR` is a copy of a `pipelines` folder (`created-pipelines.bin`,
//! `created-shaders.bin`); nothing is written to it. The pipelines are the listed ones with a
//! mesh and a pixel stage. Every pipeline of an arm has a pixel program of its own, and a
//! program belongs to one arm only (`LARP_OFFLINE_ARM` of `LARP_OFFLINE_ARMS`), so no arm
//! finds what another arm compiled, whatever the driver kept. No blob store is set: every
//! creation compiles. Windows' cache of driver compilations and the driver's own are asked
//! off for the device (`ShaderCacheControl`; the second is a hint).
//!
//! The shaders are translated first, outside the measured time. Then `LARP_OFFLINE_THREADS`
//! threads make the pipelines (`HostPipeline::new`: bindings, root signature, the driver's
//! create), starting at `LARP_OFFLINE_START_AT` (Unix seconds) when given, so that two
//! processes start together. With `LARP_OFFLINE_HALF` (0 or 1) a process takes every second
//! pipeline of its arm. The pipelines are kept until all are made, then let go, with the
//! process's private memory read before, with all alive, and after: what a resident pipeline
//! holds and what its release gives back.
//!
//! A line with the totals goes to stdout and to `LARP_OFFLINE_OUT` (appended), and one line a
//! pipeline to `LARP_OFFLINE_OUT` + `.pipelines.csv`.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::{HostPipeline, Pending};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// FNV-1a, for a split of the programs that is the same in every process.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The process's private bytes.
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a counters structure of the size given, of this process.
    unsafe {
        let mut p: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(),
            p.cb,
        );
        p.PrivateUsage as u64
    }
}

/// The pipelines of arm `arm` of `arms`: mesh and pixel stage, no variant, both programs of
/// this arm, each pixel program once; at most `count`, in the list's order.
fn arm_of(all: &[Arc<Pending>], arm: usize, arms: usize, count: usize) -> Vec<Arc<Pending>> {
    let mine = |hash: &str| fnv(hash) % arms as u64 == arm as u64;
    let mut pixels = HashSet::new();
    all.iter()
        .filter(|p| p.base.is_none() && p.graphics.is_some() && p.shaders.len() == 2)
        .filter(|p| {
            let stage = |name| p.shaders.iter().find(|s| s.stage == name);
            match (stage("mesh"), stage("pixel")) {
                (Some(mesh), Some(pixel)) => {
                    mine(&mesh.hash) && mine(&pixel.hash) && pixels.insert(pixel.hash.clone())
                }
                _ => false,
            }
        })
        .take(count)
        .cloned()
        .collect()
}

/// Runs `work(index)` for every index below `n` on `threads` threads.
fn on_threads(threads: usize, n: usize, work: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            });
        }
    });
}

#[test]
#[ignore = "requires a D3D12 device and LARP_OFFLINE_DIR; run by name with --nocapture"]
fn offline_make_speed() {
    let Some(dir) = std::env::var_os("LARP_OFFLINE_DIR").map(PathBuf::from) else {
        println!("offline: LARP_OFFLINE_DIR is not set");
        return;
    };
    let threads = env_usize("LARP_OFFLINE_THREADS", 8);
    let count = env_usize("LARP_OFFLINE_COUNT", 300);
    let arms = env_usize("LARP_OFFLINE_ARMS", 4).max(1);
    let arm = env_usize("LARP_OFFLINE_ARM", 0);
    let half = std::env::var("LARP_OFFLINE_HALF")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    let label = std::env::var("LARP_OFFLINE_LABEL").unwrap_or_default();

    let began = Instant::now();
    let mut all: Vec<Arc<Pending>> = Vec::new();
    super::super::created::read_listed(&dir, |pending| {
        let pending = Arc::new(pending);
        all.push(pending.clone());
        pending
    })
    .expect("the list and its shaders");
    // How many listed pipelines use each program.
    let mut uses: HashMap<String, u32> = HashMap::new();
    for p in &all {
        for s in &p.shaders {
            *uses.entry(s.hash.clone()).or_default() += 1;
        }
    }
    let mut set = arm_of(&all, arm, arms, count);
    if let Some(half) = half {
        set = set
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == half % 2)
            .map(|(_, p)| p)
            .collect();
    }
    let read_s = began.elapsed().as_secs_f64();
    assert!(!set.is_empty(), "no pipeline in this arm");

    // As `larp run` does before any program is translated (`LARP_SHADER_REPLACE=0`: none).
    crate::shader_replace::open("").expect("the replacement shaders' folder");
    let host = crate::host::host().expect("the host device");
    {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        let device9 = host.device.cast::<ID3D12Device9>().expect("ID3D12Device9");
        for (kind, name) in [
            (
                D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER,
                "Windows' cache of driver compilations",
            ),
            (
                D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED,
                "the driver's own cache (a hint)",
            ),
        ] {
            // SAFETY: live device, one documented cache kind and one control flag; nothing is cleared.
            let off = unsafe {
                device9.ShaderCacheControl(kind, D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE)
            };
            println!("offline: {name}: switched off: {off:?}");
        }
    }

    // The translations, outside the measured time.
    let shaders: Vec<_> = {
        let mut seen = HashSet::new();
        set.iter()
            .flat_map(|p| p.shaders.iter())
            .filter(|s| seen.insert(s.hash.clone()))
            .cloned()
            .collect()
    };
    let translating = Instant::now();
    let untranslated = AtomicUsize::new(0);
    on_threads(threads.max(8), shaders.len(), |i| {
        if shaders[i].translated().is_none() {
            untranslated.fetch_add(1, Relaxed);
        }
    });
    let translate_s = translating.elapsed().as_secs_f64();

    // Two processes start together.
    let mut late_s = 0.0;
    if let Some(at) = std::env::var("LARP_OFFLINE_START_AT")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        let at = UNIX_EPOCH + Duration::from_secs(at);
        match at.duration_since(SystemTime::now()) {
            Ok(wait) => std::thread::sleep(wait),
            Err(e) => late_s = e.duration().as_secs_f64(),
        }
    }

    let made: Vec<Mutex<Option<HostPipeline>>> = set.iter().map(|_| Mutex::new(None)).collect();
    let took_ns: Vec<AtomicU64> = set.iter().map(|_| AtomicU64::new(0)).collect();
    let private_before = private_bytes();
    let cpu_before = super::stagetimes::process_cpu_us();
    let driver_before = super::super::blobs::stages();
    let started = Instant::now();
    on_threads(threads, set.len(), |i| {
        let p = &set[i];
        let t = Instant::now();
        let pipeline = HostPipeline::new(&p.shaders, p.graphics.as_deref(), false);
        took_ns[i].store(t.elapsed().as_nanos() as u64, Relaxed);
        *made[i].lock().unwrap() = pipeline;
    });
    let wall_s = started.elapsed().as_secs_f64();
    let cpu_s = (super::stagetimes::process_cpu_us() - cpu_before) as f64 / 1e6;
    let driver_after = super::super::blobs::stages();
    let driver = |s: &super::super::blobs::Stages| {
        s.without.iter().fold((0, 0), |a, k| (a.0 + k.0, a.1 + k.1))
    };
    let (driver_n, driver_ns) = {
        let (a, b) = (driver(&driver_before), driver(&driver_after));
        (b.0 - a.0, b.1 - a.1)
    };
    let ok = made.iter().filter(|m| m.lock().unwrap().is_some()).count();
    let private_alive = private_bytes();
    for m in &made {
        m.lock().unwrap().take();
    }
    std::thread::sleep(Duration::from_secs(3));
    let private_released = private_bytes();

    let worker_s: f64 = took_ns.iter().map(|t| t.load(Relaxed) as f64 / 1e9).sum();
    let mut sorted: Vec<u64> = took_ns.iter().map(|t| t.load(Relaxed)).collect();
    sorted.sort_unstable();
    let ms = |ns: u64| ns as f64 / 1e6;
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let line = format!(
        "offline label={label} pid={} arm={arm}/{arms} half={half:?} threads={threads} pipelines={} made={ok} \
         untranslated_shaders={} read_s={read_s:.1} translate_s={translate_s:.1} late_s={late_s:.1} \
         wall_s={wall_s:.2} per_s={:.1} cpu_s={cpu_s:.1} cores_busy={:.2} worker_s={worker_s:.1} \
         worker_ms_each={:.0} median_ms={:.0} p90_ms={:.0} max_ms={:.0} driver_creates={driver_n} \
         driver_s={:.1} private_before_mb={:.0} alive_mb={:.0} released_mb={:.0} held_kb_each={:.0} \
         regained_kb_each={:.0}",
        std::process::id(),
        set.len(),
        untranslated.load(Relaxed),
        set.len() as f64 / wall_s,
        cpu_s / wall_s,
        worker_s * 1000.0 / set.len() as f64,
        ms(sorted[sorted.len() / 2]),
        ms(sorted[sorted.len() * 9 / 10]),
        ms(*sorted.last().unwrap()),
        driver_ns as f64 / 1e6,
        mb(private_before),
        mb(private_alive),
        mb(private_released),
        (private_alive as f64 - private_before as f64) / 1024.0 / ok.max(1) as f64,
        (private_alive as f64 - private_released as f64) / 1024.0 / ok.max(1) as f64,
    );
    println!("{line}");
    if let Some(out) = std::env::var_os("LARP_OFFLINE_OUT").map(PathBuf::from) {
        let append = |path: PathBuf, text: String| {
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("the output");
            file.write_all(text.as_bytes()).expect("the output");
        };
        append(out.clone(), format!("{line}\n"));
        let mut rows = String::new();
        for (p, took) in set.iter().zip(&took_ns) {
            let stage = |name| p.shaders.iter().find(|s| s.stage == name).expect("stage");
            let (mesh, pixel) = (stage("mesh"), stage("pixel"));
            let dxil = |s: &super::Shader| s.translated().map_or(0, |t| t.host.dxil.len());
            rows += &format!(
                "{label},{arm},{threads},{:.1},{},{},{},{},{},{},{},{}\n",
                ms(took.load(Relaxed)),
                mesh.hash,
                pixel.hash,
                mesh.container.len(),
                pixel.container.len(),
                dxil(mesh),
                dxil(pixel),
                uses.get(&mesh.hash).copied().unwrap_or(0),
                uses.get(&pixel.hash).copied().unwrap_or(0),
            );
        }
        let mut csv = out.into_os_string();
        csv.push(".pipelines.csv");
        append(PathBuf::from(csv), rows);
    }
    // `LARP_OFFLINE_DUMP`: the translated programs of the slowest and of the fastest pipelines
    // of this arm (`LARP_OFFLINE_DUMP_EACH` of each, default 40), to be read with a
    // disassembler: what the slow ones have in common. A scratch folder; never committed.
    if let Some(dump) = std::env::var_os("LARP_OFFLINE_DUMP").map(PathBuf::from) {
        let each = env_usize("LARP_OFFLINE_DUMP_EACH", 40);
        let mut order: Vec<usize> = (0..set.len()).collect();
        order.sort_unstable_by_key(|&i| std::cmp::Reverse(took_ns[i].load(Relaxed)));
        let picked: HashSet<usize> = order
            .iter()
            .take(each)
            .chain(order.iter().rev().take(each))
            .copied()
            .collect();
        std::fs::create_dir_all(&dump).expect("the dump folder");
        for i in picked {
            for shader in &set[i].shaders {
                let path = dump.join(format!("{}-{}.dxil", shader.stage, shader.hash));
                if let (false, Some(t)) = (path.exists(), shader.translated()) {
                    std::fs::write(path, &t.host.dxil).expect("the dump");
                }
            }
        }
    }
}
