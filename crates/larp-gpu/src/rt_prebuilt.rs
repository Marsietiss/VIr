// VODKA a88725f, 658fe2e. Here immutable builds get fresh leases.
// The lease identity is the generation, including when a name is reused.
pub(crate) fn prebuilt_compaction() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RT_PREBUILT_COMPACT").as_deref() == Ok("1")
        && larp_shader::emit::host_nvidia() && !crate::host::on_wine())
}

struct PendingCompact {
    name: u64,
    source: Arc<Lease>,
    dest: Arc<Lease>,
}
static COMPACT_QUEUE: Mutex<Vec<PendingCompact>> = Mutex::new(Vec::new());
static COMPACT_SAVED: AtomicU64 = AtomicU64::new(0);

fn compact_ready(submitted: u64, finished: u64, bytes: u64, capacity: u64) -> bool {
    submitted != 0 && submitted <= finished && bytes != 0
        && bytes <= capacity.saturating_mul(9) / 10
}

fn compact_prebuilt(l: &HostList, l4: &ID3D12GraphicsCommandList4) {
    let Ok(mut pending) = COMPACT_QUEUE.try_lock() else { return };
    let finished = crate::host::finished();
    // Bound old lease residency between sweeps and avoid repeated full
    // scans while the same set of submissions is still in flight.
    static LAST: AtomicU64 = AtomicU64::new(0);
    if pending.len() >= 64 || LAST.load(Ordering::Relaxed) == finished { return; }
    let Ok(map) = MAP.try_read() else { return };
    LAST.store(finished, Ordering::Relaxed);
    let Some(entries) = map.as_ref() else { return };
    let mut batch = Vec::new();
    for (&name, s) in entries {
        if s.top || s.updatable || !s.compactable { continue; }
        let Some(src) = &s.lease else { continue };
        let Some(stamp) = &src.submitted else { continue };
        let sent = stamp.load(Ordering::Acquire);
        if sent == 0 || sent > finished || pending.iter().any(|p| Arc::ptr_eq(&p.source, src)) { continue; }
        let Some(bytes) = s.compacted_size() else { continue };
        if compact_ready(sent, finished, bytes, src.len) {
            batch.push((name, src.clone(), bytes));
            if batch.len() == 16 || pending.len() + batch.len() == 64 { break; }
        }
    }
    drop(map);
    for (name, source, bytes) in batch {
        let Some(dest) = Lease::take(bytes).map(Arc::new) else { break };
        let Some(stamp) = dest.submitted.as_ref() else { break };
        l.hold(Box::new(source.clone()));
        l.hold(Box::new(dest.clone()));
        l.stamp_rt(stamp.clone());
        l.note_rt_write();
        l.noted_barrier();
        // SAFETY: disjoint ranges held by the recording. The immutable
        // source build completed before its postbuild qword was read.
        unsafe {
            l4.ResourceBarrier(&[uav_barrier()]);
            l4.CopyRaytracingAccelerationStructure(dest.gpu, source.gpu,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
            l4.ResourceBarrier(&[uav_barrier()]);
        }
        pending.push(PendingCompact { name, source, dest });
    }
}

fn land_compactions() {
    let Ok(mut pending) = COMPACT_QUEUE.try_lock() else { return };
    if pending.is_empty() { return; }
    let finished = crate::host::finished();
    let mut map = map();
    pending.retain(|p| {
        let stamp = p.dest.submitted.as_ref().unwrap();
        let sent = stamp.load(Ordering::Acquire);
        // Only the lease still owns the zero stamp after an unsent list resets.
        if sent == 0 { return Arc::strong_count(stamp) > 1; }
        if sent > finished { return true; }
        let Some(s) = map.as_mut().and_then(|m| m.get_mut(&p.name)) else { return false };
        if !s.lease.as_ref().is_some_and(|src| Arc::ptr_eq(src, &p.source)) { return false; }
        s.resource = p.dest.resource.clone();
        s.gpu = p.dest.gpu;
        s.size = p.dest.len;
        s.lease = Some(p.dest.clone());
        s.compactable = false;
        s.compacted = None;
        s.build_flags &= !ALLOW_COMPACTION;
        BOTTOMS.fetch_add(1, Ordering::Relaxed);
        COMPACT_SAVED.fetch_add(p.source.len - p.dest.len, Ordering::Relaxed);
        false
    });
}

fn take_stale<T>(cache: &Mutex<Option<(u64, T)>>, current: u64, previous: &AtomicU64) -> Option<(u64, T)> {
    let cutoff = previous.swap(current, Ordering::Relaxed).min(current);
    cache.try_lock().ok()?.take_if(|(at, _)| *at < cutoff)
}

#[test]
fn stale_tables_require_two_sweeps_and_keep_recordings() {
    let prev = AtomicU64::new(0);
    let recorded = Arc::new(42);
    let cache = Mutex::new(Some((3, recorded.clone())));
    assert!(take_stale(&cache, 4, &prev).is_none());
    *cache.lock().unwrap() = Some((4, recorded.clone()));
    assert!(take_stale(&cache, 5, &prev).is_none());
    assert!(take_stale(&cache, 5, &prev).is_some());
    assert_eq!(Arc::strong_count(&recorded), 1);
}

pub(crate) fn maintain_prebuilt() {
    static TRIM: OnceLock<bool> = OnceLock::new();
    static LEDGER: OnceLock<bool> = OnceLock::new();
    if prebuilt_compaction() { land_compactions(); }
    if *TRIM.get_or_init(|| std::env::var("LARP_RT_STALE_TRIM").as_deref() == Ok("1")) {
        static PREVIOUS: AtomicU64 = AtomicU64::new(0);
        if let Some(old) = take_stale(&LIVE, BOTTOMS.load(Ordering::Acquire), &PREVIOUS) {
            crate::host::retire(old);
        }
    }
    if *LEDGER.get_or_init(|| std::env::var("LARP_RT_LEDGER").as_deref() == Ok("1")) {
        let (leased, slab_bytes) = {
            let s = slabs();
            (s.leased, s.by_id.values().map(|b| b.len).sum::<u64>())
        };
        let (committed, reserved) = blocks().by_gpu.values().fold((0u64, 0u64), |(c, r), b|
            if b.sparse.is_some() { (c, r + b.width) } else { (c + b.width, r) });
        tracing::info!(leased, slab_bytes, committed, reserved,
            compact_saved_total = COMPACT_SAVED.load(Ordering::Relaxed), "RT memory bytes");
    }
}

#[test]
fn compact_only_completed_worthwhile_ranges() {
    assert!(!compact_ready(0, 5, 800, 1000));
    assert!(!compact_ready(6, 5, 800, 1000));
    assert!(!compact_ready(5, 5, 0, 1000));
    assert!(!compact_ready(5, 5, 901, 1000));
    assert!(compact_ready(5, 5, 900, 1000));
}
