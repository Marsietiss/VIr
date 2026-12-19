// Shared acquire fence across independent view slots (VODKA 8a34cee).
pub(crate) fn batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_DESCRIPTOR_BATCH").as_deref() == Ok("1"))
}

pub(crate) fn table_batch(table: u64, entries: &[u32], mask: u32, limit: u32, out: &mut [[u64; 4]]) {
    read_records_batch(entries, out, |e| {
        let k = e & mask;
        if k >= limit { 0 } else { table.checked_add(u64::from(k) * 32).unwrap_or(0) }
    }, read_words::<8>);
}

#[test]
fn snapshot_skips_missing_and_crosses_chunk() {
    let mut out = [[1u64; 4]; 35];
    read_records_batch(&[32u64; 35], &mut out, |&h| h, |_| [0; 8]);
    assert_eq!(out, [[0; 4]; 35]);
    table_batch(32, &[1, 2], 255, 1, &mut out[..2]);
    assert_eq!(out[..2], [[0; 4]; 2]);
}

fn read_records_batch<T>(
    entries: &[T],
    out: &mut [[u64; 4]],
    handle_of: impl Fn(&T) -> u64,
    mut read: impl FnMut(u64) -> [u32; 8],
) {
    use std::sync::atomic::Ordering;
    const CHUNK: usize = 32;
    debug_assert_eq!(entries.len(), out.len());
    let mut pending = [(0, &STRIPE[0].0, 0); CHUNK];
    for (entries, out) in entries.chunks(CHUNK).zip(out.chunks_mut(CHUNK)) {
        let batch = &mut pending[..entries.len()];
        for (slot, entry) in batch.iter_mut().zip(entries) {
            let handle = handle_of(entry);
            let counter = stripe(handle);
            *slot = (handle, counter, counter.load(Ordering::Acquire));
        }
        for (&(handle, _, before), words) in batch.iter().zip(out.iter_mut()) {
            if handle == 0 || handle > u64::MAX - 31 {
                *words = [0; 4];
            } else if before & (STRIPE_DONE - 1) == 0 {
                // SAFETY: eight u32s and four u64s have identical size and validity.
                *words = unsafe { std::mem::transmute(read(handle)) };
            }
        }
        // Pair with writing()'s release fence before validating every counter.
        std::sync::atomic::fence(Ordering::Acquire);
        for (&(handle, counter, before), words) in batch.iter().zip(out) {
            if (before & (STRIPE_DONE - 1) != 0 || counter.load(Ordering::Relaxed) != before)
                && handle != 0
                && handle <= u64::MAX - 31
            {
                // Reuse the single-record reader's spin, yield and park policy.
                // SAFETY: same array conversion as above.
                *words = unsafe { std::mem::transmute(read_record::<8>(handle)) };
            }
        }
    }
}

