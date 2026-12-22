//! Record the expensive CopyBufferRegion calls on two independently leased
//! command lists. Only the submitting thread touches the queue or its fences.
use super::*;

pub(super) fn enabled(n: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    n >= 512 && *ON.get_or_init(|| larp_core::switch::on("LARP_COPY_RECORD_SPLIT"))
}

type Op = (usize, usize, u64); // run, copy index, merged length

fn record(
    list: &ID3D12GraphicsCommandList,
    copies: &[CopyRef<'_>],
    ops: &[Op],
) -> windows::core::Result<()> {
    let global = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COPY,
        SyncAfter: D3D12_BARRIER_SYNC_COPY,
        AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
        AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: &global,
        },
    };
    let mut previous = ops[0].0;
    let mut enhanced = None;
    for &(run, i, len) in ops {
        // SAFETY: this recorder exclusively owns the open list. The scope
        // joins before submission and the caller retains both resources.
        unsafe {
            if run != previous {
                let v7 = match &enhanced {
                    Some(v) => v,
                    None => enhanced.insert(list.cast::<ID3D12GraphicsCommandList7>()?),
                };
                v7.Barrier(&[group]);
                previous = run;
            }
            let c = &copies[i];
            list.CopyBufferRegion(c.to, c.at, c.from, c.offset, len);
        }
    }
    // SAFETY: all commands have been recorded by this thread.
    unsafe { list.Close() }
}

impl Host {
    pub(super) fn split_copies(
        &self,
        number: u64,
        copies: &[CopyRef<'_>],
        runs: &mut copy_stream::Runs,
        info: impl Fn(usize) -> copy_stream::Info,
        batch: bool,
        observed: &mut impl FnMut(usize),
    ) -> bool {
        let count = runs.len();
        if count > 1 && !batch {
            return false;
        }
        let ops = plan(runs, info, batch, copies.len());
        if ops.len() < 512 {
            return false;
        }
        let Some(left) = self.copy_list() else {
            return false;
        };
        if count > 1 && left.1.cast::<ID3D12GraphicsCommandList7>().is_err() {
            // SAFETY: empty open list, never submitted.
            let _ = unsafe { left.1.Close() };
            return false;
        }
        let Some(right) = self.copy_list() else {
            // SAFETY: empty open list, never submitted.
            let _ = unsafe { left.1.Close() };
            return false;
        };
        static ACTIVE: std::sync::Once = std::sync::Once::new();
        ACTIVE.call_once(|| tracing::info!("LARP_COPY_RECORD_SPLIT=1 active: recording the first split copy batch"));
        let (a, b) = ops.split_at(ops.len() / 2);
        let sent = crate::submitzones::host(|| -> windows::core::Result<()> {
            std::thread::scope(|scope| -> windows::core::Result<()> {
                let worker =
                    std::thread::Builder::new().spawn_scoped(scope, || record(&left.1, copies, a));
                record(&right.1, copies, b)?;
                match worker {
                    Ok(job) => job.join().expect("copy recorder panicked"),
                    Err(_) => record(&left.1, copies, a),
                }
            })?;
            let lists = [
                Some(left.1.cast::<ID3D12CommandList>()?),
                Some(right.1.cast()?),
            ];
            // SAFETY: closed lists with distinct allocator leases. A single
            // run is disjoint. For multiple runs use separate queue executes
            // as in the legacy path, ordering even a boundary between runs.
            unsafe {
                self.copy_queue_op();
                if count == 1 {
                    Ecl::Copies.during(0, lists.len(), || self.copy_queue.ExecuteCommandLists(&lists));
                } else {
                    Ecl::Copies.during(0, 1, || self.copy_queue.ExecuteCommandLists(&lists[..1]));
                    self.copy_queue_op();
                    Ecl::Copies.during(0, 1, || self.copy_queue.ExecuteCommandLists(&lists[1..]));
                }
            }
            Ok(())
        });
        if let Err(e) = sent {
            fail(format_args!("split copy recording failed ({e})"));
        }
        keep_copy(number, left);
        keep_copy(number, right);
        let mut local = [0u64; 2 * COPY_CLASSES];
        for &(_, i, len) in &ops {
            observed(i);
            let at = 2 * copies[i].class as usize;
            local[at] += 1;
            local[at + 1] += len;
        }
        for (i, n) in local.into_iter().enumerate() {
            if n != 0 {
                COPY_COUNTS[i].fetch_add(n, Ordering::Relaxed);
            }
        }
        COPY_COUNTS[COPY_LIST_COUNT].fetch_add(2, Ordering::Relaxed);
        COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
        true
    }
}

fn plan(
    runs: &mut copy_stream::Runs,
    info: impl Fn(usize) -> copy_stream::Info,
    batch: bool,
    n: usize,
) -> Vec<Op> {
    let mut ops = Vec::with_capacity(n);
    for run in 0..runs.len() {
        runs.emit(run, &info, batch, |i, len| ops.push((run, i, len)));
    }
    ops
}

#[test]
fn split_preserves_barriers_and_merged_lengths() {
    // First two copies coalesce. A later overlapping write stays behind the barrier.
    let rows = [(1, 2, 0, 0, 4, 0), (1, 2, 4, 4, 4, 0), (1, 2, 2, 20, 3, 0)];
    for batch in [false, true] {
        let mut runs = copy_stream::Runs::Indexed(vec![vec![0, 1], vec![2]]);
        let ops = plan(&mut runs, |i| rows[i], batch, rows.len());
        let expected = if batch {
            vec![(0, 0, 8), (1, 2, 3)]
        } else {
            vec![(0, 0, 4), (0, 1, 4), (1, 2, 3)]
        };
        assert_eq!(ops, expected);
    }
}
