//! The page files in use and the system's paging, for the once-a-minute memory report
//! (`crate::memdiag`). From upstream's `larp_core::commit` (#409); the commit limit and the
//! page files' growth are read in `crate::pipeline::make`.

/// System-wide page-file bytes currently in use and current total page-file
/// size across every page file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageFileUsage {
    /// Bytes currently in use across all page files (`TotalInUse`).
    pub in_use: u64,
    /// Current total size of all page files (`TotalSize`).
    pub size: u64,
    /// Number of page files reported (0 when paging is disabled).
    pub count: usize,
}

/// Sums `(in_use, size)` pairs across page files.
fn page_file_usage_of(files: &[(u64, u64)]) -> PageFileUsage {
    let mut in_use = 0u64;
    let mut size = 0u64;
    for &(used, total) in files {
        in_use = in_use.saturating_add(used);
        size = size.saturating_add(total);
    }
    PageFileUsage { in_use, size, count: files.len() }
}

/// System-wide page-file bytes in use and total size
/// (`SystemPageFileInformationEx`); `None` when the system does not report its
/// page files (e.g. under Wine).
pub(crate) fn page_file_usage() -> Option<PageFileUsage> {
    /// The entry's first fields; a name and two sizes follow them.
    #[repr(C)]
    struct PageFileInformationEx {
        _next_entry_offset: u32,
        total_size: u32,
        total_in_use: u32,
        _peak_usage: u32,
        _name: [usize; 2],
        _minimum_size: u32,
        _maximum_size: u32,
    }
    const _: () = {
        assert!(size_of::<PageFileInformationEx>() == 40);
        assert!(std::mem::offset_of!(PageFileInformationEx, total_in_use) == 8);
    };
    const SYSTEM_PAGE_FILE_INFORMATION_EX: u32 = 144;
    let page = system_page_size()?;
    // u64s keep the entries aligned. 4 KiB holds about a hundred files; a
    // longer list is asked for again in a buffer its size.
    let mut buffer = vec![0u64; 512];
    let mut returned = 0u32;
    let mut status = 0;
    for _ in 0..3 {
        // SAFETY: the buffer and its byte length describe writable memory.
        status = unsafe {
            NtQuerySystemInformation(
                SYSTEM_PAGE_FILE_INFORMATION_EX,
                buffer.as_mut_ptr().cast(),
                (buffer.len() * 8) as u32,
                &mut returned,
            )
        };
        if status != LENGTH_MISMATCH {
            break;
        }
        buffer = vec![0u64; (returned as usize).div_ceil(8).max(buffer.len() * 2)];
    }
    if status < 0 {
        return None;
    }
    let bytes = (returned as usize).min(buffer.len() * 8);
    let base = buffer.as_ptr().cast::<u8>();
    let entries = crate::pipeline::make::entry_offsets(bytes, size_of::<PageFileInformationEx>(), |at| {
        // SAFETY: inside the buffer, where a whole entry fits; its first
        // field, 8-aligned.
        unsafe { base.add(at).cast::<u32>().read() }
    });
    let files: Vec<(u64, u64)> = entries
        .into_iter()
        .map(|at| {
            // SAFETY: an entry the system wrote inside the buffer, 8-aligned.
            let entry = unsafe { &*base.add(at).cast::<PageFileInformationEx>() };
            let size = |pages: u32| u64::from(pages).saturating_mul(page);
            (size(entry.total_in_use), size(entry.total_size))
        })
        .collect();
    Some(page_file_usage_of(&files))
}

/// `STATUS_INFO_LENGTH_MISMATCH`: the buffer passed to
/// `NtQuerySystemInformation` is too small.
const LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySystemInformation(
        class: u32,
        info: *mut std::ffi::c_void,
        length: u32,
        returned: *mut u32,
    ) -> i32;
}

/// The host's memory page size in bytes (`GetSystemInfo::dwPageSize`), or
/// `None` if Windows reports 0.
fn system_page_size() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    // SAFETY: SYSTEM_INFO is plain POD data; `info` is a writable stack local
    // filled by `GetSystemInfo`.
    let page = unsafe {
        let mut info: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut info);
        u64::from(info.dwPageSize)
    };
    (page != 0).then_some(page)
}

/// System-wide paging activity counters since boot, from
/// `NtQuerySystemInformation(SystemPerformanceInformation)`.
///
/// The four OS counters are 32-bit wrapping totals; use [`Self::delta_since`]
/// to measure activity across an interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SystemPaging {
    /// Host memory page size in bytes (`GetSystemInfo::dwPageSize`).
    pub page_size: u64,
    /// Modified pages written to page files (`DirtyPagesWriteCount`).
    pub pagefile_write_pages: u32,
    /// Page-file write I/O operations (`DirtyWriteIoCount`).
    pub pagefile_write_ios: u32,
    /// Pages read from disk to resolve hard page faults (`PageReadCount`).
    pub hard_fault_read_pages: u32,
    /// Hard-fault page-read I/O operations (`PageReadIoCount`).
    pub hard_fault_read_ios: u32,
}

/// Change in [`SystemPaging`] between two samples, wrapping cleanly across the
/// 32-bit OS counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SystemPagingDelta {
    /// Modified pages written to page files in the interval.
    pub pagefile_write_pages: u64,
    /// Page-file write I/O operations in the interval.
    pub pagefile_write_ios: u64,
    /// Pages read from disk for hard page faults in the interval.
    pub hard_fault_read_pages: u64,
    /// Hard-fault page-read I/O operations in the interval.
    pub hard_fault_read_ios: u64,
}

impl SystemPaging {
    /// Activity between `earlier` and `self`.
    pub(crate) const fn delta_since(self, earlier: SystemPaging) -> SystemPagingDelta {
        SystemPagingDelta {
            pagefile_write_pages: self.pagefile_write_pages.wrapping_sub(earlier.pagefile_write_pages) as u64,
            pagefile_write_ios: self.pagefile_write_ios.wrapping_sub(earlier.pagefile_write_ios) as u64,
            hard_fault_read_pages: self.hard_fault_read_pages.wrapping_sub(earlier.hard_fault_read_pages) as u64,
            hard_fault_read_ios: self.hard_fault_read_ios.wrapping_sub(earlier.hard_fault_read_ios) as u64,
        }
    }
}

/// Leading 312-byte layout of `SYSTEM_PERFORMANCE_INFORMATION`
/// (`SystemPerformanceInformation = 2`). Windows SDK `10.0.22621.0`:
/// `um\winternl.h` declares it only as 312 opaque bytes, which gives the
/// size; the fields and their offsets are taken from
/// `MINIDUMP_SYSTEM_PERFORMANCE_INFORMATION` in `um\minidumpapiset.h`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SystemPerformanceInfo {
    _timers_and_io_bytes: [u64; 4],
    _io_ops_commit_and_faults: [u32; 12],
    page_read_count: u32,
    page_read_io_count: u32,
    _cache_reads: [u32; 2],
    dirty_pages_write_count: u32,
    dirty_write_io_count: u32,
    _rest: [u32; 52],
}

const _: () = {
    assert!(size_of::<SystemPerformanceInfo>() == 312);
    assert!(std::mem::offset_of!(SystemPerformanceInfo, page_read_count) == 0x50);
    assert!(std::mem::offset_of!(SystemPerformanceInfo, page_read_io_count) == 0x54);
    assert!(std::mem::offset_of!(SystemPerformanceInfo, dirty_pages_write_count) == 0x60);
    assert!(std::mem::offset_of!(SystemPerformanceInfo, dirty_write_io_count) == 0x64);
};

/// Minimum bytes required from `SystemPerformanceInformation` to cover every
/// field read into [`SystemPaging`] (through `dirty_write_io_count`).
const PAGING_REQUIRED_BYTES: usize =
    std::mem::offset_of!(SystemPerformanceInfo, dirty_write_io_count) + size_of::<u32>();

fn decode_system_paging(bytes: &[u8], page_size: u64) -> Option<SystemPaging> {
    if page_size == 0 || bytes.len() < PAGING_REQUIRED_BYTES {
        return None;
    }
    let u32_at = |offset: usize| -> u32 {
        let slice: [u8; 4] = bytes[offset..offset + 4].try_into().expect("bounds checked above");
        u32::from_ne_bytes(slice)
    };
    Some(SystemPaging {
        page_size,
        pagefile_write_pages: u32_at(std::mem::offset_of!(SystemPerformanceInfo, dirty_pages_write_count)),
        pagefile_write_ios: u32_at(std::mem::offset_of!(SystemPerformanceInfo, dirty_write_io_count)),
        hard_fault_read_pages: u32_at(std::mem::offset_of!(SystemPerformanceInfo, page_read_count)),
        hard_fault_read_ios: u32_at(std::mem::offset_of!(SystemPerformanceInfo, page_read_io_count)),
    })
}

/// System-wide page-file write and hard-fault read counters
/// (`NtQuerySystemInformation(SystemPerformanceInformation)`), or `None` when
/// the system does not report them or returns fewer bytes than the fields
/// read.
///
/// `None` under Wine too. Wine answers the query, but fills only the idle
/// time, the available pages and the commit figures: these four counters
/// stay 0, and a 0 here would read as "nothing is paged".
pub(crate) fn system_paging() -> Option<SystemPaging> {
    if crate::host::on_wine() {
        return None;
    }
    query_system_paging()
}

/// [`system_paging`]'s query, with whatever the system filled in.
fn query_system_paging() -> Option<SystemPaging> {
    const SYSTEM_PERFORMANCE_INFORMATION: u32 = 2;
    let page_size = system_page_size()?;
    // 512 bytes (8-byte aligned) fits both the 312-byte base struct and the
    // 344-byte Windows 10/11 extension on the first call without allocating.
    let mut stack = [0u64; 64];
    let mut returned = 0u32;
    // SAFETY: `stack` is 512 bytes of writable aligned memory and `returned` is
    // a writable u32 on this stack for the duration of the call.
    let status = unsafe {
        NtQuerySystemInformation(
            SYSTEM_PERFORMANCE_INFORMATION,
            stack.as_mut_ptr().cast(),
            (stack.len() * size_of::<u64>()) as u32,
            &mut returned,
        )
    };
    if status >= 0 {
        let len = (returned as usize).min(stack.len() * size_of::<u64>());
        // SAFETY: `stack` is initialized `u64`s and `len <= 512`.
        let raw = unsafe { std::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), len) };
        return decode_system_paging(raw, page_size);
    }
    if status != LENGTH_MISMATCH {
        return None;
    }
    // Retry once if a newer OS returns a larger `SYSTEM_PERFORMANCE_INFORMATION`.
    let words = (returned as usize).div_ceil(size_of::<u64>()).clamp(64, 4096);
    let mut heap = vec![0u64; words];
    let length = u32::try_from(heap.len().checked_mul(size_of::<u64>())?).ok()?;
    let mut returned2 = 0u32;
    // SAFETY: `heap` and `length` describe writable memory and `returned2` is
    // a writable u32 for the call.
    let status2 = unsafe {
        NtQuerySystemInformation(
            SYSTEM_PERFORMANCE_INFORMATION,
            heap.as_mut_ptr().cast(),
            length,
            &mut returned2,
        )
    };
    if status2 < 0 {
        return None;
    }
    let len = (returned2 as usize).min(heap.len() * size_of::<u64>());
    // SAFETY: `heap` is initialized `u64`s and `len <= heap.len() * 8`.
    let raw = unsafe { std::slice::from_raw_parts(heap.as_ptr().cast::<u8>(), len) };
    decode_system_paging(raw, page_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_page_files_and_the_paging_counters_are_read() {
        if crate::host::on_wine() {
            // Wine answers the query with the four paging counters left
            // 0. Counters nobody counts are not available, and never 0.
            assert_eq!(system_paging(), None);
            return;
        }
        let usage = page_file_usage().expect("Windows reports its page files");
        assert!(usage.in_use <= usage.size, "{usage:?}");
        let paging = system_paging().expect("Windows reports SystemPerformanceInformation");
        assert!(paging.page_size >= 4096, "{paging:?}");
    }

    #[test]
    fn page_file_usage_sums_in_use_and_size_and_saturates() {
        assert_eq!(
            page_file_usage_of(&[(2 * GIB, 8 * GIB), (GIB, 4 * GIB)]),
            PageFileUsage { in_use: 3 * GIB, size: 12 * GIB, count: 2 }
        );
        assert_eq!(
            page_file_usage_of(&[]),
            PageFileUsage { in_use: 0, size: 0, count: 0 }
        );
        assert_eq!(
            page_file_usage_of(&[(u64::MAX, u64::MAX), (u64::MAX, u64::MAX)]),
            PageFileUsage { in_use: u64::MAX, size: u64::MAX, count: 2 }
        );
    }

    #[test]
    fn system_paging_decodes_sdk_offsets_rejects_short_buffers_and_wraps_deltas() {
        // Fill a buffer matching SYSTEM_PERFORMANCE_INFORMATION with distinct
        // values at the verified SDK offsets (0x50, 0x54, 0x60, 0x64) and
        // decoy bytes elsewhere.
        let mut raw = [0xAAu8; 312];
        raw[0x50..0x54].copy_from_slice(&111u32.to_ne_bytes());
        raw[0x54..0x58].copy_from_slice(&222u32.to_ne_bytes());
        raw[0x60..0x64].copy_from_slice(&333u32.to_ne_bytes());
        raw[0x64..0x68].copy_from_slice(&444u32.to_ne_bytes());
        let decoded = decode_system_paging(&raw, 4096).expect("full buffer decodes");
        assert_eq!(
            decoded,
            SystemPaging {
                page_size: 4096,
                pagefile_write_pages: 333,
                pagefile_write_ios: 444,
                hard_fault_read_pages: 111,
                hard_fault_read_ios: 222,
            }
        );
        // Short buffer or zero page size returns None rather than partial data.
        assert_eq!(decode_system_paging(&raw[..PAGING_REQUIRED_BYTES - 1], 4096), None);
        assert_eq!(decode_system_paging(&raw, 0), None);
        // Exact required length decodes.
        assert_eq!(decode_system_paging(&raw[..PAGING_REQUIRED_BYTES], 4096), Some(decoded));
        // 32-bit wraparound delta.
        let earlier = SystemPaging {
            page_size: 4096,
            pagefile_write_pages: u32::MAX - 9,
            pagefile_write_ios: u32::MAX,
            hard_fault_read_pages: 100,
            hard_fault_read_ios: u32::MAX - 2,
        };
        let later = SystemPaging {
            page_size: 4096,
            pagefile_write_pages: 5,
            pagefile_write_ios: 3,
            hard_fault_read_pages: 150,
            hard_fault_read_ios: 1,
        };
        assert_eq!(
            later.delta_since(earlier),
            SystemPagingDelta {
                pagefile_write_pages: 15,
                pagefile_write_ios: 4,
                hard_fault_read_pages: 50,
                hard_fault_read_ios: 4,
            }
        );
    }
}
