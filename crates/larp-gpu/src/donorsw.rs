//! PERF-DONORS-1: switches of changes taken from other forks on 13 Dec 2026, each off unless `=1`
//! (default off: the old path, byte for byte), each said once in the log when on.
//!
//! From larp frontier RC12 (git.gtahub.st/cuddlyblanket/larp-frontier, GPL-3.0; its `sflsw.rs`, there on
//! unless `=0`, after SFL-Larp v1.0.0 by skodar and larp-dilih):
//!
//! - `LARP_COPY_ON_GRAPHICS`: the copy queue is the graphics queue itself: the fed heap's, the buffer
//!   objects' and the pieces' copies go to it as lists of their own ahead of the submission's, and the
//!   graphics queue's waits for the copy engine go (larp-dilih measured ~1.15 ms a frame of the card
//!   standing behind those waits).
//! - `LARP_RT_PARALLEL_BLAS`: consecutive bottom-level build calls whose memory is disjoint are not
//!   separated by a full barrier.
//! - `LARP_TEX_BATCH`: the mip handles' list and the texture drain's list of one submission go to the
//!   graphics queue in one `ExecuteCommandLists`.
//! - `LARP_BYTEVIEW_PLAIN`: buffer views that end where the runtime takes them by element are made with
//!   the plain `CreateShaderResourceView`.
//! - `LARP_ALLOCATOR_TRIM`: command allocators that recorded more than 512 lists since their reset, or
//!   past 96 kept of a kind, are released instead of kept (LarpCeption v2's trim).

use std::sync::OnceLock;

/// The words that turn a fork port's switch on, and those that leave it off.
const ON_WORDS: [&str; 4] = ["1", "on", "true", "yes"];
const OFF_WORDS: [&str; 4] = ["0", "off", "false", "no"];

/// FORK-PORTS-2: a switch of a change taken from another fork, read once by its caller: on for an
/// on word (`1`, `on`, `true`, `yes`), off when unset, empty or an off word, and off with a warning
/// for any other value (its default; `larp_core::switch::on` would read such a value as on).
pub(crate) fn opt_in(name: &str) -> bool {
    opt_in_value(name, std::env::var_os(name).as_deref())
}

/// [`opt_in`] of a value already read (`None`: unset); `name` is only for the warning.
fn opt_in_value(name: &str, value: Option<&std::ffi::OsStr>) -> bool {
    let words: Vec<&str> = ON_WORDS.iter().chain(&OFF_WORDS).copied().collect();
    larp_core::switch::word_in(name, value, &words).is_some_and(|w| ON_WORDS.contains(&w))
}

fn read(cell: &OnceLock<bool>, name: &str, what: &str) -> bool {
    *cell.get_or_init(|| {
        let on = opt_in(name);
        if on {
            tracing::info!("{what} ({name}=1; PERF-DONORS-1)");
        }
        on
    })
}

#[inline]
pub(crate) fn copy_drain_early() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_COPY_DRAIN_EARLY", "Send pending fed-heap uploads before submission preparation and drain again before the copy fence")
}

#[inline]
pub(crate) fn twin_copy_skip() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_TWIN_COPY_SKIP", "Skip redundant depth twin transfers for matching ranges until intervening work or discard")
}

/// `LARP_COPY_ON_GRAPHICS`.
#[inline]
pub(crate) fn copy_on_graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_COPY_ON_GRAPHICS", "the copy queue's copies go to the graphics queue, ahead of each submission's lists")
}

/// `LARP_RT_PARALLEL_BLAS`.
#[inline]
pub(crate) fn rt_parallel_blas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_RT_PARALLEL_BLAS", "host ray tracing: consecutive bottom-level build calls with disjoint memory overlap")
}

/// `LARP_TEX_BATCH`.
#[inline]
pub(crate) fn tex_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_TEX_BATCH", "texture send: mip and drain lists sent in one ExecuteCommandLists")
}

/// `LARP_BYTEVIEW_PLAIN`.
#[inline]
pub(crate) fn byteview_plain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_BYTEVIEW_PLAIN", "buffer views under 4 GiB made by element")
}

/// `LARP_ALLOCATOR_TRIM`.
#[inline]
pub(crate) fn allocator_trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    read(&ON, "LARP_ALLOCATOR_TRIM", "command allocators: spiked and surplus ones released")
}

/// The list type of the copy queue's lists: direct ones while the copy queue is the graphics queue.
pub(crate) fn copy_list_type(on_graphics: bool) -> windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE {
    use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT};
    if on_graphics { D3D12_COMMAND_LIST_TYPE_DIRECT } else { D3D12_COMMAND_LIST_TYPE_COPY }
}

/// Whether host queue `queue` is told to wait on the GPU for the copy queue's fence: not the graphics queue
/// while the copies are on it (its own order is the wait); the compute queue still is.
pub(crate) fn waits_for_copies(queue: usize, on_graphics: bool) -> bool {
    !(on_graphics && queue == crate::queues::GRAPHICS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT};

    /// A fork port's switch is off unset, empty or at an off word, on at an on word (any case,
    /// spaces around), and off, with a warning, at any other value. Must fail: the shared
    /// reader takes such a value as on, so the two readers are told apart.
    #[test]
    fn fork_port_switches_are_off_unless_an_on_word() {
        use std::ffi::OsStr;
        let read = |v: Option<&str>| opt_in_value("LARP_TEST_FORK_PORT", v.map(OsStr::new));
        for off in [None, Some(""), Some("0"), Some("off"), Some("FALSE"), Some(" no "), Some("0\r")] {
            assert!(!read(off), "{off:?}");
        }
        for on in ["1", "on", "TRUE", " yes ", "1\r"] {
            assert!(read(Some(on)), "{on:?}");
        }
        for bad in ["2", "enable", "01", "\"1\""] {
            assert!(!read(Some(bad)), "{bad:?}: a value it does not know is the default, off");
            assert!(larp_core::switch::on_value("LARP_TEST_FORK_PORT", Some(bad)), "{bad:?}");
        }
    }

    /// `LARP_COPY_ON_GRAPHICS=1`: copy lists are direct lists (a copy list on a direct queue would be refused),
    /// and the graphics queue does not wait for its own copies; off, both as before.
    #[test]
    fn copies_on_graphics_are_direct_and_not_waited_for_by_graphics() {
        assert_eq!(copy_list_type(true), D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(!waits_for_copies(crate::queues::GRAPHICS, true));
        assert!(waits_for_copies(crate::queues::other(crate::queues::GRAPHICS), true), "compute still waits");
        // Off: the old path.
        assert_eq!(copy_list_type(false), D3D12_COMMAND_LIST_TYPE_COPY);
        assert!(waits_for_copies(crate::queues::GRAPHICS, false));
    }
}
