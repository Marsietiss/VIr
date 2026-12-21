//! Launch switches of the card-time memory routes (LARP-MEM-CARD-2). None of them changes a
//! shader or a pipeline's description, so they are runtime-only for the warm manifest
//! (`crate::pipeline::manifest`).
//!
//! - `LARP_RT_COUNTS_VRAM` (ON by default; `0` / `off` turns it off; `mapped` / `2`):
//!   the host ray tracing counts buffer (`u252`) in card memory instead of system memory
//!   (`crate::rt`). Default on because it is MEASURED -1.35 ms a frame on an RTX 5080
//!   (compute program 6d7fe774, 1.50 -> 0.147 ms at Balanced, run b1910-memcard). On: the
//!   counts go where upstream rc.4 puts them (1da3c203: a DEFAULT card buffer, no mapping)
//!   when no CPU reader needs them, else card memory the CPU maps (GPU_UPLOAD, unordered
//!   access); `mapped`: always card memory the CPU maps (our route before rc.4). A host with
//!   no card memory the CPU maps falls back to system memory by itself
//!   (`crate::rt::counts_buffer`), logged.
//! - `LARP_FEED_DIRECT=1|2` (OFF by default; off = the old path byte for byte): the fed
//!   graphics heap in card memory the CPU maps; announced bytes written straight into it
//!   where that is ordered (`crate::heapfeed`, [`FeedDirect`]). Ineffective in run
//!   b1910-memcard, with a known count-line bug (notes LARP-MEM-CARD-2, LARP-RC3-STACK-1).

use std::sync::OnceLock;

/// The names, for the tests (the warm manifest's runtime-only list names them itself).
#[cfg(test)]
pub(crate) const NAMES: [&str; 2] = ["LARP_RT_COUNTS_VRAM", "LARP_FEED_DIRECT"];

/// A value of a switch that is ON by default: trimmed; unset, empty, `1`, `on` and `true`
/// are on, `0`, `off`, `false` and `no` are off; junk is on, the measured default (never a
/// silent third mode).
pub(crate) fn on_by_default(value: Option<&std::ffi::OsStr>) -> bool {
    let Some(v) = value.and_then(|v| v.to_str()).map(str::trim) else { return true };
    !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no"))
}

/// A value of a switch that is OFF by default: trimmed; `1` / `on` is 1, `2` is 2,
/// anything else (unset, empty, `0`, `off`, junk) is 0, the old path.
pub(crate) fn level(value: Option<&std::ffi::OsStr>, most: u8) -> u8 {
    let Some(v) = value.and_then(|v| v.to_str()).map(str::trim) else { return 0 };
    let n = if v.eq_ignore_ascii_case("on") {
        1
    } else {
        v.parse::<u8>().unwrap_or(0)
    };
    if n <= most { n } else { 0 }
}

fn read(cell: &OnceLock<u8>, name: &str, most: u8, what: &str) -> u8 {
    *cell.get_or_init(|| {
        let n = level(std::env::var_os(name).as_deref(), most);
        tracing::info!(value = n, "memory route switch {name}: {what}");
        n
    })
}

/// The value of `LARP_RT_COUNTS_VRAM`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CountsVram {
    /// `0` / `off` / `false` / `no`: system memory, as before.
    Off,
    /// On (the default: unset, `1`, `on`, junk): card memory; upstream's unmapped DEFAULT
    /// buffer where no CPU reader needs the counts, else card memory the CPU maps.
    On,
    /// `mapped` / `2`: card memory the CPU maps, always (our route before rc.4).
    Mapped,
}

/// [`CountsVram`] of a value: `mapped` / `2` is [`CountsVram::Mapped`], else
/// [`on_by_default`].
pub(crate) fn counts_vram(value: Option<&std::ffi::OsStr>) -> CountsVram {
    let v = value.and_then(|v| v.to_str()).map(str::trim);
    if v.is_some_and(|v| v == "2" || v.eq_ignore_ascii_case("mapped")) {
        return CountsVram::Mapped;
    }
    if on_by_default(value) { CountsVram::On } else { CountsVram::Off }
}

/// `LARP_RT_COUNTS_VRAM` (default on).
pub(crate) fn rt_counts_vram() -> CountsVram {
    static ON: OnceLock<CountsVram> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = counts_vram(std::env::var_os("LARP_RT_COUNTS_VRAM").as_deref());
        tracing::info!(?value, "memory route switch LARP_RT_COUNTS_VRAM: ray tracing counts buffer in card memory (default on; mapped = always the CPU-mapped route)");
        value
    })
}

/// How the fed heap is fed (`LARP_FEED_DIRECT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FeedDirect {
    /// 0: copies through the copy queue, as before.
    Off,
    /// 1: written straight into the card buffer only where no host submission
    /// that may read the old bytes is unfinished and no heap copy over those
    /// pages is queued or unfinished; else (or where the bytes are those the
    /// card buffer already gets) a copy as before, or nothing.
    Ordered,
    /// 2: written straight into the card buffer unless a heap copy over those
    /// pages is queued or unfinished: relies on the title not rewriting bytes
    /// its unfinished work reads (as upstream #1931); the writes that land
    /// while host submissions are unfinished are counted, not prevented.
    TitleOrdered,
}

/// `LARP_FEED_DIRECT`.
pub(crate) fn feed_direct() -> FeedDirect {
    static ON: OnceLock<u8> = OnceLock::new();
    match read(&ON, "LARP_FEED_DIRECT", 2, "the fed heap written straight into card memory") {
        1 => FeedDirect::Ordered,
        2 => FeedDirect::TitleOrdered,
        _ => FeedDirect::Off,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn unset_is_on_and_zero_or_off_is_the_old_path() {
        assert!(on_by_default(None));
        assert!(on_by_default(Some(OsStr::new(""))));
        assert!(on_by_default(Some(OsStr::new("1"))));
        assert!(on_by_default(Some(OsStr::new(" ON "))));
        assert!(on_by_default(Some(OsStr::new("junk"))));
        assert!(!on_by_default(Some(OsStr::new("0"))));
        assert!(!on_by_default(Some(OsStr::new(" 0 "))));
        assert!(!on_by_default(Some(OsStr::new("off"))));
        assert!(!on_by_default(Some(OsStr::new("OFF"))));
        assert!(!on_by_default(Some(OsStr::new("false"))));
        assert!(!on_by_default(Some(OsStr::new("no"))));
    }

    /// `LARP_RT_COUNTS_VRAM`: on by default; `mapped` / `2` the third value; off as before.
    #[test]
    fn counts_vram_values() {
        assert_eq!(counts_vram(None), CountsVram::On);
        assert_eq!(counts_vram(Some(OsStr::new(""))), CountsVram::On);
        assert_eq!(counts_vram(Some(OsStr::new("1"))), CountsVram::On);
        assert_eq!(counts_vram(Some(OsStr::new("junk"))), CountsVram::On);
        assert_eq!(counts_vram(Some(OsStr::new(" Mapped "))), CountsVram::Mapped);
        assert_eq!(counts_vram(Some(OsStr::new("2"))), CountsVram::Mapped);
        assert_eq!(counts_vram(Some(OsStr::new("0"))), CountsVram::Off);
        assert_eq!(counts_vram(Some(OsStr::new("off"))), CountsVram::Off);
    }

    /// Direct feed uses the old path for unset and unrecognized values.
    #[test]
    fn values_parse_and_anything_else_is_the_old_path() {
        assert_eq!(level(None, 2), 0);
        assert_eq!(level(Some(OsStr::new("")), 2), 0);
        assert_eq!(level(Some(OsStr::new("0")), 2), 0);
        assert_eq!(level(Some(OsStr::new("off")), 2), 0);
        assert_eq!(level(Some(OsStr::new("junk")), 2), 0);
        assert_eq!(level(Some(OsStr::new("1 ")), 2), 1);
        assert_eq!(level(Some(OsStr::new("ON")), 2), 1);
        assert_eq!(level(Some(OsStr::new("2")), 2), 2);
        // Above the switch's highest value: off, never a silent other mode.
        assert_eq!(level(Some(OsStr::new("2")), 1), 0);
        assert_eq!(level(Some(OsStr::new("3")), 2), 0);
    }

    /// Neither switch belongs in the shader cache key.
    #[test]
    fn no_switch_is_a_shader_switch() {
        for name in NAMES {
            assert!(!larp_shader::SWITCHES.contains(&name), "{name}");
        }
    }
}
