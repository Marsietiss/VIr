//! Shared plumbing for every larp crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`pacing`]: the frame rate asked for (`LARP_FRAME_RATE`), one parser.
//! * [`runinfo`]: facts about the run that the log's summaries repeat.

/// Product identity is selected at build time, independently of shader settings.
pub const VIR: bool = cfg!(feature = "vir");
pub const PRODUCT: &str = if VIR { "VIr" } else { "LarpCity" };
pub const VIR_VERSION: &str = "0.6.0";

pub mod config;
pub mod i18n;
pub mod logging;
pub mod mipurge;
pub mod pacing;
pub mod pad;
pub mod policy;
pub mod runinfo;
pub mod switch;
pub mod upscale;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};

/// Native ultrawide output selected and verified by the runner before GPU startup.
pub static NATIVE_OUTPUT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();

#[cfg(test)]
mod tests {
    /// A build with the `vir` feature calls itself VIr (the performance panel's first line, the
    /// window's title), one without it LarpCity: run with and without `--features vir`.
    #[test]
    fn the_product_name_follows_the_vir_feature() {
        if cfg!(feature = "vir") {
            assert_eq!((super::PRODUCT, super::VIR), ("VIr", true));
        } else {
            assert_eq!((super::PRODUCT, super::VIR), ("LarpCity", false));
        }
    }
}
