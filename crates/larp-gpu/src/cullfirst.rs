//! `LARP_CULL_FIRST` (launch; default off, everything as before): port of larpcity #4772
//! (vfrcp's fork, GPL-3.0; from DILIH / GimzzyLarp): the title's culling on the card never runs
//! without its pipelines.
//!
//! Each frame the title builds a depth pyramid (`CS_InitDepthPyramid3x3`, `CS_DepthPyramid2`/`4`,
//! `PS_DownsampleMinDepth`), resets its counts (`CS_InitBatchCullDispatchArgs`,
//! `CS_BatchCullInitArgs`, `CS_InitTotalCulledMeshlets`, `CS_ClearCulledMeshletOffsets`,
//! `CS_AllocBatchCSCullOutput`) and culls (`CS_BatchCullMeshlets` and its forms,
//! `CS_Prop_`/`Tree_`/`Grass_`/`Slod_`/`Simple_BatchCull`, `CS_Visibility`, `CS_CullMaskPass`)
//! into the counts its indirect mesh dispatches read. One of them dropped (a pipeline not ready
//! in its budget, or skipped) leaves those draws with another frame's counts: trees and objects
//! flicker. With the switch a pipeline with one of these programs is waited for as a lasting one
//! (`pipeline::make` `budgeted_wait`, the async skip), and neither `LARP_SKIP_PIPELINES` nor
//! `LARP_LEAVE_OUT` takes it away (a hash of theirs that is ignored for it is said once). The AMD
//! glass-prepass crash workaround still does, and a quad variant keeps the frame's wait budget: its
//! base pipeline draws meanwhile (both upstream e2de0e7e, #6576, which has the guard on by default).
//!
//! NOT a cut: it adds waits where a pipeline is not ready (first sight of a culling program).
//! Listed with the fork's runtime PRs (UNNEEDED-WORK-1 1b); ported on MAX's order.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// The program name a shader container carries (`group:Name_hash`, ending in `_Wrapped`).
pub(crate) fn program_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let at = container.windows(END.len()).position(|w| w == END)?;
    let start = container[..at]
        .iter()
        .rposition(|&b| !(b.is_ascii_alphanumeric() || b == b'_' || b == b':'))
        .map_or(0, |i| i + 1);
    (at - start >= 4).then(|| std::str::from_utf8(&container[start..at]).ok()).flatten()
}

/// A program name without its group (`group:`) and its hash suffix (`_445ed429`).
fn bare(name: &str) -> &str {
    let name = name.rsplit(':').next().unwrap_or(name);
    match name.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) => head,
        _ => name,
    }
}

/// Whether the program named `name` builds the depth pyramid, resets the culling's counts or
/// culls.
pub(crate) fn in_chain(name: &str) -> bool {
    let n = bare(name);
    let has = |s: &str| n.contains(s);
    has("DepthPyramid")
        || has("DownsampleMinDepth")
        || has("HiZ")
        || has("Hiz")
        || has("BatchCull")
        || has("CullMeshlets")
        || has("CulledMeshlet")
        || has("BatchCSCull")
        || has("BatchNoCull")
        || has("CullMaskPass")
        || n == "CS_Visibility"
}

/// Whether `shader` is part of the culling chain (compute and pixel programs; by name, asked
/// once per shader).
pub(crate) fn is(shader: &crate::pipeline::Shader) -> bool {
    static SEEN: Mutex<Option<HashMap<String, bool>>> = Mutex::new(None);
    if !matches!(shader.stage, "compute" | "pixel") {
        return false;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    *seen
        .get_or_insert_with(HashMap::new)
        .entry(shader.hash.clone())
        .or_insert_with(|| program_name(&shader.container.get()).is_some_and(in_chain))
}

/// Whether any of `shaders` is part of the chain, with the switch on.
pub(crate) fn any(shaders: &[std::sync::Arc<crate::pipeline::Shader>]) -> bool {
    on() && shaders.iter().any(|s| is(s))
}

/// `LARP_CULL_FIRST` (read once; `1`, `on`, `true`, `yes`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Waiting for this chain changes the set of visible draws: off unless asked for.
        let on = larp_core::switch::on("LARP_CULL_FIRST");
        if on {
            tracing::info!("LARP_CULL_FIRST: the title's culling chain waits for its pipelines and is never skipped (#4772)");
        }
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The chain's programs are named and others are not. Must fail: a planted rule on the bare
    /// word "Cull" would take `PS_CullingDebug`-like names; the real one does not.
    #[test]
    fn cull_first_names_the_chain_only() {
        let container = b"\x00\x01pass:CS_BatchCullMeshlets_445ed429_Wrapped\x00";
        assert_eq!(program_name(container), Some("pass:CS_BatchCullMeshlets_445ed429"));
        for yes in ["CS_InitDepthPyramid3x3", "PS_DownsampleMinDepth_0badf00d", "g:CS_Tree_BatchCull", "CS_Visibility", "CS_CullMaskPass"] {
            assert!(in_chain(yes), "{yes}");
        }
        for no in ["PS_Forward", "CS_Visibility2", "CS_Lighting_12345678", "PS_CullingDebug"] {
            assert!(!in_chain(no), "{no}");
        }
        let planted = |n: &str| bare(n).contains("Cull");
        assert!(planted("PS_CullingDebug") && !in_chain("PS_CullingDebug"), "the planted rule is caught");
    }
}
