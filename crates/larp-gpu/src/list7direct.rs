//! `LARP_LIST7_DIRECT` (launch; on by default since 21 Dec, `0` turns it off): port of larpcity #2416
//! (vfrcp's fork, GPL-3.0), the parts ours lacks.
//!
//! | site | before | with the switch |
//! |---|---|---|
//! | `draw.rs` mesh draws | `QueryInterface` for List6 (and its Release) per draw | the list's own `list7` |
//! | `host.rs` card budget (make, zero) | `QueryInterface` for List2 | `list7` |
//! | `draw.rs` a pipeline change | `used_pipeline` (a lock and a string hash) + two `keep` (two locks) | `keep_pipeline`: one lock; the name only at the pipeline's first bind on the list |
//! | `host.rs` submit, open buffer objects | `HashSet` (SipHash) of pointers | `FastSet` |
//! | `draw.rs` table views (`viewed`) | the filter runs over every byte | skipped when it can keep none |
//!
//! Exactness: the D3D12 calls made are the same calls on the same list object (`list7` is the
//! list, cast once when it is made). A pipeline's name is the same at every bind, so naming it at
//! its first bind on a list gives the same set; the kept objects are the same set. The `viewed`
//! skip is taken only where the filter keeps nothing (no byte, or no slot bit and not every slot).
//!
//! Already in ours, so not ported: #2416's "reuse HostList::list7" for `Barrier` (ours casts
//! once, `host.rs` `list7`) and the resolve (ported with `LARP_TARGETED_UAV`).
//!
//! The fork's own number: none (EXA).

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on_unless_off("LARP_LIST7_DIRECT");
        if on {
            tracing::info!("LARP_LIST7_DIRECT: mesh draws and the budget through list7, one lock per pipeline change (#2416)");
        }
        on
    })
}

#[cfg(test)]
mod tests {
    /// `keep_pipeline` keeps both objects, as two `keep` calls did, and says "first" once per
    /// pipeline per list, also when another site kept the pipeline first. Must fail: a rule that
    /// took `kept_ids` for "first" (planted) misses the pipeline kept before its bind.
    #[test]
    fn keep_pipeline_keeps_both_and_names_each_pipeline_once() {
        let Some(host) = crate::host::host() else {
            eprintln!("no host: skipped");
            return;
        };
        let list = host.new_list().expect("a list");
        let pso = host.uav_buffer(crate::hostmem::Pool::Bind, 256).expect("a buffer");
        let root = host.uav_buffer(crate::hostmem::Pool::Bind, 256).expect("a buffer");
        let other = host.uav_buffer(crate::hostmem::Pool::Bind, 256).expect("a buffer");
        // Another site keeps `other` first (a native pipeline, a bake).
        list.keep(&other);
        let planted_first = !list.kept_for_test(&other);
        assert!(list.keep_pipeline(&pso, &root), "first bind");
        assert!(list.kept_for_test(&pso) && list.kept_for_test(&root), "both kept");
        assert!(!list.keep_pipeline(&pso, &root), "second bind: not first");
        assert!(list.keep_pipeline(&other, &root), "kept before, still a first bind");
        assert!(!planted_first, "the planted rule (first = not kept yet) would miss it");
        list.close();
        list.release();
        assert!(!list.kept_for_test(&pso), "released with the list");
    }
}
