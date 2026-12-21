//! `LARP_DRAW_LEAN` (launch; on by default since 21 Dec, `0` turns it off): the draw path's calls into the
//! host that give nothing back (port of larpcity #3043, vfrcp's fork, GPL-3.0).
//!
//! | site (`crate::draw`) | before | with the switch |
//! |---|---|---|
//! | `view_bias`, root UAVs, root SRVs, the dump's `copy_at` | `GetGPUVirtualAddress` of the copy's buffer, then `gpu(a) - base` | `Shadow::offset(a)` |
//! | indirect executions: the host command signature | a clone (AddRef/Release) per execution | borrowed from the process-wide cache |
//! | indirect executions: the title's record buffer, executed where it is | a clone per execution | borrowed |
//!
//! Exactness: every `Shadow` is made with `gpu` = its own buffer's `GetGPUVirtualAddress`
//! (`crate::shadow` `Shadow::new`'s six callers), so `gpu(a) - base` = `a - start` =
//! `offset(a)` (test `lean_offset_is_the_buffer_offset`, on the card). The signatures are
//! never let go (`draw::host_signature_made` keeps each to the end), so a borrowed pointer stays
//! valid. The D3D12 calls recorded are the same, with the same arguments.
//!
//! Not ported, ours does it already: #3043's `UserDataValues` stack buffer (ours reuses one
//! scratch vector per state, `draw.rs` `self.scratch.values`, no allocation after the first
//! draw) and `prepare_with` (ours has no repeated `host_pipeline` lookup on the indirect
//! path: `prepare` / `prepare_for` take the state's bound pipeline).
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
        let on = larp_core::switch::on_unless_off("LARP_DRAW_LEAN");
        if on {
            tracing::info!("LARP_DRAW_LEAN: no host call for a copy's offset, signatures and record buffers borrowed (#3043)");
        }
        on
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn draw_lean_is_on_by_default() {
        if std::env::var_os("LARP_DRAW_LEAN").is_none() {
            assert!(super::on());
        }
        super::TEST_ON.set(Some(false));
        assert!(!super::on());
        super::TEST_ON.set(None);
    }
}
