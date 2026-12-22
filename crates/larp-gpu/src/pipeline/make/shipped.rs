//! FIRSTDRAW-1 (22 Dec), `LARP_DRAWN_SHIPPED` (on unless `0` or `off`, read once): the pipelines
//! draws asked for in our own play, shipped with the program as a list of ids, used beside the
//! PC's own list (`drawn-pipelines.txt`).
//!
//! Why: a new install has no list of its own. Every pipeline is compiled on the loading screen,
//! but which of the 110,700 stay resident was then a matter of which was compiled first: a cold
//! start of 0.6.2 kept 7,498 of them, let 17,469 go, and drew 1,306 pipelines its own list of 493
//! did not name; 1,019 of those were made again at their first draw, on drawing threads, 622 of
//! them in the world's first frame (3.7 s). All 1,306 are on this list.
//!
//! What is in it: 16 bytes a pipeline, the pipeline's key ([`super::key_of`]): the start of a
//! BLAKE3 over hashes of its shaders and the text of its state. Nothing of the title can be read
//! out of it. The order is that of the first draws. A key depends on the title's version and on
//! three render target formats the card may lack; one that does not match names nothing, and the
//! part of the budget held back for it is given on before the menu's hold ends
//! ([`super::admit::take_back`]).
//!
//! What it does: the first [`kept_most`] are kept resident once made, as the PC's own are
//! ([`super::drawn_before`]), and the same ones follow the PC's own in
//! [`super::first_use_order`] (`LARP_LOAD_AHEAD`). It is no part of the first set of
//! `LARP_WARM_FIRST` nor of `LARP_QUAD_PREWARM=drawn`: those read the PC's own.
//!
//! Off: the PC's own list alone, as before.

use std::collections::HashSet;
use std::sync::OnceLock;

static IDS: &[u8] = include_bytes!("../drawn-shipped.ids");
/// Bytes of one id: a key is their hex text.
const ID: usize = 16;
/// On a PC with less memory than [`WHOLE_FROM_GIB`], only the first this many are kept resident
/// (some 0.9 GB): in the cold start above they hold 93 % of what was drawn past its own list.
const KEPT_SMALL: usize = 3000;
/// Installed memory from which the whole list is kept (a PC sold with 32 GB reads 31).
const WHOLE_FROM_GIB: u64 = 24;

/// `LARP_DRAWN_SHIPPED`: on unless `0` or `off`.
pub(super) fn on_of(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_of(std::env::var("LARP_DRAWN_SHIPPED").ok().as_deref()))
}

/// The keys of `ids`, in their order.
fn keys_of(ids: &[u8]) -> Vec<String> {
    ids.chunks_exact(ID).map(|id| id.iter().map(|b| format!("{b:02x}")).collect()).collect()
}

/// The shipped keys in the order of their first draws; none with the switch off.
fn keys() -> Vec<String> {
    if on() { keys_of(IDS) } else { Vec::new() }
}

/// How many of the list a PC with `ram_gib` of memory keeps resident.
pub(super) fn kept_most(ram_gib: Option<u64>) -> usize {
    if ram_gib.is_some_and(|g| g >= WHOLE_FROM_GIB) { usize::MAX } else { KEPT_SMALL }
}

/// Those of the list a PC with `ram_gib` of memory uses, in their order.
pub(super) fn used(ram_gib: Option<u64>) -> Vec<String> {
    let mut keys = keys();
    keys.truncate(kept_most(ram_gib));
    keys
}

/// The keys to keep resident besides the PC's `own`.
pub(super) fn kept(own: &HashSet<String>, ram_gib: Option<u64>) -> Vec<String> {
    let listed = if on() { IDS.len() / ID } else { 0 };
    let more: Vec<String> = used(ram_gib).into_iter().filter(|k| !own.contains(k)).collect();
    tracing::info!(
        on = on(),
        listed,
        kept_besides_the_pcs_own = more.len(),
        ram_gib = ?ram_gib,
        "pipelines (LARP_DRAWN_SHIPPED): the shipped list of drawn pipelines (ids only)"
    );
    more
}

/// `own`'s order, then the shipped keys it does not have.
pub(super) fn after(mut own: Vec<String>, shipped: Vec<String>) -> Vec<String> {
    let more: Vec<String> = {
        let have: HashSet<&str> = own.iter().map(String::as_str).collect();
        shipped.into_iter().filter(|k| !have.contains(k.as_str())).collect()
    };
    own.extend(more);
    own
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_unless_turned_off() {
        for on in [None, Some(""), Some("1"), Some("on")] {
            assert!(on_of(on), "{on:?}");
        }
        for off in ["0", " 0 ", "off"] {
            assert!(!on_of(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn the_shipped_file_is_whole_ids_each_once() {
        assert!(!IDS.is_empty() && IDS.len().is_multiple_of(ID));
        let keys = keys_of(IDS);
        assert!(keys.len() > KEPT_SMALL, "{}", keys.len());
        // a key as `key_of` writes one
        assert!(keys.iter().all(|k| k.len() == 32 && k.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))));
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len(), "one twice");
        // nothing readable went in
        let text = IDS.split(|b| !(b.is_ascii_graphic() || *b == b' ')).map(<[u8]>::len).max();
        assert!(text.unwrap_or(0) < ID, "a run of text of {text:?} bytes");
    }

    #[test]
    fn a_small_pc_keeps_the_first_ones_only() {
        assert_eq!(kept_most(Some(15)), KEPT_SMALL, "16 GB");
        assert_eq!(kept_most(None), KEPT_SMALL, "not known: as a small one");
        assert_eq!(kept_most(Some(31)), usize::MAX, "32 GB");
        assert_eq!(kept_most(Some(63)), usize::MAX);
    }

    /// REVIEW-111 B: a small PC's first-use order names no more than it keeps.
    #[test]
    fn a_small_pcs_order_ends_where_its_kept_ones_do() {
        assert_eq!(used(Some(15)), keys_of(IDS)[..KEPT_SMALL]);
        assert_eq!(after(Vec::new(), used(Some(15))).len(), KEPT_SMALL);
        assert_eq!(kept(&HashSet::new(), Some(15)), used(Some(15)), "the same ones");
        assert_eq!(used(Some(31)), keys_of(IDS), "32 GB: all");
    }

    /// `LARP_DRAWN_SHIPPED=0`: none in the order, none kept, and nothing held back of the budget.
    #[test]
    fn off_the_list_is_in_nothing() {
        crate::pipeline::isolated_pipeline_test(&[("LARP_DRAWN_SHIPPED", "0"), ("LARP_PIPELINE_ADMIT_MB", "2048")], || {
            assert!(used(Some(31)).is_empty() && kept(&HashSet::new(), Some(31)).is_empty());
            assert!(!super::super::drawn_before("no key"));
            assert_eq!(super::super::admit::take_back().0, 0);
        });
    }

    #[test]
    fn the_pcs_own_order_comes_first_and_no_key_twice() {
        let v = |k: &[&str]| k.iter().map(|k| (*k).to_owned()).collect::<Vec<_>>();
        assert_eq!(after(v(&["c", "a"]), v(&["a", "b", "c", "d"])), v(&["c", "a", "b", "d"]));
        assert_eq!(after(v(&["c", "a"]), Vec::new()), v(&["c", "a"]), "off: its own alone");
        assert_eq!(after(Vec::new(), v(&["a", "b"])), v(&["a", "b"]), "a new install");
    }

    /// Writes the list anew from the `drawn-pipelines.txt` that `LARP_SHIPPED_FROM` names:
    /// `cargo test -p larp-gpu --lib write_the_shipped_list -- --ignored`.
    #[test]
    #[ignore = "writes the source tree"]
    fn write_the_shipped_list() {
        let from = std::env::var("LARP_SHIPPED_FROM").expect("LARP_SHIPPED_FROM names a drawn-pipelines.txt");
        let mut seen = HashSet::new();
        let mut ids = Vec::new();
        for key in std::fs::read_to_string(from).unwrap().lines().map(str::trim) {
            if key.len() == 2 * ID && key.bytes().all(|b| b.is_ascii_hexdigit()) && seen.insert(key.to_owned()) {
                ids.extend((0..ID).map(|i| u8::from_str_radix(&key[2 * i..2 * i + 2], 16).unwrap()));
            }
        }
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/src/pipeline/drawn-shipped.ids"), ids).unwrap();
    }
}
