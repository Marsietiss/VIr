//! STATICVIEW-1 (`LARP_STATIC_VIEW_PROMO`, `all` by default): static views as declared registers, ported
//! from larp-more-better v0.8.0 (engine 4f79012: `crates/larp-shader/src/emit/lower.rs`
//! `select_static_views`, `static_table_entry_of`, `descriptor_handle`; `emit/shader.rs`
//! `StaticView`, `static_view_handle`, `static_view_md_type`), GPL-3.0-or-later as this crate
//! is; larp-more-better's own base is larp-frontier (CuddlyBlanket).
//!
//! A translated program reads a table's view in two steps: the heap slot the host wrote for the
//! entry in the stage's lists (`t<SLOT_TABLES>`), then the view at that slot of the heap. A view
//! the program loads from one fixed entry is the same view for the whole dispatch, so here it is
//! declared as a register of its own (`t<reg>` or `u<reg>` in [`super::STATIC_VIEW_SPACE`]),
//! which the host fills when it records the dispatch: the program reads neither the list's word
//! nor the heap by it.
//!
//! Ours differs from larp-more-better's in three ways, each to keep the port small and exact:
//! - Each view is a one-view table that the host points at the very heap slot the stage's list
//!   holds for the entry (`larp-gpu` `draw.rs`), as the lists' own `t<SLOT_TABLES>` is bound.
//!   larp-more-better copies the descriptors into a run of slots of its own from a CPU shadow of
//!   its staging region, one table for all. Ours copies nothing and reads by construction what
//!   the heap pick read; it costs a root dword a view, which the lowering's root budget bounds
//!   ([`super::DIRECT_BUDGET_COMPUTE`]: past it, fewer views, the most used first).
//! - Compute programs only (larp-more-better also promotes pixel programs of few inputs).
//! - Typed views only: images and typed buffers. A raw view's list word may name bytes in the
//!   heap view in place of a slot (`BYTES_IN_HEAP`), and its shift is read by slot: raw views
//!   keep the lists (constant and raw buffer views have root views of their own already,
//!   `LARP_ROOT_VIEWS`).
//!
//! Fail closed: a view at an entry the code computes, a lane's own, one not on a 32-byte entry,
//! a use of another kind or form than the entry's first promoted one, a sampler's entry, or a
//! view past the cap keeps today's path; so does every program the gates refuse (counted by
//! reason, [`counts`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::lower::Parts;
use crate::gfx10::Fields;
use crate::native::{HwStage, NativeProgram, RootType};
use crate::resource::{Address, Site, Source};

/// larp-more-better's floor for compute (`LARP_CS_SPACE4_MIN_INSTS`' default): a program of
/// fewer instructions is not promoted in the gated form.
pub(super) const MIN_INSTS: usize = 700;
/// larp-more-better's `MIN_STATIC_VIEW_COUNT_CS`: a program with fewer views to promote is not
/// promoted in the gated form (it excluded their measured regressions, all of 8 views or fewer).
pub(super) const MIN_VIEWS: usize = 12;
/// larp-more-better's caps on a compute program's static views (`MAX_STATIC_SRVS_CS`,
/// `MAX_STATIC_UAVS`).
pub(super) const MAX_SRVS: u8 = 32;
pub(super) const MAX_UAVS: u8 = 16;

/// Why a compute program kept every view on the lists ([`Counts::refused`]).
pub const REASONS: [&str; 5] = [
    "a hand-written form fixes its layout",
    "its unordered views are ordered",
    "under 700 instructions",
    "too few views to promote",
    "the root budget",
];
const NATIVE: usize = 0;
const ORDERED: usize = 1;
const FEW_INSTS: usize = 2;
const FEW_VIEWS: usize = 3;
const BUDGET: usize = 4;

/// This run's translations since the start: compute programs translated with views promoted,
/// the views promoted, and the compute programs that kept every view on the lists, by reason
/// ([`REASONS`]). A translation served from the disk cache is not counted (the host counts
/// what it binds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub programs: u64,
    pub views: u64,
    pub refused: [u64; REASONS.len()],
}

static PROGRAMS: AtomicU64 = AtomicU64::new(0);
static VIEWS: AtomicU64 = AtomicU64::new(0);
static REFUSED: [AtomicU64; REASONS.len()] = [const { AtomicU64::new(0) }; REASONS.len()];

pub(super) fn counts() -> Counts {
    Counts {
        programs: PROGRAMS.load(Relaxed),
        views: VIEWS.load(Relaxed),
        refused: std::array::from_fn(|k| REFUSED[k].load(Relaxed)),
    }
}

thread_local! {
    /// The views the attempt being lowered may promote at most (the root budget's retry lowers
    /// it, [`set_cap`]), and why the last plan of this thread refused its program.
    static CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    static LAST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Before an attempt of `lower`: at most `cap` views (`usize::MAX`: no cap).
pub(super) fn set_cap(cap: usize) {
    CAP.set(cap);
}

/// The cap [`set_cap`] set.
pub(super) fn cap() -> usize {
    CAP.get()
}

/// After the attempt of `lower` that stands: counts its program, `views` views promoted, or the
/// reason its plan refused it (the root budget's among them: a cap below the floors).
pub(super) fn counted(views: usize) {
    let refused = LAST.take();
    if views > 0 {
        PROGRAMS.fetch_add(1, Relaxed);
        VIEWS.fetch_add(views as u64, Relaxed);
    } else if let Some(k) = refused {
        REFUSED[k].fetch_add(1, Relaxed);
    }
}

/// The entries a program may promote ([`plan`]): (table root parameter, entry).
#[derive(Default)]
pub(super) struct Plan {
    pub keys: HashSet<(u8, u32)>,
}

/// The programs whose hand-written forms (`larp-gpu` `native.rs`) are checked against the
/// translation's layout, as `Lower::promote_tables` keeps them.
fn hand_written(h: u64) -> bool {
    matches!(
        h,
        0xf842_5d3c_03df_62a0
            | 0x34fb_51b8_a031_2e82
            | 0x940c_2635_dc13_12f4
            | 0x2dc3_64df_5d32_78b8
            | 0x87df_9971_1607_dd60
            | 0x915e_d81e_a580_a276
            | 0x8bbc_bda6_008e_aa37
    )
}

/// The table entry (root parameter, entry) a descriptor is loaded from, when it is one fixed
/// entry: a scalar load (no lane's own: no waterfall), at an offset fixed in the code, through a
/// root parameter of type `Table`, on a 32-byte entry. After larp-more-better's
/// `static_table_entry_of`.
pub(super) fn entry_of(native: &NativeProgram, scalar: &HashMap<Site, Address>, waterfall: &[Site], src: &Source) -> Option<(u8, u32)> {
    let Source::Loaded { load, first } = src else {
        return None;
    };
    if waterfall.contains(load) {
        return None;
    }
    let a = scalar.get(load)?;
    if a.dynamic.is_some() {
        return None;
    }
    let rp = native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let total = a.offset.checked_add(4 * u32::from(*first))?;
    // (the reach `Lower::table_site` allows a table's fixed entries, and only an entry the
    // program's resource list names: the host's list for the stage reaches it)
    if total & 31 != 0 || total >= 1 << 19 {
        return None;
    }
    let dword = (total >> 5) * 8;
    if !native.used.iter().any(|u| u.root == RootType::Table && u.slot == rp.slot && u.table_offset_dwords == dword) {
        return None;
    }
    Some((rp.slot, total >> 5))
}

/// The form of a typed view's handle (`annotateHandle`'s two words) a static view may take:
/// (DXIL resource kind, unordered, component type, component count). None for a raw,
/// structured, multisampled or cube unordered view, a rasterizer ordered or globally coherent
/// one, and elements of another type than 32-bit integers or floats.
pub(super) fn typed(props: (u32, u32)) -> Option<(u8, bool, u8, u8)> {
    let shape = (props.0 & 0xff) as u8;
    let uav = props.0 & 0x1000 != 0;
    if props.0 & !0x10ff != 0 {
        return None;
    }
    // 1 Texture1D, 2 Texture2D, 4 Texture3D, 5 TextureCube, 6 Texture1DArray,
    // 7 Texture2DArray, 9 TextureCubeArray, 10 TypedBuffer
    let kind_ok = if uav { matches!(shape, 1 | 2 | 4 | 6 | 7 | 10) } else { matches!(shape, 1 | 2 | 4 | 5 | 6 | 7 | 9 | 10) };
    let comp_ty = (props.1 & 0xff) as u8;
    let count = ((props.1 >> 8) & 0xf) as u8;
    (kind_ok && matches!(comp_ty, 4 | 5 | 9) && (1..=4).contains(&count) && props.1 >> 12 == 0).then_some((shape, uav, comp_ty, count))
}

/// The entries the compute program of `x` may promote (with `form`'s floors, at most `cap`, the
/// most used first), or why it keeps every view on the lists (noted for [`counted`]). `lists`:
/// the attempt is the program's form through the lists (the root budget's fallback), which
/// promotes nothing and is not counted. After larp-more-better's `select_static_views`.
pub(super) fn plan(
    x: &Parts,
    descriptors: &HashMap<(Site, bool), &Source>,
    scalar: &HashMap<Site, Address>,
    form: u8,
    lists: bool,
    ordered: bool,
) -> Plan {
    LAST.set(None);
    if x.native.stage != HwStage::Cs || lists || form == super::STATIC_VIEWS_OFF {
        return Plan::default();
    }
    let refuse = |k: usize| {
        LAST.set(Some(k));
        Plan::default()
    };
    if hand_written(super::by_hash::current_hash()) {
        return refuse(NATIVE);
    }
    if ordered {
        return refuse(ORDERED);
    }
    let gated = form == super::STATIC_VIEWS_GATED;
    let insts: usize = x.p.blocks.iter().map(|b| b.insts.len()).sum();
    if gated && insts < MIN_INSTS {
        return refuse(FEW_INSTS);
    }
    let waterfall = &x.res.waterfall.loads;
    let mut out_of: HashSet<(u8, u32)> = HashSet::new();
    let mut uses: BTreeMap<(u8, u32), u32> = BTreeMap::new();
    for (&((b, i), sampler), &src) in descriptors {
        let Some(key) = entry_of(x.native, scalar, waterfall, src) else {
            continue;
        };
        if sampler {
            out_of.insert(key);
            continue;
        }
        let inst = &x.p.blocks[b].insts[i];
        let typed = match inst.fields {
            Fields::Image { .. } => true,
            Fields::Buffer { .. } => inst.name().contains("_format"),
            _ => false,
        };
        if typed {
            *uses.entry(key).or_default() += 1;
        }
    }
    let mut ranked: Vec<((u8, u32), u32)> = uses.into_iter().filter(|(k, _)| !out_of.contains(k)).collect();
    if ranked.is_empty() || (gated && ranked.len() < MIN_VIEWS) {
        return refuse(FEW_VIEWS);
    }
    ranked.sort_by_key(|&(key, n)| (std::cmp::Reverse(n), key));
    let most = cap().min(usize::from(MAX_SRVS) + usize::from(MAX_UAVS));
    if most == 0 || (gated && most < MIN_VIEWS) {
        return refuse(BUDGET);
    }
    Plan { keys: ranked.into_iter().take(most).map(|(key, _)| key).collect() }
}

#[cfg(test)]
mod tests {
    use super::super::{STATIC_VIEWS_ALL, STATIC_VIEWS_GATED, STATIC_VIEWS_OFF, static_view_form, with_static_views};

    #[test]
    fn forms_parse_as_the_switch_says() {
        for (v, form) in [
            (None, STATIC_VIEWS_OFF),
            (Some(""), STATIC_VIEWS_OFF),
            (Some("0"), STATIC_VIEWS_OFF),
            (Some("off"), STATIC_VIEWS_OFF),
            (Some("2"), STATIC_VIEWS_OFF),
            (Some("1"), STATIC_VIEWS_GATED),
            (Some(" On "), STATIC_VIEWS_GATED),
            (Some("yes"), STATIC_VIEWS_GATED),
            (Some("all"), STATIC_VIEWS_ALL),
            (Some("ALL"), STATIC_VIEWS_ALL),
        ] {
            assert_eq!(static_view_form(v), form, "{v:?}");
        }
        assert_eq!(with_static_views(STATIC_VIEWS_ALL, super::super::static_view_promo), STATIC_VIEWS_ALL);
    }

    #[test]
    fn typed_forms_only() {
        use super::typed;
        assert_eq!(typed((2, 0x409)), Some((2, false, 9, 4)), "a 2D texture of four floats");
        assert_eq!(typed((7 | 0x1000, 0x405)), Some((7, true, 5, 4)), "an unordered 2D array of uints");
        assert_eq!(typed((10 | 0x1000, 0x105)), Some((10, true, 5, 1)), "an unordered typed buffer of one uint");
        for bad in [
            (11, 0),           // raw
            (11 | 0x1000, 0),  // raw unordered
            (12, 16),          // structured
            (3, 0x409),        // multisampled
            (5 | 0x1000, 0x409), // unordered cube
            (2 | 0x2000 | 0x1000, 0x409), // rasterizer ordered
            (2 | 0x4000 | 0x1000, 0x409), // globally coherent
            (14 | 0x8000, 0),  // a comparison sampler
            (2, 0x408),        // halves
            (2, 0x009),        // no components
            (13, 65536),       // a constant buffer
        ] {
            assert_eq!(typed(bad), None, "{bad:x?}");
        }
    }

    /// `LARP_STATIC_VIEW_CENSUS=<folder>[;<folder>...]`: each compute container (`.cdxil`) there,
    /// translated gated and for all programs: the views each would declare, or why it is refused,
    /// and the totals (`LARP_STATIC_VIEW_CENSUS_FORM=gated` or `all`: that form alone). Run with
    /// the launch's switches set (they change the root budget).
    #[test]
    #[ignore = "by hand: LARP_STATIC_VIEW_CENSUS=<folder of .cdxil>[;...]"]
    fn static_view_census() {
        use super::{REASONS, counts};
        let Some(list) = std::env::var_os("LARP_STATIC_VIEW_CENSUS") else { return };
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_native_fp16(true);
        crate::emit::set_view_heap_limit(1_000_000 - 1);
        crate::emit::set_view_title_limit(1_000_000 - 1 - 1 - (1 << 17) - (1 << 18));
        let mut files: Vec<std::path::PathBuf> = std::env::split_paths(&list)
            .flat_map(|d| std::fs::read_dir(d).expect("folder").filter_map(Result::ok).map(|e| e.path()))
            .filter(|f| f.extension().is_some_and(|e| e == "cdxil"))
            .collect();
        // (a program in two of the folders is counted once)
        files.sort_by_key(|f| f.file_name().map(|n| n.to_owned()));
        files.dedup_by_key(|f| f.file_name().map(|n| n.to_owned()));
        let only = std::env::var("LARP_STATIC_VIEW_CENSUS_FORM").ok();
        for (form, name) in [(STATIC_VIEWS_GATED, "gated"), (STATIC_VIEWS_ALL, "all")] {
            if only.as_deref().is_some_and(|o| o != name) {
                continue;
            }
            let (mut programs, mut views, mut srvs, mut untranslated) = (0, 0, 0, 0);
            let mut refused = [0u32; REASONS.len()];
            for f in &files {
                let bytes = std::fs::read(f).expect("container");
                let before = counts();
                let t = with_static_views(form, || crate::emit::translate(&bytes));
                let after = counts();
                let file = f.file_stem().unwrap().to_string_lossy().into_owned();
                let Ok(t) = t else {
                    untranslated += 1;
                    println!("{name}\t{file}\tnot translated");
                    continue;
                };
                if t.static_views.is_empty() {
                    let why = (0..REASONS.len()).find(|&i| after.refused[i] > before.refused[i]);
                    if let Some(i) = why {
                        refused[i] += 1;
                    }
                    println!("{name}\t{file}\t{}", why.map_or("not a compute stage", |i| REASONS[i]));
                    continue;
                }
                programs += 1;
                views += t.static_views.len();
                let s = t.static_views.iter().filter(|v| !v.uav).count();
                srvs += s;
                println!("{name}\t{file}\t{} views ({s} read, {} unordered)", t.static_views.len(), t.static_views.len() - s);
            }
            let why: Vec<String> = REASONS.iter().zip(refused).filter(|(_, n)| *n > 0).map(|(r, n)| format!("{n} {r}")).collect();
            println!(
                "TOTAL {name}: {} containers, {programs} programs with {views} views promoted ({srvs} read, {} unordered); refused: {}; not translated: {untranslated}",
                files.len(),
                views - srvs,
                why.join(", ")
            );
        }
    }
}
