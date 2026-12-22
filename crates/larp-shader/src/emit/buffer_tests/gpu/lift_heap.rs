//! RECOMP-VS: views the lifter's `view_of` refused (`lift.rs`; its hooks name `heap::`). Test code, as
//! `lift.rs`.
//!
//! - An untyped buffer the program picks from the view heap at an index it computes (root type
//!   `ResourceHeap`; `lower.rs` `smem`, `buffer`, `slot_stride`, `view_shift`): a raw view of the heap
//!   slot (`Setup::RawHeap`), no used-resource entry says more of it, so the host's tables by heap slot
//!   do: the bytes per element (`strides`, for an access by index, [`element`]), the bytes the raw view
//!   begins early by (`shifts`). A scalar buffer load of a slot whose stride is 0 reads a constant
//!   buffer instead ([`scalar`]). Atomics stay refused: the translation picks between a typed and a raw
//!   handle there.
//! - The size of a writable view, read as numbers from its descriptor ([`written_size`]; `lower.rs`
//!   `descriptor_data`): a raw buffer's records, an image's width, height and layers with one level.

use std::fmt::Write as _;

use super::{L, R, View, hex, index, no};
use crate::emit::shader::{SLOT_STRIDES, SLOT_STRIDES_COUNT, VIEW_STRIDE_BITS};
use crate::gfx10::{Fields, Operand};
use crate::ir::Reg;
use crate::native::{ResourceType, RootType};
use crate::resource::{Site, Source};

/// What of the host's the program's heap picks read.
#[derive(Default)]
pub(super) struct Picks {
    strides: bool,
    constants: bool,
}

/// Whether the buffer instruction at `s` reads a view picked from the heap.
pub(super) fn picked(l: &L, s: Site) -> bool {
    let Some(Source::Loaded { load, .. }) = l.descs.get(&s) else { return false };
    l.scalar.get(load).and_then(|a| l.native.layout.get(a.param)).is_some_and(|p| p.root == RootType::ResourceHeap)
}

/// The variable with the heap slot of a view `Setup::RawHeap` made (`h<k>`: `w<k>`).
fn slot(view: &View, at: usize) -> R<String> {
    match view {
        View::Raw { handle, .. } | View::RawRw { handle, .. } if handle.starts_with('h') => Ok(format!("w{}", &handle[1..])),
        _ => no(format!("{at:#x}: a view picked from the heap that is not raw")),
    }
}

/// The host's bytes per element of the view in heap slot `w`.
fn stride(l: &mut L, w: &str) -> String {
    l.picks.strides = true;
    let t = l.temp();
    l.line(&format!("uint n{t} = strides.Load(min({w}, {}u) << 2u) & {VIEW_STRIDE_BITS:#x}u;", SLOT_STRIDES_COUNT - 1));
    format!("n{t}")
}

/// The variable with the heap slot of a typed view `Setup::TypedHeap` made (`h<k>`: `w<k>`); only for a
/// view [`picked`] from the heap.
pub(super) fn typed_slot(handle: &str, at: usize) -> R<String> {
    match handle.strip_prefix('h') {
        Some(k) if !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()) => Ok(format!("w{k}")),
        _ => no(format!("{at:#x}: a typed view picked from the heap of no slot")),
    }
}

/// The host's whole word for heap slot `w` (`lower.rs` `slot_word`: stride and kind bits).
pub(super) fn slot_word(l: &mut L, w: &str) -> String {
    l.picks.strides = true;
    let t = l.temp();
    l.line(&format!("uint n{t} = strides.Load(min({w}, {}u) << 2u);", SLOT_STRIDES_COUNT - 1));
    format!("n{t}")
}

/// The byte of element `i` plus `off` through a view picked from the heap (`lower.rs` `element_byte`
/// with a stride the code does not know).
pub(super) fn element(l: &mut L, view: &View, i: &str, off: &str, at: usize) -> R<String> {
    let w = slot(view, at)?;
    let n = stride(l, &w);
    Ok(if crate::emit::ports::index_wrap() {
        format!("(({n} != 0u && {i} > 0x7fffffffu / max({n}, 1u)) ? 0xffffffffu : {i} * {n} + {off})")
    } else {
        format!("{i} * {n} + {off}")
    })
}

/// `n` dwords (up to four) from byte `off` for a scalar buffer load of a view picked from the heap:
/// raw where the host's table gives the slot a stride, else as a constant buffer.
pub(super) fn scalar(l: &mut L, view: &View, off: &str, n: u32, uniform: bool, at: usize) -> R<Vec<String>> {
    let w = slot(view, at)?;
    let View::Raw { handle, shift } = view else {
        return no(format!("{at:#x}: a scalar load of a view the program writes"));
    };
    let s = stride(l, &w);
    l.picks.constants = true;
    let t = l.temp();
    let (ty, of) = if n == 1 { ("uint".to_owned(), String::new()) } else { (format!("uint{n}"), n.to_string()) };
    let part = |k: u32| if n == 1 { format!("t{t}") } else { format!("t{t}.{}", ["x", "y", "z", "w"][k as usize]) };
    l.line(&format!("{ty} t{t}; uint a{t} = {off};"));
    l.line(&format!("if ({s} != 0u) {{ t{t} = {handle}.Load{of}(shifted(a{t}, {shift})); }}"));
    let mut other = format!("else {{ ConstantBuffer<HeapRows> c{t} = ResourceDescriptorHeap[{}];", index(&w, uniform));
    for k in 0..n {
        let _ = write!(other, " {} = c{t}.r[(a{t} + {}u) >> 4u][((a{t} + {}u) >> 2u) & 3u];", part(k), 4 * k, 4 * k);
    }
    l.line(&format!("{other} }}"));
    Ok((0..n).map(part).collect())
}

/// What the heap picks need declared.
pub(super) fn header(l: &L, f: &mut String) {
    if l.picks.strides {
        let _ = writeln!(f, "ByteAddressBuffer strides : register(t{SLOT_STRIDES}, space1);");
    }
    if l.picks.constants {
        let _ = writeln!(f, "struct HeapRows {{ uint4 r[4096]; }};");
    }
}

/// The writable image type a size is asked of, and the descriptor's kind bits (`lower.rs`
/// `descriptor_data`: 1D, 2D, 3D, 1D array, 2D array).
fn written_image(dim: u8, un: &str) -> Option<(u32, &'static str)> {
    Some(match dim {
        0 => (1, "RWTexture1D<float4>"),
        1 => (2, "RWTexture2D<float4>"),
        2 => (4, "RWTexture3D<float4>"),
        4 => (6, "RWTexture1DArray<float4>"),
        // (`array_kind`: a cube array is a sampled view's)
        5 if un != "image_sample_lz" => (7, "RWTexture2DArray<float4>"),
        _ => return None,
    })
}

/// The call that measures a writable image, into `w`, `h`, `d` of number `t`.
fn measure(kind: u32, handle: &str, t: usize) -> String {
    match kind {
        1 => format!("{handle}.GetDimensions(w{t});"),
        2 => format!("{handle}.GetDimensions(w{t}, h{t});"),
        6 => format!("{handle}.GetDimensions(w{t}, d{t});"),
        _ => format!("{handle}.GetDimensions(w{t}, h{t}, d{t});"),
    }
}

/// Dword `rel` of a writable image's descriptor from its size (one level; `lower.rs`
/// `descriptor_data`), none for the address and the format.
fn image_word(rel: u32, kind: u32, t: usize) -> Option<String> {
    let ty = [0u32, 8, 9, 0, 10, 0, 12, 13][kind as usize];
    Some(match rel {
        1 => format!("((w{t} - 1u) << 30u)"),
        2 => format!("((((w{t} - 1u) >> 2u) & 0x3fffu) | ((h{t} - 1u) << 14u))"),
        3 => format!("{:#x}u", 0xFACu32 | ty << 28),
        4 => format!("(d{t} - 1u)"),
        _ => return None,
    })
}

/// The dwords of the descriptor of a view the program writes, read as numbers: `u` is the
/// instruction that uses it, from dword `first` of the load at `s` on.
pub(super) fn written_size(l: &mut L, s: Site, u: Site, first: u8) -> R<()> {
    let inst = l.inst(s);
    let at = inst.machine.offset;
    let Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. } = inst.fields else {
        return no(format!("{at:#x}: a descriptor load"));
    };
    let mut words = Vec::new();
    for (k, w) in inst.writes.iter().enumerate() {
        if w.0 == Reg::S(code + k as u8) && l.need.contains(&w.1) {
            words.push(((k as u32).wrapping_sub(u32::from(first)), w.1));
        }
    }
    let ui = l.inst(u);
    let un = ui.name();
    let src = Source::Loaded { load: s, first };
    match ui.fields {
        Fields::Image { dim, .. } if !un.starts_with("image_bvh") => {
            let Some((kind, ty)) = written_image(dim, un) else {
                return no(format!("{at:#x}: the size of a writable image of dimension {dim} ({un})"));
            };
            let t = l.temp();
            let mut out = Vec::new();
            for (rel, v) in words {
                // (the address and format have no value in the translation either (`Val::Missing`, `stale`):
                // it translates only where they reach nothing but dead paths, the old value of a write under
                // EXEC a loop carries, say; a placeholder stands in for them here)
                let e = image_word(rel, kind, t).unwrap_or_else(|| "0u".to_owned());
                out.push((v, e));
            }
            l.typed_ty = ty;
            let view = l.view_of(src, at, true);
            l.typed_ty = "Buffer<float4>";
            let View::Typed { handle } = view? else {
                return no(format!("{at:#x}: a writable image's size through a raw view"));
            };
            l.line(&format!("uint w{t}, h{t} = 1u, d{t} = 1u;"));
            l.line(&measure(kind, &handle, t));
            for (v, e) in out {
                l.assign(v, &e, None);
            }
            Ok(())
        }
        Fields::Buffer { .. } => {
            if words.iter().any(|w| w.0 != 2) {
                return no(format!("{at:#x}: a writable buffer's address or format read as numbers"));
            }
            let used = l.used_kind_of(&src);
            if used.is_some_and(|x| x.kind == ResourceType::Cbv) {
                return no(format!("{at:#x}: a constant buffer's descriptor read as numbers"));
            }
            let t = l.temp();
            // (a typed view counts elements, a raw one bytes, less those it begins early by)
            let n = if un.starts_with("buffer_load_format") || un.starts_with("buffer_store_format") {
                l.typed_ty = "RWBuffer<float4>";
                let view = l.view_of(src, at, true);
                l.typed_ty = "Buffer<float4>";
                let View::Typed { handle } = view? else {
                    return no(format!("{at:#x}: a typed buffer's size through a raw view"));
                };
                l.line(&format!("uint d{t};"));
                l.line(&format!("{handle}.GetDimensions(d{t});"));
                format!("d{t}")
            } else {
                l.raw_rw = true;
                let view = l.view_of(src, at, false);
                l.raw_rw = false;
                let View::RawRw { handle, shift } = view? else {
                    return no(format!("{at:#x}: a writable buffer's size through another view"));
                };
                l.line(&format!("uint d{t};"));
                l.line(&format!("{handle}.GetDimensions(d{t});"));
                let bytes = format!("(max(d{t}, {shift}) - {shift})");
                match used.map(|x| x.stride).filter(|&x| x > 1) {
                    Some(stride) => format!("({bytes} / {})", hex(stride)),
                    None => bytes,
                }
            };
            for (_, v) in words {
                l.assign(v, &n, None);
            }
            Ok(())
        }
        _ => no(format!("{at:#x}: a writable view's descriptor read as numbers ({un})")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_writable_images_descriptor_words_are_the_translations() {
        assert_eq!(written_image(1, "image_store"), Some((2, "RWTexture2D<float4>")));
        assert_eq!(written_image(5, "image_store"), Some((7, "RWTexture2DArray<float4>")));
        // must fail: a cube, and a cube array sampled
        assert_eq!((written_image(3, "image_store"), written_image(5, "image_sample_lz")), (None, None));
        // 0xfac: the identity swizzle; type 9 is 2D, 13 a 2D array; one level: no last level
        assert_eq!(image_word(3, 2, 7).as_deref(), Some("0x90000facu"));
        assert_eq!(image_word(3, 7, 7).as_deref(), Some("0xd0000facu"));
        assert_eq!(image_word(4, 7, 7).as_deref(), Some("(d7 - 1u)"));
        assert_eq!((image_word(0, 2, 7), image_word(5, 2, 7)), (None, None));
        assert_eq!(measure(6, "h1", 3), "h1.GetDimensions(w3, d3);");
        assert_eq!(measure(7, "h1", 3), "h1.GetDimensions(w3, h3, d3);");
    }

    #[test]
    fn a_heap_picks_slot_is_its_handles_number() {
        let raw = |h: &str| View::Raw { handle: h.into(), shift: "s4".into() };
        assert_eq!(slot(&raw("h4"), 0).map_err(|e| e.0), Ok("w4".to_owned()));
        assert!(slot(&raw("root3"), 0).is_err(), "must fail: a root view has no slot");
        assert!(slot(&View::Typed { handle: "h4".into() }, 0).is_err(), "must fail: a typed view");
    }

    #[test]
    fn a_typed_heap_picks_slot_is_its_handles_number() {
        assert_eq!(typed_slot("h12", 0).map_err(|e| e.0), Ok("w12".to_owned()));
        assert!(typed_slot("h", 0).is_err() && typed_slot("rows3", 0).is_err(), "must fail: no number");
    }
}
