//! RECOMP-1: a mesh program's parameter exports, where the translation stores them in its own
//! way (`lower.rs`, the export's `param_row` and `halves`):
//! - the 2020 compiler's zeroed first entry (usage `Other(0)`): the one output row no other
//!   entry names ([`unnamed_row`], `Lower::unnamed_row`); none such, nothing is stored;
//! - a 16-bit row (`lower::half_outputs`): each exported dword carries halves, and each half
//!   goes to a 32-bit float element (the host declares them 32-bit), `legacyF16ToF32` of the
//!   low half and of the high half (`f16tof32` here); one half a dword (the low one) unless the
//!   row packs two (`pack2`), when `lower::packed_half` says which row and column each half of
//!   the parameter is ([`half_sources`]);
//! - an ordinary row whose element the console marks 16-bit: the translation refuses it ("a
//!   16-bit output the stage data does not mark"), so does this.
//!
//! Per-primitive outputs (`param` bit 7) stay refused (`lift.rs`).

use std::collections::{BTreeSet, HashMap};

use super::{L, Out, R, Refused, no};
use crate::dxbc::{Container, FourCC};
use crate::emit::container::SigElement;
use crate::native::{NativeProgram, StageIo, Usage};

/// The console's vertex output rows, as the translation reads them.
#[derive(Debug, Default)]
pub(super) struct Rows {
    /// The console container's output signature (`emit::signature` of `OSG1`).
    elements: Vec<SigElement>,
    /// `lower::half_outputs`: a 16-bit row's (two a dword, the partner row).
    halves: HashMap<u8, (bool, Option<u8>)>,
    /// [`unnamed_row`].
    unnamed: Option<u8>,
}

impl Rows {
    /// Whether a 16-bit row packs two halves a dword; none: the row is an ordinary one.
    pub(super) fn packed(&self, row: u8) -> Option<bool> {
        self.halves.get(&row).map(|h| h.0)
    }

    /// Whether the console marks the element at `row`, channel `ch` 16-bit.
    pub(super) fn marked_half(&self, row: u8, ch: u8) -> bool {
        self.elements.iter().find(|o| o.row == Some(u32::from(row)) && ch >= o.col && ch < o.col + o.cols).is_some_and(|o| o.half)
    }
}

/// A mesh program's [`Rows`].
pub(super) fn rows(c: &Container, native: &NativeProgram) -> R<Box<Rows>> {
    let elements = match c.part(FourCC::OSG1) {
        Some(p) => crate::emit::signature(p.data).map_err(|e| Refused(format!("the output signature: {e:?}")))?,
        None => Vec::new(),
    };
    let halves = crate::emit::lower::half_outputs(&native.io, &elements);
    let unnamed = unnamed_row(&native.io, &elements);
    Ok(Box::new(Rows { elements, halves, unnamed }))
}

/// `Lower::unnamed_row`: the one arbitrary output row no per-vertex entry other than the zeroed
/// one names; none when there are none or several.
fn unnamed_row(io: &StageIo, elements: &[SigElement]) -> Option<u8> {
    let StageIo::Ms(ms) = io else {
        return None;
    };
    let named = |r: u32| ms.outputs.iter().any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r);
    let free: BTreeSet<u32> = elements.iter().filter(|o| o.kind == 0).filter_map(|o| o.row).filter(|&r| !named(r)).collect();
    match free.into_iter().collect::<Vec<_>>()[..] {
        [r] => u8::try_from(r).ok(),
        _ => None,
    }
}

/// Where each half of a 16-bit row's export goes: (channel, high half, register, column), in
/// the translation's order (channel, then low before high); halves with no element are left out.
pub(super) fn half_sources(rows: &Rows, row: u8, pack2: bool) -> Vec<(u8, bool, u32, u8)> {
    let packs: Vec<(u8, Option<u8>)> = rows.halves.iter().filter(|(_, h)| h.0).map(|(&r, h)| (r, h.1)).collect();
    let mut out = Vec::new();
    for ch in 0..4u8 {
        for high in [false, true] {
            let h = 2 * ch + u8::from(high);
            let src = if pack2 { crate::emit::lower::packed_half(&rows.elements, &packs, row, h) } else { (!high).then_some((row, ch)) };
            let Some((r, c)) = src else { continue };
            if rows.elements.iter().any(|o| o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols) {
                out.push((ch, high, u32::from(r), c));
            }
        }
    }
    out
}

/// The row a mesh parameter export writes in the ordinary way (`lift.rs` `export`), or none when
/// it writes nothing or was written here (a 16-bit row).
pub(super) fn param(l: &mut L, usage: Usage, row: u8, guard: &str, vals: &[Option<String>]) -> R<Option<u8>> {
    let Some(rows) = l.m.rows.take() else {
        return Ok(Some(row));
    };
    let r = param_inner(l, &rows, usage, row, guard, vals);
    l.m.rows = Some(rows);
    r
}

fn param_inner(l: &mut L, rows: &Rows, usage: Usage, row: u8, guard: &str, vals: &[Option<String>]) -> R<Option<u8>> {
    let row = match usage {
        Usage::Other(0) => match rows.unnamed {
            Some(r) => r,
            None => return Ok(None),
        },
        _ => row,
    };
    let Some(&(pack2, _)) = rows.halves.get(&row) else {
        for ch in 0..4u8 {
            if vals.get(usize::from(ch)).is_some_and(Option::is_some)
                && rows.elements.iter().find(|o| o.row == Some(u32::from(row)) && ch >= o.col && ch < o.col + o.cols).is_some_and(|o| o.half)
            {
                return no(format!("param row {row}: a 16-bit output the stage data does not mark"));
            }
        }
        return Ok(Some(row));
    };
    let mut writes = Vec::new();
    for (ch, high, reg, c) in half_sources(rows, row, pack2) {
        let Some(x) = vals.get(usize::from(ch)).cloned().flatten() else { continue };
        // the translation's element at that register and column (none: it declares none, as for an
        // ordinary row nothing reads)
        let Some(o) = l.outs.iter().find(|o| o.reg == reg && o.system == 0 && u32::from(c) >= o.first && u32::from(c) < o.first + o.count) else {
            continue;
        };
        if o.ty != "float" {
            return no(format!("param row {row}: a 16-bit half into a {} output", o.ty));
        }
        let lhs = if o.count == 1 { format!("verts[_t].{}", o.field) } else { format!("verts[_t].{}.{}", o.field, ["x", "y", "z", "w"][(u32::from(c) - o.first) as usize]) };
        let bits = if high { format!("({x} >> 16u)") } else { x };
        writes.push(format!("{lhs} = f16tof32({bits});"));
    }
    if !writes.is_empty() {
        let limit = if l.m.threads > l.m.max_v { format!(" && _t < {}u", l.m.max_v) } else { String::new() };
        l.line(&format!("if ({guard}_t < _nv{limit}) {{"));
        l.depth += 1;
        for w in writes {
            l.line(&w);
        }
        l.depth -= 1;
        l.line("}");
    }
    Ok(None)
}

/// Where channel `ch` of a `pos1` / `pos2` export goes (`lower.rs` `export`, `Target::Position(1..=2)`):
/// without the misc vector those carry the clip, then the cull distances, in semantic order, flat
/// over their columns; a channel past them is one the clipper does not enable (nothing).
/// (index into `outs`, column)
fn distance_slot(outs: &[Out], n: u8, ch: u8) -> Option<(usize, u32)> {
    let mut dists: Vec<usize> = (0..outs.len()).filter(|&i| matches!(outs[i].system, 2 | 3)).collect();
    dists.sort_by_key(|&i| (outs[i].system, outs[i].index));
    let k = usize::from(n - 1) * 4 + usize::from(ch);
    dists.iter().flat_map(|&i| (0..outs[i].count).map(move |c| (i, c))).nth(k)
}

/// A mesh program's `pos1` / `pos2` export: its channels into the clip and cull distances.
pub(super) fn distances(l: &mut L, n: u8, guard: &str, vals: &[Option<String>]) -> R<()> {
    let mut writes = Vec::new();
    for (ch, x) in vals.iter().enumerate() {
        let Some(x) = x else { continue };
        let Some((i, c)) = distance_slot(&l.outs, n, ch as u8) else { continue };
        let o = &l.outs[i];
        let lhs = if o.count == 1 { format!("verts[_t].{}", o.field) } else { format!("verts[_t].{}.{}", o.field, ["x", "y", "z", "w"][c as usize]) };
        writes.push(format!("{lhs} = asfloat({x});"));
    }
    if writes.is_empty() {
        return Ok(());
    }
    let limit = if l.m.threads > l.m.max_v { format!(" && _t < {}u", l.m.max_v) } else { String::new() };
    l.line(&format!("if ({guard}_t < _nv{limit}) {{"));
    l.depth += 1;
    for w in writes {
        l.line(&w);
    }
    l.depth -= 1;
    l.line("}");
    Ok(())
}

/// The interpolation modifier of each output (`lift.rs` `file`'s struct, in its order), so dxc
/// packs the struct where the translation's signature has it. dxc places each element in order
/// at the first row and column it fits (a row holds one interpolation mode), so a narrow element
/// the translation puts beside a later row's (one float at w of row 13) would go into an earlier
/// row's free columns (w of row 6) and the signatures would differ. Such a row of float outputs
/// is written `centroid` (else `sample`): a mode no earlier row has, so its elements pack only
/// there. With one sample a pixel both are the pixel's centre, as `linear` is; the host's
/// stages link by register and mask, not by the output's mode (`sig.py` checks the rows after
/// dxc, the pipeline compares no output modes), and the pixel stage reads with its own modes.
/// Rows the default places right, and outputs with clip or cull distances, are written as before.
pub(super) fn packing(outs: &[Out]) -> Vec<&'static str> {
    let mut modes = vec![""; outs.len()];
    let sorted = outs.windows(2).all(|w| (w[0].reg, w[0].first) < (w[1].reg, w[1].first));
    if !sorted || outs.iter().any(|o| matches!(o.system, 2 | 3) || o.first + o.count > 4) {
        return modes;
    }
    // (the rows as dxc fills them: each its class, the columns taken)
    let mut rows: Vec<(&str, u8)> = Vec::new();
    let mut k = 0;
    while k < outs.len() {
        let ids: Vec<usize> = (k..outs.len()).take_while(|&x| outs[x].reg == outs[k].reg).collect();
        k += ids.len();
        let float = ids.iter().all(|&x| outs[x].ty == "float" && outs[x].system == 0);
        let options: &[(&str, &str)] = if float { &[("", "linear"), ("centroid ", "centroid"), ("sample ", "sample")] } else { &[("", "")] };
        let mut chosen = None;
        for &(modifier, class) in options {
            let mut trial = rows.clone();
            if ids.iter().all(|&x| place(&mut trial, class_of(&outs[x], class), outs[x].count) == (outs[x].reg, outs[x].first)) {
                chosen = Some((modifier, trial));
                break;
            }
        }
        match chosen {
            Some((modifier, trial)) => {
                rows = trial;
                for &x in &ids {
                    modes[x] = modifier;
                }
            }
            // (none places it: written as before, `sig.py` refuses what dxc makes of it)
            None => {
                for &x in &ids {
                    place(&mut rows, class_of(&outs[x], "linear"), outs[x].count);
                }
            }
        }
    }
    modes
}

/// The packing class of an output: SV_Position its own, integers flat, floats `float`'s.
fn class_of<'a>(o: &Out, float: &'a str) -> &'a str {
    match (o.system, o.ty) {
        (1, _) => "position",
        (_, "float") => float,
        _ => "flat",
    }
}

/// dxc's first fit: the first row (of the class, or empty) and column with `count` columns
/// free, taken; (row, column).
fn place<'a>(rows: &mut Vec<(&'a str, u8)>, class: &'a str, count: u32) -> (u32, u32) {
    let want = ((1u32 << count) - 1) as u8;
    for r in 0.. {
        if r == rows.len() {
            rows.push(("", 0));
        }
        let (c, used) = rows[r];
        if !(c.is_empty() || c == class) {
            continue;
        }
        for col in 0..=(4 - count) {
            if used & (want << col) == 0 {
                rows[r] = (class, used | want << col);
                return (r as u32, col);
            }
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{MeshIo, VsOutput};

    fn el(name: &str, row: u32, col: u8, cols: u8, half: bool) -> SigElement {
        SigElement { name: name.into(), index: 0, kind: 0, comp: 9, interp: 0, row: Some(row), col, cols, usage: 0, half }
    }

    fn out(usage: Usage, row: u8, param: u8, fp16: bool, pack2: bool) -> VsOutput {
        VsOutput { usage, row, param, fp16, pack2 }
    }

    fn ms(outputs: Vec<VsOutput>) -> StageIo {
        StageIo::Ms(MeshIo { outputs, clip_cntl: 0, threads: 64, max_vertices: 64, max_primitives: 64, topology: 2, lds_bytes: 0 })
    }

    #[test]
    fn the_zeroed_first_entry_writes_the_one_row_no_entry_names() {
        let elements = vec![el("TEXCOORD", 0, 0, 4, false), el("TEXCOORD", 1, 0, 4, false), el("TEXCOORD", 2, 0, 2, false)];
        let io = ms(vec![out(Usage::Other(0), 0, 0, false, false), out(Usage::Generic, 0, 1, false, false), out(Usage::Generic, 2, 2, false, false)]);
        assert_eq!(unnamed_row(&io, &elements), Some(1));
        // must fail: two rows no entry names, none is taken
        let io = ms(vec![out(Usage::Other(0), 0, 0, false, false), out(Usage::Generic, 2, 1, false, false)]);
        assert_eq!(unnamed_row(&io, &elements), None);
        // a per-primitive entry names no vertex row
        let io = ms(vec![out(Usage::Other(0), 0, 0, false, false), out(Usage::Generic, 0, 1, false, false), out(Usage::Generic, 1, 0x80, false, false), out(Usage::Generic, 2, 2, false, false)]);
        assert_eq!(unnamed_row(&io, &elements), Some(1));
    }

    #[test]
    fn halves_go_where_the_translation_puts_them() {
        // row 1 packs two halves a dword with its partner, row 2 (the next 16-bit row no entry names)
        let elements = vec![el("SV_Position", 0, 0, 4, false), el("TEXCOORD", 1, 0, 4, true), el("TEXCOORD", 2, 0, 2, true), el("TEXCOORD", 3, 0, 3, true)];
        let io = ms(vec![out(Usage::Generic, 1, 0, true, true), out(Usage::Generic, 3, 1, true, false)]);
        let halves = crate::emit::lower::half_outputs(&io, &elements);
        assert_eq!(halves.get(&1), Some(&(true, Some(2))));
        assert_eq!(halves.get(&3), Some(&(false, None)));
        let rows = Rows { elements, halves, unnamed: None };
        // channel c of row 1: dword c, low then high half; dwords 0-1 fill row 1, dword 2 row 2
        assert_eq!(
            half_sources(&rows, 1, true),
            vec![(0, false, 1, 0), (0, true, 1, 1), (1, false, 1, 2), (1, true, 1, 3), (2, false, 2, 0), (2, true, 2, 1)]
        );
        // one half a dword: the low halves, channels the element covers
        assert_eq!(half_sources(&rows, 3, false), vec![(0, false, 3, 0), (1, false, 3, 1), (2, false, 3, 2)]);
        // must fail: as if every half went to its own row's channel, the packed row loses its partner
        assert_ne!(half_sources(&rows, 1, true), half_sources(&rows, 1, false));
    }

    fn dist(system: u32, index: u32, count: u32) -> Out {
        Out { field: format!("d{system}_{index}"), semantic: String::new(), index, system, ty: "float", reg: 0, first: 0, count }
    }

    #[test]
    fn distances_go_where_the_translation_puts_them() {
        // signature order cull1, clip0 (2 columns), cull0: clip first, then cull by index
        let outs = [dist(3, 1, 1), dist(2, 0, 2), dist(0, 0, 4), dist(3, 0, 1)];
        assert_eq!(distance_slot(&outs, 1, 0), Some((1, 0)));
        assert_eq!(distance_slot(&outs, 1, 1), Some((1, 1)));
        assert_eq!(distance_slot(&outs, 1, 2), Some((3, 0)));
        assert_eq!(distance_slot(&outs, 1, 3), Some((0, 0)));
        assert_eq!(distance_slot(&outs, 2, 0), None);
        // the must-fail twin: signature order would put cull1 first
        assert_ne!(distance_slot(&outs, 1, 0), Some((0, 0)));
    }

    fn o(semantic: &str, ty: &'static str, reg: u32, first: u32, count: u32) -> Out {
        Out { field: format!("o{reg}_{first}"), semantic: semantic.into(), index: 0, system: u32::from(semantic == "SV_Position"), ty, reg, first, count }
    }

    #[test]
    fn rows_pack_where_the_translation_puts_them() {
        // a float3 at rows 6 and 13, one float at w of row 13: by default the float would go to
        // w of row 6, so row 13 is written centroid; the rest as before
        let outs = [
            o("SV_Position", "float", 0, 0, 4),
            o("A", "uint", 1, 0, 1),
            o("B", "uint", 1, 1, 1),
            o("C", "float", 2, 0, 4),
            o("D", "float", 3, 0, 3),
            o("E", "float", 4, 0, 3),
            o("F", "float", 4, 3, 1),
            o("G", "float", 5, 0, 4),
        ];
        assert_eq!(packing(&outs), vec!["", "", "", "", "", "centroid ", "centroid ", ""]);
        // must fail: all linear, the float lands at w of row 3
        let mut rows = Vec::new();
        let placed: Vec<(u32, u32)> = outs.iter().map(|x| place(&mut rows, class_of(x, "linear"), x.count)).collect();
        assert_eq!(placed[6], (3, 3));
        // a struct the default already places: nothing changes
        assert!(packing(&outs[..5]).iter().all(|m| m.is_empty()));
    }
}
