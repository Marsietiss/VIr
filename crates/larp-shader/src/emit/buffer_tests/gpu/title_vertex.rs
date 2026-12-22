//! RECOMP-VS: a vertex program's part of the sameness check (`title_programs.rs`): the attributes the
//! host's input layout feeds and the registers the console's fetch routine leaves them in, and where
//! its exports land among the translation's outputs (the clip and cull distances of `pos1` and
//! `pos2`, the halves of a 16-bit row). A record of the tap is a vertex: 64 an instance.

use std::collections::BTreeMap;

use super::{RECORD, half, mix};
use crate::dxbc::{Container, FourCC};
use crate::emit::container::SigElement;
use crate::native::{NativeProgram, StageIo};

/// The bytes of a vertex the input layout reads: a register of the signature each 16 bytes.
pub(super) const ROW: u32 = 16;

/// What an export's dword is of the output it goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    /// Its low or (true) high half, a 32-bit float of the output.
    Half(bool),
}

/// A vertex program's interface, from its translation's container.
#[derive(Debug, Default, Clone)]
pub(super) struct Vertex {
    /// The translation's attributes (`ISG1` without the system values).
    fed: Vec<SigElement>,
    /// The translation's outputs, in its order: the order of a tap's record.
    pub(super) outputs: Vec<SigElement>,
    /// By export target and channel: the halves of 16-bit rows, as (part, output, its channel).
    halves: BTreeMap<(u8, u8), Vec<(Part, u32, u8)>>,
}

impl Vertex {
    pub(super) fn of(native: &NativeProgram, console: &[u8], dxil: &[u8]) -> Result<Vertex, String> {
        let part = |bytes: &[u8], name: FourCC| -> Result<Vec<SigElement>, String> {
            let c = Container::parse(bytes).map_err(|e| format!("{e:?}"))?;
            match c.part(name) {
                Some(p) => crate::emit::signature(p.data).map_err(|e| format!("{e:?}")),
                None => Ok(Vec::new()),
            }
        };
        let StageIo::Vs { outputs, .. } = &native.io else { return Err("no vertex program".to_owned()) };
        let mut fed = part(dxil, FourCC::ISG1)?;
        fed.retain(|e| e.kind == 0 && e.row.is_some());
        let own = part(console, FourCC::OSG1)?;
        let translated = part(dxil, FourCC::OSG1)?;
        let rows = crate::emit::lower::half_outputs(&native.io, &own);
        let packs: Vec<(u8, Option<u8>)> = rows.iter().filter(|(_, h)| h.0).map(|(&r, h)| (r, h.1)).collect();
        let mut halves: BTreeMap<(u8, u8), Vec<(Part, u32, u8)>> = BTreeMap::new();
        for o in outputs {
            let Some(&(pack2, _)) = rows.get(&o.row) else { continue };
            for ch in 0..4u8 {
                for high in [false, true] {
                    let to = if pack2 { crate::emit::lower::packed_half(&own, &packs, o.row, 2 * ch + u8::from(high)) } else { (!high).then_some((o.row, ch)) };
                    let Some((r, c)) = to else { continue };
                    if let Some(id) = holding(&translated, r, c) {
                        halves.entry((32 + (o.param & 0x7F), ch)).or_default().push((Part::Half(high), id as u32, c - translated[id].col));
                    }
                }
            }
        }
        Ok(Vertex { fed, outputs: translated, halves })
    }

    /// The attribute `c` of register `row` of vertex `v`: floats of a few sizes, small whole numbers.
    fn value(&self, seed: u32, v: u32, row: u32, c: u8) -> u32 {
        let whole = self.fed.iter().any(|e| e.row == Some(row) && (e.col..e.col + e.cols).contains(&c) && e.comp != 9);
        let column = mix(seed.wrapping_mul(0x9E37_79B9) ^ 0xA77A ^ row << 8 ^ u32::from(c));
        let x = mix(column ^ v.wrapping_mul(0x0101_0193) ^ 0x2545_F491);
        let unit = f32::from_bits(0x3F80_0000 | x >> 9) - 1.0;
        match (whole, column >> 30) {
            (true, 0) => x & 1,
            (true, _) => x & 31,
            (false, 0) => (unit * 2.0 - 1.0).to_bits(),
            (false, 1) => unit.to_bits(),
            (false, 2) => (unit * 16.0 - 8.0).to_bits(),
            (false, _) => (unit * 200.0 - 100.0).to_bits(),
        }
    }

    /// Bytes a vertex of the vertex buffer (0: the program reads none).
    pub(super) fn stride(&self) -> u32 {
        self.fed.iter().filter_map(|e| e.row).max().map_or(0, |r| (r + 1) * ROW)
    }

    /// The vertex buffer, `ROW` bytes a register.
    pub(super) fn buffer(&self, seed: u32, vertices: u32) -> Vec<u8> {
        (0..vertices)
            .flat_map(|v| (0..self.stride() / 4).map(move |d| (v, d)))
            .flat_map(|(v, d)| self.value(seed, v, d / 4, (d % 4) as u8).to_le_bytes())
            .collect()
    }

    /// The registers instance `g`'s vertices start with: the vertex id, the instance id, the
    /// attributes where the fetch routine leaves them.
    pub(super) fn registers(&self, native: &NativeProgram, seed: u32, g: u32, threads: usize) -> Vec<Vec<u32>> {
        let mut out = vec![(0..threads as u32).collect(), vec![0; threads], vec![0; threads], vec![g; threads]];
        if let StageIo::Vs { inputs, .. } = &native.io {
            for i in inputs {
                for c in (0..4u8).filter(|c| i.mask >> c & 1 == 1) {
                    let at = usize::from(i.vgpr + c);
                    if out.len() <= at {
                        out.resize(at + 1, vec![0; threads]);
                    }
                    out[at] = (0..threads as u32).map(|v| self.value(seed, v, i.row.into(), c)).collect();
                }
            }
        }
        out
    }

    /// Where the parameter and position exports land: (the first dword of a record, the first
    /// channel in the export, channels) by target. A row of halves is not among them ([`Vertex::half`]).
    pub(super) fn exports(&self, native: &NativeProgram) -> BTreeMap<u8, Vec<(u32, u8, u8)>> {
        let mut out: BTreeMap<u8, Vec<(u32, u8, u8)>> = BTreeMap::new();
        if let Some(id) = self.outputs.iter().position(|e| e.kind == 3) {
            out.insert(12, vec![(id as u32 * 4, 0, 4)]);
        }
        for (target, part) in distances(&self.outputs) {
            out.entry(target).or_default().push(part);
        }
        if let StageIo::Vs { outputs, .. } = &native.io {
            for o in outputs {
                let target = 32 + (o.param & 0x7F);
                if (0..4).any(|c| self.halves.contains_key(&(target, c))) {
                    continue;
                }
                let ids = (0..self.outputs.len()).filter(|&id| self.outputs[id].kind == 0 && self.outputs[id].row == Some(o.row.into()));
                out.insert(target, ids.map(|id| (id as u32 * 4, self.outputs[id].col, self.outputs[id].cols)).collect());
            }
        }
        out
    }

    /// The tap's dwords (of a record) one export's channel gives through a 16-bit row, with their bits.
    pub(super) fn half(&self, target: u8, ch: u8, x: u32) -> Vec<(usize, u32)> {
        let Some(parts) = self.halves.get(&(target, ch)) else { return Vec::new() };
        parts
            .iter()
            .filter(|p| (p.1 as usize) < RECORD / 4)
            .map(|&(Part::Half(high), id, c)| (id as usize * 4 + usize::from(c), half(if high { x >> 16 } else { x & 0xFFFF })))
            .collect()
    }

    /// Whether a tap's dword of a record is a channel an output has.
    pub(super) fn has(&self, d: usize) -> bool {
        self.outputs.get(d / 4).is_some_and(|e| d % 4 < usize::from(e.cols)) && d < RECORD
    }
}

/// Where `pos1` and `pos2` (targets 13, 14) land (`lower.rs` `export`: the clip, then the cull
/// distances, in semantic order; a distance element over two vectors gives a piece of itself in each):
/// a channel at a time, as [`Vertex::exports`] has them.
pub(super) fn distances(outputs: &[SigElement]) -> Vec<(u8, (u32, u8, u8))> {
    let mut dists: Vec<usize> = (0..outputs.len()).filter(|&i| matches!(outputs[i].kind, 6 | 7)).collect();
    dists.sort_by_key(|&i| (outputs[i].kind, outputs[i].index));
    let flat = dists.into_iter().flat_map(|i| (0..outputs[i].cols).map(move |c| i as u32 * 4 + u32::from(c)));
    flat.zip(0u8..).map(|(dword, at)| (13 + at / 4, (dword, at % 4, 1))).collect()
}

fn holding(elements: &[SigElement], row: u8, c: u8) -> Option<usize> {
    elements.iter().position(|e| e.kind == 0 && e.row == Some(row.into()) && (e.col..e.col + e.cols).contains(&c))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn el(name: &str, index: u32, kind: u8, comp: u8, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement { name: name.into(), index, kind, comp, interp: 0, row: Some(row), col, cols, usage: 0, half: false }
    }

    fn program() -> (NativeProgram, Vertex) {
        use crate::native::{Usage, VsInput, VsOutput};
        let io = StageIo::Vs {
            inputs: vec![VsInput { usage: Usage::Generic, row: 0, mask: 0x7, vgpr: 4 }, VsInput { usage: Usage::Generic, row: 1, mask: 0x3, vgpr: 8 }],
            outputs: vec![VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16: false, pack2: false }],
        };
        let native = NativeProgram { stage: crate::native::HwStage::Vs, wave64: true, vgprs: 12, layout: Vec::new(), used: Vec::new(), io, code: Vec::new() };
        let v = Vertex {
            fed: vec![el("POSITION", 0, 0, 9, 0, 0, 3), el("BLENDINDICES", 0, 0, 5, 1, 0, 2)],
            outputs: vec![el("SV_Position", 0, 3, 9, 0, 0, 4), el("TEXCOORD", 0, 0, 9, 1, 0, 2), el("SV_CullDistance", 0, 7, 9, 2, 3, 1), el("SV_ClipDistance", 0, 6, 9, 2, 0, 3), el("SV_ClipDistance", 1, 6, 9, 3, 0, 2)],
            halves: BTreeMap::from([((33, 1), vec![(Part::Half(false), 1, 0), (Part::Half(true), 1, 1)])]),
        };
        (native, v)
    }

    #[test]
    fn a_vertex_starts_with_what_the_vertex_buffer_holds() {
        let (native, v) = program();
        let bytes = v.buffer(3, 64);
        assert_eq!((v.stride(), bytes.len()), (32, 64 * 32));
        let word = |vertex: usize, row: usize, c: usize| u32::from_le_bytes(bytes[vertex * 32 + row * 16 + 4 * c..][..4].try_into().unwrap());
        let regs = v.registers(&native, 3, 2, 64);
        assert_eq!((regs[0][7], regs[3][7], regs.len()), (7, 2, 10));
        for n in [0, 7, 63] {
            assert_eq!([regs[4][n], regs[5][n], regs[6][n]], [word(n, 0, 0), word(n, 0, 1), word(n, 0, 2)]);
            assert_eq!([regs[8][n], regs[9][n]], [word(n, 1, 0), word(n, 1, 1)]);
            assert!(regs[8][n] < 32 && regs[9][n] < 32, "whole numbers are small");
        }
        // must fail: another seed's vertices are others
        assert_ne!(v.buffer(4, 64), bytes);
        assert_ne!(regs[4][0], regs[4][1]);
    }

    #[test]
    fn exports_land_where_the_translation_stores_them() {
        let (native, v) = program();
        let e = v.exports(&native);
        assert_eq!(e[&12], [(0, 0, 4)]);
        assert_eq!(e[&32], [(4, 0, 2)]);
        // clip 0 (three), clip 1 (two, over both vectors), then the cull distance
        assert_eq!(e[&13], [(12, 0, 1), (13, 1, 1), (14, 2, 1), (16, 3, 1)]);
        assert_eq!(e[&14], [(17, 0, 1), (8, 1, 1)]);
        assert_eq!(v.half(33, 1, 0x3C00_4000), [(4, 2.0f32.to_bits()), (5, 1.0f32.to_bits())]);
        assert!(v.half(33, 0, 0).is_empty());
        assert_eq!((v.has(3), v.has(5), v.has(6), v.has(60)), (true, true, false, false));
    }
}
