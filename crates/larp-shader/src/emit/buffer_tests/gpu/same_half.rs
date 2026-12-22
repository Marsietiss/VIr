//! RECOMP-1: `same` (`title_programs.rs`) reading a mesh program's 16-bit parameter rows, which it
//! refused ("16-bit outputs"). The translation stores each half of an exported dword in a 32-bit
//! float element (`lower.rs`: `legacyF16ToF32` of the low half and of the high half; one half a
//! dword, the low one, unless the row packs two, when `lower::packed_half` says which row and
//! column each half goes to); `lift_mesh.rs` writes the native form so. So the reference's export
//! gives the tap half by half: each half widened to its f32 bits, at the dword of the element the
//! translation stores it in.

use crate::dxbc::{Container, FourCC};
use crate::emit::container::SigElement;
use crate::native::StageIo;

/// The console container's output signature (its rows marked 16-bit); none when it has none.
pub(super) fn console_outputs(bytes: &[u8]) -> Vec<SigElement> {
    let Ok(c) = Container::parse(bytes) else { return Vec::new() };
    c.part(FourCC::OSG1).and_then(|p| crate::emit::signature(p.data).ok()).unwrap_or_default()
}

/// Where the halves of the export of 16-bit row `row` land in a thread's record of the tap:
/// (channel of the export, high half, dword of the outputs, four an element), in the translation's order. `console`:
/// [`console_outputs`]; `translation`: the translation's output signature (its element `id` is at
/// dwords `4 id ..`, the element's first column at the first). A half whose register and column
/// neither signature has is left out, as the translation leaves it out.
pub(super) fn half_taps(io: &StageIo, console: &[SigElement], translation: &[SigElement], row: u8) -> Result<Vec<(u8, bool, usize)>, String> {
    let halves = crate::emit::lower::half_outputs(io, console);
    let Some(&(pack2, _)) = halves.get(&row) else {
        return Err(format!("16-bit output row {row}: not a 16-bit row of the signature"));
    };
    let packs: Vec<(u8, Option<u8>)> = halves.iter().filter(|(_, h)| h.0).map(|(&r, h)| (r, h.1)).collect();
    let within = |e: &SigElement, r: u8, c: u8| e.row == Some(u32::from(r)) && (e.col..e.col + e.cols).contains(&c);
    let mut taps = Vec::new();
    for ch in 0..4u8 {
        for high in [false, true] {
            let h = 2 * ch + u8::from(high);
            let src = if pack2 { crate::emit::lower::packed_half(console, &packs, row, h) } else { (!high).then_some((row, ch)) };
            let Some((r, c)) = src else { continue };
            if !console.iter().any(|e| within(e, r, c)) {
                continue;
            }
            let Some(id) = translation.iter().position(|e| e.kind == 0 && within(e, r, c)) else { continue };
            let e = &translation[id];
            if e.comp != 9 {
                return Err(format!("16-bit output row {row}: a half into an output of component type {}", e.comp));
            }
            // (the caller places the dword in a record and bounds it: `title_programs.rs` `placed`)
            taps.push((ch, high, id * 4 + usize::from(c - e.col)));
        }
    }
    Ok(taps)
}

/// The f32 bits of the half in the low 16 bits of `h`, exactly (`legacyF16ToF32`, `f16tof32`):
/// denormal halves are normal floats, infinities stay, a NaN keeps its payload.
pub(super) fn widen(h: u32) -> u32 {
    let sign = (h & 0x8000) << 16;
    let (exp, man) = (h >> 10 & 0x1F, h & 0x3FF);
    match (exp, man) {
        (0, 0) => sign,
        (0, mut m) => {
            let mut e = 127 - 14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | e << 23 | (m & 0x3FF) << 13
        }
        (31, m) => sign | 0x7F80_0000 | m << 13,
        (e, m) => sign | (e + 112) << 23 | m << 13,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{MeshIo, Usage, VsOutput};

    #[test]
    fn halves_widen_exactly() {
        assert_eq!(widen(0x3C00), 1.0f32.to_bits());
        assert_eq!(widen(0xC000), (-2.0f32).to_bits());
        assert_eq!(widen(0x7BFF), 65504.0f32.to_bits());
        assert_eq!(widen(0x0001), 2.0f32.powi(-24).to_bits());
        assert_eq!(widen(0x03FF), (1023.0f32 * 2.0f32.powi(-24)).to_bits());
        assert_eq!(widen(0x8000), (-0.0f32).to_bits());
        assert_eq!(widen(0x7C00), f32::INFINITY.to_bits());
        assert_eq!(widen(0x7E01), 0x7FC0_2000);
        // the high half is the caller's to shift down: only the low 16 bits are read
        assert_eq!(widen(0xABCD_3C00), 1.0f32.to_bits());
        // must fail: the exponent rebiased by 127 - 15 = 112 and no other
        assert_ne!(widen(0x3C00), (0x3C00u32 >> 10 & 0x1F) << 23);
    }

    fn el(row: u32, col: u8, cols: u8, half: bool, comp: u8) -> SigElement {
        SigElement { name: "TEXCOORD".into(), index: 0, kind: 0, comp, interp: 0, row: Some(row), col, cols, usage: 0, half }
    }

    fn io(outputs: Vec<VsOutput>) -> StageIo {
        StageIo::Ms(MeshIo { outputs, clip_cntl: 0, threads: 64, max_vertices: 64, max_primitives: 64, topology: 2, lds_bytes: 0 })
    }

    #[test]
    fn halves_land_at_the_translations_elements() {
        // row 1 packs two 16-bit rows a dword (its partner row 2, which no entry names); row 3 one half a dword
        let console = vec![el(1, 0, 4, true, 9), el(2, 0, 2, true, 9), el(3, 0, 3, true, 9)];
        let outs = vec![VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16: true, pack2: true }, VsOutput { usage: Usage::Generic, row: 3, param: 1, fp16: true, pack2: false }];
        let io = io(outs);
        // the translation's elements: position (id 0), then the rows (ids 1-3), all 32-bit floats
        let mut position = el(0, 0, 4, false, 9);
        position.kind = 3;
        let translation = vec![position, el(1, 0, 4, false, 9), el(2, 0, 2, false, 9), el(3, 0, 3, false, 9)];
        let packed = half_taps(&io, &console, &translation, 1).unwrap();
        // dword c of the export: its low and high half, row 1's four columns then row 2's two
        let want_packed: Vec<(u8, bool, usize)> = (0..6u8).map(|h| (h / 2, h % 2 == 1, if h < 4 { 4 + usize::from(h) } else { 8 + usize::from(h - 4) })).collect();
        assert_eq!(packed, want_packed);
        assert_eq!(half_taps(&io, &console, &translation, 3).unwrap(), vec![(0, false, 12), (1, false, 13), (2, false, 14)]);
        // must fail: read as one half a dword, row 1 loses its partner's halves
        let mut unpacked = io.clone();
        if let StageIo::Ms(ms) = &mut unpacked {
            ms.outputs[0].pack2 = false;
        }
        assert_ne!(half_taps(&unpacked, &console, &translation, 1).unwrap(), want_packed);
        // a row that is not 16-bit is not this function's
        assert!(half_taps(&io, &console, &translation, 2).is_err());
        // a half into an integer element: refused
        let mut ints = translation.clone();
        ints[3].comp = 5;
        assert!(half_taps(&io, &console, &ints, 3).is_err());
    }
}
