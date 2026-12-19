//! What only a mesh program has: the counts and the culled primitives at its start, the early end
//! of its loop over threads, and the primitives it exports.
//!
//! A unit of the lowering (`by_hash::UNITS`): only a mesh program reaches it, and only a mesh
//! program's key holds it. Nothing else may call in here.

use super::{Attr, Bin, Export, Inst, Lower, Reg, TAPS, Term, V, Val, Why, flags, pred};

impl Lower<'_> {
    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane first culls
    // its primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    pub(super) fn mesh_validate_and_clamp(&mut self, mut mesh: crate::emit::shader::Mesh) -> Result<crate::emit::shader::Mesh, Why> {
        #[cfg(test)]
        crate::emit::by_hash::unit_ran("mesh");
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use crate::emit::container::{MESH_OUTPUT_LIMIT, MESH_OUTPUT_SHOWN, mesh_output_bytes};
        let (outputs, prims) = (&self.s.outputs, &self.s.prims);
        let fits = |m: crate::emit::shader::Mesh| {
            mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives) <= MESH_OUTPUT_LIMIT
        };
        if !fits(mesh) {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            // shortcut: outputs a little past the cap even at the lane count
            // are still emitted with the lower maxima: the card delivers them
            // ([`MESH_OUTPUT_SHOWN`]). More takes the device away.
            if mesh_output_bytes(&self.s.outputs, &self.s.prims, mesh.max_vertices, mesh.max_primitives) > MESH_OUTPUT_SHOWN {
                return Err("mesh outputs past what the card delivers");
            }
            self.s.mesh = Some(mesh);
        }
        // `LARP_DEBUG_MESH_MAX` (a measurement, not a setting: it drops geometry; ported from
        // `vfrcp/Larp-vfrcp` `d66754e0`, GPL-3.0-or-later): the maxima come down to its number,
        // so the counts are clamped to it, lanes past it write nothing and primitives naming a
        // vertex past it are culled, all by the guards the maxima already drive. With `c` the
        // container still declares the maxima it had, which tells the reservation's cost from
        // the dropped work's.
        if let Some((cap, declare)) = crate::emit::xcost::debug_mesh_max() {
            let before = (mesh.max_vertices, mesh.max_primitives);
            mesh.max_vertices = mesh.max_vertices.min(cap);
            mesh.max_primitives = mesh.max_primitives.min(cap);
            if !declare {
                mesh.declared = Some(before);
            }
            self.s.mesh = Some(mesh);
        }
        Ok(mesh)
    }

    pub(super) fn mesh_prologue(&mut self, mesh: crate::emit::shader::Mesh) {
        #[cfg(test)]
        crate::emit::by_hash::unit_ran("mesh");
        let threads = self.s.threads.expect("mesh")[0];
        // (a prepass compute form's code starts after its record is taken: `self.cur`)
        let e = if super::mesh_prepass() { self.cur } else { self.s.entry };
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.mesh_counts_set(e, v, p);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.mesh_indices(self.cur, &[index, z, z, z]);
            self.end_guarded(at, &[]);
        }
    }

    /// `LARP_MESH_PASSES`: an allocation request is sent here (`s_sendmsg` GS_ALLOC_REQ, M0 =
    /// vertices | primitives << 12, twelve bits each): the larger count is made in this
    /// block and noted for [`Self::mesh_passes`]. A request whose M0 the lowering does not
    /// hold leaves the program without the early end.
    pub(super) fn asked_here(&mut self, inst: &Inst) {
        #[cfg(test)]
        crate::emit::by_hash::unit_ran("mesh");
        let m0 = inst.read(Reg::S(crate::ir::M0)).ok_or("an allocation request without M0").and_then(|v| self.i32_of(v));
        let m0 = match m0 {
            Ok(m0) => m0,
            Err(_) => {
                self.asked = Err("an allocation request whose counts the lowering does not hold");
                return;
            }
        };
        let c = self.cur;
        let (mask, twelve) = (self.s.m.i32(0xFFF), self.s.m.i32(12));
        let vertices = self.s.m.bin(c, Bin::And, m0, mask);
        let shifted = self.s.m.bin(c, Bin::LShr, m0, twelve);
        let primitives = self.s.m.bin(c, Bin::And, shifted, mask);
        let more = self.s.m.cmp(c, pred::IUGT, vertices, primitives);
        let larger = self.s.m.select(c, more, vertices, primitives);
        if let Ok(asked) = self.asked.as_mut() {
            asked.push((c, larger));
        }
    }

    /// `LARP_MESH_PASSES` ([`crate::emit::ports::mesh_passes`]): the mesh loop `made` ends after the
    /// last pass that holds a thread below either count asked for. Each thread carries
    /// the larger count of the request it sent (the largest number until it sent one); at
    /// a pass's end the wave takes the least of its lanes', and the next pass, threads
    /// `32 next` and up, runs only if `32 next` is below it. `Err`, the loop as it was:
    /// no request followed, or a write that is not a stage output (a thread past the
    /// counts could still have work).
    ///
    /// One thing a thread past the counts does write is ours: the prologue has thread `t`
    /// cull primitive `t` (and `t` + the group's `threads`, ...) before the program runs
    /// ([`Self::mesh_prologue`]), and the host draws every primitive of the declared count.
    /// So the primitives of the passes after the first are culled here before the loop,
    /// by the lane that stands for them, and a pass that does not run leaves them culled.
    pub(super) fn mesh_passes(&mut self, made: crate::emit::bitcode::MeshLoop, threads: u32) -> Result<(), &'static str> {
        #[cfg(test)]
        crate::emit::by_hash::unit_ran("mesh");
        let asked = self.asked.clone()?;
        if asked.is_empty() {
            return Err("no allocation request");
        }
        // (tests: the harness's tap stores each output a second time, `Lower::tap`, and a
        // fixture may be let its own store)
        let taps = TAPS.with(std::cell::Cell::get);
        #[cfg(test)]
        let taps = taps + crate::emit::ports::TEST_MESH_PASSES_STORES.get();
        if self.s.m.writes_past_outputs(taps).is_some() {
            return Err("a write that is not a stage output");
        }
        let mut defs = Vec::with_capacity(asked.len());
        for (b, a) in asked {
            // An instruction is where it stands now; a constant count stays with the block
            // the request was lowered in (the entry's code is the loop's header now).
            let at = match a {
                V::Inst(_) => self.s.m.block_of(a).ok_or("the request's counts were not kept")?,
                _ if b == 0 => made.header,
                _ => b,
            };
            defs.push((at, a));
        }
        let never = self.s.m.i32(u32::MAX);
        let mine = self.s.m.reaching(&defs, never, made.latch);
        let (least, unsigned) = (self.s.m.i8(2), self.s.m.i8(1));
        let i32t = self.s.t.i32;
        let need = self.s.op(made.latch, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[mine, least, unsigned]);
        self.s.flags |= flags::WAVE_OPS;
        #[cfg(test)]
        let need = if crate::emit::ports::mesh_passes_planted() {
            let one = self.s.m.i32(1);
            self.s.m.bin(made.latch, Bin::LShr, need, one)
        } else {
            need
        };
        let five = self.s.m.i32(5);
        let first = self.s.m.bin(made.latch, Bin::Shl, made.next, five);
        let reached = self.s.m.cmp(made.latch, pred::IULT, first, need);
        let more = self.s.m.bin(made.latch, Bin::And, made.more, reached);
        self.s.m.terminate(made.latch, Term::CondBr(more, made.header, made.exit));
        // The culls of the passes after the first, before the loop (the planted form leaves
        // them out too: primitives of a pass that did not run keep what their memory held).
        #[cfg(test)]
        if crate::emit::ports::mesh_passes_planted() {
            return Ok(());
        }
        let primitives = self.s.mesh.as_ref().map_or(0, |m| m.max_primitives);
        let (e, void) = (self.s.entry, self.s.t.void);
        let lane = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let (z, last) = (self.s.m.i32(0), self.s.m.i32(primitives.saturating_sub(1)));
        for past in (0..primitives).step_by(threads.max(1) as usize) {
            for pass in 1..threads / 32 {
                let start = past + 32 * pass;
                if start >= primitives {
                    continue;
                }
                let k = self.s.m.i32(start);
                let mut index = self.s.m.bin(e, Bin::Add, lane, k);
                if start + 32 > primitives {
                    // (a lane past the last primitive culls the last one again)
                    let inside = self.s.m.cmp(e, pred::IULT, index, last);
                    index = self.s.m.select(e, inside, index, last);
                }
                self.mesh_indices(e, &[index, z, z, z]);
            }
        }
        let _ = void;
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
    /// indices 0: no area).
    pub(super) fn emit_indices(&mut self, e: &Export, guard: Option<V>) -> Result<(), Why> {
        #[cfg(test)]
        crate::emit::by_hash::unit_ran("mesh");
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let x = self.i32_of(v)?;
        let flat = self.mesh_thread();
        // LARP_MESH_SPLIT_GROUPS: group half h emits console primitives [64h,64h+64)
        // into host slots [0,64). The host slot is flat-64h; only lanes in the half
        // export (the in-half guard replaces the lane<count guard). The vertices are
        // all written by both groups, so the indices reference present vertices.
        let split = self.mesh_split_active();
        let mut host_slot = flat;
        let mut split_guard: Option<V> = None;
        if split {
            let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else { unreachable!() };
            // The actual per-group primitive declaration (64 normally; the planted
            // too-low form makes it 1, so the export guard clips detectably).
            let per_group = self.s.mesh.map_or(crate::emit::mesh_split::SPLIT_PRIMS, |m| m.max_primitives);
            let prims = self.s.m.i32(per_group);
            let one = self.s.m.i32(1);
            let half = self.s.m.bin(self.cur, Bin::And, g, one);
            let base = self.s.m.bin(self.cur, Bin::Mul, half, prims);
            host_slot = self.s.m.bin(self.cur, Bin::Sub, flat, base);
            let lo = self.s.m.cmp(self.cur, pred::IUGE, flat, base);
            let end = self.s.m.bin(self.cur, Bin::Add, base, prims);
            let hi = self.s.m.cmp(self.cur, pred::IULT, flat, end);
            split_guard = Some(self.s.m.bin(self.cur, Bin::And, lo, hi));
        }
        let guard = if split {
            match (guard, split_guard) {
                (Some(g), Some(sg)) => Some(self.s.m.bin(self.cur, Bin::And, g, sg)),
                (None, Some(sg)) => Some(sg),
                (g, _) => g,
            }
        } else if let Some(mesh) = self.s.mesh {
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            if threads > mesh.max_primitives {
                let p = self.s.m.i32(mesh.max_primitives);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, p);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            }
        } else {
            guard
        };
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let mut culled = self.s.m.cmp(c, pred::SLT, x, z);
        // A primitive that names a vertex past the declared count, or one
        // no lane writes (lane n writes vertex n alone), is culled too: the
        // host would read a vertex nothing set, at any position.
        let written = self.s.mesh.map(|m| {
            m.max_vertices
                .min(self.s.threads.map_or(u32::MAX, |t| t[0]))
        });
        let mut indices = [z; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            let (shift, mask) = (self.s.m.i32(10 * k as u32), self.s.m.i32(crate::emit::corner_index_mask()));
            let i = self.s.m.bin(c, Bin::LShr, x, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            // the wave split: console wave j's vertices are this group's 0..64
            let i = match self.split_wave_j() {
                Some(j) => {
                    let k64 = self.s.m.i32(64);
                    let base = self.s.m.bin(c, Bin::Mul, j, k64);
                    self.s.m.bin(c, Bin::Sub, i, base)
                }
                None => i,
            };
            if let Some(n) = written {
                let n = self.s.m.i32(n);
                let past = self.s.m.cmp(c, pred::IUGE, i, n);
                culled = self.s.m.bin(c, Bin::Or, culled, past);
            }
            *slot = i;
        }
        let mut args = vec![host_slot];
        for i in indices {
            args.push(self.s.m.select(c, culled, z, i));
        }
        self.mesh_indices(c, &args);
        #[cfg(test)]
        {
            // the wave split: the corners tapped in console numbering (64 j + slot), as the tap
            // keeps sub-group j's vertices at console threads 64 j + lane
            let wave_j = self.split_wave_j();
            for (k, &a) in args.iter().enumerate() {
                let a = match wave_j {
                    Some(j) if k > 0 => {
                        let k64 = self.s.m.i32(64);
                        let base = self.s.m.bin(c, Bin::Mul, j, k64);
                        self.s.m.bin(c, Bin::Add, a, base)
                    }
                    _ => a,
                };
                self.tap(60 + k as u32, a);
            }
        }
        self.end_guarded(at, &[]);
        Ok(())
    }
}
