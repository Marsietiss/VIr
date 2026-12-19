//! The draw state's part in `crate::widen` (`LARP_ASYNC_WIDEN`, `LARP_DISPATCH_GROUP`): a title
//! list that records into two host lists at once (its graphics list and a side or group list,
//! `crate::list`) keeps what each host list was given, and which dispatches may go to a side.

use super::{InputKey, PrepassPass, Sent, State, groups_of};
use crate::host::HostList;
use crate::object::This;

/// What one host list was given ([`State::widen_swap`]): pipeline, root signatures, heaps, the
/// root arguments sent under them, and what its vertex and index buffers were recorded from.
#[derive(Default)]
pub(super) struct Bound {
    id: u64,
    pipeline: usize,
    roots: [usize; 2],
    heaps: [usize; 2],
    sent: Sent,
    vertex: Option<InputKey>,
    index: Option<InputKey>,
}

impl State {
    /// The title list's calls go from host list `from` to host list `to` (its graphics list and
    /// its side or group list, by turns): what `from` was given is kept, and `to` takes back what
    /// it was given when it was left, or, for a list not seen yet, nothing (the next bind sets the
    /// heaps, root signatures, pipeline and root arguments, as after a cut).
    pub(crate) fn widen_swap(&mut self, from: &HostList, to: &HostList) {
        let (from, to) = (from.id(), to.id());
        if from == to {
            return;
        }
        let mut kept = self.widen_other.take().unwrap_or_default();
        let back = (kept.id == to).then(|| {
            (
                kept.pipeline,
                kept.roots,
                kept.heaps,
                std::mem::take(&mut kept.sent),
                kept.vertex.take(),
                kept.index.take(),
            )
        });
        kept.id = from;
        kept.pipeline = std::mem::take(&mut self.host_pipeline);
        kept.roots = std::mem::take(&mut self.host_roots);
        kept.heaps = std::mem::take(&mut self.host_heaps);
        kept.sent = std::mem::take(&mut self.sent);
        kept.vertex = self.input_vertex.take();
        kept.index = self.input_index.take();
        if let Some((pipeline, roots, heaps, sent, vertex, index)) = back {
            self.host_pipeline = pipeline;
            self.host_roots = roots;
            self.host_heaps = heaps;
            self.sent = sent;
            self.input_vertex = vertex;
            self.input_index = index;
        }
        self.widen_other = Some(kept);
    }

    /// The host lists the kept side was of are gone or new ones begin (a cut, a fork, a join):
    /// nothing kept is taken back.
    pub(crate) fn widen_forget(&mut self) {
        self.widen_other = None;
    }

    /// Whether the dispatch of `x` by `y` by `z` (threads with `threads`) with the bound state may
    /// go into a side list (`crate::widen`): a direct dispatch of a compute pipeline with no work of
    /// the layer's in it that a graphics list or queue order stands for: no opacity bake, pixel
    /// reads, reflection weights, title memory or structures by address, mesh prepass pass.
    /// Its program's key, whether it starts a side ([`crate::widen::starts`]) and its groups.
    pub(crate) fn widen_class(&self, x: u32, y: u32, z: u32, threads: bool) -> Option<(u64, bool, u64)> {
        if x == 0 || y == 0 || z == 0 || self.prepass_pass != PrepassPass::Both {
            return None;
        }
        let this = self.pipeline as This;
        if crate::pipeline::is_skipped(this) || crate::pipeline::is_builder(this) {
            return None;
        }
        let p = crate::pipeline::host_pipeline(this)?;
        if !p.compute {
            return None;
        }
        let hash = p.stages.first()?.shader.hash.as_str();
        if crate::omm::on() && crate::omm::vet::bakes(p) {
            return None;
        }
        if crate::readpixels::near() && crate::readpixels::of(hash).next().is_some() {
            return None;
        }
        if self.reflection_weighs(p) {
            return None;
        }
        for stage in &p.stages {
            let t = stage.translated();
            if stage.plan.memory || stage.plan.structures || stage.heap_structures || stage.walks_listed || t.stores_by_address {
                return None;
            }
        }
        let [gx, gy, gz] = if threads { groups_of(p, [x, y, z]) } else { [x, y, z] };
        let groups = u64::from(gx) * u64::from(gy) * u64::from(gz);
        if groups == 0 {
            return None;
        }
        Some((crate::widen::key(hash), crate::widen::starts(hash, groups), groups))
    }

    /// `LARP_ASYNC_WIDEN=2`: what the bound compute pipeline's dispatch reads and writes, into
    /// `keys` as `crate::framegraph::key_of` names resources (title memory ranges, or a resource
    /// with no memory by itself): its root views by the title's address and the size its setter
    /// stored, and each constant, shader-resource and unordered-access view of its tables (with
    /// an unordered view's counter); samplers and the layer's own slots name none. Whether that
    /// is all it touches (`crate::pipeline::views_named` made and true for every stage, no store
    /// by address, every view found): when not, the side counts as touching every resource.
    pub(crate) fn widen_keys(&self, keys: &mut Vec<(u64, u64)>) -> bool {
        use super::Root;
        use crate::descriptor::View;
        use larp_shader::{ResourceType, RootType};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(true);
        let mut complete = true;
        let mut push = |k: (u64, u64)| {
            if k != (0, 0) && !keys.contains(&k) {
                keys.push(k);
            }
        };
        for stage in &p.stages {
            let t = stage.translated();
            complete &= !t.stores_by_address;
            complete &= crate::pipeline::views_named(&stage.shader) == Some(true);
            for slots in [&stage.root_cbvs, &stage.root_srvs, &stage.root_uavs] {
                for &(slot, _) in slots {
                    if slot >= larp_shader::emit::sites::SLOT_RTAS {
                        continue;
                    }
                    match roots.get(usize::from(slot)) {
                        Some(&Root::View(address, size)) if address != 0 => push((address, address.saturating_add(size.max(4)))),
                        _ => complete = false,
                    }
                }
            }
            for u in t.used.iter() {
                match u.root {
                    RootType::Table => {}
                    RootType::ResourceHeap => {
                        complete = false;
                        continue;
                    }
                    _ => continue,
                }
                if !matches!(u.kind, ResourceType::Srv | ResourceType::Cbv | ResourceType::Uav) {
                    continue;
                }
                let view = match roots.get(usize::from(u.slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4),
                    _ => None,
                };
                let key = match &view {
                    Some(View::Constant(address, size)) => (*address, address.saturating_add(u64::from(*size).max(1))),
                    Some(View::Shader(r, _)) => crate::framegraph::key_of(*r as This),
                    Some(View::Unordered(r, counter, _)) => {
                        if *counter != 0 {
                            push(crate::framegraph::key_of(*counter as This));
                        }
                        crate::framegraph::key_of(*r as This)
                    }
                    Some(View::Placed(_, resource, desc)) => {
                        let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                        (at, at.saturating_add(crate::resource::placed_bytes(resource).unwrap_or(1).max(1)))
                    }
                    _ => (0, 0),
                };
                if key == (0, 0) {
                    complete = false;
                    continue;
                }
                push(key);
            }
        }
        complete
    }
}
