//! SHADER-PGO, step 1 (`LARP_SHADER_PROFILE`, `crate::shaderprofile`): what a bind gives the
//! profile of a listed program. Reads the draw's state; sets and sends nothing.

use super::{Root, State};
use crate::object::This;
use crate::shaderprofile as sp;

impl State {
    /// One stage of a bind with the switch on. `values`: the stage's user data as just sent
    /// (empty for a stage without).
    #[cold]
    #[inline(never)]
    pub(super) fn shader_profile(&self, stage_idx: usize, shader: &crate::pipeline::Shader, compute: bool, user: &[larp_shader::emit::UserData], values: &[u32]) {
        let Some(g) = sp::global() else { return };
        // A new bind: the draws the thread still holds had no size the processor saw.
        if stage_idx == 0 {
            sp::weigh(None);
        }
        let hash = shader.hash.trim_end_matches("-spec");
        let Some(program) = g.program(hash, shader.stage, || shader.container.get()) else { return };
        let Ok(ready) = &program.ready else { return };
        let Some((serial, capture)) = sp::turn(g, &program) else { return };
        let heaps: sp::Heaps = self.heaps.map(|h| {
            if h == 0 {
                return (0, 0);
            }
            let heap = crate::descriptor::heap(h as This);
            (heap.start, heap.end() - heap.start)
        });
        let roots = self.roots_ref(compute);
        let start = sp::start_registers(ready.stage, &ready.layout, &heaps, |slot| match roots.get(usize::from(slot)) {
            Some(Root::Table(handle)) => sp::Arg::Table(*handle),
            Some(Root::View(address, _)) => sp::Arg::View(*address),
            Some(c @ (Root::Constants(_) | Root::Short { .. } | Root::Four(_))) => sp::Arg::Words(c.words()),
            _ => sp::Arg::None,
        });
        let user: Vec<(u32, u32, String)> =
            user.iter().filter_map(|u| values.get(u.index as usize).map(|&v| (u.index, v, format!("{:?} of root {} dword {}", u.root, u.slot, u.dword)))).collect();
        // The bound tables as one number: the nearest thing the processor has to a material.
        let tables = roots.iter().fold(0u64, |key, r| match r {
            Root::Table(handle) => key.rotate_left(17) ^ handle,
            _ => key.rotate_left(1),
        });
        let state = [self.pipeline as u64, self.targets_key, tables];
        // The sizes the title gave its root views (0: none), for a capture.
        let views: Vec<(u8, u64)> = if capture {
            roots.iter().enumerate().filter_map(|(slot, r)| match r {
                Root::View(_, size) => Some((slot as u8, *size)),
                _ => None,
            }).collect()
        } else {
            Vec::new()
        };
        sp::observe_with(&program, ready, &sp::Live, heaps, &start, &user, state, (sp::frame_number(g), serial), capture, &views, g.cfg.card);
    }
}
