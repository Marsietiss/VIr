//! RECOMP-VS: descriptors the lifter's `view_of` does not follow by itself (`lift.rs`; its hooks name
//! `desc::`): one chosen by control flow ([`Source::Phi`]), by SCC ([`Source::Select`]), by a lane
//! mask ([`Source::Lanes`]), joined where lanes meet again ([`Source::LanePhi`]) or read by each lane at
//! its own address ([`Source::Fetched`]). Test code, as `lift.rs`.
//!
//! The translation joins the descriptors' heap words, each made at the end of the way in it comes by
//! (`lower.rs` `descriptor_phi`, `lane_heap_index`). Here their ADDRESSES are joined, in a variable of
//! the join (`_d<n>`) that each way in sets ([`edge`]), and the word is read once, where the view is
//! used: a word is a function of the address alone (the lists are read-only), so it is the same one.
//! A descriptor that may differ between lanes is indexed non-uniformly, as the translation's is.
//!
//! Refused: sources whose views are of different kinds (a table's constants and a raw buffer, say),
//! root views and immediate descriptors among them, a view the host binds directly.

use super::{L, Need, R, Refused, Setup, View, hex, no};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::Reg;
use crate::native::{ResourceType, RootType};
use crate::resource::{Role, Site, Source};

/// The joins the program's descriptors need: the block, one source a way in (none: no lane that uses
/// the descriptor comes by it), the variable.
#[derive(Default)]
pub(super) struct Joins(Vec<Join>);

struct Join {
    block: usize,
    args: Vec<Option<Source>>,
    name: String,
}

impl Joins {
    /// The variable of the join of `args` at `block`, and whether it is a new one.
    fn of(&mut self, block: usize, args: Vec<Option<Source>>) -> (String, bool) {
        if let Some(j) = self.0.iter().find(|j| j.block == block && j.args == args) {
            return (j.name.clone(), false);
        }
        let name = format!("_d{}", self.0.len());
        self.0.push(Join { block, args, name: name.clone() });
        (name, true)
    }
}

fn arms(src: &Source) -> Option<(usize, Vec<Option<Source>>)> {
    match src {
        Source::Phi { block, args } => Some((*block, args.iter().cloned().map(Some).collect())),
        Source::LanePhi { block, args } => Some((*block, args.clone())),
        _ => None,
    }
}

/// What the address of `src` needs; its joins get their variables.
pub(super) fn need(l: &mut L, src: &Source, at: usize, work: &mut Vec<Need>) -> R<()> {
    if let Some((block, args)) = arms(src) {
        let (name, new) = l.joins.of(block, args.clone());
        if new {
            l.pre.push_str(&format!("    uint {name} = 0u;\n"));
            for a in args.into_iter().flatten() {
                l.need_from(a, at, work)?;
            }
        }
        return Ok(());
    }
    match src {
        Source::Select { scc, args } => {
            l.need_scc(*scc, work);
            args.iter().try_for_each(|a| l.need_from(a.clone(), at, work))
        }
        Source::Lanes { mask, args } => {
            let m = *l.st.masks.get(mask).ok_or(Refused(format!("{at:#x}: a descriptor picked by an untracked mask")))?;
            l.need_bool(m, work)?;
            args.iter().try_for_each(|a| l.need_from(a.clone(), at, work))
        }
        Source::Fetched { load, .. } => {
            let (own, base, _) = fetched(l, *load, at)?;
            l.need_value(own, work);
            if let Some(b) = base {
                l.need_value(b, work);
            }
            Ok(())
        }
        other => no(format!("{at:#x}: a descriptor the lifter cannot follow ({})", super::kind_of(other))),
    }
}

/// A per-lane descriptor load's address: the lane's part, the scalar base, the offset (`lower.rs`
/// `fetched_index`: the low dword of the address, heap addresses fit in it).
fn fetched(l: &L, load: Site, at: usize) -> R<(crate::ir::Value, Option<crate::ir::Value>, u32)> {
    let bad = || Refused(format!("{at:#x}: a per-lane descriptor load"));
    let li = l.inst(load);
    let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), saddr, offset, .. } = &li.fields else {
        return Err(bad());
    };
    let own = li.read(Reg::V(*reg)).ok_or_else(bad)?;
    let base = match *saddr {
        Some(Operand::Scalar { code, .. }) if code != NULL => Some(li.read(Reg::S(code)).ok_or_else(bad)?),
        _ => None,
    };
    Ok((own, base, *offset as i32 as u32))
}

/// The byte address of the descriptor `src` names in its table or heap, and whether every thread has
/// the same.
fn address(l: &mut L, src: &Source, at: usize) -> R<(String, bool)> {
    if let Some((block, args)) = arms(src) {
        let (name, new) = l.joins.of(block, args.clone());
        if new {
            return no(format!("{at:#x}: a joined descriptor nothing needed (a lifter gap)"));
        }
        // (`lower.rs` `joined_alike`: every way in from a block all threads run)
        let mut alike = matches!(src, Source::Phi { .. }) && l.p.blocks[block].preds.iter().all(|&q| l.together.get(q).copied().unwrap_or(false));
        for a in args.iter().flatten() {
            alike = alike && address(l, a, at)?.1;
        }
        return Ok((name, alike));
    }
    match src {
        Source::Loaded { load, first } => {
            let bad = || Refused(format!("{at:#x}: a descriptor load"));
            let li = l.inst(*load);
            let Fields::Smem { base, offset, soffset, .. } = &li.fields else {
                return Err(bad());
            };
            let Operand::Scalar { code, .. } = *base else {
                return Err(bad());
            };
            let b = li.read(Reg::S(code)).ok_or_else(bad)?;
            let so = match *soffset {
                Operand::Scalar { code, .. } if code != NULL => Some(li.read(Reg::S(code)).ok_or_else(bad)?),
                _ => None,
            };
            let mut addr = format!("{} + {}", l.val(b), hex((*offset as u32).wrapping_add(4 * u32::from(*first))));
            let mut uniform = l.uni.contains(&b);
            if let Some(so) = so {
                uniform &= l.uni.contains(&so);
                addr = format!("{addr} + {}", l.val(so));
            }
            Ok((addr, uniform))
        }
        Source::Fetched { load, first } => {
            let (own, base, offset) = fetched(l, *load, at)?;
            let mut addr = format!("{} + {}", l.val(own), hex(offset.wrapping_add(4 * u32::from(*first))));
            if let Some(b) = base {
                addr = format!("{addr} + {}", l.val(b));
            }
            Ok((addr, false))
        }
        Source::Select { scc: by, args } | Source::Lanes { mask: by, args } => {
            let [a, b] = &args[..] else {
                return no(format!("{at:#x}: a descriptor picked from {} sources", args.len()));
            };
            let (cond, mut alike) = if matches!(src, Source::Lanes { .. }) {
                let m = *l.st.masks.get(by).ok_or(Refused(format!("{at:#x}: a descriptor picked by an untracked mask")))?;
                (l.boolean(m)?, false)
            } else {
                let c = format!("c_{}", by.0);
                l.bools.insert(c.clone());
                (c, l.uni.contains(by))
            };
            let (a, ua) = address(l, a, at)?;
            let (b, ub) = address(l, b, at)?;
            alike = alike && ua && ub;
            Ok((format!("({cond} ? ({a}) : ({b}))"), alike))
        }
        other => no(format!("{at:#x}: a descriptor the lifter cannot follow ({})", super::kind_of(other))),
    }
}

/// The variables of the joins at `to`, set for a thread that comes from `from`: before the joins'
/// own values change (a loop's way back). One after another through temporaries where there are more.
pub(super) fn edge(l: &mut L, from: usize, to: usize) -> R<()> {
    let Some(k) = l.p.blocks[to].preds.iter().position(|&q| q == from) else {
        return Ok(()); // (`lift.rs` `edge` refuses it)
    };
    let at = l.p.blocks[to].offset;
    let mine: Vec<(String, Option<Source>)> = l.joins.0.iter().filter(|j| j.block == to).map(|j| (j.name.clone(), j.args.get(k).cloned().flatten())).collect();
    let mut sets = Vec::new();
    for (name, arg) in &mine {
        let x = match arg {
            Some(a) => address(l, a, at)?.0,
            None => "0u".to_owned(),
        };
        if x == *name {
            continue;
        }
        if mine.len() == 1 {
            sets.push(format!("{name} = {x};"));
        } else {
            let t = l.temp();
            l.line(&format!("uint t{t} = {x};"));
            sets.push(format!("{name} = t{t};"));
        }
    }
    for s in sets {
        l.line(&s);
    }
    Ok(())
}

/// The one way every source of `src` is set up as a view (`lift.rs` `view_of`, by its root and the
/// kind the layout names).
fn setup_of(l: &L, src: &Source, at: usize, typed: bool) -> R<Setup> {
    let mut found: Option<Setup> = None;
    for leaf in src.leaves() {
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf else {
            return no(format!("{at:#x}: a descriptor joined with a {} one", super::kind_of(leaf)));
        };
        let a = *l.scalar.get(load).ok_or(Refused(format!("{at:#x}: an untracked descriptor load")))?;
        let rp = l.native.layout.get(a.param).ok_or(Refused(format!("{at:#x}: a descriptor of no root parameter")))?;
        let dword = a.offset / 4 + u32::from(*first);
        let one = match rp.root {
            RootType::Table => {
                if a.dynamic.is_none() && l.shader.direct_constants.iter().any(|d| d.table_param == rp.slot && d.entry == dword / 8) {
                    return no(format!("{at:#x}: a descriptor joined with a view the host binds directly"));
                }
                match l.used_kind(rp.user_data, dword).map(|u| u.kind) {
                    _ if typed => Setup::TypedList,
                    Some(ResourceType::Uav) => Setup::RawUav,
                    other if l.raw_rw => return no(format!("{at:#x}: a write through a table view of kind {other:?}")),
                    Some(ResourceType::Cbv) => Setup::Constants,
                    Some(ResourceType::Srv) => Setup::Raw,
                    other => return no(format!("{at:#x}: a table view of kind {other:?}")),
                }
            }
            RootType::ResourceHeap if typed => Setup::TypedHeap,
            other => return no(format!("{at:#x}: a joined descriptor loaded through {other:?}")),
        };
        if *found.get_or_insert(one) != one {
            return no(format!("{at:#x}: a descriptor joined from views of different kinds ({found:?} and {one:?})"));
        }
    }
    found.ok_or(Refused(format!("{at:#x}: a joined descriptor of no source")))
}

/// The view a joined descriptor gives (`lift.rs` `view_of`).
pub(super) fn view(l: &mut L, src: &Source, at: usize, typed: bool) -> R<View> {
    let kind = setup_of(l, src, at, typed)?;
    let (addr, uniform) = address(l, src, at)?;
    l.tables |= kind != Setup::TypedHeap;
    l.shifts |= matches!(kind, Setup::Raw | Setup::RawUav);
    Ok(l.setup(kind, &addr, uniform))
}

/// The heap index and kind of a joined sampler (`lift.rs` `sampler`: descriptor at byte o is index
/// o / 16), as the statement that makes it and its name.
pub(super) fn sampler(l: &mut L, src: &Source, at: usize, cmp: bool) -> R<String> {
    for leaf in src.leaves() {
        let (Source::Loaded { load, .. } | Source::Fetched { load, .. }) = leaf else {
            return no(format!("{at:#x}: a sampler joined with a {} one", super::kind_of(leaf)));
        };
        let root = l.scalar.get(load).and_then(|a| l.native.layout.get(a.param)).map(|p| p.root);
        if !matches!(root, Some(RootType::Table | RootType::SamplerHeap)) {
            return no(format!("{at:#x}: a joined sampler loaded through {root:?}"));
        }
    }
    let (addr, uniform) = address(l, src, at)?;
    let k = l.temp();
    let ty = if cmp { "SamplerComparisonState" } else { "SamplerState" };
    l.line(&format!("{ty} q{k} = SamplerDescriptorHeap[{}];", super::index(&format!("({addr}) >> 4u"), uniform)));
    Ok(format!("q{k}"))
}

/// Whether the descriptor of the access at `s` is a joined one of this module.
pub(super) fn joined(src: &Source) -> bool {
    !matches!(src, Source::Loaded { .. } | Source::Built { .. } | Source::Constant(_))
}

/// Tests' and the listing's word on the joined descriptors of a program.
pub(super) fn listed(res: &crate::resource::Resources) -> Vec<String> {
    res.descriptors.iter().filter(|d| joined(&d.source)).map(|d| format!("{:?} {}: {:?}", d.site, if d.role == Role::Sampler { "sampler" } else { "view" }, d.source)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_join_has_one_variable_however_often_it_is_used() {
        let load = |n: usize| Source::Loaded { load: (n, 0), first: 0 };
        let phi = Source::Phi { block: 3, args: vec![load(1), load(2)] };
        let lanes = Source::LanePhi { block: 3, args: vec![Some(load(1)), None] };
        let mut j = Joins::default();
        let mut of = |s: &Source| {
            let (b, a) = arms(s).expect("a join");
            j.of(b, a)
        };
        assert_eq!(of(&phi), ("_d0".to_owned(), true));
        assert_eq!(of(&lanes), ("_d1".to_owned(), true));
        assert_eq!(of(&phi), ("_d0".to_owned(), false));
        // must fail: the same sources joined at another block are another join
        assert_eq!(of(&Source::Phi { block: 4, args: vec![load(1), load(2)] }), ("_d2".to_owned(), true));
        assert!(joined(&phi) && joined(&lanes) && !joined(&load(1)));
        assert!(arms(&Source::Select { scc: crate::ir::Value(1), args: vec![load(1), load(2)] }).is_none());
    }
}
