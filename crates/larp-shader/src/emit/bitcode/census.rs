//! Tests only: what the module a translation wrote holds (instructions, raw loads and the
//! dwords they ask for), for the counts over a pipeline book that say what a switch
//! changes (`emit::ports_tests`). Counts of code, not of GPU time.

use super::{Cast, Const, Module, Op, Term, TypeDef, V};

/// What made `v`: through bitcasts, selects and phis, the instructions and constants at
/// the ends, each as `int:<what>` (an integer result), `float:<what>` or `const:<bits>`.
/// For the scan of integers stored through float-typed views.
pub(crate) fn made_by(m: &Module, v: V) -> Vec<String> {
    let mut out = std::collections::BTreeSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut work = vec![v];
    while let Some(v) = work.pop() {
        if !seen.insert(v) || seen.len() > 256 {
            continue;
        }
        match v {
            V::Inst(i) => {
                let inst = &m.insts[i as usize];
                let kind = if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)) { "int" } else { "float" };
                let call = |x: &V| match x {
                    V::Inst(j) => match &m.insts[*j as usize].op {
                        Op::Call(f, _) => m.funcs[*f as usize].name.trim_start_matches("dx.op.").to_owned(),
                        _ => "a part".to_owned(),
                    },
                    _ => "a part".to_owned(),
                };
                match &inst.op {
                    Op::Cast(Cast::Bitcast, x) => work.push(*x),
                    Op::Select(_, t, f) => work.extend([*t, *f]),
                    Op::Phi(incoming) => work.extend(incoming.iter().map(|x| x.0)),
                    Op::Bin(op, ..) => drop(out.insert(format!("{kind}:{op:?}"))),
                    Op::Cast(op, _) => drop(out.insert(format!("{kind}:{op:?}"))),
                    Op::Call(f, _) => drop(out.insert(format!("{kind}:{}", m.funcs[*f as usize].name.trim_start_matches("dx.op.")))),
                    Op::Extract(a, _) => drop(out.insert(format!("{kind}:{}", call(a)))),
                    Op::Load(_) => drop(out.insert(format!("{kind}:load"))),
                    _ => drop(out.insert(format!("{kind}:other"))),
                }
            }
            V::Const(c) => match &m.consts[c as usize].1 {
                Const::Int(x) => drop(out.insert(format!("const:{:#x}", *x as u32))),
                Const::Float(x) => drop(out.insert(format!("const:{x:#x}f"))),
                _ => drop(out.insert("const:undef".to_owned())),
            },
            _ => drop(out.insert("other".to_owned())),
        }
    }
    out.into_iter().collect()
}

/// What a written module holds: the instructions [`Module::write`] writes (the live ones),
/// its blocks, and its buffer reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub insts: usize,
    pub blocks: usize,
    pub phis: usize,
    /// `dx.op.rawBufferLoad` calls, and the dwords their masks ask for.
    pub raw_loads: usize,
    pub raw_dwords: usize,
    /// `dx.op.cbufferLoadLegacy` calls.
    pub cb_loads: usize,
    /// Every other read of a resource (`bufferLoad`, `textureLoad`, `sample*`).
    pub other_loads: usize,
    pub selects: usize,
    pub branches: usize,
    /// `dx.op.barrier` calls (a group barrier each: every thread of the group meets there),
    /// `dx.op.wave*` calls, and atomic operations (`dx.op.atomic*` and `atomicrmw` /
    /// `cmpxchg` on group memory): what a console wave run as host waves of 32 costs
    /// beside its own instructions (TRANSLATOR-GAPS; counts, not GPU time).
    pub barriers: usize,
    pub wave_ops: usize,
    pub atomics: usize,
    /// The instructions that stand inside a loop (a block of a natural loop), and the
    /// resource reads among them: what runs once per turn. A switch that keeps work in a
    /// loop, or moves it out, shows here where the instruction count stays as it was
    /// (TRANSLATOR-GAPS; with `LARP_MESH_LOOP` a mesh program's whole body is a loop).
    pub loop_insts: usize,
    pub loop_loads: usize,
    /// The same, two loops deep or deeper.
    pub deep_insts: usize,
}

impl std::ops::AddAssign for Census {
    fn add_assign(&mut self, o: Self) {
        self.insts += o.insts;
        self.blocks += o.blocks;
        self.phis += o.phis;
        self.raw_loads += o.raw_loads;
        self.raw_dwords += o.raw_dwords;
        self.cb_loads += o.cb_loads;
        self.other_loads += o.other_loads;
        self.selects += o.selects;
        self.branches += o.branches;
        self.barriers += o.barriers;
        self.wave_ops += o.wave_ops;
        self.atomics += o.atomics;
        self.loop_insts += o.loop_insts;
        self.loop_loads += o.loop_loads;
        self.deep_insts += o.deep_insts;
    }
}

thread_local! {
    /// The census of the last module this thread finished (`Shader::finish`).
    static LAST: std::cell::Cell<Option<Census>> = const { std::cell::Cell::new(None) };
}

/// The census of the last module this thread finished, once.
pub(crate) fn take() -> Option<Census> {
    LAST.take()
}

/// Notes `m`, about to be written, as this thread's last module.
pub(crate) fn note(m: &Module) {
    LAST.set(Some(census(m)));
}

/// Per block: the natural loops it stands in (0: none). A loop is a block that dominates a
/// block branching back to it, with every block that reaches that branch without passing
/// the header.
fn loop_depths(m: &Module) -> Vec<u32> {
    let tree = m.dominator_tree();
    let n = m.blocks.len();
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        let up = tree.idom[b];
        if up == b || up == usize::MAX {
            return false;
        }
        b = up;
    };
    let mut depth = vec![0u32; n];
    for &header in &tree.order {
        let latches: Vec<usize> = tree.preds[header].iter().copied().filter(|&p| tree.idom[p] != usize::MAX && dominates(header, p)).collect();
        if latches.is_empty() {
            continue;
        }
        let mut inside = vec![false; n];
        inside[header] = true;
        let mut work = Vec::new();
        for latch in latches {
            if !inside[latch] {
                inside[latch] = true;
                work.push(latch);
            }
        }
        while let Some(b) = work.pop() {
            for &p in &tree.preds[b] {
                if !inside[p] {
                    inside[p] = true;
                    work.push(p);
                }
            }
        }
        for (d, _) in depth.iter_mut().zip(&inside).filter(|(_, i)| **i) {
            *d += 1;
        }
    }
    depth
}

pub(crate) fn census(m: &Module) -> Census {
    let live = m.live();
    let depths = loop_depths(m);
    let mut c = Census::default();
    for (at, b) in m.blocks.iter().enumerate() {
        let depth = depths[at];
        if b.term.is_none() && b.body.is_empty() && b.phis.is_empty() {
            continue;
        }
        c.blocks += 1;
        c.branches += usize::from(matches!(b.term, Some(Term::CondBr(..))));
        for &i in b.phis.iter().chain(&b.body) {
            if !live[i as usize] {
                continue;
            }
            c.insts += 1;
            c.loop_insts += usize::from(depth >= 1);
            c.deep_insts += usize::from(depth >= 2);
            let loads = c.raw_loads + c.cb_loads + c.other_loads;
            match &m.insts[i as usize].op {
                Op::Phi(_) => c.phis += 1,
                Op::Select(..) => c.selects += 1,
                Op::AtomicRmw(..) | Op::CmpXchg(..) => c.atomics += 1,
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.strip_prefix("dx.op.").unwrap_or("");
                    if name.starts_with("rawBufferLoad") {
                        c.raw_loads += 1;
                        let mask = args.get(4).and_then(|&v| match v {
                            V::Const(_) => m.int_value(v),
                            _ => None,
                        });
                        c.raw_dwords += mask.map_or(4, |k| (k as u8).count_ones() as usize);
                    } else if name.starts_with("cbufferLoadLegacy") {
                        c.cb_loads += 1;
                    } else if name.starts_with("bufferLoad") || name.starts_with("textureLoad") || name.starts_with("sample") {
                        c.other_loads += 1;
                    } else if name.starts_with("barrier") {
                        c.barriers += 1;
                    } else if name.starts_with("wave") {
                        c.wave_ops += 1;
                    } else if name.starts_with("atomic") {
                        c.atomics += 1;
                    }
                }
                _ => {}
            }
            if depth >= 1 {
                c.loop_loads += c.raw_loads + c.cb_loads + c.other_loads - loads;
            }
        }
    }
    c
}
