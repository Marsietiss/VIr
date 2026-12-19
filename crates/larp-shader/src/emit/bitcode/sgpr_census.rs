//! Tests only (REG-STEPS): what is live at the peak-pressure point of a written module, and
//! how much of it the console held in scalar registers (wave-uniform: proved by
//! [`Module::invariant_insts`]'s rules, joins included). Counts of words, not card time:
//! the census that says whether marking uniform values (`WaveReadLaneFirst`) or keeping
//! descriptors as handles can take a program past its next register step.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::{Module, Op, Term, V, for_each_operand};

thread_local! {
    static SEEN: RefCell<Option<Vec<Peak>>> = const { RefCell::new(None) };
}

/// The peak of one module.
#[derive(Debug, Clone, Default)]
pub(crate) struct Peak {
    /// Words live across the instruction with the most.
    pub words: u32,
    /// Of those: values proved wave-uniform (joins taken).
    pub uniform: u32,
    /// Of those uniform: phis (loop counters and joins of one value).
    pub uniform_phis: u32,
    /// Of the uniform: already a `WaveReadLaneFirst` (marked by `LARP_UNIFORM`).
    pub marked: u32,
    /// Of the per-lane words: phis whose every input is uniform but not one value (a loop
    /// counter on uniform bounds, a join of two uniform values).
    pub phi_of_uniform: u32,
    /// Words by what made the value, uniform ones prefixed `u:`.
    pub kinds: BTreeMap<String, u32>,
    pub insts: usize,
    /// Uniform read results live at the peak, per read call: (words, how the read is made).
    pub reads: BTreeMap<u32, (u32, String)>,
}

/// Called after the module clean-up of every translation on this thread while [`collect`] runs.
pub(crate) fn observe(m: &Module) {
    SEEN.with(|s| {
        if let Some(all) = s.borrow_mut().as_mut() {
            all.push(peak(m));
        }
    });
}

pub(crate) fn collect<T>(f: impl FnOnce() -> T) -> (T, Vec<Peak>) {
    SEEN.with(|s| *s.borrow_mut() = Some(Vec::new()));
    let out = f();
    (out, SEEN.with(|s| s.borrow_mut().take()).unwrap_or_default())
}

fn kind(m: &Module, x: u32) -> String {
    match &m.insts[x as usize].op {
        Op::Call(f, _) => m.funcs[*f as usize].name.trim_start_matches("dx.op.").to_owned(),
        Op::Extract(V::Inst(a), _) => match &m.insts[*a as usize].op {
            Op::Call(f, _) => format!("{}.x", m.funcs[*f as usize].name.trim_start_matches("dx.op.")),
            _ => "extract".to_owned(),
        },
        Op::Bin(b, ..) => format!("{b:?}"),
        Op::Cast(c, _) => format!("{c:?}"),
        Op::Cmp(..) => "cmp".to_owned(),
        Op::Select(..) => "select".to_owned(),
        Op::Phi(..) => "phi".to_owned(),
        Op::Load(_) => "load".to_owned(),
        _ => "other".to_owned(),
    }
}

fn chain(m: &Module, v: V, depth: u32) -> String {
    match v {
        V::Const(c) => match &m.consts[c as usize].1 {
            super::Const::Int(x) => format!("{x}"),
            _ => "k".to_owned(),
        },
        V::Inst(i) if depth > 0 => {
            let k = kind(m, i);
            let mut parts = Vec::new();
            if let Op::Call(_, args) = &m.insts[i as usize].op {
                for &a in args.iter().skip(1).take(3) {
                    parts.push(chain(m, a, depth - 1));
                }
            } else {
                for_each_operand(&m.insts[i as usize].op, |a| parts.push(chain(m, a, depth - 1)));
            }
            format!("{k}({})", parts.join(","))
        }
        V::Inst(i) => format!("%{}", kind(m, i)),
        _ => "?".to_owned(),
    }
}

/// A read: its handle's making and its address, a few levels deep.
fn describe(m: &Module, args: &[V]) -> String {
    let h = args.get(1).map_or("?".to_owned(), |&h| chain(m, h, 3));
    let a = args.get(2).map_or("?".to_owned(), |&a| chain(m, a, 2));
    format!("h={h} at={a}")
}

pub(crate) fn peak(m: &Module) -> Peak {
    let tree = m.dominator_tree();
    let ni = m.insts.len();
    let n = m.blocks.len();
    let mut reached = vec![false; n];
    let mut home = vec![usize::MAX; ni];
    let mut users: Vec<Vec<u32>> = vec![Vec::new(); ni];
    for &b in &tree.order {
        reached[b] = true;
        for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
            home[i as usize] = b;
            for_each_operand(&m.insts[i as usize].op, |v| {
                if let V::Inst(x) = v
                    && users[x as usize].last() != Some(&i)
                {
                    users[x as usize].push(i);
                }
            });
        }
    }
    let (_, live_out) = m.live_sets(&tree, &reached, &home);
    let inv = m.invariant_with_joins_pub(true);
    let width = |x: u32| m.sink_width(x, &users);
    let mut best: (u32, Vec<u32>) = (0, Vec::new());
    for &b in &tree.order {
        let mut live: std::collections::BTreeSet<u32> = live_out[b].ones().collect();
        if let Some(Term::CondBr(V::Inst(c), ..)) = m.blocks[b].term {
            live.insert(c);
        }
        for &i in m.blocks[b].body.iter().rev() {
            live.remove(&i);
            for_each_operand(&m.insts[i as usize].op, |v| {
                if let V::Inst(x) = v {
                    live.insert(x);
                }
            });
            let words: u32 = live.iter().map(|&x| width(x)).sum();
            if words > best.0 {
                best = (words, live.iter().copied().collect());
            }
        }
    }
    let mut p = Peak { words: best.0, insts: ni, ..Peak::default() };
    for &x in &best.1 {
        let w = width(x);
        if w == 0 {
            continue;
        }
        let k = kind(m, x);
        if inv[x as usize] {
            p.uniform += w;
            if matches!(m.insts[x as usize].op, Op::Phi(_)) {
                p.uniform_phis += w;
            }
            if k == "waveReadLaneFirst.i32" || k.starts_with("waveReadLaneFirst") {
                p.marked += w;
            }
            *p.kinds.entry(format!("u:{k}")).or_default() += w;
            let call = match m.insts[x as usize].op {
                Op::Extract(V::Inst(a), _) => a,
                _ => x,
            };
            if let Op::Call(_, args) = &m.insts[call as usize].op
                && k.starts_with("rawBufferLoad")
            {
                let e = p.reads.entry(call).or_insert_with(|| (0, describe(m, args)));
                e.0 += w;
            }
        } else {
            if let Op::Phi(edges) = &m.insts[x as usize].op
                && edges.iter().all(|&(v, _)| match v {
                    V::Inst(j) => inv[j as usize],
                    V::Const(_) => true,
                    _ => false,
                })
            {
                p.phi_of_uniform += w;
            }
            *p.kinds.entry(k).or_default() += w;
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    /// `LARP_SGPR_CENSUS=<container>[;<container>...]`: per program, the words live at its
    /// peak and how many of them are wave-uniform. Run with the launch's switches set.
    #[test]
    #[ignore = "by hand: LARP_SGPR_CENSUS=<cdxil>[;...]"]
    fn sgpr_census() {
        let Some(list) = std::env::var_os("LARP_SGPR_CENSUS") else { return };
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_native_fp16(true);
        crate::emit::set_view_heap_limit(1_000_000 - 1);
        crate::emit::set_view_title_limit(1_000_000 - 1 - 1 - (1 << 17) - (1 << 18));
        for f in std::env::split_paths(&list) {
            let bytes = std::fs::read(&f).expect("container");
            let (out, peaks) = super::collect(|| crate::emit::translate(&bytes).map(|t| t.dxil.len()));
            let name = f.file_name().unwrap().to_string_lossy().into_owned();
            if out.is_err() {
                println!("{name}: not translated");
                continue;
            }
            for p in peaks {
                let mut kinds: Vec<_> = p.kinds.iter().collect();
                kinds.sort_by(|a, b| b.1.cmp(a.1));
                let top: Vec<String> = kinds.iter().take(14).map(|(k, w)| format!("{k}={w}")).collect();
                println!(
                    "{name}: insts {} peak {} words, uniform {} (phis {}, marked {}), per-lane phis of uniform inputs {} | {}",
                    p.insts, p.words, p.uniform, p.uniform_phis, p.marked, p.phi_of_uniform, top.join(" ")
                );
                if std::env::var_os("LARP_SGPR_READS").is_some() {
                    let mut by: BTreeMap<String, (u32, u32)> = BTreeMap::new();
                    for (w, d) in p.reads.values() {
                        let e = by.entry(d.clone()).or_default();
                        e.0 += 1;
                        e.1 += w;
                    }
                    for (d, (n, w)) in by {
                        println!("    {n} reads {w} words: {d}");
                    }
                }
            }
        }
    }
}
