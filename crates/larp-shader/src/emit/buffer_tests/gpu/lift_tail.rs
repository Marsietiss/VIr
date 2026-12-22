//! RECOMP-1: shared tails in the lifter's region walk (`lift.rs` `region`, AUTOREWRITE's; the
//! hooks there are one line each and name this module). A branch whose two arms both go on into
//! a block the branch itself dominates, before the arms join (the arms share the code from that
//! block to the join: `if (a) { .. if (b) goto T; } else { if (c) goto T; } .. T: .. J:`), is
//! written the way a structuriser writes it: a flag each arm sets where it reaches the shared
//! block (the joins of that block set by the edge in, as everywhere), the arms closed, then the
//! shared blocks once under the flag, on to the join. Each thread runs the same blocks in the
//! same order with the same values as on the console's way through them; only the nesting of
//! the HLSL differs. Taken only where the walk could not write the shared blocks again on each
//! way (`copyable`: a big block, an export, a loop), so what lifted before is written as before.
//! Test code, as `lift.rs`.

use super::{L, R};

/// `region`'s branch hook, before the arms: the shared blocks of the branch at `b` (its arms
/// `arms`, joining at `j`), each with its flag declared and set to stop the arms' walk.
pub(super) fn open(l: &mut L, b: usize, j: usize, arms: [usize; 2]) -> Vec<usize> {
    let n = l.p.blocks.len();
    let mut tails: Vec<usize> = (0..n)
        .filter(|&t| t != b && t != j && !arms.contains(&t) && l.idom[t] == b && joins_at(l, t, j) && !l.shared.contains_key(&t))
        .filter(|&t| (0..n).any(|x| l.dominates(t, x) && !l.copyable(x)))
        .collect();
    // (in the walk's order: one shared block may lead into another, whose flag it then sets)
    tails.sort_by_key(|&t| l.order.iter().position(|&x| x == t).unwrap_or(n));
    for &t in &tails {
        let f = format!("g_tail{t}");
        l.line(&format!("bool {f} = false;"));
        l.shared.insert(t, f);
    }
    tails
}

/// Whether every way on from `t` passes `j` (`j` on `t`'s chain of post-dominators).
fn joins_at(l: &L, mut t: usize, j: usize) -> bool {
    let n = l.p.blocks.len();
    for _ in 0..=n {
        if t == j {
            return true;
        }
        if t >= n {
            return false;
        }
        t = l.ipdom[t];
    }
    false
}

/// `region`'s hook at each block it reaches: a shared block an arm reached sets its flag and
/// ends that arm's walk (true: stop).
pub(super) fn reached(l: &mut L, b: usize) -> bool {
    match l.shared.get(&b).cloned() {
        Some(f) => {
            l.line(&format!("{f} = true;"));
            true
        }
        None => false,
    }
}

/// `region`'s branch hook, after the arms: each shared block's blocks once, under its flag, on
/// to the join `j`.
pub(super) fn close(l: &mut L, tails: Vec<usize>, j: usize) -> R<()> {
    for t in tails {
        let Some(f) = l.shared.remove(&t) else { continue };
        l.line(&format!("if ({f}) {{"));
        l.depth += 1;
        l.region(t, j)?;
        l.depth -= 1;
        l.line("}");
    }
    Ok(())
}
