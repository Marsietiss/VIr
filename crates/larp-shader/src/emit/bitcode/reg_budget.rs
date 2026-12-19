//! `LARP_REG_BUDGET` (OCC-STEPS, 18 Dec): a register budget, per program, for the NVIDIA
//! occupancy steps.
//!
//! An SM's register file is four partitions of 16K 32-bit registers; a warp takes 32 x the
//! program's registers rounded up to 8. So warps an SM: 168 regs 12, 128 16, 96 20, 80 24 (and
//! 176..256: 8). A cut that does not cross a step gains nothing. Measured on the RTX 5080
//! (builds\occ-steps\TABLE.md, Nsight GPU Trace of the occ harness): mesh `adc5c689b0552cc2`
//! (drawn with pixel 64ea0f34, the 2nd heaviest draw a frame) sits at 176 regs = 8 warps;
//! without `LARP_CUT_LICM`'s loop-invariant hoist it is 168 = 12 warps (achieved 6.4 -> 9.1),
//! 33.6 -> 27.0 us a call. The hoist holds values across the `LARP_MESH_LOOP` loop. On most
//! other programs the hoist is neutral or better (pixel 64ea0f34 55 -> 63 regs without it), so
//! the budget is per program.
//!
//! What it does: a listed program is translated with its own [`Levers`] ([`LISTED`]): cut bits
//! left out (`xcost::cut`; adc5c689: `LARP_CUT_LICM`), exact passes added (`LARP_REMAT`,
//! `LARP_SINK`, `LARP_LOAD_SPEC`, `LARP_UNIFORM` forms) and load passes added
//! (`LARP_XLATE_LOADS` bits), each measured to cross a step for that program. Every lever is an
//! exact form (the device check, `occ_tests::occ_reg_budget_equivalence`, compares every output
//! value on and off, with a planted wrong output as the must-fail control).
//!
//! `LARP_REG_BUDGET`: unset or `0` off (nothing changes, keys included); `1` the measured list
//! ([`LISTED`]); else `+`/`,`-separated hash prefixes (8 to 16 hex digits): a listed program with
//! its row's levers, any other with [`LICM`].

use super::{Module, Op, V};

use crate::emit::xcost::CUT_LICM;

/// What the budget does to one program: `cut_off` cut bits left out (`xcost::CUT_*`),
/// `spec_on` exact-pass bits added (`xcost::SPEC_*`: remat, sink, load spec, uniform),
/// `loads_on` load passes added (`xcost::LOADS_*`), `exact` fast forms left out ([`EXACT_LEGACY_MUL`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Levers {
    pub(crate) cut_off: u32,
    pub(crate) spec_on: u32,
    pub(crate) loads_on: u32,
    pub(crate) exact: u32,
}

/// `exact` bit: `LARP_LEGACY_MUL_FAST`'s fast legacy multiply left out (the exact guards of each
/// factor, as with the switch off).
pub(crate) const EXACT_LEGACY_MUL: u32 = 1;

/// No loop-invariant hoist (the first lever: adc5c689 176 -> 168 regs).
pub(crate) const LICM: Levers = Levers { cut_off: CUT_LICM, spec_on: 0, loads_on: 0, exact: 0 };
/// The programs measured to cross a step with the budget (`LARP_REG_BUDGET=1`), with their levers.
/// Measured and NOT listed (18 Dec, builds\occ-steps): the exact legacy multiply on pixels
/// e5e9af2b / 47ec4323 (past the 12-warp cap in Nsight, but not exact against the fast form the
/// launch uses, and 47ec 10 % slower), 3ec62eca (same values, 1.5 % slower), `LARP_CUT_CLASS` off
/// on c9443dc5 (5 % slower); mesh ff2afa5e: best lever `LARP_SINK=1` 152 -> 136, short of 128.
pub(crate) const LISTED: &[(u64, Levers)] = &[(0xadc5_c689_b055_2cc2, LICM)];

fn row(h: u64) -> Option<Levers> {
    LISTED.iter().find(|r| r.0 == h).map(|r| r.1)
}

#[cfg(test)]
thread_local! {
    /// Tests on this thread: Some((on, planted)) whatever the environment says; planted
    /// also writes a wrong value into the first vertex output (the must-fail control).
    pub(crate) static TEST: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
    /// Tests on this thread: the levers a program the budget acts on takes, in place of its
    /// row (the harness's lever sweep, `LARP_OCC_LEVERS`).
    pub(crate) static LEVERS: std::cell::Cell<Option<Levers>> = const { std::cell::Cell::new(None) };
}

/// Tests only: a lever set by name, `+`-joined: `licm0` / `<cut>0` (`class0`, `bfe0`, ...: that
/// cut bit left out), `sink1`, `sink2`, `remat1`, `remat2`, `loadspec`, `uniform`, `loadswide`, `loadsdom`, `loadsall`, `legacy` (exact legacy multiply).
#[cfg(test)]
pub(crate) fn parse_levers(spec: &str) -> Levers {
    use crate::emit::xcost::*;
    let mut l = Levers { cut_off: 0, spec_on: 0, loads_on: 0, exact: 0 };
    for t in spec.split('+').map(str::trim).filter(|t| !t.is_empty() && *t != "base") {
        match t {
            "sink1" => l.spec_on |= SPEC_SINK,
            "sink2" => l.spec_on |= SPEC_SINK | SPEC_SINK_READS,
            "remat1" => l.spec_on |= SPEC_REMAT_I1,
            "remat2" => l.spec_on |= SPEC_REMAT_I1 | SPEC_REMAT_CHEAP,
            "loadspec" => l.spec_on |= SPEC_LOAD_SPEC,
            "uniform" => l.spec_on |= SPEC_UNIFORM,
            "loadswide" => l.loads_on |= LOADS_WIDE,
            "loadsdom" => l.loads_on |= LOADS_DOM,
            "loadsall" => l.loads_on |= LOADS_ALL,
            "deep" => l.exact |= 1 << 16,
            "chain" => l.exact |= 2 << 16,
            "both" => l.exact |= 3 << 16,
            "late" => l.exact |= 1 << 8,
            "lead4" => l.exact |= 5 << 8,
            "lead16" => l.exact |= 17 << 8,
            "lead64" => l.exact |= 65 << 8,
            "legacy" => l.exact |= EXACT_LEGACY_MUL,
            "uread" => l.exact |= 1 << 24,
            "uread2" => l.exact |= 3 << 24,
            "rv" => l.exact |= 1 << 28,
            cut => {
                let bit = match cut.strip_suffix('0') {
                    Some("licm") => CUT_LICM,
                    Some("shift") => CUT_SHIFT,
                    Some("smem") => CUT_SMEM,
                    Some("half") => CUT_HALF,
                    Some("norm") => CUT_NORM,
                    Some("bfe") => CUT_BFE,
                    Some("mask") => CUT_MASK,
                    Some("fault") => CUT_FAULT,
                    Some("mul24") => CUT_MUL24,
                    Some("ushort") => CUT_USHORT,
                    Some("class") => CUT_CLASS,
                    Some("ubfe") => CUT_UBFE,
                    Some("fence") => CUT_FENCE,
                    Some("barriers") => CUT_BARRIERS,
                    _ => panic!("lever {cut:?}: not known"),
                };
                l.cut_off |= bit;
            }
        }
    }
    l
}

/// The names `LARP_REG_BUDGET` gives (read once): None off; empty = [`LISTED`].
fn names() -> &'static Option<Vec<String>> {
    static NAMES: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| parse(std::env::var("LARP_REG_BUDGET").ok().as_deref()))
}

pub(crate) fn parse(v: Option<&str>) -> Option<Vec<String>> {
    match v.map(str::trim) {
        None | Some("" | "0") => None,
        Some("1") => Some(Vec::new()),
        Some(list) => Some(
            list.split(['+', ','])
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| (8..=16).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .collect(),
        ),
    }
}

fn listed(names: &[String], h: u64) -> bool {
    if names.is_empty() {
        return row(h).is_some();
    }
    let full = format!("{h:016x}");
    names.iter().any(|n| full.starts_with(n.as_str()))
}

/// Whether the budget acts on the program of hash `h`.
pub(crate) fn acts(h: u64) -> bool {
    if h == 0 {
        return false;
    }
    #[cfg(test)]
    if let Some((on, _)) = TEST.get() {
        return on && match names() {
            Some(n) => listed(n, h),
            None => row(h).is_some(),
        };
    }
    names().as_ref().is_some_and(|n| listed(n, h))
}

/// The levers of program `h`, if the budget acts on it.
pub(crate) fn levers(h: u64) -> Option<Levers> {
    #[cfg(test)]
    if let Some(l) = LEVERS.get() {
        return acts(h).then_some(l);
    }
    acts(h).then(|| row(h).unwrap_or(LICM))
}

/// The levers of the program being translated on this thread (None at once when off).
#[inline]
pub(crate) fn current() -> Option<Levers> {
    #[cfg(not(test))]
    if names().is_none() {
        return None;
    }
    levers(crate::emit::by_hash::current_hash())
}

/// Whether the current program's levers leave out fast form `bit` ([`EXACT_LEGACY_MUL`]).
pub(crate) fn exact(bit: u32) -> bool {
    current().is_some_and(|l| l.exact & bit != 0)
}

/// Whether the current program's levers add exact-pass bit `bit` (`xcost::SPEC_*`).
pub(crate) fn spec(bit: u32) -> bool {
    current().is_some_and(|l| l.spec_on & bit != 0)
}

/// Tests only: whether the planted form is asked for (and the budget acts on `h`).
fn planted(h: u64) -> bool {
    #[cfg(test)]
    if let Some((_, plant)) = TEST.get() {
        return plant && (acts(h) || schedule(h).is_some() || final_sink(h).is_some());
    }
    let _ = h;
    false
}

/// The translation key: a program the budget acts on takes a tag and this file's code in its
/// key; every other digest is `d` as it was.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let d = if probe_exec(h) {
        let mut key = blake3::Hasher::new();
        key.update(&d);
        key.update(b"LARP_PROBE_EXEC v1");
        key.update(crate::key_text(include_str!("reg_budget.rs")).as_bytes());
        *key.finalize().as_bytes()
    } else {
        d
    };
    let d = if let Some(mode) = final_sink(h) {
        let mut key = blake3::Hasher::new();
        key.update(&d);
        key.update(b"LARP_REG_SINK");
        key.update(&[mode]);
        key.update(include_bytes!("reg_budget.rs"));
        key.update(include_bytes!("sink.rs"));
        *key.finalize().as_bytes()
    } else {
        d
    };
    let d = if root_views_for(h) {
        let mut key = blake3::Hasher::new();
        key.update(&d);
        key.update(b"LARP_ROOT_VIEWS_FOR v1");
        key.update(include_bytes!("reg_budget.rs"));
        // ROOT-VIEWS-GATE: the switches key leaves the direct forms unset while `LARP_ROOT_VIEWS`
        // is off, but they change these programs' translations: keyed here instead.
        key.update(&[
            u8::from(crate::emit::direct_cbv()),
            u8::from(crate::emit::direct_buffers()),
            u8::from(crate::emit::direct_buffers_srv()),
            u8::from(crate::emit::direct_cbv_shift()),
        ]);
        *key.finalize().as_bytes()
    } else {
        d
    };
    let d = if let Some(mode) = reread(h) {
        let mut key = blake3::Hasher::new();
        key.update(&d);
        key.update(b"LARP_REG_REREAD");
        key.update(&[mode]);
        key.update(include_bytes!("reg_budget.rs"));
        key.update(include_bytes!("remat.rs"));
        key.update(include_bytes!("uniform.rs"));
        *key.finalize().as_bytes()
    } else {
        d
    };
    let d = if let Some(lead) = schedule(h) {
        let mut key = blake3::Hasher::new();
        key.update(&d);
        key.update(b"LARP_REG_SCHEDULE");
        key.update(&[lead]);
        key.update(include_bytes!("reg_budget.rs"));
        *key.finalize().as_bytes()
    } else {
        d
    };
    if !acts(h) {
        return d;
    }
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(b"LARP_REG_BUDGET v2");
    k.update(include_str!("reg_budget.rs").as_bytes());
    // the passes a lever can add (not in the digest while their switch is off globally)
    let l = levers(h).unwrap_or(LICM);
    k.update(&[l.cut_off, l.spec_on, l.loads_on, l.exact].map(u32::to_le_bytes).concat());
    for code in [include_str!("remat.rs"), include_str!("sink.rs"), include_str!("latency.rs"), include_str!("uniform.rs"), include_str!("bases.rs")] {
        k.update(code.as_bytes());
    }
    *k.finalize().as_bytes()
}

impl Module {
    /// Tests only ([`TEST`] planted): the value the first `storeVertexOutput.f32` (mesh) or
    /// `storeOutput.f32` (pixel) of a computed value stores becomes 19.25 for every reader (the
    /// store and the test tap alike). 0 (nothing done) outside that.
    pub(crate) fn reg_budget_plant(&mut self) -> usize {
        if !planted(crate::emit::by_hash::current_hash()) {
            return 0;
        }
        let wrong = self.f32(19.25_f32.to_bits());
        #[cfg(test)]
        if std::env::var("LARP_EQUIV_REG_PLANT").as_deref() == Ok("1") {
            let mut stores = 0;
            for inst in &mut self.insts {
                if let Op::Call(f, args) = &mut inst.op
                    && self.funcs[*f as usize].name == "dx.op.textureStore.f32"
                    && args.len() == 10
                {
                    args[5] = wrong;
                    stores += 1;
                }
            }
            return stores;
        }
        let Some(x) = self.insts.iter().find_map(|inst| match &inst.op {
            Op::Call(f, args) if matches!(self.funcs[*f as usize].name.as_str(), "dx.op.storeVertexOutput.f32" | "dx.op.storeOutput.f32") && args.len() >= 5 => match args[4] {
                V::Inst(x) => Some(x),
                _ => None,
            },
            _ => None,
        }) else {
            return 0;
        };
        let mut users = Vec::new();
        for (u, inst) in self.insts.iter().enumerate() {
            let mut reads = false;
            super::for_each_operand(&inst.op, |v| reads |= v == V::Inst(x));
            if reads {
                users.push(u as u32);
            }
        }
        for &u in &users {
            self.replace_operand(V::Inst(u), V::Inst(x), wrong);
        }
        users.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reg_budget_names_and_gate() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("1")), Some(Vec::new()));
        let n = parse(Some("adc5c689+ABCDEF0123,xyz")).unwrap();
        assert_eq!(n, vec!["adc5c689".to_owned(), "abcdef0123".to_owned()]);
        assert!(listed(&n, 0xadc5_c689_b055_2cc2));
        assert!(!listed(&n, 0x64ea_0f34_28db_6a24));
        let h0 = LISTED[0].0;
        assert!(listed(&[], h0) && !listed(&[], 0x64ea_0f34_28db_6a24));
        // off: no key change, no program acted on, no lever
        TEST.set(Some((false, false)));
        assert!(!acts(h0) && levers(h0).is_none());
        assert_eq!(keyed(h0, [7; 32]), [7; 32]);
        TEST.set(Some((true, false)));
        assert!(acts(h0) && !acts(0x64ea_0f34_28db_6a24) && !acts(0));
        assert_ne!(keyed(h0, [7; 32]), [7; 32]);
        assert_eq!(keyed(0x64ea_0f34_28db_6a24, [7; 32]), [7; 32]);
        assert_eq!(levers(h0), Some(LICM));
        assert_eq!(levers(0x64ea_0f34_28db_6a24), None);
        // every row's levers are its own; no row twice
        for (k, &(h, l)) in LISTED.iter().enumerate() {
            assert_eq!(levers(h), Some(l));
            assert!(l.cut_off | l.spec_on | l.loads_on | l.exact != 0, "{h:016x} has no lever");
            assert!(LISTED[..k].iter().all(|r| r.0 != h), "{h:016x} twice");
        }
        TEST.set(None);
    }
}

/// LARP_REG_SCHEDULE=16hex:lead[+16hex:lead...] selects a scheduling distance
/// in original instruction positions. Missing, 0 or malformed rows do nothing.
fn parse_schedule(s: &str) -> Vec<(u64, u8)> {
    s.split('+').filter_map(|row| {
        let (hash, lead) = row.split_once(':')?;
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let h = u64::from_str_radix(hash, 16).ok()?;
        let n = lead.parse().ok()?;
        (h != 0).then_some((h, n))
    }).collect()
}

fn schedule(h: u64) -> Option<u8> {
    #[cfg(test)]
    if let Some((on, _)) = TEST.get() {
        if !on { return None; }
        if let Some(l) = LEVERS.get() {
            return ((l.exact >> 8) as u8).checked_sub(1).filter(|_| acts(h));
        }
    }
    static ROWS: std::sync::OnceLock<Vec<(u64, u8)>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| parse_schedule(&std::env::var("LARP_REG_SCHEDULE").unwrap_or_default()))
        .iter().find(|r| r.0 == h).map(|r| r.1)
}

/// LARP_REG_SINK=16hex:mode[+...] runs a final pure sink. Bit 0 allows
/// cheap integer operations to follow their consumers into a loop. Bit 1
/// gives chains one extra operand of slack so their producers can follow.
fn final_sink(h: u64) -> Option<u8> {
    #[cfg(test)]
    if let Some((on, _)) = TEST.get() {
        if !on { return None; }
        if let Some(l) = LEVERS.get() {
            let mode = (l.exact >> 16) as u8;
            return (mode != 0 && acts(h)).then_some(mode);
        }
    }
    static ROWS: std::sync::OnceLock<Vec<(u64, u8)>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| parse_schedule(&std::env::var("LARP_REG_SINK").unwrap_or_default()))
        .iter().find(|r| r.0 == h && (1..=3).contains(&r.1)).map(|r| r.1)
}

/// `LARP_ROOT_VIEWS_FOR=<hash prefix>[+...]` (REG-STEPS, off by default): `LARP_ROOT_VIEWS`
/// for these programs only (`emit::lower::root_views`): their table views read at fixed
/// offsets go through root views of their own (root CBVs with `LARP_DIRECT_CBV`), the console's
/// scalar constants on the card's constant path. Measured per program (occ harness, RTX 5080):
/// fog compute 87df9971 168 -> 128 regs, 9938c251 168 -> 95; pixels 3ec62eca / e5e9af2b /
/// c9443dc5 / 47ec4323 take MORE registers with it, so it is not for every program. The
/// program's translation key takes a tag; every other key is as before.
pub(crate) fn root_views_for(h: u64) -> bool {
    if h == 0 {
        return false;
    }
    #[cfg(test)]
    if let Some((on, _)) = TEST.get() {
        if let Some(l) = LEVERS.get() {
            return on && l.exact & (1 << 28) != 0 && acts(h);
        }
    }
    static NAMES: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    NAMES
        .get_or_init(|| parse(std::env::var("LARP_ROOT_VIEWS_FOR").ok().as_deref()).filter(|n| !n.is_empty()))
        .as_ref()
        .is_some_and(|n| listed(n, h))
}

/// LARP_REG_REREAD=16hex:mode[+...] (REG-STEPS, off by default): the program's wave-uniform
/// values and reads of read-only views at uniform places are made again in each block that
/// reads them (`remat.rs` REMAT_UREAD), so they are not held live across loops and long
/// stretches. Mode 1: those; 3: also `LARP_REMAT=2`'s cheap forms. Other modes do nothing.
fn reread(h: u64) -> Option<u8> {
    #[cfg(test)]
    if let Some((on, _)) = TEST.get() {
        if !on { return None; }
        if let Some(l) = LEVERS.get() {
            let mode = ((l.exact >> 24) & 0xF) as u8;
            return (mode != 0 && acts(h)).then_some(mode);
        }
    }
    static ROWS: std::sync::OnceLock<Vec<(u64, u8)>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| parse_schedule(&std::env::var("LARP_REG_REREAD").unwrap_or_default()))
        .iter().find(|r| r.0 == h && matches!(r.1, 1 | 3)).map(|r| r.1)
}

impl Module {
    pub(super) fn schedule_registers(&mut self) {
        let hash = crate::emit::by_hash::current_hash();
        if probe_exec(hash) {
            self.fold_probe_exec();
        }
        if let Some(mode) = reread(hash) {
            use super::remat::{REMAT_CHEAP, REMAT_I1, REMAT_UREAD};
            let forms = REMAT_UREAD | if mode & 2 != 0 { REMAT_I1 | REMAT_CHEAP } else { 0 };
            if self.remat(forms, false).made > 0 {
                // the originals whose every reader took a copy are unread now
                let effects = self.effects();
                self.drop_dead_insts(&effects);
            }
        }
        if let Some(mode) = final_sink(hash) {
            use super::sink::{SINK_PURE, SINK_LOOP, SINK_CHAIN};
            let deep = if mode & 1 != 0 { SINK_LOOP } else { 0 };
            let chain = if mode & 2 != 0 { SINK_CHAIN } else { 0 };
            self.sink(SINK_PURE | deep | chain, false);
        }
        if let Some(lead) = schedule(hash) {
            self.schedule_local(usize::from(lead));
        }
    }

    /// Compute deadlines backwards after dead code removal. Move only ALU, keep
    /// calls and memory in order. A value used outside the block is always made
    /// before the terminator, including PHI edge uses. Stable ties put producers
    /// before consumers even when the requested lead is zero.
    fn schedule_local(&mut self, lead: usize) {
        let mut deadline = vec![usize::MAX; self.insts.len()];
        for block in &mut self.blocks {
            let body = &mut block.body;
            for &id in body.iter() {
                deadline[id as usize] = body.len();
            }
            for (pos, &id) in body.iter().enumerate().rev() {
                let op = &self.insts[id as usize].op;
                let dst = match op {
                    Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) | Op::Extract(..) | Op::Gep(..) =>
                        deadline[id as usize].saturating_sub(lead).max(pos),
                    _ => pos,
                };
                deadline[id as usize] = dst;
                super::for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        deadline[i as usize] = deadline[i as usize].min(dst);
                    }
                });
            }
            body.sort_by_key(|&id| deadline[id as usize]);
        }
    }
}

#[cfg(test)]
#[test]
fn reg_schedule_scope_and_order() {
    use super::Bin;
    assert!(parse_schedule("0+deadbeef:4+0000000000000000:1+1234567890123456:256").is_empty());
    assert_eq!(parse_schedule("d4f7cbbbf181e452:0"), [(0xd4f7_cbbb_f181_e452, 0)]);
    let mut m = Module::default();
    let b = m.new_block();
    let k = m.i32(7);
    let a = m.bin(b, Bin::Add, k, k);
    let x = m.bin(b, Bin::And, k, k);
    let y = m.bin(b, Bin::Or, x, k);
    let z = m.bin(b, Bin::Sub, a, y);
    let order = |m: &Module| m.blocks[b].body.iter().copied().map(V::Inst).collect::<Vec<_>>();
    m.schedule_local(16);
    assert_eq!(order(&m), [a, x, y, z]);
    m.schedule_local(1);
    assert_eq!(order(&m), [x, a, y, z]);
}

#[cfg(test)]
#[test]
fn reg_schedule_keys_are_scoped() {
    let h = LISTED[0].0;
    let other = 0x1234_5678_89ab_cdef;
    let unchanged = [7; 32];
    let mut keys = std::collections::HashSet::new();
    for spec in ["base", "late", "lead4", "lead16", "lead64", "deep", "chain", "both", "chain+lead4", "uread", "uread2", "uread+deep", "rv", "rv+uread"] {
        LEVERS.set(Some(parse_levers(spec)));
        TEST.set(Some((false, false)));
        assert_eq!(keyed(h, unchanged), unchanged);
        assert_eq!((schedule(h), final_sink(h), reread(h), root_views_for(h)), (None, None, None, false));
        TEST.set(Some((true, false)));
        assert_eq!(keyed(other, unchanged), unchanged);
        let key = keyed(h, unchanged);
        assert_ne!(key, unchanged);
        assert!(keys.insert(key), "{spec} reused another schedule key");
    }
    assert_eq!((schedule(h), final_sink(h), reread(h), root_views_for(h)), (None, None, Some(1), true));
    assert!(!root_views_for(other) && !root_views_for(0));
    assert!(parse_schedule("3ec62ecabb36f1d2:2").iter().all(|r| !matches!(r.1, 1 | 3)), "mode 2 is not a reread form");
    TEST.set(None);
    LEVERS.set(None);
}

// Screen-probe temporal resolve. In the archived wave32 translation one EXEC
// predicate guards 173 register writes. The register's previous value is often
// read only to guard another write under exactly the same predicate.
const PROBE_HASH: u64 = 0x34fb_51b8_a031_2e82;

#[cfg(test)]
thread_local! {
    static PROBE_TEST: std::cell::Cell<Option<(bool, bool)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_probe_exec<T>(on: bool, plant: bool, f: impl FnOnce() -> T) -> T {
    let old = PROBE_TEST.replace(Some((on, plant)));
    let out = f();
    PROBE_TEST.set(old);
    out
}

fn probe_exec(h: u64) -> bool {
    if h != PROBE_HASH {
        return false;
    }
    #[cfg(test)]
    if let Some((on, _)) = PROBE_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_PROBE_EXEC").is_ok_and(|s| s.trim() == "1"))
}

impl Module {
    // All these operations are local to the lane, with no side effects. Keep
    // addresses, shifts, division, float-to-int, wave/quad and unknown operations
    // opaque even when their result is subsequently masked.
    fn probe_lane_math(&self, op: &Op) -> bool {
        use super::{Bin, Cast, Const};
        match op {
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, ..) => true,
            Op::Cast(c, _) => !matches!(c, Cast::FpToUi | Cast::FpToSi),
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                let Some(&V::Const(k)) = args.first() else { return false };
                // FAbs, min/max, multiply-add and bit-field extracts.
                matches!(self.consts[k as usize].1, Const::Int(6 | 35..=40 | 46 | 48 | 49 | 51 | 52))
            }
            _ => false,
        }
    }

    /// Trace what is observable when the most frequent EXEC intersection is false.
    /// A select's true arm contributes nothing on those lanes. Every other
    /// operand of an observed instruction is conservatively observed. Phi edges,
    /// terminators and inter-block uses always observe both outcomes, so a single
    /// reverse walk in SSA body order suffices even for a loop. On true lanes we
    /// substitute exactly the original true arm, without changing any arithmetic.
    fn fold_probe_exec(&mut self) -> usize {
        use super::{Bin, Term, for_each_operand};
        let n = self.insts.len();
        let mut owner = vec![usize::MAX; n];
        let mut count = vec![0usize; n];
        let mut best = 1;
        let mut guard = None;
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in &block.body {
                owner[i as usize] = b;
                if let Op::Select(c @ V::Inst(j), _, _) = self.insts[i as usize].op
                    && matches!(self.insts[j as usize].op, Op::Bin(Bin::And, ..))
                {
                    count[j as usize] += 1;
                    if count[j as usize] > best {
                        best = count[j as usize];
                        guard = Some(c);
                    }
                }
            }
        }
        let Some(guard) = guard else { return 0 };
        let mut observed = vec![false; n];
        for (b, block) in self.blocks.iter().enumerate() {
            if let Some(Term::CondBr(V::Inst(j), _, _)) = block.term {
                observed[j as usize] = true;
            }
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v
                        && (owner[i as usize] != b || owner[j as usize] != b)
                    {
                        observed[j as usize] = true;
                    }
                });
            }
        }
        let mut changed = 0;
        let mut replace = vec![None; n];
        for block in &self.blocks {
            for &i in block.body.iter().rev() {
                let op = &self.insts[i as usize].op;
                let needed = observed[i as usize] || !self.probe_lane_math(op);
                let mut mark = |v| {
                    if let V::Inst(j) = v {
                        observed[j as usize] = true;
                    }
                };
                if let Op::Select(c, t, f) = *op && c == guard {
                    if needed {
                        mark(c);
                        mark(f);
                    } else {
                        #[cfg(test)]
                        let t = if PROBE_TEST.get() == Some((true, true)) { f } else { t };
                        replace[i as usize] = Some(t);
                        changed += 1;
                    }
                } else if needed {
                    for_each_operand(op, mark);
                }
            }
        }
        if changed != 0 {
            // Resolve chains in definition order. No replaced value escapes its block.
            for block in &self.blocks {
                for &i in &block.body {
                    let resolve = |v| match v {
                        V::Inst(j) => replace[j as usize].unwrap_or(v),
                        _ => v,
                    };
                    super::opt::map_operands(&mut self.insts[i as usize].op, resolve);
                    if let Some(v) = replace[i as usize] {
                        replace[i as usize] = Some(resolve(v));
                    }
                }
            }
            let effects = self.effects();
            self.drop_dead_insts(&effects);
        }
        changed
    }
}

#[cfg(test)]
#[test]
fn probe_exec_key_is_local() {
    let d = [7; 32];
    let other = PROBE_HASH ^ 1;
    let keys = |on| with_probe_exec(on, false, || (keyed(PROBE_HASH, d), keyed(other, d)));
    let off = keys(false);
    let on = keys(true);
    assert_ne!(on.0, off.0);
    assert_eq!(on.1, off.1);
    assert_eq!(keys(false), off);
}

#[cfg(test)]
#[test]
fn probe_exec_keeps_escaping_and_false_arm_reads() {
    use super::{Bin, Term, pred};
    for escape in [false, true] {
        let mut m = Module::default();
        let b = m.new_block();
        let exit = m.new_block();
        let (x, y) = (m.i32(1), m.i32(2));
        let p = m.cmp(b, pred::NE, x, y);
        let q = m.cmp(b, pred::IULT, x, y);
        let mask = m.bin(b, Bin::And, p, q);
        let old = m.select(b, mask, x, y);
        let first = m.select(b, mask, y, x);
        let second = m.select(b, mask, first, old);
        let sum = m.bin(b, Bin::Add, second, x);
        let out = m.select(b, mask, sum, old);
        let check = m.cmp(b, pred::EQ, out, y);
        m.terminate(b, Term::CondBr(check, exit, exit));
        if escape {
            let other = m.cmp(exit, pred::EQ, second, y);
            let end = m.new_block();
            m.terminate(exit, Term::CondBr(other, end, end));
            m.terminate(end, Term::Ret);
        } else {
            m.terminate(exit, Term::Ret);
        }
        // first feeds only the true arm, even if second escapes.
        assert_eq!(m.fold_probe_exec(), if escape { 1 } else { 2 });
        let V::Inst(i) = sum else { unreachable!() };
        let Op::Bin(_, input, _) = m.insts[i as usize].op else { unreachable!() };
        assert_eq!(input, if escape { second } else { y });
        assert!(m.blocks[b].body.iter().any(|&i| V::Inst(i) == old));
    }
}
