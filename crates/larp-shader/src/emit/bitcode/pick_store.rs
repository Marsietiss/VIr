//! `LARP_PICK_SEEN` (PICK-SEEN, `crate::pick_seen`; diagnostic, off by default): a listed draw
//! program stores its number in the map of seen slots at every slot it picks from the view heap.
//!
//! - A pick is a view handle made of a slot number the program computes: its number passed the
//!   clamp at the end of the title's slots (`Lower::heap_slot`), or is one the code fixes. A view
//!   named by a table comes as the slot the layer's lists hold; those are in every record of a
//!   frame by name, and are left out.
//! - The store stands right before the first instruction that takes the handle, in each block that
//!   takes it and is reached without passing another that does. So a slot is recorded by the lanes
//!   that make the access and no other: a handle made early and read behind a branch records
//!   behind the branch.
//! - Through a typed view (one unsigned dword an element), not a raw one: a raw view must be
//!   declared in the program's flags, which this pass, run on a finished module, cannot do.
//! - Helper pixels store nothing, so a slot only helpers picked is not seen; it bears on
//!   derivatives alone.
//! - The picture is the same. A pixel program that wrote no memory before may now run before its
//!   depth test; the passes that leave alone a program that writes (`mesh_once`, `reads_once`)
//!   leave a listed mesh program alone.
//!
//! Off, and in a program not listed, nothing here runs and no key changes.

use super::super::{Attr, Cast, Const, Inst, Module, Op, TypeDef, V, for_each_operand, opt};
use crate::HwStage;
use crate::emit::ports;
use crate::pick_seen;

const CREATE: &str = "dx.op.createHandleFromHeap";
const ANNOTATE: &str = "dx.op.annotateHandle";
const UMIN: i64 = 40;

/// A listed program's key takes its number, the map's slot and the pass; every other digest is
/// `d` as it was.
pub(crate) fn keyed(h: u64, d: [u8; 32]) -> [u8; 32] {
    let number = pick_seen::number(h);
    if number == 0 {
        return d;
    }
    pick_seen::note_asked(h, number);
    let mut k = blake3::Hasher::new();
    k.update(&d);
    k.update(
        format!(
            "LARP_PICK_SEEN v1 {number} {} {} {}",
            pick_seen::slot(),
            pick_seen::SLOTS,
            pick_seen::PLANES
        )
        .as_bytes(),
    );
    k.update(crate::key_text(include_str!("pick_store.rs")).as_bytes());
    *k.finalize().as_bytes()
}

/// A picked handle: the slot number, and where its stores go (block, the instruction they stand
/// before).
struct Pick {
    index: V,
    at: Vec<(usize, u32)>,
}

impl Module {
    /// Runs the pass for the current program; the stores made.
    pub(super) fn pick_store(&mut self) -> usize {
        let hash = crate::emit::by_hash::current_hash();
        let number = pick_seen::number(hash);
        let Some(stage) = ports::current_stage().filter(|_| number != 0) else {
            return 0;
        };
        if stage == HwStage::Cs {
            pick_seen::note_made(hash, stage, 0, true);
            return 0;
        }
        let slot = pick_seen::slot();
        // (the clean-up may run twice)
        if self
            .heap_handles()
            .iter()
            .any(|h| self.int_value(h.1) == Some(i64::from(slot)))
        {
            return 0;
        }
        let wrote = self.writes_past_outputs(0).is_some();
        let picks = self.picks();
        let stores = picks.iter().map(|p| p.at.len()).sum();
        if stores > 0 {
            self.store_picks(&picks, number, slot);
        }
        pick_seen::note_made(hash, stage, stores, wrote);
        stores
    }

    /// The name a call's function goes by; `None` for any other instruction.
    fn pick_callee(&self, i: u32) -> Option<(&str, &[V])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        Some((self.funcs[*f as usize].name.as_str(), args))
    }

    /// The view handles reached code makes from the heap: the instruction and the slot number.
    fn heap_handles(&self) -> Vec<(u32, V)> {
        let reached = self.reached();
        let mut out = Vec::new();
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in &blk.body {
                if let Some((CREATE, args)) = self.pick_callee(i)
                    && let &[_, index, sampler, _] = args
                    && self.int_value(sampler) == Some(0)
                {
                    out.push((i, index));
                }
            }
        }
        out
    }

    /// Whether the slot number `v` is the title's own: computed, or fixed in the code. Not: one
    /// the layer's lists or user data give, or a slot past the title's.
    fn is_pick(&self, v: V) -> bool {
        let limit = i64::from(crate::emit::view_title_limit());
        let mut seen = std::collections::HashSet::new();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            let i = match v {
                V::Inst(i) => i,
                V::Const(c) => match self.consts[c as usize].1 {
                    Const::Int(x) if (0..limit).contains(&x) => return true,
                    _ => continue,
                },
                _ => continue,
            };
            match &self.insts[i as usize].op {
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    match name {
                        "dx.op.binary.i32"
                            if args.len() == 3 && self.int_value(args[0]) == Some(UMIN) =>
                        {
                            // the title's end; any other bound is the heap's, which says nothing
                            if args[1..].iter().any(|&a| self.int_value(a) == Some(limit)) {
                                return true;
                            }
                            let computed = args[1..]
                                .iter()
                                .filter(|a| self.int_value(**a).is_none())
                                .count();
                            let end = |a: &V| computed == 1 && self.int_value(*a).is_some();
                            work.extend(args[1..].iter().copied().filter(|a| !end(a)));
                        }
                        // the lists (a raw read) and user data, with no clamp after them
                        _ if name.starts_with("dx.op.rawBufferLoad")
                            || name.starts_with("dx.op.cbufferLoad") => {}
                        _ if name.starts_with("dx.op.waveReadLane") => {
                            work.extend(args.get(1).copied())
                        }
                        _ => return true,
                    }
                }
                Op::Extract(v, _) | Op::Cast(Cast::Bitcast, v) => work.push(*v),
                Op::Select(_, a, b) => work.extend([*a, *b]),
                Op::Phi(inc) => work.extend(inc.iter().map(|x| x.0)),
                Op::Bin(_, a, b) => work.extend(
                    [*a, *b]
                        .into_iter()
                        .filter(|&x| self.int_value(x).is_none()),
                ),
                _ => return true,
            }
        }
        false
    }

    /// Every pick of the program, with the places its stores go.
    fn picks(&self) -> Vec<Pick> {
        let mut which = vec![usize::MAX; self.insts.len()];
        let mut out = Vec::new();
        for (i, index) in self.heap_handles() {
            if self.is_pick(index) {
                which[i as usize] = out.len();
                out.push(Pick {
                    index,
                    at: Vec::new(),
                });
            }
        }
        if out.is_empty() {
            return out;
        }
        let (rpo, _, idom) = self.analyze();
        // an annotated handle is the handle
        for &b in &rpo {
            for &i in &self.blocks[b].body {
                if let Some((ANNOTATE, args)) = self.pick_callee(i)
                    && let Some(&V::Inst(h)) = args.get(1)
                {
                    which[i as usize] = which[h as usize];
                }
            }
        }
        // the first taker in each block (reverse postorder: a block after those that dominate it)
        for &b in &rpo {
            for &i in &self.blocks[b].body {
                if matches!(self.pick_callee(i), Some((ANNOTATE, _))) {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let V::Inst(h) = v else { return };
                    let Some(p) = out.get_mut(which[h as usize]) else {
                        return;
                    };
                    if !p.at.iter().any(|&(a, _)| opt::dominates(&idom, a, b)) {
                        p.at.push((b, i));
                    }
                });
            }
        }
        out
    }

    /// Puts a new call into `block` before its instruction `before` (none: at the block's start).
    fn pick_call(
        &mut self,
        block: usize,
        before: Option<u32>,
        name: &str,
        attr: Attr,
        ret: super::super::Ty,
        args: Vec<V>,
    ) -> V {
        let params = args.iter().map(|&a| self.type_of(a)).collect();
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let V::Func(f) = self.function(name, fty, Some(attr), false) else {
            unreachable!()
        };
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty: ret,
            op: Op::Call(f, args),
        });
        let body = &mut self.blocks[block].body;
        let at = before.map_or(0, |b| {
            body.iter()
                .position(|&x| x == b)
                .expect("the taker is in its block")
        });
        body.insert(at, i);
        V::Inst(i)
    }

    fn store_picks(&mut self, picks: &[Pick], number: u32, slot: u32) {
        let handle = self.named_struct_by_name("dx.types.Handle");
        let props = self.named_struct_by_name("dx.types.ResourceProperties");
        let (i32t, void) = (self.int(32), self.void());
        let (no, undef) = (self.bool(false), self.undef(i32t));
        // the map, at the start of the program: a typed buffer (10) that can be written (bit 12)
        // of one (1 << 8) unsigned 32-bit (5) channel
        let (op, s) = (self.i32(218), self.i32(slot));
        // (in this order at the block's start: each is put before the one made before it)
        let first = self.blocks[0].body.first().copied();
        let h = self.pick_call(
            0,
            first,
            CREATE,
            Attr::ReadNone,
            handle,
            vec![op, s, no, no],
        );
        let fields = [self.i32(10 | 0x1000), self.i32(5 | 1 << 8)];
        let p = self.aggregate(props, &fields);
        let op = self.i32(216);
        let map = self.pick_call(0, first, ANNOTATE, Attr::ReadNone, handle, vec![op, h, p]);
        let plane = (number % pick_seen::PLANES) * pick_seen::SLOTS;
        let (op, value, plane, mask) =
            (self.i32(69), self.i32(number), self.i32(plane), self.i8(15));
        for p in picks {
            for &(b, before) in &p.at {
                let i = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i32t,
                    op: Op::Bin(super::super::Bin::Add, p.index, plane),
                });
                let body = &mut self.blocks[b].body;
                let at = body
                    .iter()
                    .position(|&x| x == before)
                    .expect("the taker is in its block");
                body.insert(at, i);
                let args = vec![op, map, V::Inst(i), undef, value, value, value, value, mask];
                self.pick_call(
                    b,
                    Some(before),
                    "dx.op.bufferStore.i32",
                    Attr::NoUnwind,
                    void,
                    args,
                );
            }
        }
    }

    /// The structure type `name`, which the program already has.
    fn named_struct_by_name(&mut self, name: &str) -> super::super::Ty {
        let at = self
            .types
            .iter()
            .position(|t| matches!(t, TypeDef::Struct(Some(n), _) if n == name));
        super::super::Ty(at.expect("a program with a heap handle has its types") as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Term, Ty, pred};
    use super::*;
    use crate::emit::equiv_tests::{HEAP, TITLE_LIMIT};

    const H: u64 = 0xd4f7_cbbb_0000_0001;

    struct Kit {
        m: Module,
        handle: Ty,
        props: Ty,
        ret: Ty,
    }

    impl Kit {
        fn new() -> Kit {
            crate::emit::set_view_heap_limit(HEAP - 1);
            crate::emit::set_view_title_limit(TITLE_LIMIT);
            let mut m = Module::default();
            m.new_block();
            let i8p = {
                let b = m.int(8);
                m.ptr(b)
            };
            let (i32t, f32t) = (m.int(32), m.float());
            let handle = m.named_struct("dx.types.Handle", vec![i8p]);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            Kit {
                m,
                handle,
                props,
                ret,
            }
        }

        fn op(&mut self, b: usize, name: &str, attr: Attr, ret: Ty, args: Vec<V>) -> V {
            let params = args.iter().map(|&a| self.m.type_of(a)).collect();
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            let f = self.m.function(name, fty, Some(attr), false);
            self.m.call(b, f, args)
        }

        /// A number of each lane's own, as an input gives it.
        fn input(&mut self, b: usize, n: u32) -> V {
            let i32t = self.m.int(32);
            let args = vec![self.m.i32(4), self.m.i32(n)];
            self.op(b, "dx.op.loadInput.i32", Attr::ReadNone, i32t, args)
        }

        fn clamp(&mut self, b: usize, v: V, end: u32) -> V {
            let i32t = self.m.int(32);
            let args = vec![self.m.i32(40), v, self.m.i32(end)];
            self.op(b, "dx.op.binary.i32", Attr::ReadNone, i32t, args)
        }

        /// The view at slot number `index`, as the translator makes one.
        fn view(&mut self, b: usize, index: V) -> V {
            let index = self.clamp(b, index, HEAP - 1);
            let no = self.m.bool(false);
            let (h, args) = (self.handle, vec![self.m.i32(218), index, no, no]);
            let v = self.op(b, CREATE, Attr::ReadNone, h, args);
            let fields = [self.m.i32(11), self.m.i32(0)];
            let p = self.m.aggregate(self.props, &fields);
            let args = vec![self.m.i32(216), v, p];
            self.op(b, ANNOTATE, Attr::ReadNone, h, args)
        }

        fn read(&mut self, b: usize, view: V) -> V {
            let (ret, args) = (self.ret, vec![self.m.i32(139), view, self.m.i32(0)]);
            self.op(b, "dx.op.rawBufferLoad.f32", Attr::ReadOnly, ret, args)
        }

        fn run(&mut self, list: &str, stage: HwStage) -> usize {
            let list = pick_seen::List::parse(Some(list), || unreachable!()).unwrap();
            let old = pick_seen::TEST.replace(list);
            let n = {
                let _s = ports::enter_scope(H, stage);
                let _h = crate::emit::by_hash::enter_hash(H);
                self.m.pick_store()
            };
            pick_seen::TEST.replace(old);
            n
        }

        /// The names of a block's calls, in order.
        fn calls(&self, b: usize) -> Vec<&str> {
            let short = |i: &u32| {
                self.m
                    .pick_callee(*i)
                    .map(|c| c.0.strip_prefix("dx.op.").unwrap())
            };
            self.m.blocks[b].body.iter().filter_map(short).collect()
        }

        fn stores(&self) -> Vec<usize> {
            (0..self.m.blocks.len())
                .map(|b| {
                    self.calls(b)
                        .iter()
                        .filter(|c| **c == "bufferStore.i32")
                        .count()
                })
                .collect()
        }
    }

    /// A view picked in the entry block and read behind a branch (block 1) and, past the join
    /// (3), again and again: a store in front of the read behind the branch and one at the
    /// join, none on the way that reads nothing (2), none at the reads those stand before.
    #[test]
    fn pick_seen_stores_stand_where_lanes_read() {
        let mut k = Kit::new();
        for _ in 0..4 {
            k.m.new_block();
        }
        let n = k.input(0, 0);
        let slot = k.clamp(0, n, TITLE_LIMIT);
        let view = k.view(0, slot);
        let c = k.m.cmp(0, pred::EQ, n, slot);
        k.m.terminate(0, Term::CondBr(c, 1, 2));
        k.read(1, view);
        k.read(1, view);
        k.m.terminate(1, Term::Br(3));
        k.m.terminate(2, Term::Br(3));
        k.read(3, view);
        k.m.terminate(3, Term::Br(4));
        k.read(4, view);
        k.m.terminate(4, Term::Ret);
        assert_eq!(k.run("d4f7cbbb", HwStage::Ps), 2);
        assert_eq!(k.stores(), [0, 1, 0, 1, 0]);
        assert_eq!(
            k.calls(1),
            ["bufferStore.i32", "rawBufferLoad.f32", "rawBufferLoad.f32"]
        );
        // the map is made once, first of all
        assert_eq!(k.calls(0)[..2], ["createHandleFromHeap", "annotateHandle"]);
        let first = k.m.heap_handles()[0].1;
        assert_eq!(k.m.int_value(first), Some(i64::from(TITLE_LIMIT + 3)));
        // the clean-up runs twice: the second time finds the map and adds nothing
        assert_eq!(k.run("d4f7cbbb", HwStage::Ps), 0);
        assert_eq!(k.stores(), [0, 1, 0, 1, 0]);
    }

    /// What is stored, and where: the number in the list, at the slot the handle is made of, in
    /// the plane of that number.
    #[test]
    fn pick_seen_stores_the_number_at_the_slot() {
        let mut k = Kit::new();
        let n = k.input(0, 0);
        let slot = k.clamp(0, n, TITLE_LIMIT);
        let view = k.view(0, slot);
        k.read(0, view);
        k.m.terminate(0, Term::Ret);
        assert_eq!(
            k.run(
                "00000001+00000002+00000003+00000004+00000005+d4f7cbbb",
                HwStage::Ms
            ),
            1
        );
        let store = k.m.blocks[0]
            .body
            .iter()
            .find(|&&i| matches!(k.m.pick_callee(i), Some(("dx.op.bufferStore.i32", _))))
            .unwrap();
        let args = k.m.pick_callee(*store).unwrap().1.to_vec();
        assert_eq!(
            args[4..8]
                .iter()
                .map(|&v| k.m.int_value(v))
                .collect::<Vec<_>>(),
            [Some(6); 4]
        );
        let V::Inst(at) = args[2] else {
            panic!("the place is computed")
        };
        let Op::Bin(super::super::super::Bin::Add, index, plane) = k.m.insts[at as usize].op else {
            panic!("slot + plane")
        };
        assert_eq!(k.m.int_value(plane), Some(i64::from(2 * pick_seen::SLOTS)));
        let picked =
            k.m.heap_handles()
                .into_iter()
                .find(|h| k.m.int_value(h.1).is_none())
                .unwrap();
        assert_eq!(index, picked.1, "the number the handle is made of, clamped");
    }

    /// Not picks: a view the layer's lists name (a raw read with no clamp at the title's end), a
    /// slot past the title's, and a choice of the two. A pick: a slot the code fixes, and a
    /// choice with one computed number in it. Nothing at all: a program not listed, a compute
    /// program, the switch unset.
    #[test]
    fn pick_seen_takes_picks_alone() {
        let build = |what: u32| {
            let mut k = Kit::new();
            let i32t = k.m.int(32);
            let lists = k.input(0, 9);
            let no = k.m.bool(false);
            let (h, args) = (k.handle, vec![k.m.i32(217), no]);
            let bound = k.op(0, "dx.op.createHandleFromBinding", Attr::ReadNone, h, args);
            let word = k.read(0, bound);
            let f = k.m.extract(0, word, 0);
            let table = k.m.cast(0, Cast::Bitcast, f, i32t);
            let computed = k.clamp(0, lists, TITLE_LIMIT);
            let (fixed, own) = (k.m.i32(77), k.m.i32(TITLE_LIMIT + 1));
            let c = k.m.cmp(0, pred::EQ, lists, fixed);
            let index = match what {
                0 => table,
                1 => own,
                2 => k.m.select(0, c, table, own),
                3 => fixed,
                4 => k.m.select(0, c, table, computed),
                _ => computed,
            };
            let view = k.view(0, index);
            k.read(0, view);
            k.m.terminate(0, Term::Ret);
            k
        };
        for (what, stores) in [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1)] {
            assert_eq!(
                build(what).run("d4f7cbbb", HwStage::Ps),
                stores,
                "kind {what}"
            );
        }
        for (list, stage) in [
            ("d4f7cbbc", HwStage::Ps),
            ("d4f7cbbb", HwStage::Cs),
            ("0", HwStage::Ps),
        ] {
            let mut k = build(5);
            let (insts, funcs) = (k.m.insts.len(), k.m.funcs.len());
            assert_eq!(k.run(list, stage), 0, "{list} {stage:?}");
            assert_eq!(
                (k.m.insts.len(), k.m.funcs.len()),
                (insts, funcs),
                "{list} {stage:?}: the module is as it was"
            );
        }
    }

    /// The key: a listed program's alone changes, with its number and the map's slot; with the
    /// switch unset none does.
    #[test]
    fn pick_seen_keys_only_the_listed_programs() {
        crate::emit::set_view_heap_limit(HEAP - 1);
        crate::emit::set_view_title_limit(TITLE_LIMIT);
        let d = [7u8; 32];
        let key = |list: &str, h: u64| {
            let list = pick_seen::List::parse(Some(list), || unreachable!()).unwrap();
            let old = pick_seen::TEST.replace(list);
            let k = super::super::keyed(h, d);
            pick_seen::TEST.replace(old);
            k
        };
        assert_eq!(super::super::keyed(H, d), d, "unset: the key as it was");
        assert_eq!(key("0", H), d, "off: the key as it was");
        assert_eq!(key("3b8e20bf", H), d, "a program not listed keeps its key");
        let one = key("d4f7cbbb", H);
        assert_ne!(
            one, d,
            "must fail: the changed program has the unchanged one's key"
        );
        assert_ne!(
            key("3b8e20bf+d4f7cbbb", H),
            one,
            "another number stores another value"
        );
        assert!(
            !crate::SWITCHES.contains(&"LARP_PICK_SEEN"),
            "the list must not enter every program's key"
        );
        for text in crate::sources() {
            for own in [
                include_str!("pick_store.rs"),
                include_str!("../../pick_seen.rs"),
                include_str!("cut2_d4fx.rs"),
            ] {
                assert!(
                    *text != own,
                    "the pass would change the key of every program"
                );
            }
        }
    }
}
