//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) mod guards;
pub mod legacy;
pub mod opt;
mod pairs;
mod proven;
pub mod spec;
pub mod uniform;
pub mod latency;
pub(crate) mod cut2_de41;
pub(crate) mod cut2_d4f7;
pub(crate) mod loop_ver;
pub mod few_inputs;
pub mod mesh_once;
pub mod waterfall;
mod group;
pub mod remat;
pub mod sink;
pub(crate) mod bases;
pub(crate) mod rows;
pub(crate) mod cut2_0144;
pub(crate) mod reg_budget;
pub(crate) mod cut2_3b8e;
pub(crate) mod cut2_d4fx;
#[cfg(test)]
pub(crate) mod census;
#[cfg(test)]
pub(crate) mod sgpr_census;
// `LARP_FAST_FP` (`emit::ports::fast_fp`); off, nothing in it runs.
mod fastfp;
pub(crate) use fastfp::strict_kind;

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal lookup
/// tables that are never iterated (so output ordering never depends on hashes).
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    pub(super) fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Double,
    /// A 16-bit float (`LARP_F16_NATIVE=1` only: a module with one declares native
    /// 16-bit types, [`Module::native_low_precision`]).
    Half,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// What [`Module::mesh_loop`] made: the loop's header, the block every pass ends in with
/// its `next` pass number and whether there is one (`more`, the branch to the header or to
/// `exit`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MeshLoop {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub next: V,
    pub more: V,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    /// A float narrowed to a smaller float (`LARP_F16_NATIVE=1` only).
    FpTrunc = 7,
    /// `fpext` (LLVM's cast code 8): a float to a wider float, exactly.
    FpExt = 8,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f32: Option<Ty>,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// The module declares native 16-bit types (`UseNativeLowPrecision`): its data
    /// layout is then the one of 16-bit scalars stored as 16 bits, as the validator
    /// requires of such a module. Off for every module but one with a [`TypeDef::Half`]
    /// value (`LARP_F16_NATIVE=1`).
    pub(crate) native_low_precision: bool,
    /// `LARP_FAST_FP` ([`fastfp`]): `fast` on the f32 binary operations outside
    /// [`Self::strict_fp_insts`] when written.
    fast_fp: bool,
    /// Output signature ids whose backward cone stays strict ([`fastfp`]).
    strict_outputs: Vec<u32>,
    /// Instructions the lowering asked to keep strict ([`Self::keep_strict`]).
    kept_strict: Vec<u32>,
    /// `LARP_FMA_PRECISE` ([`Self::mark_fmads_precise`]): the node `!{i32 1}` every `FMad`
    /// call is written with as its `!dx.precise`; none writes the module as it always was.
    precise_fmad: Option<Md>,
    /// `LARP_MESH_LOOP_READS`: the loop [`Self::mesh_loop`] made is to have the reads every
    /// pass makes alike made once before it ([`Self::loop_reads_once`], at the end of
    /// [`Self::optimise`]). `Some(true)` (tests only): the planted wrong form.
    pub(crate) reads_once: Option<bool>,
    /// `LARP_MESH_ONCE` ([`mesh_once`]): the module holds the loop over a mesh group's waves.
    pub(crate) once: bool,
}

impl Module {
    /// The module's data layout: DXIL's legacy one (16-bit scalars stored as 32 bits,
    /// minimum precision), or with native 16-bit types the one DXC writes for them.
    fn data_layout(&self) -> &'static [u8] {
        if self.native_low_precision {
            b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
        } else {
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
        }
    }

    /// Whether any reached instruction has a 16-bit float result or operand.
    pub(crate) fn uses_half(&self) -> bool {
        let half = |t: Ty| self.types[t.0 as usize] == TypeDef::Half;
        if !self.types.iter().any(|t| *t == TypeDef::Half) {
            return false;
        }
        let reached = self.reached();
        self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).any(|(_, blk)| {
            blk.phis.iter().chain(&blk.body).any(|&i| {
                let inst = &self.insts[i as usize];
                let mut any = half(inst.ty);
                for_each_operand(&inst.op, |v| any |= half(self.type_of(v)));
                any
            })
        })
    }

    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    /// The 16-bit float type (`LARP_F16_NATIVE=1` only).
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an f32 constant (unwrapping `bitcast` from `i32`); `None` for anything else.
    pub fn float_k(&self, mut v: V) -> Option<f32> {
        loop {
            match v {
                V::Const(i) => {
                    return match self.consts[i as usize].1 {
                        Const::Float(bits) => Some(f32::from_bits(bits)),
                        Const::Int(bits)
                            if matches!(self.types[self.consts[i as usize].0.0 as usize], TypeDef::Int(32)) =>
                        {
                            Some(f32::from_bits(bits as u32))
                        }
                        _ => None,
                    };
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Cast(Cast::Bitcast, inner) => v = inner,
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    #[cfg(all(test, windows))]
    pub(super) fn typed_buffer_accesses(&self) -> impl Iterator<Item = (&str, [i64; 2], Option<i64>)> {
        self.insts.iter().filter_map(move |inst| {
            let Op::Call(func, args) = &inst.op else { return None };
            let name = self.funcs[*func as usize].name.as_str();
            let store = name.starts_with("dx.op.bufferStore.");
            if !store && !name.starts_with("dx.op.bufferLoad.") {
                return None;
            }
            let V::Inst(handle) = *args.get(1)? else { return None };
            let Op::Call(annotate, props) = &self.insts[handle as usize].op else { return None };
            if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *props.get(2)? else { return None };
            let Const::Aggregate(values) = &self.consts[props as usize].1 else { return None };
            let [kind, format] = values.as_slice() else { return None };
            let props = [self.int_value(V::Const(*kind))?, self.int_value(V::Const(*format))?];
            let mask = if store { self.int_value(*args.last()?) } else { None };
            Some((name, props, mask))
        })
    }

    /// Each `cbufferLoadLegacy` on `handle`, before any clean-up: its constant row, and the
    /// value added to that row if the row is `row + value` (`None` for a constant row).
    #[cfg(test)]
    pub(super) fn cbuffer_rows(&self, handle: V) -> Vec<(i64, Option<V>)> {
        self.insts.iter().filter_map(|inst| {
            let Op::Call(func, args) = &inst.op else { return None };
            if !self.funcs[*func as usize].name.starts_with("dx.op.cbufferLoadLegacy.") || args.get(1) != Some(&handle) {
                return None;
            }
            let row = *args.get(2)?;
            if let Some(r) = self.int_value(row) {
                return Some((r, None));
            }
            let V::Inst(i) = row else { return None };
            let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op else { return None };
            Some((self.int_value(a)?, Some(b)))
        }).collect()
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    /// [`Self::store`], giving the store's instruction (`Module::split_before` finds it by that).
    pub fn store_inst(&mut self, block: usize, ptr: V, value: V) -> V {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value))
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    /// Moves instruction `at` of `block` and everything after it, with the block's end, to a
    /// new block, which `block` then branches to; the joins that name `block` as a way in name
    /// the new block (its successors are now the new block's). The new block.
    pub fn split_before(&mut self, block: usize, at: V) -> usize {
        let V::Inst(i) = at else { panic!("a split before a non-instruction") };
        let k = self.blocks[block].body.iter().position(|&x| x == i).expect("the instruction is in the block");
        let new = self.new_block();
        let tail = self.blocks[block].body.split_off(k);
        self.blocks[new].body = tail;
        self.blocks[new].term = self.blocks[block].term.take();
        for inst in &mut self.insts {
            if let Op::Phi(inc) = &mut inst.op {
                for x in inc.iter_mut().filter(|x| x.1 == block) {
                    x.1 = new;
                }
            }
        }
        self.blocks[block].term = Some(Term::Br(new));
        new
    }

    /// Insertion point after the last prerequisite of new user-data reads. A graphics
    /// shader also depends on the driver's dynamic row zero. Refuse an unexpected layout.
    pub(super) fn root_insert(&self, entry: usize, handle: V, zero: Option<V>) -> Option<(usize, usize)> {
        let body = &self.blocks[entry].body;
        let pos = |v| body.iter().position(|&i| V::Inst(i) == v);
        let mut at = pos(handle)?;
        if let Some(z) = zero {
            at = at.max(pos(z)?);
        }
        Some((at + 1, body.len()))
    }

    /// The new cbuffer loads were appended to entry after lowering. Move them just past
    /// their prerequisites and forward the old i32 results. Normal DCE drops the old
    /// chains, including their address arithmetic, without changing any other reader.
    pub(super) fn root_forward(&mut self, entry: usize, (at, old_len): (usize, usize), replacements: &std::collections::HashMap<V, V>) {
        let body = &mut self.blocks[entry].body;
        debug_assert!(body[..at].iter().all(|&i| !replacements.contains_key(&V::Inst(i))));
        body[at..].rotate_left(old_len - at);
        let forward = |v: &mut V| {
            if let Some(&new) = replacements.get(v) {
                *v = new;
            }
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, forward);
        }
        for block in &mut self.blocks {
            if let Some(Term::CondBr(v, _, _)) = &mut block.term {
                forward(v);
            }
        }
    }

    /// Makes instruction `user` read `new` wherever it reads `old`.
    pub fn replace_operand(&mut self, user: V, old: V, new: V) {
        let V::Inst(u) = user else { return };
        map_operands(&mut self.insts[u as usize].op, |v| {
            if *v == old {
                *v = new;
            }
        });
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    /// `LARP_FMA_PRECISE`: every `FMad` call of the module (`dx.op.tertiary.f32` and, of
    /// native halves, `dx.op.tertiary.f16`, opcode 46)
    /// is written with the attachment `!dx.precise !{i32 1}`, as DXC marks a precise `mad`.
    /// The mark is found when the module is written, so it holds for what the passes copy,
    /// merge or move. Asked once or often, the same.
    pub fn mark_fmads_precise(&mut self) {
        if self.precise_fmad.is_none() {
            let one = self.i32(1);
            let one = self.md_value(one);
            self.precise_fmad = Some(self.md_node(vec![Some(one)]));
        }
    }

    /// Each f32 product that is a factor of an `FMad` or of another product (`all`: every f32
    /// product and its uses) goes there through an exclusive or with `zero`, an i32 that is 0
    /// when the program runs but not known to be. For a mesh prepass's compute form: in a
    /// compute program NVIDIA's driver regroups `(x * x) * b + c` as `x * (x * b) + c`, which
    /// rounds apart, also where every operation is marked precise and where the product is
    /// `FMad(x, x, -0.0)`; in the mesh program it does not (RTX 5080, df4b2c77 at 0x9e4).
    /// `zero` is made in a block every other follows. Gives how many.
    pub fn hold_products(&mut self, zero: V, all: bool) -> usize {
        let float = |m: &Self, i: u32| matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Float);
        let product = |m: &Self, v: V| match v {
            V::Inst(i) => (matches!(m.insts[i as usize].op, Op::Bin(Bin::Mul, ..)) && float(m, i)).then_some(i),
            _ => None,
        };
        // (the product, the place of what is stored for it)
        let mut held: FxHashMap<u32, V> = FxHashMap::default();
        for i in 0..self.insts.len() as u32 {
            let factors = match &self.insts[i as usize].op {
                Op::Call(_, args) if self.is_fmad(i) => [args[1], args[2]],
                Op::Bin(Bin::Mul, x, y) => [*x, *y],
                _ => continue,
            };
            let itself = all.then(|| product(self, V::Inst(i))).flatten();
            for k in factors.into_iter().filter_map(|v| product(self, v)).chain(itself) {
                held.insert(k, V::Inst(k));
            }
        }
        let (i32t, f32t) = (self.type_of(zero), self.float());
        let before = self.insts.len();
        for block in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[block].body);
            for i in body {
                self.blocks[block].body.push(i);
                if held.contains_key(&i) {
                    let bits = self.push(block, i32t, Op::Cast(Cast::Bitcast, V::Inst(i)));
                    let bits = self.push(block, i32t, Op::Bin(Bin::Xor, bits, zero));
                    let v = self.push(block, f32t, Op::Cast(Cast::Bitcast, bits));
                    held.insert(i, v);
                }
            }
        }
        let new = |v: &mut V| {
            if let V::Inst(i) = v
                && let Some(&h) = held.get(i)
            {
                *v = h;
            }
        };
        for i in 0..before as u32 {
            let fmad = self.is_fmad(i);
            match &mut self.insts[i as usize].op {
                Op::Call(_, args) if fmad => args[1..if all { 4 } else { 3 }].iter_mut().for_each(new),
                Op::Bin(Bin::Mul, x, y) => [x, y].into_iter().for_each(new),
                Op::Bin(_, x, y) if all => [x, y].into_iter().for_each(new),
                _ => {}
            }
        }
        held.len()
    }

    /// Whether instruction `i` is an `FMad` call.
    fn is_fmad(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(f, args)
            if matches!(self.funcs[*f as usize].name.as_str(), "dx.op.tertiary.f32" | "dx.op.tertiary.f16")
                && args.first().is_some_and(|&k| self.int_k(k) == Some((32, 46))))
    }

    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// `LARP_MESH_LOOP` (LARP-SHADER-2): a mesh program of `passes` waves of 32 threads
    /// becomes a program of one wave that runs its code `passes` times, pass `k` as the
    /// threads `32 k` to `32 k + 31` (its flat thread index, `flattenedThreadIdInGroup`,
    /// is `32 k` plus the lane's). NVIDIA runs a mesh group in one warp, and so keeps the
    /// state of all its threads in each lane's registers at once (measured on the RTX
    /// 5080: one program 64 registers at 32 threads, 112 at 64, 197 at 128); in the loop a
    /// lane holds one pass's at a time. The caller declares the group 32 threads wide.
    ///
    /// The same program, thread for thread: each pass is one host wave of the threads it
    /// stands for, in the order the host makes waves of a group's flat indices, so wave
    /// operations see the same lanes; the loop is uniform, so every lane takes every pass.
    /// The output counts (and what they are made of) stay once, before the loop. Refused
    /// (`Err`, the module unchanged) where a pass would see another's work or its thread index
    /// otherwise: thread-group shared memory, a barrier, a thread id other than the flat
    /// index, a count call not in the entry block or made of what cannot be made once before
    /// the loop, no flat index read at all, or a wave operation in a program that returns
    /// early where some lanes could start the next pass before others leave this one (the
    /// return of an empty group, [`Self::empty_group_return`], which every lane takes or none
    /// does, aside; ported from `vfrcp/Larp-vfrcp` `39d1f91d`, GPL-3.0-or-later).
    ///
    /// `planted` (tests only) starts at the second pass, so the first wave's threads (0 to 31,
    /// which every program that writes an output has) never run: a wrong form the
    /// equivalence check must catch. (Swapping lanes in pairs is not one: it relabels every
    /// use of the index alike; stopping a pass early is not seen where threads 96 and up
    /// write nothing.)
    pub(crate) fn mesh_loop(&mut self, passes: u32, planted: bool) -> Result<MeshLoop, &'static str> {
        if passes < 2 {
            return Err("one wave: nothing to loop");
        }
        if self.globals.iter().any(|g| g.space == 3) {
            return Err("thread-group shared memory");
        }
        let reached = self.reached();
        let effects = self.effects();
        let mut flats = Vec::new();
        let mut counts = None;
        let mut lanes = false;
        for (b, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let Op::Call(f, _) = &self.insts[i as usize].op else { continue };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.flattenedThreadIdInGroup") {
                    flats.push(i);
                } else if name.starts_with("dx.op.threadId") || name.starts_with("dx.op.barrier") {
                    return Err("a thread id other than the flat index, or a barrier");
                } else if name.starts_with("dx.op.setMeshOutputCounts") {
                    if counts.is_some() || b != 0 {
                        return Err("output counts set twice or not in the entry block");
                    }
                    counts = Some(i);
                }
                // (a lane's own index and the wave's width ask no other lane)
                lanes |= effects[*f as usize] == opt::Effect::Lanes
                    && !name.starts_with("dx.op.waveGetLaneIndex")
                    && !name.starts_with("dx.op.waveGetLaneCount");
            }
        }
        let Some(&first_flat) = flats.first() else {
            return Err("no flat thread index read");
        };
        let rets: Vec<usize> = (0..self.blocks.len())
            .filter(|&b| reached[b] && matches!(self.blocks[b].term, Some(Term::Ret)))
            .collect();
        // (the entry's return of an empty group tests the counts alone: every lane takes it or
        // none does; ported from `vfrcp/Larp-vfrcp` `39d1f91d`, GPL-3.0-or-later)
        let empty = counts.and_then(|c| self.empty_group_return(c));
        if lanes && rets.iter().filter(|&&b| Some(b) != empty).count() > 1 {
            return Err("a wave operation in a program that returns early");
        }
        if successors(self.blocks[0].term).contains(&0) || !self.blocks[0].phis.is_empty() {
            return Err("the entry block is a loop's");
        }
        let before = match counts {
            Some(c) => self.counts_made_of(c, &flats, &effects)?,
            None => Vec::new(),
        };
        // The entry's code moves to the loop's header; the entry keeps the counts and what
        // they are made of.
        let header = self.new_block();
        let moved = std::mem::take(&mut self.blocks[0]);
        self.blocks[header] = moved;
        for inst in &mut self.insts {
            if let Op::Phi(inc) = &mut inst.op {
                for x in inc.iter_mut().filter(|x| x.1 == 0) {
                    x.1 = header;
                }
            }
        }
        if let Some(c) = counts {
            let body = std::mem::take(&mut self.blocks[header].body);
            let (kept, rest): (Vec<u32>, Vec<u32>) = body.into_iter().partition(|i| before.contains(i));
            self.blocks[header].body = rest.into_iter().filter(|&i| i != c).collect();
            self.blocks[0].body = kept;
            self.blocks[0].body.push(c);
        }
        self.blocks[0].term = Some(Term::Br(header));
        // The pass number and the thread's index in the console's group, at the header's top.
        let i32t = self.int(32);
        let pass = self.phi(header, i32t);
        let made = self.new_block();
        let Op::Call(flat_fn, flat_args) = self.insts[first_flat as usize].op.clone() else { unreachable!() };
        let lane = self.push(made, i32t, Op::Call(flat_fn, flat_args));
        let five = self.i32(5);
        let base = self.bin(made, Bin::Shl, pass, five);
        let index = self.bin(made, Bin::Add, base, lane);
        let mut top = std::mem::take(&mut self.blocks[made].body);
        let fresh = top.clone();
        top.append(&mut self.blocks[header].body);
        self.blocks[header].body = top;
        let olds: Vec<V> = flats.iter().map(|&i| V::Inst(i)).collect();
        for i in 0..self.insts.len() as u32 {
            if !fresh.contains(&i) {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    if olds.contains(v) {
                        *v = index;
                    }
                });
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|i| !flats.contains(i));
        }
        // Every return ends a pass; the last pass returns.
        let latch = self.new_block();
        let exit = self.new_block();
        for b in rets {
            let b = if b == 0 { header } else { b };
            self.blocks[b].term = Some(Term::Br(latch));
        }
        let one = self.i32(1);
        let next = self.bin(latch, Bin::Add, pass, one);
        let limit = self.i32(passes);
        let more = self.cmp(latch, pred::IULT, next, limit);
        self.blocks[latch].term = Some(Term::CondBr(more, header, exit));
        self.blocks[exit].term = Some(Term::Ret);
        let first = self.i32(u32::from(planted));
        self.set_phi(pass, vec![(first, 0), (next, latch)]);
        Ok(MeshLoop { header, latch, exit, next, more })
    }

    /// [`Self::mesh_loop`]: the block that only returns, where the entry ends in a branch on a
    /// comparison of the output counts call `c`'s operands and constants (an empty group
    /// returns at once). The counts are the group's, so every lane of a pass takes that way or
    /// none does. Ported from `vfrcp/Larp-vfrcp` `39d1f91d` (GPL-3.0-or-later).
    fn empty_group_return(&self, c: u32) -> Option<usize> {
        let Op::Call(_, args) = &self.insts[c as usize].op else { return None };
        let Some(Term::CondBr(V::Inst(k), t, f)) = self.blocks[0].term else { return None };
        let counted = |v: V| matches!(v, V::Const(_)) || args[1..].contains(&v);
        if !matches!(self.insts[k as usize].op, Op::Cmp(_, a, b) if counted(a) && counted(b)) {
            return None;
        }
        [t, f].into_iter().find(|&b| {
            b != 0 && self.blocks[b].phis.is_empty() && self.blocks[b].body.is_empty() && matches!(self.blocks[b].term, Some(Term::Ret))
        })
    }

    /// [`Self::mesh_loop`]: the instructions of the entry block the output counts call `c` is
    /// made of, which stay before the loop with it. Empty for constant counts (`lower.rs`'s
    /// prologue declares the maxima); computed counts are refused unless every instruction of
    /// their cone can be made once for every pass: arithmetic, a constant table's read, a call
    /// without an effect, or a read with no write of the entry block above it; never a wave
    /// operation, a store or the thread's index. Ported from `vfrcp/Larp-vfrcp` `39d1f91d`
    /// (GPL-3.0-or-later).
    fn counts_made_of(&self, c: u32, flats: &[u32], effects: &[opt::Effect]) -> Result<Vec<u32>, &'static str> {
        let entry = &self.blocks[0].body;
        let at = |i: u32| entry.iter().position(|&x| x == i);
        let first_write = entry
            .iter()
            .position(|&i| match &self.insts[i as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => effects[*f as usize] == opt::Effect::Writes,
                _ => false,
            })
            .unwrap_or(usize::MAX);
        let constant_table = |mut p: V| {
            for _ in 0..16 {
                match p {
                    V::Global(g) => return self.globals[g as usize].init.is_some(),
                    V::Inst(i) => match &self.insts[i as usize].op {
                        Op::Gep(_, base, _) => p = *base,
                        _ => return false,
                    },
                    _ => return false,
                }
            }
            false
        };
        let mut cone = Vec::new();
        let mut work = Vec::new();
        for_each_operand(&self.insts[c as usize].op, |v| work.push(v));
        while let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if cone.contains(&i) {
                continue;
            }
            if flats.contains(&i) {
                return Err("output counts made of the thread's index");
            }
            let pos = at(i).ok_or("output counts made outside the entry block")?;
            let once = match &self.insts[i as usize].op {
                Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
                Op::Load(p) => constant_table(*p),
                Op::Call(f, _) => match effects[*f as usize] {
                    opt::Effect::Pure => true,
                    opt::Effect::Reads => pos < first_write,
                    opt::Effect::Lanes | opt::Effect::Writes => false,
                },
                Op::Phi(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
            };
            if !once {
                return Err("output counts made of what is not made once before the loop");
            }
            cone.push(i);
            for_each_operand(&self.insts[i as usize].op, |v| work.push(v));
        }
        Ok(cone)
    }

    /// Test-only: runs the module as one lane whose `flattenedThreadIdInGroup` (and
    /// `threadIdInGroup`) is `lane`, over its integer ops and branches, and gives the index
    /// operand of every `emitIndices` (169) and `storeVertexOutput` (171) call it reaches,
    /// in order, as `(opcode, index)`. Other calls give 0; floats are not modelled.
    /// Ported from `vfrcp/Larp-vfrcp` `39d1f91d` (GPL-3.0-or-later).
    #[cfg(test)]
    pub(crate) fn mesh_rows_of_lane(&self, lane: i64) -> Vec<(i64, i64)> {
        let mut vals: HashMap<u32, i64> = HashMap::new();
        let get = |vals: &HashMap<u32, i64>, v: V| match v {
            V::Inst(i) => vals.get(&i).copied().unwrap_or(0),
            _ => self.int_value(v).unwrap_or(0),
        };
        let mut out = Vec::new();
        let (mut b, mut prev) = (0usize, usize::MAX);
        for _ in 0..100_000 {
            let incoming: Vec<(u32, i64)> = self.blocks[b]
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(inc) = &self.insts[p as usize].op else { unreachable!() };
                    let v = inc.iter().find(|(_, from)| *from == prev).map(|&(v, _)| v);
                    (p, v.map_or(0, |v| get(&vals, v)))
                })
                .collect();
            vals.extend(incoming);
            for &i in &self.blocks[b].body {
                let x = match &self.insts[i as usize].op {
                    Op::Bin(op, l, r) => {
                        let (l, r) = (get(&vals, *l) as u32, get(&vals, *r) as u32);
                        i64::from(match op {
                            Bin::Add => l.wrapping_add(r),
                            Bin::Sub => l.wrapping_sub(r),
                            Bin::Mul => l.wrapping_mul(r),
                            Bin::Shl => l.wrapping_shl(r),
                            Bin::LShr => l.wrapping_shr(r),
                            Bin::And => l & r,
                            Bin::Or => l | r,
                            Bin::Xor => l ^ r,
                            _ => 0,
                        })
                    }
                    Op::Cmp(p, l, r) => {
                        let (l, r) = (get(&vals, *l) as u32, get(&vals, *r) as u32);
                        i64::from(match *p {
                            pred::EQ => l == r,
                            pred::NE => l != r,
                            pred::IUGT => l > r,
                            pred::IUGE => l >= r,
                            pred::IULT => l < r,
                            pred::IULE => l <= r,
                            pred::SGT => (l as i32) > (r as i32),
                            pred::SGE => (l as i32) >= (r as i32),
                            pred::SLT => (l as i32) < (r as i32),
                            pred::SLE => (l as i32) <= (r as i32),
                            _ => false,
                        })
                    }
                    Op::Select(c, t, f) => get(&vals, if get(&vals, *c) != 0 { *t } else { *f }),
                    Op::Cast(_, v) => get(&vals, *v),
                    Op::Call(_, args) => match args.first().and_then(|&a| self.int_value(a)) {
                        Some(95 | 96) => lane,
                        Some(code @ 169) => {
                            out.push((code, get(&vals, args[1])));
                            0
                        }
                        Some(code @ 171) => {
                            out.push((code, get(&vals, *args.last().unwrap())));
                            0
                        }
                        _ => 0,
                    },
                    _ => 0,
                };
                vals.insert(i, x);
            }
            prev = b;
            b = match self.blocks[b].term {
                Some(Term::Br(t)) => t,
                Some(Term::CondBr(c, t, f)) => {
                    if get(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
                Some(Term::Ret) | None => return out,
            };
        }
        panic!("lane {lane} did not return");
    }

    /// The block whose body holds instruction `v`.
    pub(crate) fn block_of(&self, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        self.blocks.iter().position(|b| b.body.contains(&i))
    }

    /// The first call a reached block makes that writes anything but a stage output (a
    /// buffer or texture store, an atomic, a counter), past the first `allowed` buffer
    /// stores (tests: the harness's tap, a fixture's own store).
    pub(crate) fn writes_past_outputs(&self, allowed: usize) -> Option<&str> {
        const WRITES: &[&str] = &[
            "dx.op.bufferStore",
            "dx.op.rawBufferStore",
            "dx.op.textureStore",
            "dx.op.atomic",
            "dx.op.bufferUpdateCounter",
            "dx.op.writeSamplerFeedback",
        ];
        let reached = self.reached();
        let mut raw = 0;
        for blk in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).map(|(_, b)| b) {
            for &i in &blk.body {
                let Op::Call(f, _) = &self.insts[i as usize].op else { continue };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.rawBufferStore") || name.starts_with("dx.op.bufferStore") {
                    raw += 1;
                    if raw <= allowed {
                        continue;
                    }
                }
                if WRITES.iter().any(|w| name.starts_with(w)) {
                    return Some(name);
                }
            }
        }
        None
    }

    /// The value a variable of each thread holds at the top of block `at`: `init` from the
    /// entry on, and from the end of each block of `defs` the value given with it (the last
    /// of a block's wins). Where paths with different values meet a phi is made; a phi
    /// whose paths all bring one value is that value, and is not kept.
    pub(crate) fn reaching(&mut self, defs: &[(usize, V)], init: V, at: usize) -> V {
        let preds = self.dominator_tree().preds;
        let ty = self.type_of(init);
        let mut end: std::collections::HashMap<usize, V> = defs.iter().copied().collect();
        end.entry(0).or_insert(init);
        let mut start: std::collections::HashMap<usize, V> = std::collections::HashMap::new();
        // (block, its phi, what each edge brings); filled as the walk meets joins.
        let mut phis: Vec<(usize, V, Vec<(V, usize)>)> = Vec::new();
        // The walk, with its own stack: a block's value at its top is asked for once.
        enum Step {
            Start(usize),
            Fill(usize, usize),
        }
        let mut work = vec![Step::Start(at)];
        while let Some(step) = work.pop() {
            match step {
                Step::Start(b) => {
                    if start.contains_key(&b) {
                        continue;
                    }
                    match preds[b].as_slice() {
                        [] => {
                            start.insert(b, init);
                        }
                        [p] => match end.get(p).or_else(|| start.get(p)) {
                            Some(&v) => {
                                start.insert(b, v);
                            }
                            None => {
                                work.push(Step::Start(b));
                                work.push(Step::Start(*p));
                            }
                        },
                        _ => {
                            let phi = self.phi(b, ty);
                            start.insert(b, phi);
                            phis.push((b, phi, Vec::new()));
                            work.push(Step::Fill(b, phis.len() - 1));
                            for &p in &preds[b] {
                                if !end.contains_key(&p) {
                                    work.push(Step::Start(p));
                                }
                            }
                        }
                    }
                }
                Step::Fill(b, n) => {
                    phis[n].2 = preds[b].iter().map(|p| (*end.get(p).or_else(|| start.get(p)).expect("walked"), *p)).collect();
                }
            }
        }
        // A phi that only ever brings one other value is that value.
        let mut same: std::collections::HashMap<V, V> = std::collections::HashMap::new();
        let find = |same: &std::collections::HashMap<V, V>, mut v: V| {
            while let Some(&to) = same.get(&v) {
                v = to;
            }
            v
        };
        loop {
            let mut changed = false;
            for (_, phi, brings) in &phis {
                if same.contains_key(phi) {
                    continue;
                }
                let mut one = None;
                let mut many = false;
                for &(v, _) in brings {
                    let v = find(&same, v);
                    if v == *phi || one == Some(v) {
                        continue;
                    }
                    if one.is_some() {
                        many = true;
                        break;
                    }
                    one = Some(v);
                }
                if let (false, Some(v)) = (many, one) {
                    same.insert(*phi, v);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for (b, phi, brings) in phis {
            let V::Inst(i) = phi else { unreachable!() };
            if same.contains_key(&phi) {
                self.blocks[b].phis.retain(|&p| p != i);
            } else {
                self.set_phi(phi, brings.into_iter().map(|(v, p)| (find(&same, v), p)).collect());
            }
        }
        find(&same, start[&at])
    }

    /// GPU-RECOMPILE-3 route 1 (`LARP_MESH_REPACK=split`): the program as one of the `k` mesh
    /// groups an amplification stage launches for console group `g` (payload `{g, k}`, 8 bytes,
    /// `emit::split_amplification`), on meshlet records split into runs of <=64 vertices /
    /// <=64 primitives with each console record cut into exactly `k` records in order
    /// (`mesh_repack::pad_title`). Every group id the program reads becomes `g * k + j` (`j` the
    /// group id the amplification launch gives), so group `g`'s record `(g mod n)` becomes
    /// records `k (g mod n) + j` of the `k n` records, and its instance `g / n` stays. The caller
    /// declares 64 threads: lanes 64..127 of a console group have nothing to export when its
    /// counts are <=64, and a program with no group memory, no barrier, no thread id but the
    /// flat index and no store but its outputs gives them nothing else to do (each host wave
    /// of 32 keeps its lanes, so wave operations see the same lanes).
    ///
    /// `planted` (tests only) drops `j` (`g * k`): every sub-group reads its group's first run,
    /// a wrong form the device differential must catch.
    /// `taps` (tests only): the raw stores the harness's tap made (`Lower::tap`), the only
    /// writes past the outputs let through.
    /// `wave` (the wave split, `lower::with_split64_wave`): the group id reads (x) become the
    /// payload's g, and the lowering's own reads of component y (its sub-group j) become the
    /// mesh group's id x (j of the K = 2 the amplification stage launched); `planted`: j read
    /// as 0 (both sub-groups run console wave 0).
    pub(crate) fn mesh_split(&mut self, planted: bool, taps: usize, wave: bool) -> Result<(), &'static str> {
        if self.globals.iter().any(|g| g.space == 3) {
            return Err("thread-group shared memory");
        }
        const WRITES: &[&str] = &[
            "dx.op.bufferStore",
            "dx.op.rawBufferStore",
            "dx.op.textureStore",
            "dx.op.atomic",
            "dx.op.bufferUpdateCounter",
            "dx.op.writeSamplerFeedback",
        ];
        let reached = self.reached();
        let mut groups = Vec::new();
        let mut waves = Vec::new();
        let mut flat = false;
        let mut raw_stores = 0usize;
        for blk in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).map(|(_, b)| b) {
            for &i in blk.phis.iter().chain(&blk.body) {
                match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        // (no group memory: a store is to a private array, which no other lane reads)
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name.starts_with("dx.op.groupId") {
                            match args.get(1).and_then(|&a| self.int_value(a)) {
                                Some(0) => groups.push(i),
                                Some(1) if wave => waves.push(i),
                                _ => return Err("a group id other than x"),
                            }
                        } else if name.starts_with("dx.op.flattenedThreadIdInGroup") {
                            flat = true;
                        } else if name.starts_with("dx.op.threadId") || name.starts_with("dx.op.barrier") {
                            return Err("a thread id other than the flat index, or a barrier");
                        } else if name.starts_with("dx.op.getMeshPayload") {
                            return Err("a payload already read");
                        } else if name.starts_with("dx.op.rawBufferStore") {
                            raw_stores += 1;
                        } else if WRITES.iter().any(|w| name.starts_with(w)) {
                            return Err("a write other than the outputs");
                        }
                    }
                    _ => {}
                }
            }
        }
        if raw_stores > taps {
            return Err("a write other than the outputs");
        }
        if !flat {
            return Err("no flat thread index read");
        }
        if groups.is_empty() && !wave {
            return Err("no group id read: the records are not picked by the group");
        }
        if wave && waves.is_empty() {
            return Err("the wave split: no wave index read");
        }
        // The payload, read at the top of the entry block: g * k + j.
        let i32t = self.int(32);
        let payload_ty = self.named_struct("struct.LarpSplit", vec![i32t, i32t]);
        let payload_ptr = self.ptr(payload_ty);
        let get_ty = self.func_ty(payload_ptr, vec![i32t]);
        let get = self.function("dx.op.getMeshPayload.struct.LarpSplit", get_ty, Some(Attr::NoUnwind), false);
        let Op::Call(group_fn, mut group_args) = self.insts[groups.first().or(waves.first()).copied().unwrap() as usize].op.clone() else { unreachable!() };
        // (the mesh group's own id x: j)
        group_args[1] = self.i32(0);
        let first = self.insts.len() as u32;
        let code = self.i32(170);
        let p = self.call(0, get, vec![code]);
        let zero = self.i32(0);
        let one = self.i32(1);
        let i32p = self.ptr(i32t);
        let gp = self.push(0, i32p, Op::Gep(payload_ty, p, vec![zero, zero]));
        let kp = self.push(0, i32p, Op::Gep(payload_ty, p, vec![zero, one]));
        let g = self.load(0, gp);
        let k = self.load(0, kp);
        let j = self.push(0, i32t, Op::Call(group_fn, group_args));
        let (group, sub) = if wave {
            (g, if planted { zero } else { j })
        } else {
            let base = self.bin(0, Bin::Mul, g, k);
            (if planted { base } else { self.bin(0, Bin::Add, base, j) }, j)
        };
        let made: Vec<u32> = (first..self.insts.len() as u32).collect();
        // to the top of the entry block, before anything reads a group id
        self.blocks[0].body.retain(|i| !made.contains(i));
        let rest = std::mem::take(&mut self.blocks[0].body);
        self.blocks[0].body = made.clone();
        self.blocks[0].body.extend(rest);
        let olds: Vec<V> = groups.iter().map(|&i| V::Inst(i)).collect();
        let wave_olds: Vec<V> = waves.iter().map(|&i| V::Inst(i)).collect();
        for i in 0..self.insts.len() as u32 {
            if !made.contains(&i) {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    if olds.contains(v) {
                        *v = group;
                    } else if wave_olds.contains(v) {
                        *v = sub;
                    }
                });
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|i| !groups.contains(i) && !waves.contains(i));
        }
        Ok(())
    }

    /// The blocks block `b` branches to.
    fn successors(&self, b: usize) -> Succs {
        successors(self.blocks[b].term)
    }

    /// `LARP_JOIN_EDGES` (on by default on Windows, `super::join_edges`): a block with no phi
    /// and no instruction that only jumps on (the lowering gives every forward edge into a
    /// join a block of its own, for what it computes on that edge, and most stay empty) is
    /// left out: the block before it goes straight on and the target's phis name that block.
    /// A loop whose exits all lead to one join then has one exit block, as DXC's code has, not
    /// one empty block per exit, which the AMD compiler joined behind per-lane flags. Not
    /// where the block before already reaches the target (its two sides would be one block
    /// with two values), nor for the entry. Exact: no instruction moves. A block left out
    /// keeps no way in, so [`Self::write`] (blocks reached from the entry) leaves it out.
    /// Ported from cool_fox 1e316adbe.
    pub fn skip_empty_edges(&mut self) {
        let n = self.blocks.len();
        let reached = {
            let mut seen = vec![false; n];
            let mut stack = Vec::new();
            if n > 0 {
                seen[0] = true;
                stack.push(0usize);
            }
            while let Some(b) = stack.pop() {
                for &s in self.successors(b).iter() {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            seen
        };
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in self.successors(b).iter() {
                preds[s].push(b);
            }
        }
        // (tests: the planted wrong form swaps the sides of the first conditional branch changed)
        let mut plant = super::loop_plant() & super::PLANT_JOIN_EDGES != 0;
        for t in 1..n {
            if !reached[t] || !self.blocks[t].phis.is_empty() || !self.blocks[t].body.is_empty() {
                continue;
            }
            let Some(Term::Br(target)) = self.blocks[t].term else {
                continue;
            };
            let [p] = preds[t][..] else { continue };
            if target == t || p == t || self.successors(p).contains(&target) {
                continue;
            }
            let to = |x: usize| if x == t { target } else { x };
            self.blocks[p].term = match self.blocks[p].term {
                Some(Term::Br(x)) => Some(Term::Br(to(x))),
                Some(Term::CondBr(c, x, y)) if std::mem::take(&mut plant) => Some(Term::CondBr(c, to(y), to(x))),
                Some(Term::CondBr(c, x, y)) => Some(Term::CondBr(c, to(x), to(y))),
                other => other,
            };
            for &id in &self.blocks[target].phis {
                if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                    for (_, from) in incoming.iter_mut() {
                        if *from == t {
                            *from = p;
                        }
                    }
                }
            }
            // (no way in: not written)
            preds[t].clear();
            if let Some(k) = preds[target].iter().position(|&q| q == t) {
                preds[target][k] = p;
            }
            self.blocks[t].term = Some(Term::Ret);
        }
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges. Its legacy structurizer, in older vkd3d-proton builds, got
    /// loops leaving both to a return and to the code after them wrong, and
    /// the NVIDIA Linux driver crashed compiling what it made of them; the
    /// module is not reshaped for those builds.
    pub fn single_latches(&mut self) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if split {
            let analysis = self.analyze();
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        } else {
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        }
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    pub fn write(&self) -> Vec<u8> {
        let est_words = self
            .insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256);
        let mut w = Writer::with_capacity(est_words);
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        w.record_bytes(3, &[], self.data_layout());
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        // (`LARP_FMA_PRECISE` alone: the kind of the mark, after LLVM's own.)
        .chain(self.precise_fmad.map(|_| "dx.precise"))
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        // (`LARP_FAST_FP` alone: `None` writes what it always did.)
        let strict = self.fast_fp.then(|| self.strict_fp_insts());
        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // (`LARP_FMA_PRECISE` alone: the place of each `FMad` among the function's
        // instructions, terminators and those without a value counted.)
        let (mut place, mut marked) = (0u64, Vec::new());
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                if self.precise_fmad.is_some() && self.is_fmad(i) {
                    marked.push(place);
                }
                place += 1;
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) if strict.as_ref().is_some_and(|s| self.fast_bin(i, s)) => {
                        // `fast` (LLVM 3.7: unsafe algebra, no NaNs, no infinities, no signed
                        // zeros, reciprocals): `LARP_FAST_FP` alone.
                        w.record(2, &[rel(*a), rel(*b), *op as u64, 0x1f]);
                    }
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
            place += 1;
        }
        if let Some(md) = self.precise_fmad
            && !marked.is_empty()
        {
            // METADATA_ATTACHMENT: [instruction, kind, node] for each marked call.
            w.enter(METADATA_ATTACHMENT_BLOCK, 3);
            for at in marked {
                w.record(11, &[at, PRECISE_KIND, u64::from(md.0)]);
            }
            w.exit();
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const METADATA_ATTACHMENT_BLOCK: u64 = 16;
/// The id `dx.precise` has in the kinds table (after LLVM 3.7's fourteen).
const PRECISE_KIND: u64 = 14;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
/// Whether `LARP_BITCODE_BYTES` is on (read once; [`Writer::finish`]).
fn bitcode_bytes() -> bool {
    #[cfg(test)]
    if let Some(on) = BITCODE_BYTES_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_BITCODE_BYTES").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    static BITCODE_BYTES_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_BITCODE_BYTES` gives the bytes the word loop gives, at every length around the 4 KiB
/// pieces. Must fail: a planted big-endian word would differ.
#[cfg(test)]
#[test]
fn bitcode_bytes_finish_is_the_word_loop() {
    for n in [0usize, 1, 3, 1023, 1024, 1025, 4096 + 7] {
        let words: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0xdead_beef).collect();
        let make = || Writer { words: words.clone(), ..Writer::default() };
        BITCODE_BYTES_TEST.set(Some(false));
        let old = make().finish();
        BITCODE_BYTES_TEST.set(Some(true));
        let new = make().finish();
        BITCODE_BYTES_TEST.set(None);
        assert_eq!(old, new, "{n} words");
        if n > 0 {
            let planted: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
            assert_ne!(planted, new);
        }
    }
}

#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width <= 32 && (width == 64 || v >> width == 0));
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        // `LARP_BITCODE_BYTES` (launch, default off; port of larpcity #4316, vfrcp's fork, which
        // writes the bytes directly): the words go out in one copy of their little-endian bytes,
        // not one at a time. The same bytes (the host is little-endian; checked at compile time).
        if bitcode_bytes() {
            const _: () = assert!(cfg!(target_endian = "little"));
            let mut out = vec![0u8; self.words.len() * 4];
            for (o, w) in out.chunks_exact_mut(4 * 1024).zip(self.words.chunks(1024)) {
                // (Per 4 KiB: the compiler turns each into one copy.)
                for (b, w) in o.chunks_exact_mut(4).zip(w) {
                    b.copy_from_slice(&w.to_le_bytes());
                }
            }
            let tail = self.words.len() / 1024 * 1024;
            for (i, w) in self.words[tail..].iter().enumerate() {
                out[(tail + i) * 4..(tail + i) * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            return out;
        }
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod ticket_sim {
    //! WAVE-TICKET's model host (`lower::ticket_base`): runs the main function of a module for
    //! one thread group, one host wave at a time from one group barrier to the next (in an
    //! order given per round), the lanes of a wave in step: where some lanes branch one way and
    //! some the other, the first way's lanes run, then the other's, and they go on together
    //! from the branch's immediate post-dominator. Group memory (LDS) is the only memory and
    //! holds [`GARBAGE`] until stored to. What it models of the instructions is what the
    //! ticket emits; anything else is an error.
    use super::*;
    use std::collections::HashMap;

    /// What a dword of group memory holds before anything stored to it.
    pub(crate) const GARBAGE: u32 = 0xDEAD_BEEF;

    /// One host wave of 32 lanes: the group's flat thread index each lane runs (`None`: no
    /// thread, an inactive lane).
    pub(crate) type Wave = [Option<u32>; 32];

    type Vals = HashMap<u32, [Option<[u32; 4]>; 32]>;

    enum Flow {
        /// Waits at a group barrier; goes on from (block, instruction).
        Barrier(usize, usize),
        /// Came to the block it was to stop at.
        Reached,
        Ret,
    }

    struct WaveState {
        lanes: Wave,
        vals: Vals,
        /// Each lane's way into the block it is in.
        prev: [usize; 32],
        /// Where it waits (block, instruction); `None` once returned.
        at: Option<(usize, usize)>,
    }

    struct Run<'a> {
        m: &'a Module,
        ipdom: Vec<usize>,
        lds: HashMap<u32, u32>,
    }

    fn lanes_of(mask: u32) -> impl Iterator<Item = usize> {
        (0..32).filter(move |l| mask >> l & 1 != 0)
    }

    /// Immediate post-dominators of the main function's blocks (`usize::MAX`: the exit).
    fn ipdoms(m: &Module) -> Vec<usize> {
        let n = m.blocks.len();
        let exit = n;
        let succ = |b: usize| -> Vec<usize> {
            let s = successors(m.blocks[b].term);
            if s.len == 0 { vec![exit] } else { s.to[..s.len].to_vec() }
        };
        // pdom[b]: the blocks (and the exit) on every way from b to the exit
        let mut pdom: Vec<Vec<bool>> = vec![vec![true; n + 1]; n + 1];
        pdom[exit] = vec![false; n + 1];
        pdom[exit][exit] = true;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                let mut set = vec![true; n + 1];
                for s in succ(b) {
                    for (x, v) in set.iter_mut().enumerate() {
                        *v &= pdom[s][x];
                    }
                }
                set[b] = true;
                if set != pdom[b] {
                    pdom[b] = set;
                    changed = true;
                }
            }
        }
        (0..n)
            .map(|b| {
                // the strict post-dominator nearest b: the one with the most post-dominators
                (0..n)
                    .filter(|&x| x != b && pdom[b][x])
                    .max_by_key(|&x| pdom[x].iter().filter(|&&v| v).count())
                    .unwrap_or(usize::MAX)
            })
            .collect()
    }

    impl Run<'_> {
        fn get(&self, w: &WaveState, v: V, lane: usize) -> Result<[u32; 4], String> {
            match v {
                V::Const(_) => Ok([self.m.int_k(v).map_or(0, |(_, x)| x as u32), 0, 0, 0]),
                V::Global(_) => Ok([0; 4]),
                V::Inst(i) => w
                    .vals
                    .get(&i)
                    .and_then(|l| l[lane])
                    .ok_or_else(|| format!("lane {lane} reads instruction {i} before it is set")),
                V::Func(_) => Err("a function as a value".into()),
            }
        }

        fn is_barrier(&self, inst: u32) -> bool {
            matches!(&self.m.insts[inst as usize].op, Op::Call(f, _) if self.m.funcs[*f as usize].name.starts_with("dx.op.barrier"))
        }

        fn step(&mut self, w: &mut WaveState, inst: u32, mask: u32) -> Result<(), String> {
            let op = self.m.insts[inst as usize].op.clone();
            let first = mask.trailing_zeros() as usize;
            let mut out: [Option<[u32; 4]>; 32] = w.vals.get(&inst).copied().unwrap_or([None; 32]);
            let scalar = |x: u32| Some([x, 0, 0, 0]);
            match op {
                Op::Call(f, args) => {
                    let code = args.first().and_then(|&a| self.m.int_value(a));
                    for l in lanes_of(mask) {
                        out[l] = match code {
                            Some(96) => scalar(w.lanes[l].ok_or("an inactive lane runs")?),
                            Some(111) => scalar(l as u32),
                            Some(110) => scalar(u32::from(l == first)),
                            Some(118) => scalar(self.get(w, args[1], first)?[0]),
                            // a sample: four words of its place alone
                            Some(62) => {
                                let at = self.get(w, args[1], l)?[0];
                                Some([1, 2, 3, 4].map(|k| at.wrapping_mul(0x9E37_79B9).rotate_left(k) ^ k))
                            }
                            Some(116) => {
                                let mut bits = 0u32;
                                for k in lanes_of(mask) {
                                    if self.get(w, args[1], k)?[0] != 0 {
                                        bits |= 1 << k;
                                    }
                                }
                                Some([bits, 0, 0, 0])
                            }
                            _ => return Err(format!("{} is not modelled", self.m.funcs[f as usize].name)),
                        };
                    }
                }
                Op::Bin(b, x, y) => {
                    for l in lanes_of(mask) {
                        let (x, y) = (self.get(w, x, l)?[0], self.get(w, y, l)?[0]);
                        out[l] = scalar(match b {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x.checked_div(y).ok_or("a division by zero")?,
                            Bin::URem => x.checked_rem(y).ok_or("a division by zero")?,
                            Bin::Shl => x << (y & 31),
                            Bin::LShr => x >> (y & 31),
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            other => return Err(format!("{other:?} is not modelled")),
                        });
                    }
                }
                Op::Cmp(p, x, y) => {
                    for l in lanes_of(mask) {
                        let (x, y) = (self.get(w, x, l)?[0], self.get(w, y, l)?[0]);
                        out[l] = scalar(u32::from(match p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            other => return Err(format!("compare {other} is not modelled")),
                        }));
                    }
                }
                Op::Select(c, t, f) => {
                    for l in lanes_of(mask) {
                        let c = self.get(w, c, l)?[0];
                        out[l] = Some(self.get(w, if c != 0 { t } else { f }, l)?);
                    }
                }
                Op::Extract(agg, k) => {
                    for l in lanes_of(mask) {
                        out[l] = scalar(self.get(w, agg, l)?[k as usize]);
                    }
                }
                Op::Cast(Cast::ZExt | Cast::Trunc | Cast::Bitcast, v) => {
                    for l in lanes_of(mask) {
                        out[l] = Some(self.get(w, v, l)?);
                    }
                }
                // a pointer is the dword's index (one array of group memory)
                Op::Gep(_, _, idx) => {
                    for l in lanes_of(mask) {
                        out[l] = scalar(self.get(w, *idx.last().ok_or("an address with no index")?, l)?[0]);
                    }
                }
                Op::Load(p) => {
                    for l in lanes_of(mask) {
                        let at = self.get(w, p, l)?[0];
                        out[l] = scalar(self.lds.get(&at).copied().unwrap_or(GARBAGE));
                    }
                }
                Op::Store(p, v) => {
                    for l in lanes_of(mask) {
                        let (at, v) = (self.get(w, p, l)?[0], self.get(w, v, l)?[0]);
                        self.lds.insert(at, v);
                    }
                    return Ok(());
                }
                Op::AtomicRmw(Rmw::Add, p, v) => {
                    for l in lanes_of(mask) {
                        let (at, v) = (self.get(w, p, l)?[0], self.get(w, v, l)?[0]);
                        let old = self.lds.get(&at).copied().unwrap_or(GARBAGE);
                        self.lds.insert(at, old.wrapping_add(v));
                        out[l] = scalar(old);
                    }
                }
                other => return Err(format!("{other:?} is not modelled")),
            }
            w.vals.insert(inst, out);
            Ok(())
        }

        /// Runs the lanes `mask` of wave `w` from instruction `i` of block `b`, until `stop`
        /// (entered), a barrier (only with every lane together: `depth` 0) or the return.
        fn exec(&mut self, w: &mut WaveState, mut b: usize, mut i: usize, mask: u32, stop: Option<usize>, depth: usize) -> Result<Flow, String> {
            loop {
                if i == 0 {
                    if Some(b) == stop {
                        return Ok(Flow::Reached);
                    }
                    for &phi in &self.m.blocks[b].phis.clone() {
                        let Op::Phi(inc) = self.m.insts[phi as usize].op.clone() else { unreachable!() };
                        let mut out = w.vals.get(&phi).copied().unwrap_or([None; 32]);
                        for l in lanes_of(mask) {
                            let &(v, _) = inc.iter().find(|x| x.1 == w.prev[l]).ok_or_else(|| format!("a join in block {b} with no value from block {}", w.prev[l]))?;
                            out[l] = Some(self.get(w, v, l)?);
                        }
                        w.vals.insert(phi, out);
                    }
                }
                let body = self.m.blocks[b].body.clone();
                while i < body.len() {
                    let inst = body[i];
                    i += 1;
                    if self.is_barrier(inst) {
                        if depth > 0 {
                            return Err(format!("a group barrier in block {b}, where the lanes of a wave are apart"));
                        }
                        return Ok(Flow::Barrier(b, i));
                    }
                    self.step(w, inst, mask)?;
                }
                for l in lanes_of(mask) {
                    w.prev[l] = b;
                }
                match self.m.blocks[b].term {
                    Some(Term::Ret) if depth == 0 => return Ok(Flow::Ret),
                    Some(Term::Ret) | None => return Err(format!("block {b} ends where the lanes of a wave are apart")),
                    Some(Term::Br(t)) => b = t,
                    Some(Term::CondBr(c, t, f)) => {
                        let mut taken = 0u32;
                        for l in lanes_of(mask) {
                            if self.get(w, c, l)?[0] != 0 {
                                taken |= 1 << l;
                            }
                        }
                        let other = mask & !taken;
                        if other == 0 {
                            b = t;
                        } else if taken == 0 {
                            b = f;
                        } else {
                            let j = self.ipdom[b];
                            if j == usize::MAX {
                                return Err(format!("the ways of block {b}'s branch never meet"));
                            }
                            for (to, m) in [(t, taken), (f, other)] {
                                if !matches!(self.exec(w, to, 0, m, Some(j), depth + 1)?, Flow::Reached) {
                                    return Err(format!("the ways of block {b}'s branch do not meet at block {j}"));
                                }
                            }
                            b = j;
                        }
                    }
                }
                i = 0;
            }
        }
    }

    /// Runs the main function of `m` for one thread group on the host waves `waves`: each
    /// round runs every wave not yet returned, in the order `orders[round % orders.len()]`,
    /// until it waits at a group barrier or returns; every wave must wait at the same barrier
    /// as the others or all must return. The value of `watch` in each lane: (flat thread
    /// index, value), in wave and lane order.
    pub(crate) fn run(m: &Module, waves: &[Wave], orders: &[Vec<usize>], watch: V) -> Result<Vec<(u32, u32)>, String> {
        let mut run = Run { m, ipdom: ipdoms(m), lds: HashMap::new() };
        let mut states: Vec<WaveState> =
            waves.iter().map(|&lanes| WaveState { lanes, vals: HashMap::new(), prev: [usize::MAX; 32], at: Some((0, 0)) }).collect();
        for round in 0..1000 {
            if states.iter().all(|s| s.at.is_none()) {
                let V::Inst(watch) = watch else { return Err("the value watched is no instruction".into()) };
                let mut out = Vec::new();
                for s in &states {
                    for l in 0..32 {
                        if let Some(flat) = s.lanes[l] {
                            let v = s.vals.get(&watch).and_then(|v| v[l]).ok_or("a lane never set the value watched")?;
                            out.push((flat, v[0]));
                        }
                    }
                }
                return Ok(out);
            }
            let order = &orders[round % orders.len()];
            let (mut waiting, mut ended) = (Vec::new(), false);
            for &k in order {
                let s = &mut states[k];
                let Some((b, i)) = s.at else { continue };
                let mask = (0..32).filter(|&l| s.lanes[l].is_some()).fold(0u32, |m, l| m | 1 << l);
                match run.exec(s, b, i, mask, None, 0)? {
                    Flow::Barrier(b, i) => {
                        s.at = Some((b, i));
                        waiting.push((b, i));
                    }
                    Flow::Ret => {
                        s.at = None;
                        ended = true;
                    }
                    Flow::Reached => unreachable!(),
                }
            }
            waiting.sort_unstable();
            waiting.dedup();
            if waiting.len() > 1 || !waiting.is_empty() && ended {
                return Err(format!("a missed rendezvous: waves wait at {waiting:?}{}", if ended { " while others returned" } else { "" }));
            }
        }
        Err("the group did not finish".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Module::reaching`] (`LARP_MESH_PASSES`): a loop whose body sets the variable on one
    /// of two paths. The value at the loop's end is a join of the set value and what the
    /// pass began with, which is a join of the start value and the last pass's; with no
    /// setter it is the start value and with a setter every path passes it is that value,
    /// and neither keeps a phi (the must-fail twins: a phi left there would be idle code).
    #[test]
    fn reaching_value_joins_where_paths_differ_and_keeps_no_idle_phi() {
        // 0 entry -> 1 header -> (2 sets | 3) -> 4 join -> 5 latch -> (1 | 6 exit)
        let graph = || {
            let mut m = Module::default();
            for _ in 0..7 {
                m.new_block();
            }
            let (a, b) = (m.i32(1), m.i32(2));
            let c = m.cmp(0, pred::IULT, a, b);
            m.terminate(0, Term::Br(1));
            m.terminate(1, Term::CondBr(c, 2, 3));
            m.terminate(2, Term::Br(4));
            m.terminate(3, Term::Br(4));
            m.terminate(4, Term::Br(5));
            m.terminate(5, Term::CondBr(c, 1, 6));
            m.terminate(6, Term::Ret);
            let (init, set) = (m.i32(u32::MAX), m.i32(70));
            (m, init, set)
        };
        let phis = |m: &Module| -> Vec<usize> { m.blocks.iter().map(|b| b.phis.len()).collect() };
        let (mut m, init, set) = graph();
        let at_end = m.reaching(&[(2, set)], init, 5);
        assert_eq!(phis(&m), [0, 1, 0, 0, 1, 0, 0], "one join at the header and one where the paths meet");
        let (V::Inst(join), header) = (at_end, V::Inst(m.blocks[1].phis[0])) else { panic!("not the join: {at_end:?}") };
        assert_eq!(m.blocks[4].phis, [join]);
        let brings = |m: &Module, v: V| {
            let V::Inst(i) = v else { unreachable!() };
            let Op::Phi(inc) = &m.insts[i as usize].op else { panic!("not a phi") };
            let mut inc = inc.clone();
            inc.sort_by_key(|x| x.1);
            inc
        };
        assert_eq!(brings(&m, at_end), [(set, 2), (header, 3)]);
        assert_eq!(brings(&m, header), [(init, 0), (at_end, 5)]);
        // No setter: the start value, and no phi.
        let (mut m, init, _) = graph();
        assert_eq!(m.reaching(&[], init, 5), init);
        assert_eq!(phis(&m), [0; 7], "a phi kept for one value");
        // Set where every path passes: that value, and no phi.
        let (mut m, init, set) = graph();
        assert_eq!(m.reaching(&[(1, set)], init, 5), set);
        assert_eq!(phis(&m), [0; 7], "a phi kept for one value");
        // The last setter of a block wins.
        let (mut m, init, set) = graph();
        let other = m.i32(3);
        assert_eq!(m.reaching(&[(4, other), (4, set)], init, 5), set);
    }

    /// `LARP_MESH_LOOP` (`Module::mesh_loop`) on computed counts: the counts call and what it
    /// is made of stay before the loop, and a wave operation beside the entry's return of an
    /// empty group is looped. Refused: counts made of the thread's index, and a wave operation
    /// beside a return some lanes take. Ported from `vfrcp/Larp-vfrcp` `39d1f91d`
    /// (GPL-3.0-or-later).
    #[test]
    fn mesh_loop_keeps_computed_counts_before_the_loop() {
        let build = |per_lane_return: bool, of_thread: bool| {
            let mut m = Module::default();
            let (i32t, void) = (m.int(32), m.void());
            let sig = |m: &mut Module, ret: Ty, n: usize| {
                let t = m.func_ty(ret, vec![i32t; n]);
                m.ptr(t);
                t
            };
            let (s1, s2, s3, s5) = (sig(&mut m, i32t, 1), sig(&mut m, i32t, 2), sig(&mut m, void, 3), sig(&mut m, void, 5));
            let flat = m.function("dx.op.flattenedThreadIdInGroup.i32", s1, Some(Attr::ReadNone), false);
            let first = m.function("dx.op.waveReadLaneFirst.i32", s2, Some(Attr::NoUnwind), false);
            let counts = m.function("dx.op.setMeshOutputCounts", s3, Some(Attr::NoUnwind), false);
            let emit = m.function("dx.op.emitIndices", s5, Some(Attr::NoUnwind), false);
            let e = m.new_block();
            let (k0, k40, k64, k96, k118, k168, k169) = (m.i32(0), m.i32(40), m.i32(64), m.i32(96), m.i32(118), m.i32(168), m.i32(169));
            let t = m.call(e, flat, vec![k96]);
            let n = m.bin(e, Bin::Add, if of_thread { t } else { k40 }, k0);
            let c = m.call(e, counts, vec![k168, n, n]);
            let empty = m.cmp(e, pred::EQ, n, k0);
            let (done, body) = (m.new_block(), m.new_block());
            m.terminate(e, Term::CondBr(empty, done, body));
            m.terminate(done, Term::Ret);
            let w = m.call(body, first, vec![k118, t]);
            m.call(body, emit, vec![k169, w, k0, k0, k0]);
            if per_lane_return {
                let (early, rest) = (m.new_block(), m.new_block());
                let low = m.cmp(body, pred::IULT, t, k64);
                m.terminate(body, Term::CondBr(low, early, rest));
                m.terminate(early, Term::Ret);
                m.terminate(rest, Term::Ret);
            } else {
                m.terminate(body, Term::Ret);
            }
            (m, c, n)
        };
        let (mut m, c, n) = build(false, false);
        let made = m.mesh_loop(4, false).expect("looped");
        let (V::Inst(c), V::Inst(n)) = (c, n) else { unreachable!() };
        assert_eq!(m.blocks[0].body, vec![n, c], "the counts and what they are made of before the loop");
        assert!(matches!(m.blocks[0].term, Some(Term::Br(h)) if h == made.header));
        assert!(!m.blocks[made.header].body.contains(&c));
        assert_eq!(build(true, false).0.mesh_loop(4, false).err(), Some("a wave operation in a program that returns early"));
        assert_eq!(build(false, true).0.mesh_loop(4, false).err(), Some("output counts made of the thread's index"));
    }

    /// `Module::mesh_loop` as a lane runs it ([`Module::mesh_rows_of_lane`]): the 32 lanes of
    /// the looped program write each of the group's 128 primitives once, as the group's
    /// 128 threads did; the planted form (from the second pass on) misses the first 32.
    /// Ported from `vfrcp/Larp-vfrcp` `39d1f91d` (GPL-3.0-or-later).
    #[test]
    fn mesh_loop_runs_every_thread_of_the_group_once() {
        let build = || {
            let mut m = Module::default();
            let (i32t, void) = (m.int(32), m.void());
            let s1 = m.func_ty(i32t, vec![i32t]);
            m.ptr(s1);
            let s3 = m.func_ty(void, vec![i32t; 3]);
            m.ptr(s3);
            let s5 = m.func_ty(void, vec![i32t; 5]);
            m.ptr(s5);
            let flat = m.function("dx.op.flattenedThreadIdInGroup.i32", s1, Some(Attr::ReadNone), false);
            let counts = m.function("dx.op.setMeshOutputCounts", s3, Some(Attr::NoUnwind), false);
            let emit = m.function("dx.op.emitIndices", s5, Some(Attr::NoUnwind), false);
            let e = m.new_block();
            let (k0, k96, k128, k168, k169) = (m.i32(0), m.i32(96), m.i32(128), m.i32(168), m.i32(169));
            m.call(e, counts, vec![k168, k128, k128]);
            let t = m.call(e, flat, vec![k96]);
            m.call(e, emit, vec![k169, t, k0, k0, k0]);
            m.terminate(e, Term::Ret);
            m
        };
        let rows = |m: &Module| {
            let mut rows: Vec<i64> = (0..32).flat_map(|lane| m.mesh_rows_of_lane(lane)).map(|(_, row)| row).collect();
            rows.sort_unstable();
            rows
        };
        let whole = build();
        assert_eq!(rows(&whole), (0..32).collect::<Vec<_>>(), "unlooped, lanes 0 to 31 are threads 0 to 31");
        let mut looped = build();
        looped.mesh_loop(4, false).expect("looped");
        assert_eq!(rows(&looped), (0..128).collect::<Vec<_>>(), "looped: each thread of the group once");
        let mut planted = build();
        planted.mesh_loop(4, true).expect("looped");
        assert_eq!(rows(&planted), (32..128).collect::<Vec<_>>(), "must fail: the planted form misses the first pass");
    }

    #[test]
    fn writer_record_bytes_and_finish_match_reference() {
        let payloads: &[(&[u64], &[u8])] = &[
            (&[], b""),
            (&[], b"dxil-ms-dx"),
            (&[0], b"dbg"),
            (&[42, 999], b"dx.op.rawBufferLoad.i32"),
            (
                &[],
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        ];
        for &(prefix, bytes) in payloads {
            let mut w_new = Writer::with_capacity(16);
            w_new.enter(MODULE_BLOCK, 3);
            w_new.record_bytes(6, prefix, bytes);
            w_new.exit();
            let got = w_new.finish();

            let mut w_ref = Writer::default();
            w_ref.enter(MODULE_BLOCK, 3);
            let mut ops = prefix.to_vec();
            ops.extend(bytes.iter().map(|&b| u64::from(b)));
            w_ref.record(6, &ops);
            w_ref.exit();
            w_ref.align();
            let expected: Vec<u8> = w_ref.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn primitive_type_cache_preserves_insertion_order_and_single_latches() {
        let mut m = Module::default();
        let f = m.float();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        assert_eq!(m.types, vec![TypeDef::Float, TypeDef::Int(32), TypeDef::Int(1), TypeDef::Int(8), TypeDef::Void]);
        assert_eq!(m.float(), f);
        assert_eq!(m.int(32), i32t);
        assert_eq!(m.int(1), i1t);
        assert_eq!(m.int(8), i8t);
        assert_eq!(m.void(), void);

        // Nested loop with shared latch (triggers split_shared_latches + unify_latches).
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let entry = m.new_block();
        let outer = m.new_block();
        let inner = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let zero = m.i32(0);
        let one = m.i32(1);
        let p_outer = m.phi(outer, i32t);
        let p_inner = m.phi(inner, i32t);
        let next = m.bin(latch, Bin::Add, p_inner, one);
        let c1 = m.cmp(latch, pred::IULT, next, one);
        let c2 = m.cmp(outer, pred::EQ, p_outer, zero);
        m.terminate(entry, Term::Br(outer));
        m.terminate(outer, Term::CondBr(c2, inner, exit));
        m.terminate(inner, Term::Br(latch));
        m.terminate(latch, Term::CondBr(c1, inner, outer));
        m.terminate(exit, Term::Ret);
        m.set_phi(p_outer, vec![(zero, entry), (next, latch)]);
        m.set_phi(p_inner, vec![(p_outer, outer), (next, latch)]);

        m.single_latches();
        let bytes = m.write();
        assert!(bytes.starts_with(b"BC\xC0\xDE"));
    }
}

#[cfg(test)]
// ca64b8f7 (LARP_JOIN_EDGES): its tests, beside ours (both modules were named `tests`).
mod edge_tests {
    use super::*;

    #[test]
    fn empty_edge_blocks_are_left_out() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let (b0, e1, b2, e2, j, e3, k) = (
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
        );
        let (zero, one) = (m.i32(0), m.i32(1));
        let c = m.cmp(b0, pred::EQ, zero, one);
        m.terminate(b0, Term::CondBr(c, e1, b2));
        m.terminate(e1, Term::Br(j));
        let x = m.call(b2, f, vec![zero, one]);
        m.terminate(b2, Term::Br(e2));
        m.terminate(e2, Term::Br(j));
        let p = m.phi(j, i32t);
        m.set_phi(p, vec![(zero, e1), (x, e2)]);
        // j also reaches k directly: its edge block on the other side stays
        m.terminate(j, Term::CondBr(c, e3, k));
        m.terminate(e3, Term::Br(k));
        let q = m.phi(k, i32t);
        m.set_phi(q, vec![(p, e3), (one, j)]);
        let _ = m.call(k, f, vec![q, p]);
        m.terminate(k, Term::Ret);
        m.skip_empty_edges();
        assert!(matches!(m.blocks[b0].term, Some(Term::CondBr(_, t, f)) if t == j && f == b2));
        assert!(matches!(m.blocks[b2].term, Some(Term::Br(t)) if t == j));
        let V::Inst(pi) = p else { unreachable!() };
        let Op::Phi(inc) = &m.insts[pi as usize].op else { panic!() };
        assert_eq!(inc.iter().map(|&(_, b)| b).collect::<Vec<_>>(), [b0, b2]);
        assert!(matches!(m.blocks[j].term, Some(Term::CondBr(_, t, f)) if t == e3 && f == k));
        assert!(matches!(m.blocks[e3].term, Some(Term::Br(t)) if t == k));
        let _ = m.write();
    }
}
