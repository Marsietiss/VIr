//! The machine: registers, memory, waves and their order.

use std::collections::{BTreeSet, HashMap};

use super::formats::{Format, Kind};
use super::num;
use crate::gfx10::{self, Encoding, Fields, Instruction, Operand};

pub(super) const VCC: usize = 106;
pub(super) const M0: usize = 124;
pub(super) const NULL: u8 = 125;
pub(super) const EXEC: usize = 126;
/// The address the program's code is taken to lie at.
pub const CODE: u64 = 0x10_0000_0000;

pub(super) type R<T> = Result<T, String>;

/// Memory by areas: a first address and the bytes from there on. An access outside every
/// area is an error of the test, not a zero.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Memory(pub Vec<(u64, Vec<u8>)>);

impl Memory {
    fn at(&mut self, at: u64, n: usize) -> R<&mut [u8]> {
        self.0
            .iter_mut()
            .find_map(|(base, bytes)| {
                let from = usize::try_from(at.checked_sub(*base)?).ok()?;
                bytes.get_mut(from..from.checked_add(n)?)
            })
            .ok_or_else(|| format!("memory at {at:#x} is in no area"))
    }
    pub fn read(&mut self, at: u64, n: usize) -> R<u32> {
        let mut w = [0; 4];
        w[..n].copy_from_slice(self.at(at, n)?);
        Ok(u32::from_le_bytes(w))
    }
    pub fn write(&mut self, at: u64, n: usize, v: u32) -> R<()> {
        self.at(at, n)?.copy_from_slice(&v.to_le_bytes()[..n]);
        Ok(())
    }
}

/// In which order the waves of a group, and the lanes of one memory instruction, go: what the
/// console leaves open. A result that changes with it is not the program's to promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// Each wave to its next barrier, the first wave and the first lane first.
    Forward,
    /// The last wave first (lanes stay in order).
    Backward,
    /// Waves in turns of 1 to 16 instructions, by this seed.
    Mixed(u64),
}

/// One group of a dispatch.
#[derive(Debug, Clone)]
pub struct Dispatch {
    pub wave64: bool,
    /// VGPRs a wave has; one past them reads v0.
    pub vgprs: u16,
    pub threads: [u32; 3],
    /// `s0`.. at the start: user data, then the group's id where the program asks for it.
    pub sgprs: Vec<u32>,
    /// Thread id components given in v0, v1, v2.
    pub ids: u8,
    pub lds_bytes: u32,
    /// The program record's FLOAT_MODE (the title's is 0xC0 in every program).
    pub float_mode: u8,
    pub order: Order,
    /// Instructions after which the run is given up.
    pub limit: u64,
}

/// What a run gives besides the memory it wrote.
#[derive(Debug, Clone, Default)]
pub struct Run {
    pub lds: Vec<u8>,
    pub steps: u64,
    /// Byte offsets of the instructions that ran with a lane in EXEC, for coverage.
    pub reached: BTreeSet<usize>,
    /// Rules the run leaned on that no document at hand settles, or results only good to a
    /// last place: a program that met one is not proven by equality, nor refuted by a difference.
    pub open: BTreeSet<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Runs,
    Waits,
    Ended,
}

pub(super) struct Wave {
    /// By operand code: 0-105, VCC 106/107, M0 124, EXEC 126/127.
    pub s: [u32; 128],
    pub scc: bool,
    pub v: Vec<[u32; 64]>,
    pub pc: usize,
    /// MODE: round modes in 3:0, denormal modes in 7:4, DX10_CLAMP 8, IEEE 9.
    pub mode: u32,
    pub state: State,
    pub wave64: bool,
}

pub(super) struct Machine<'a> {
    pub wave64: bool,
    pub lanes: usize,
    pub lds: Vec<u8>,
    pub mem: &'a mut Memory,
    pub open: BTreeSet<&'static str>,
}

impl Wave {
    /// The lanes in EXEC. (A 32-lane wave's is the low word; the high one is a register like
    /// any other.)
    pub fn exec(&self) -> u64 {
        self.lane_mask(EXEC)
    }
    pub fn lane_mask(&self, at: usize) -> u64 {
        if self.wave64 { self.pair(at) } else { self.s[at].into() }
    }
    pub fn pair(&self, at: usize) -> u64 {
        u64::from(self.s[at]) | u64::from(self.s[at + 1]) << 32
    }
    pub fn has(&self, lane: usize) -> bool {
        self.exec() >> lane & 1 == 1
    }
    /// Writes a scalar register; `null` takes nothing.
    pub fn set(&mut self, code: u8, v: u32) -> R<()> {
        match code {
            NULL => {}
            0..=107 | 124 | 126 | 127 => self.s[usize::from(code)] = v,
            _ => return Err(format!("a write of scalar register code {code}")),
        }
        Ok(())
    }
    pub fn set_op(&mut self, op: Option<Operand>, v: u64) -> R<()> {
        match op {
            Some(Operand::Scalar { code, dwords: 1 }) => self.set(code, v as u32),
            Some(Operand::Scalar { code: NULL, .. }) => Ok(()),
            Some(Operand::Scalar { code, dwords: 2 }) => {
                self.set(code, v as u32)?;
                self.set(code + 1, (v >> 32) as u32)
            }
            op => Err(format!("a scalar result in {op:?}")),
        }
    }
    /// VGPR `reg`, or v0 where the wave has no such register.
    pub fn vreg(&self, reg: usize) -> &[u32; 64] {
        self.v.get(reg).unwrap_or(&self.v[0])
    }
    /// A scalar source of 1 or 2 dwords. `signed`: a 32-bit literal of a 64-bit operand is
    /// extended by its sign.
    pub fn scalar(&self, op: &Operand, signed: bool) -> R<u64> {
        Ok(match *op {
            Operand::Scalar { code: NULL, .. } => 0,
            Operand::Scalar { code, dwords } => {
                let at = usize::from(code);
                if !(at <= 107 || at == 124 || at >= 126) {
                    return Err(format!("a read of scalar register code {code}"));
                }
                match dwords {
                    1 => self.s[at].into(),
                    2 => self.pair(at),
                    n => return Err(format!("a scalar source of {n} dwords")),
                }
            }
            Operand::Literal(v) => if signed { v as i32 as i64 as u64 } else { v.into() },
            // Whole numbers; as 64 bits for a 64-bit operand.
            Operand::Const(c @ 128..=192) => u64::from(c) - 128,
            Operand::Const(c @ 193..=208) => (192 - i64::from(c)) as u64,
            Operand::Const(c @ 240..=248) => inline_f32(c).into(),
            Operand::Const(251) => (self.lane_mask(VCC) == 0).into(),
            Operand::Const(252) => (self.exec() == 0).into(),
            Operand::Const(253) => self.scc.into(),
            op => return Err(format!("a scalar source {op:?}")),
        })
    }
}

/// The inline float constants 240 to 248 as singles.
pub(super) fn inline_f32(code: u8) -> u32 {
    let x = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
    x.get(usize::from(code - 240)).map_or(0x3e22_f983, |x| x.to_bits())
}

/// Runs one group of the program `code`; `mem` holds what it wrote after it.
pub fn run(code: &[u8], d: &Dispatch, mem: &mut Memory) -> R<Run> {
    let list: Vec<(Instruction, Fields)> = gfx10::decode(code)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|i| {
            let f = i.fields(d.wave64);
            (i, f)
        })
        .collect();
    let index: HashMap<usize, usize> = list.iter().enumerate().map(|(k, (i, _))| (i.offset, k)).collect();
    let lanes = if d.wave64 { 64 } else { 32 };
    let total = d.threads.iter().product::<u32>() as usize;
    if total == 0 || d.sgprs.len() > 104 || d.vgprs == 0 {
        return Err("not a dispatch".to_owned());
    }
    let mut waves: Vec<Wave> = (0..total.div_ceil(lanes))
        .map(|w| {
            let mut s = [0; 128];
            s[..d.sgprs.len()].copy_from_slice(&d.sgprs);
            let here = (total - w * lanes).min(lanes);
            let exec = if here == 64 { u64::MAX } else { (1 << here) - 1 };
            (s[EXEC], s[EXEC + 1]) = (exec as u32, (exec >> 32) as u32);
            let mut v = vec![[0u32; 64]; usize::from(d.vgprs).max(3)];
            for lane in 0..here {
                let t = (w * lanes + lane) as u32;
                let [x, y, _] = d.threads;
                for (c, id) in [t % x, t / x % y, t / (x * y)].into_iter().enumerate().take(usize::from(d.ids)) {
                    v[c][lane] = id;
                }
            }
            Wave { s, scc: false, v, pc: 0, mode: u32::from(d.float_mode) | 1 << 8, state: State::Runs, wave64: d.wave64 }
        })
        .collect();
    let mut m = Machine { wave64: d.wave64, lanes, lds: vec![0; d.lds_bytes as usize], mem, open: BTreeSet::new() };
    let mut out = Run::default();
    let mut seed = match d.order {
        Order::Mixed(s) => s | 1,
        _ => 1,
    };
    let n = waves.len();
    let mut turn = 0;
    loop {
        // The next wave that can go, from `turn` on.
        let next = (0..n).map(|k| (turn + k) % n).map(|k| if d.order == Order::Backward { n - 1 - k } else { k });
        let Some(w) = next.into_iter().find(|&w| waves[w].state == State::Runs) else {
            // Every wave waits or has ended: a barrier all that live have reached.
            let mut any = false;
            for w in waves.iter_mut().filter(|w| w.state == State::Waits) {
                w.state = State::Runs;
                any = true;
            }
            if !any {
                break;
            }
            continue;
        };
        let slice = if let Order::Mixed(_) = d.order {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            turn = (seed >> 32) as usize % n;
            1 + (seed & 15)
        } else {
            u64::MAX
        };
        for _ in 0..slice {
            let wave = &mut waves[w];
            if wave.state != State::Runs {
                break;
            }
            let &at = index.get(&wave.pc).ok_or_else(|| format!("no instruction decoded at {:#x}", wave.pc))?;
            let (inst, fields) = &list[at];
            out.steps += 1;
            if out.steps > d.limit {
                return Err(format!("not ended after {} instructions (at {:#x})", d.limit, inst.offset));
            }
            if wave.exec() != 0 {
                out.reached.insert(inst.offset);
            }
            watch(w, inst.offset, &waves[w]);
            let wave = &mut waves[w];
            step(&mut m, wave, inst, fields)
                .map_err(|e| format!("{:#x} {}: {e}", inst.offset, inst.name().unwrap_or("?")))?;
        }
    }
    out.lds = m.lds;
    out.open = m.open;
    Ok(out)
}

/// `LARP_REFERENCE_WATCH` ("2cb4:v30,s32;1480:v7", places and registers) with `LARP_REFERENCE_RAYS`: what the
/// registers hold before the instruction there runs, for each lane in EXEC.
fn watch(at: usize, offset: usize, w: &Wave) {
    type Places = std::collections::BTreeMap<usize, Vec<(bool, usize)>>;
    static PLACES: std::sync::OnceLock<Places> = std::sync::OnceLock::new();
    let places = PLACES.get_or_init(|| {
        let Ok(text) = std::env::var("LARP_REFERENCE_WATCH") else { return Places::new() };
        let one = |r: &str| (r.starts_with('v'), r[1..].parse().expect("LARP_REFERENCE_WATCH: a register"));
        let place = |p: &str| {
            let (at, regs) = p.split_once(':').expect("LARP_REFERENCE_WATCH: a place and its registers");
            (usize::from_str_radix(at, 16).expect("LARP_REFERENCE_WATCH: a place"), regs.split(',').map(one).collect())
        };
        text.split(';').map(place).collect()
    });
    let Some(regs) = places.get(&offset) else { return };
    super::bvh::note(|| {
        let lanes = (0..if w.wave64 { 64 } else { 32 }).filter(|&l| w.has(l));
        let line = |l: usize| {
            let x: Vec<String> = regs.iter().map(|&(v, r)| format!("{:x}", if v { w.v[r][l] } else { w.s[r] })).collect();
            format!("@{offset:x} wave {at} lane {l} {}\n", x.join(" "))
        };
        lanes.map(line).collect()
    });
}

fn step(m: &mut Machine, w: &mut Wave, inst: &Instruction, fields: &Fields) -> R<()> {
    let next = inst.offset + 4 * inst.words.len();
    w.pc = next;
    let name = inst.name().ok_or("an unknown opcode")?;
    match fields {
        Fields::Sopp { imm } => {
            let jump = match name {
                "s_branch" => true,
                "s_cbranch_scc0" => !w.scc,
                "s_cbranch_scc1" => w.scc,
                "s_cbranch_vccz" => w.lane_mask(VCC) == 0,
                "s_cbranch_vccnz" => w.lane_mask(VCC) != 0,
                "s_cbranch_execz" => w.exec() == 0,
                "s_cbranch_execnz" => w.exec() != 0,
                "s_endpgm" => {
                    w.state = State::Ended;
                    false
                }
                "s_barrier" => {
                    w.state = State::Waits;
                    false
                }
                "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" => false,
                "s_round_mode" => {
                    w.mode = w.mode & !0xf | u32::from(*imm) & 0xf;
                    false
                }
                "s_denorm_mode" => {
                    w.mode = w.mode & !0xf0 | (u32::from(*imm) & 0xf) << 4;
                    false
                }
                _ => return Err("not in the reference".to_owned()),
            };
            if jump {
                w.pc = (next as i64 + 4 * i64::from(*imm as i16)) as usize;
            }
            Ok(())
        }
        Fields::Sop { dst, src, imm } => {
            match name {
                "s_getpc_b64" => return w.set_op(*dst, CODE + next as u64),
                "s_setpc_b64" => {
                    w.pc = w.scalar(&src[0], false)?.wrapping_sub(CODE) as usize;
                    return Ok(());
                }
                _ => {}
            }
            super::scalar::alu(w, name, *dst, src, *imm, inst.encoding == Encoding::Sopk)
        }
        Fields::Smem { data, base, offset, soffset, .. } => smem(m, w, name, data, base, *offset, soffset),
        Fields::Valu(v) => super::vector::alu(m, w, inst, name, v),
        Fields::Ds { dst, addr, data, offset0, offset1, gds: false } => {
            super::share::ds(m, w, name, *dst, *addr, data, [*offset0, *offset1])
        }
        Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds: false, tfe: false, cache } => {
            let at = Place { addr: *addr, rsrc: *rsrc, soffset: *soffset, offset: *offset, offen: *offen, idxen: *idxen };
            if name.contains("_format_") {
                return formatted(m, w, name, *data, &at, *format);
            }
            buffer(m, w, name, *data, &at, cache.glc)
        }
        Fields::Flat { dst, addr, data, saddr, offset, lds: false, .. } if inst.encoding == Encoding::Global => {
            global(m, w, name, *dst, *addr, *data, *saddr, *offset)
        }
        Fields::Image { .. } => super::image::image(m, w, name, fields),
        _ => Err("not in the reference".to_owned()),
    }
}

/// `dwordx4` and the like.
fn dwords(name: &str) -> usize {
    let tail = name.rsplit("dword").next().unwrap_or("");
    tail.strip_prefix('x').and_then(|n| n.parse().ok()).unwrap_or(1)
}

#[allow(clippy::too_many_arguments)]
fn smem(m: &mut Machine, w: &mut Wave, name: &str, data: &Option<Operand>, base: &Operand, offset: i32, soffset: &Operand) -> R<()> {
    let (Some(Operand::Scalar { code: to, .. }), Operand::Scalar { code: from, .. }) = (data, base) else {
        return Err("not in the reference".to_owned());
    };
    let from = usize::from(*from);
    let sum = w.scalar(soffset, false)?.wrapping_add(offset as i64 as u64);
    let n = dwords(name);
    let mut got = Vec::with_capacity(n);
    if name.starts_with("s_load_dword") {
        let at = w.pair(from).wrapping_add(sum) & !3;
        for k in 0..n {
            got.push(m.mem.read(at + 4 * k as u64, 4)?);
        }
    } else if name.starts_with("s_buffer_load_dword") {
        // (7.2.1: the stride only bounds the read; the guide's "size" line reads as bytes
        // without a stride and records of it with one)
        let v = View::of(&w.s[from..from + 4])?;
        let size = if v.stride == 0 { u64::from(v.records) } else { u64::from(v.records) * u64::from(v.stride) };
        for k in 0..n {
            let at = (sum & !3) + 4 * k as u64;
            got.push(if at + 4 <= size { m.mem.read((v.base & !3) + at, 4)? } else { 0 });
        }
    } else {
        return Err("not in the reference".to_owned());
    }
    for (k, v) in got.into_iter().enumerate() {
        w.set(to + k as u8, v)?;
    }
    Ok(())
}

/// A buffer descriptor (V#).
struct View {
    base: u64,
    stride: u32,
    records: u32,
    /// Out-of-bounds rule, 0 to 3 (table 35).
    bounds: u32,
}

impl View {
    fn of(d: &[u32]) -> R<Self> {
        if d[1] >> 31 == 1 || d[3] >> 23 & 1 == 1 {
            return Err("a swizzled or lane-indexed buffer".to_owned());
        }
        Ok(View {
            base: u64::from(d[0]) | u64::from(d[1] & 0xffff) << 32,
            stride: d[1] >> 16 & 0x3fff,
            records: d[2],
            bounds: d[3] >> 28 & 3,
        })
    }
}

struct Place {
    addr: Operand,
    rsrc: Operand,
    soffset: Operand,
    offset: u16,
    offen: bool,
    idxen: bool,
}

impl Place {
    /// The address of `lane`'s whole element of `size` bytes, `None` out of bounds.
    fn element(&self, w: &Wave, v: &View, lane: usize, size: u64, open: &mut BTreeSet<&'static str>) -> R<Option<u64>> {
        // ([`Place::of`] counts in dwords: an element of less is a dword's first bytes)
        if size < 4 && v.bounds == 3 {
            open.insert("the bounds of a raw view read by an element under a dword");
        }
        self.of(w, v, lane, 0, (size as usize).div_ceil(4), true, open)
    }
    /// The address of dword `k` (of `n`) for `lane`, `None` out of bounds. `whole`: all or
    /// nothing (atomics).
    #[allow(clippy::too_many_arguments)]
    fn of(&self, w: &Wave, v: &View, lane: usize, k: usize, n: usize, whole: bool, open: &mut BTreeSet<&'static str>) -> R<Option<u64>> {
        let Operand::Vector { reg, .. } = self.addr else { return Err("a buffer address".to_owned()) };
        let reg = usize::from(reg);
        let index = if self.idxen { w.vreg(reg)[lane] } else { 0 };
        let offset = if self.offen { w.vreg(reg + usize::from(self.idxen))[lane] } else { 0 };
        let sgpr = w.scalar(&self.soffset, false)?;
        let inner = u64::from(offset) + u64::from(self.offset);
        let (from, size) = if whole { (inner, 4 * n as u64) } else { (inner + 4 * k as u64, 4) };
        let (index, records, stride) = (u64::from(index), u64::from(v.records), u64::from(v.stride));
        let out = match v.bounds {
            // (the guide's letter; whether the scalar offset counts it does not say)
            0 => index >= records || (if whole { inner } else { from }) >= stride,
            1 => index >= records,
            2 => records == 0,
            // raw: bytes, less what the scalar offset takes
            _ => from + size > records.saturating_sub(sgpr),
        };
        if v.bounds == 0 && (sgpr != 0 || stride == 0) {
            open.insert("the bounds of a structured view with a scalar offset or without a stride");
        }
        if v.bounds == 3 && index != 0 {
            open.insert("the bounds of a raw view read by index");
        }
        Ok((!out).then(|| v.base + sgpr + index * stride + inner + 4 * k as u64))
    }
}

fn buffer(m: &mut Machine, w: &mut Wave, name: &str, data: Option<Operand>, at: &Place, returns: bool) -> R<()> {
    let Operand::Scalar { code, .. } = at.rsrc else { return Err("a buffer descriptor".to_owned()) };
    let v = View::of(&w.s[usize::from(code)..usize::from(code) + 4])?;
    let Some(Operand::Vector { reg, .. }) = data else { return Err("buffer data".to_owned()) };
    let reg = usize::from(reg);
    let n = dwords(name);
    if w.exec() != 0 && w.v.len() < reg + n {
        return Err("buffer data past the wave's registers".to_owned());
    }
    for lane in 0..m.lanes {
        if !w.has(lane) {
            continue;
        }
        if name.starts_with("buffer_load_dword") {
            // (the address is read before any dword comes back: it may lie in the registers loaded)
            let mut got = Vec::with_capacity(n);
            for k in 0..n {
                got.push(match at.of(w, &v, lane, k, n, false, &mut m.open)? {
                    Some(a) => m.mem.read(a, 4)?,
                    None => 0,
                });
            }
            for (k, x) in got.into_iter().enumerate() {
                w.v[reg + k][lane] = x;
            }
        } else if name.starts_with("buffer_store_dword") {
            for k in 0..n {
                if let Some(a) = at.of(w, &v, lane, k, n, false, &mut m.open)? {
                    m.mem.write(a, 4, w.v[reg + k][lane])?;
                }
            }
        } else if let Some(op) = name.strip_prefix("buffer_atomic_") {
            let x = w.v[reg][lane];
            let compare = if op == "cmpswap" { w.vreg(reg + 1)[lane] } else { 0 };
            let old = match at.of(w, &v, lane, 0, 1, true, &mut m.open)? {
                Some(a) => {
                    let old = m.mem.read(a, 4)?;
                    m.mem.write(a, 4, atomic(op, old, x, compare)?)?;
                    old
                }
                None => 0,
            };
            if returns {
                w.v[reg][lane] = old;
            }
        } else {
            return Err("not in the reference".to_owned());
        }
    }
    Ok(())
}

/// `buffer_` and `tbuffer_` loads and stores by a format: the view's, or the instruction's.
fn formatted(m: &mut Machine, w: &mut Wave, name: &str, data: Option<Operand>, at: &Place, own: Option<u8>) -> R<()> {
    let Operand::Scalar { code, .. } = at.rsrc else { return Err("a buffer descriptor".to_owned()) };
    let d: [u32; 4] = std::array::from_fn(|i| w.s[usize::from(code) + i]);
    let v = View::of(&d)?;
    let format = Format::of(own.map_or(d[3] >> 12 & 0x7f, u32::from))?;
    let Some(Operand::Vector { reg, .. }) = data else { return Err("buffer data".to_owned()) };
    let reg = usize::from(reg);
    let n = match name.rsplit('_').next() {
        Some("x") => 1,
        Some("xy") => 2,
        Some("xyz") => 3,
        Some("xyzw") => 4,
        _ => return Err("not in the reference".to_owned()),
    };
    let d16 = name.contains("_d16_");
    if w.exec() != 0 && w.v.len() < reg + if d16 { (n + 1) / 2 } else { n } {
        return Err("buffer data past the wave's registers".to_owned());
    }
    let size = format.size();
    let mut out = Vec::new();
    let on = w.exec();
    for lane in (0..m.lanes).filter(|&l| on >> l & 1 == 1) {
        // (all or nothing, by the element)
        let place = at.element(w, &v, lane, size as u64, &mut m.open)?;
        if place.is_some_and(|p| p % size.min(4) as u64 != 0) {
            return Err("a formatted access off its element's size".to_owned());
        }
        if name.contains("_store_") {
            if d16 {
                return Err("not in the reference".to_owned());
            }
            let mut c = [0; 4];
            for (k, c) in c.iter_mut().enumerate().take(n) {
                *c = w.v[reg + k][lane];
            }
            if format.bits[n..].iter().any(|&b| b != 0) {
                m.open.insert("a formatted store of fewer components than its format has");
            }
            for (k, b) in format.write(c)?.into_iter().enumerate() {
                if let Some(p) = place {
                    m.mem.write(p + k as u64, 1, b.into())?;
                }
            }
            continue;
        }
        let bytes = match place {
            Some(p) => Some((0..size as u64).map(|k| m.mem.read(p + k, 1).map(|b| b as u8)).collect::<R<Vec<_>>>()?),
            None => None,
        };
        let c = bytes.as_deref().map(|b| format.read(b));
        for k in 0..n {
            // The view's select for this component: 0, 1, or X to W as 4 to 7.
            let x = match d[3] >> (3 * k) & 7 {
                0 => 0,
                1 => format.one(),
                s @ 4..=7 => match c {
                    None => 0,
                    Some(c) => c[s as usize - 4].unwrap_or_else(|| {
                        m.open.insert("a component the buffer's format has not");
                        if s == 7 { format.one() } else { 0 }
                    }),
                },
                s => return Err(format!("a destination select of {s}")),
            };
            out.push((k, lane, x));
        }
    }
    for (k, lane, x) in out {
        if !d16 {
            w.v[reg + k][lane] = x;
            continue;
        }
        let half = if matches!(format.kind, Kind::Uint | Kind::Sint) {
            x & 0xffff
        } else {
            m.open.insert("how a 16-bit formatted load rounds");
            num::round(num::value(x.into(), num::F32, false), num::F16, 0, false) as u32
        };
        let r = &mut w.v[reg + k / 2][lane];
        *r = if k % 2 == 1 { *r & 0xffff | half << 16 } else if k + 1 == n { *r & 0xffff_0000 | half } else { half };
    }
    Ok(())
}

/// What an atomic leaves in memory, by the name's operation.
pub(super) fn atomic(op: &str, old: u32, x: u32, compare: u32) -> R<u32> {
    Ok(match op {
        "add" => old.wrapping_add(x),
        "sub" => old.wrapping_sub(x),
        "rsub" => x.wrapping_sub(old),
        "inc" => if old >= x { 0 } else { old + 1 },
        "dec" => if old == 0 || old > x { x } else { old - 1 },
        "smin" => (old as i32).min(x as i32) as u32,
        "smax" => (old as i32).max(x as i32) as u32,
        "umin" => old.min(x),
        "umax" => old.max(x),
        "and" => old & x,
        "or" => old | x,
        "xor" => old ^ x,
        "swap" => x,
        "cmpswap" => if old == compare { x } else { old },
        _ => return Err(format!("the atomic {op}")),
    })
}

#[allow(clippy::too_many_arguments)]
fn global(m: &mut Machine, w: &mut Wave, name: &str, dst: Option<Operand>, addr: Option<Operand>, data: Option<Operand>, saddr: Option<Operand>, offset: i16) -> R<()> {
    let Some(Operand::Vector { reg: a, dwords: wide }) = addr else { return Err("an address".to_owned()) };
    let base = match saddr {
        Some(Operand::Scalar { code: NULL, .. }) | None => 0,
        Some(s) => w.scalar(&s, false)?,
    };
    let n = dwords(name);
    let on = w.exec();
    for lane in (0..m.lanes).filter(|&l| on >> l & 1 == 1) {
        let lo = u64::from(w.vreg(usize::from(a))[lane]);
        let hi = if wide == 2 { u64::from(w.vreg(usize::from(a) + 1)[lane]) << 32 } else { 0 };
        let at = base.wrapping_add(lo | hi).wrapping_add(i64::from(offset) as u64);
        if at & 3 != 0 {
            return Err("an address not of a dword".to_owned());
        }
        match (dst, data) {
            (Some(Operand::Vector { reg, .. }), None) if name.starts_with("global_load_dword") => {
                let mut got = Vec::with_capacity(n);
                for k in 0..n {
                    // (two answers where nothing is: some programs read there and drop most of it)
                    got.push(match m.mem.read(at + 4 * k as u64, 4) {
                        Ok(x) => x,
                        Err(_) => {
                            m.open.insert("a load from where there is no memory");
                            if super::bvh::is_other() { 0xFFFF_FFFF } else { 0 }
                        }
                    });
                }
                for (k, x) in got.into_iter().enumerate() {
                    w.v.get_mut(usize::from(reg) + k).ok_or("a register the wave has not")?[lane] = x;
                }
            }
            (None, Some(Operand::Vector { reg, .. })) if name.starts_with("global_store_dword") => {
                for k in 0..n {
                    m.mem.write(at + 4 * k as u64, 4, w.vreg(usize::from(reg) + k)[lane])?;
                }
            }
            _ => return Err("not in the reference".to_owned()),
        }
    }
    Ok(())
}
