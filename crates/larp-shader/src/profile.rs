//! SHADER-PGO, step 1: the profile of a console program's draws, for the translator's later
//! specialised variants (`LARP_SHADER_PROFILE`, `larp-gpu` `shaderprofile.rs`). Nothing here is
//! run by a translation: no file of [`crate::sources`] calls it, and it changes no program.
//!
//! Three parts, all processor side:
//! - [`Prepared::follow`], the chain follower: the program's SSA form ([`crate::ir`]) evaluated
//!   with the registers a draw starts with and the memory it is given ([`Space`]). A value is
//!   DRAW-LEVEL when it follows from those alone: start registers, constants, whole-number scalar
//!   arithmetic of draw-level values, and reads of memory at a draw-level address. Every such
//!   read is logged with its address and how many reads stand before it (its depth: the chain
//!   table -> descriptor -> address -> value), every branch on a draw-level condition with its
//!   outcome, every view and texture a draw-level descriptor names. A value that went through a
//!   vector register is marked ([`Meta::vec`]): it is the same in the lanes that were on at its
//!   write, which the follower does not prove to be all lanes that later read it. So is a read
//!   whose address has a high half that only one side of a join set (the console's compiler
//!   clears a table address's high half inside a branch and reads through it after the join; the
//!   other side holds what the register had on entry, which nothing gave it). What it does not
//!   know it leaves unknown, never guessed: masks, floats, wave reductions, loop-carried values.
//! - [`Profile`], the value profile of one program over many draws: per key the values seen, their
//!   share of draws (and of the draws' size where known), and whether the value is a function of
//!   a named bound state. Bounded: [`TOP`] values a key, [`STATES`] states a relation, [`KEYS`]
//!   keys a program.
//! - [`Draw`], one whole draw captured for replay in the reference (`crate::reference`,
//!   tests only), as text ([`Draw::text`], [`Draw::parse`]).
//!
//! The console's descriptors are not in title memory on the host: a table entry is the layer's
//! record of the view. [`ViewKind::words`] gives the console's words for such a record, the same
//! for the follower in the game and for the replay.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use crate::gfx10::{Encoding, Fields, NULL, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// Values a key keeps apart; draws of further values are counted together.
pub const TOP: usize = 32;
/// States a key's relation to one kind of bound state follows; past them it is "?".
pub const STATES: usize = 256;
/// Keys a program's profile holds; further keys are counted and dropped.
pub const KEYS: usize = 2048;
/// The kinds of bound state a value is held against, in the order of [`Profile::observe`]'s `state`.
pub const STATE_NAMES: [&str; 3] = ["pipeline", "targets", "tables"];

// ---------------------------------------------------------------------------------------------
// A captured draw
// ---------------------------------------------------------------------------------------------

/// Bytes of console memory from `at` on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Area {
    pub at: u64,
    pub bytes: Vec<u8>,
    pub what: String,
}

/// What a descriptor names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewKind {
    Null,
    /// Title memory read as a buffer; `stride` 0: raw, or typed where `format` (the host view's DXGI
    /// format, 0 where none or unknown) says (written ` f<format>` after the stride; older captures
    /// have none: 0).
    Buffer { address: u64, len: u64, stride: u32, format: u32 },
    /// A constant view: rows of 16 bytes.
    Constants { address: u64, len: u64 },
    /// A texture by its identity; no texel is captured.
    Texture { id: u64, format: u32, size: [u32; 3], mips: u32, dim: u8 },
    Sampler,
    /// A record the capture has no words for.
    Unknown,
}

/// The descriptor at console address `at` (a table's or a heap's entry).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct View {
    pub at: u64,
    pub kind: ViewKind,
    pub what: String,
}

impl ViewKind {
    /// The console's descriptor words for the view, as the reference's tests make them
    /// (`emit/buffer_tests/gpu/title_programs.rs` `Shape::descriptor`, `Shape::words`). A
    /// texture's has no address: the replay puts made-up texels of one level where it likes.
    pub fn words(&self) -> [u32; 8] {
        // (X, Y, Z and W as they are)
        let select = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        let buffer = |at: u64, stride: u32, records: u64, bounds: u32, format: u32| {
            [at as u32, (at >> 32) as u32 & 0xffff | stride << 16, records.min(u64::from(u32::MAX)) as u32, select | format << 12 | bounds << 28, 0, 0, 0, 0]
        };
        match *self {
            ViewKind::Null | ViewKind::Unknown | ViewKind::Sampler => [0; 8],
            ViewKind::Buffer { address, len, stride: 0, .. } => buffer(address, 0, len, 3, 20),
            ViewKind::Buffer { address, len, stride, .. } => {
                let format = match stride {
                    8 => 62,
                    12 => 72,
                    16 => 75,
                    _ => 20,
                };
                buffer(address, stride & 0x3fff, len / u64::from(stride), 0, format)
            }
            ViewKind::Constants { address, len } => buffer(address, 16, len / 16, 2, 77),
            ViewKind::Texture { size, dim, .. } => {
                let [w, h, d] = size.map(|n| n.max(1) - 1);
                let kind = match dim {
                    0 => 8,
                    2 => 10,
                    5 => 13,
                    _ => 9,
                };
                [0, 77 << 20 | (w & 3) << 30, w >> 2 | h << 14, select | kind << 28, d, 0, 0, 0]
            }
        }
    }
}

/// Texels of an image a draw reads or writes (`LARP_PROGRAM_CAPTURE_CARD`): one level, from a
/// slice on, read back from the card, rows packed (`size[0] * texel` bytes each), then the depths,
/// then the slices.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Texels {
    /// The view's console address, as its `view` record has it.
    pub view: u64,
    /// After the draw (its output, an image it writes) or before it (its input).
    pub after: bool,
    pub level: u32,
    pub slice: u32,
    pub slices: u32,
    /// Width, height and depth of the level.
    pub size: [u32; 3],
    /// The host format (DXGI) and its bytes a texel.
    pub format: u32,
    pub texel: u32,
    pub bytes: Vec<u8>,
    pub what: String,
}

/// A range the capture did not take, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub at: u64,
    pub len: u64,
    pub why: String,
}

/// A memory read of the program as the follower saw it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Read {
    /// The instruction's byte offset in the code.
    pub offset: usize,
    pub op: String,
    /// The address read, or with `lane` the first byte of the view the lanes read in.
    pub at: u64,
    pub len: u64,
    /// Reads behind the address, this one counted.
    pub depth: u8,
    /// The address differs between lanes; only the view is draw-level.
    pub lane: bool,
    /// The address went through a vector register ([`Meta::vec`]).
    pub vec: bool,
}

/// One draw of a program with what the reference needs to run it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Draw {
    pub hash: String,
    pub stage: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub frame: u64,
    /// The program's draw number in the run.
    pub serial: u64,
    /// The bound state's key, by name.
    pub state: Vec<(String, u64)>,
    /// The draw's size where the processor knows it, by name (mesh groups, vertices).
    pub weight: Option<(String, u64)>,
    /// What the stage's record says of how a group starts, by name: `threads.x/y/z`, `lds`,
    /// `ids`, `user` (the first user register), `mesh.stride`, `ps.input_addr`, `group.<k>`.
    pub shape: Vec<(String, u64)>,
    /// The machine code the draw ran, exports patched for 32 bits as the translation takes it.
    pub code: Vec<u8>,
    /// Scalar registers at the start: number, value, what fills it.
    pub sgprs: Vec<(u8, u32, String)>,
    /// The host program's user data as sent: index, value, kind.
    pub user: Vec<(u32, u32, String)>,
    pub areas: Vec<Area>,
    pub views: Vec<View>,
    pub refused: Vec<Refused>,
    pub reads: Vec<Read>,
    /// Branches on a draw-level condition: offset, taken.
    pub branches: Vec<(usize, bool)>,
    pub notes: Vec<String>,
    /// A dispatch's groups as the title asked them (x, y, z; a mesh draw's: x, 1, 1).
    pub groups: Option<[u32; 3]>,
    /// The ranges the program writes, read back from the card right after the draw
    /// (`LARP_PROGRAM_CAPTURE_CARD`): the translation's own output in the game. Their bytes before
    /// the draw are among `areas`.
    pub afters: Vec<Area>,
    pub texels: Vec<Texels>,
}

const MAGIC: &str = "shader-profile-draw 1";

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn unhex(text: &str) -> Result<Vec<u8>, String> {
    if text == "-" {
        return Ok(Vec::new());
    }
    if text.len() % 2 != 0 || !text.is_ascii() {
        return Err("bytes that are no pairs of hex digits".to_owned());
    }
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).map_err(|_| "a byte that is no hex".to_owned())).collect()
}

/// A field's text without spaces or line ends (the format is words on lines).
fn word_of(text: &str) -> String {
    if text.is_empty() { "-".to_owned() } else { text.replace([' ', '\n', '\r', '\t'], "_") }
}

impl Draw {
    /// The draw as text: a record a line, its fields by spaces, free text last.
    pub fn text(&self) -> String {
        let mut s = String::new();
        let line = |text: &str| text.replace(['\n', '\r'], " ");
        let _ = writeln!(s, "{MAGIC}");
        let _ = writeln!(s, "program {} {} wave64 {} vgprs {}", word_of(&self.hash), word_of(&self.stage), u8::from(self.wave64), self.vgprs);
        let _ = writeln!(s, "at frame {} serial {}", self.frame, self.serial);
        for (name, key) in &self.state {
            let _ = writeln!(s, "state {} {key:x}", word_of(name));
        }
        if let Some((name, n)) = &self.weight {
            let _ = writeln!(s, "weight {} {n}", word_of(name));
        }
        for (name, n) in &self.shape {
            let _ = writeln!(s, "shape {} {n}", word_of(name));
        }
        let _ = writeln!(s, "code {}", if self.code.is_empty() { "-".to_owned() } else { hex(&self.code) });
        for (reg, value, what) in &self.sgprs {
            let _ = writeln!(s, "sgpr {reg} {value:08x} {}", line(what));
        }
        for (index, value, what) in &self.user {
            let _ = writeln!(s, "user {index} {value:08x} {}", line(what));
        }
        for a in &self.areas {
            let _ = writeln!(s, "area {:x} {} {}", a.at, if a.bytes.is_empty() { "-".to_owned() } else { hex(&a.bytes) }, line(&a.what));
        }
        for v in &self.views {
            let kind = match &v.kind {
                ViewKind::Null => "null".to_owned(),
                ViewKind::Unknown => "unknown".to_owned(),
                ViewKind::Sampler => "sampler".to_owned(),
                ViewKind::Buffer { address, len, stride, format } => format!("buffer {address:x} {len:x} {stride} f{format}"),
                ViewKind::Constants { address, len } => format!("constants {address:x} {len:x}"),
                ViewKind::Texture { id, format, size: [w, h, d], mips, dim } => format!("texture {id:x} {format} {w} {h} {d} {mips} {dim}"),
            };
            let _ = writeln!(s, "view {:x} {kind} {}", v.at, line(&v.what));
        }
        for r in &self.refused {
            let _ = writeln!(s, "refused {:x} {:x} {}", r.at, r.len, line(&r.why));
        }
        for r in &self.reads {
            let _ = writeln!(s, "read {:x} {} {:x} {:x} {} {} {}", r.offset, word_of(&r.op), r.at, r.len, r.depth, u8::from(r.lane), u8::from(r.vec));
        }
        for (offset, taken) in &self.branches {
            let _ = writeln!(s, "branch {offset:x} {}", u8::from(*taken));
        }
        for n in &self.notes {
            let _ = writeln!(s, "note {}", line(n));
        }
        if let Some([x, y, z]) = self.groups {
            let _ = writeln!(s, "groups {x} {y} {z}");
        }
        for a in &self.afters {
            let _ = writeln!(s, "after {:x} {} {}", a.at, if a.bytes.is_empty() { "-".to_owned() } else { hex(&a.bytes) }, line(&a.what));
        }
        for t in &self.texels {
            let [w, h, d] = t.size;
            let bytes = if t.bytes.is_empty() { "-".to_owned() } else { hex(&t.bytes) };
            let _ = writeln!(
                s,
                "texels {:x} {} {} {} {} {w} {h} {d} {} {} {bytes} {}",
                t.view,
                u8::from(t.after),
                t.level,
                t.slice,
                t.slices,
                t.format,
                t.texel,
                line(&t.what)
            );
        }
        s
    }

    /// Reads [`Draw::text`]. An unknown record, a missing field or a number that is none is an
    /// error with its line: a capture is never read in part.
    pub fn parse(text: &str) -> Result<Draw, String> {
        let mut lines = text.lines().enumerate();
        match lines.next() {
            Some((_, first)) if first.trim_end() == MAGIC => {}
            _ => return Err(format!("line 1: not a captured draw (wants `{MAGIC}`)")),
        }
        let mut d = Draw::default();
        let mut named = false;
        for (n, raw) in lines {
            let raw = raw.trim_end();
            if raw.is_empty() {
                continue;
            }
            let fail = |why: String| format!("line {}: {why}", n + 1);
            let (kind, rest) = raw.split_once(' ').unwrap_or((raw, ""));
            let mut parts = Fields_ { rest };
            let one = (|| -> Result<(), String> {
                match kind {
                    "program" => {
                        d.hash = parts.word()?.to_owned();
                        d.stage = parts.word()?.to_owned();
                        parts.name("wave64")?;
                        d.wave64 = parts.dec()? != 0;
                        parts.name("vgprs")?;
                        d.vgprs = u16::try_from(parts.dec()?).map_err(|_| "more registers than a wave has".to_owned())?;
                        named = true;
                    }
                    "at" => {
                        parts.name("frame")?;
                        d.frame = parts.dec()?;
                        parts.name("serial")?;
                        d.serial = parts.dec()?;
                    }
                    "state" => d.state.push((parts.word()?.to_owned(), parts.hex()?)),
                    "weight" => d.weight = Some((parts.word()?.to_owned(), parts.dec()?)),
                    "shape" => d.shape.push((parts.word()?.to_owned(), parts.dec()?)),
                    "code" => d.code = unhex(parts.word()?)?,
                    "sgpr" => {
                        let reg = u8::try_from(parts.dec()?).map_err(|_| "no scalar register".to_owned())?;
                        d.sgprs.push((reg, parts.hex()? as u32, parts.rest.to_owned()));
                    }
                    "user" => d.user.push((parts.dec()? as u32, parts.hex()? as u32, parts.rest.to_owned())),
                    "area" => d.areas.push(Area { at: parts.hex()?, bytes: unhex(parts.word()?)?, what: parts.rest.to_owned() }),
                    "view" => {
                        let at = parts.hex()?;
                        let kind = match parts.word()? {
                            "null" => ViewKind::Null,
                            "unknown" => ViewKind::Unknown,
                            "sampler" => ViewKind::Sampler,
                            "buffer" => {
                                let (address, len, stride) = (parts.hex()?, parts.hex()?, parts.dec()? as u32);
                                // (` f<format>`: a typed view's host format; older captures have none)
                                let format = match parts.rest.trim_start().split_once(' ').map_or(parts.rest.trim_start(), |w| w.0).strip_prefix('f').and_then(|f| f.parse::<u32>().ok()) {
                                    Some(f) => {
                                        parts.word()?;
                                        f
                                    }
                                    None => 0,
                                };
                                ViewKind::Buffer { address, len, stride, format }
                            }
                            "constants" => ViewKind::Constants { address: parts.hex()?, len: parts.hex()? },
                            "texture" => ViewKind::Texture {
                                id: parts.hex()?,
                                format: parts.dec()? as u32,
                                size: [parts.dec()? as u32, parts.dec()? as u32, parts.dec()? as u32],
                                mips: parts.dec()? as u32,
                                dim: parts.dec()? as u8,
                            },
                            other => return Err(format!("a view of kind `{other}`")),
                        };
                        d.views.push(View { at, kind, what: parts.rest.to_owned() });
                    }
                    "refused" => d.refused.push(Refused { at: parts.hex()?, len: parts.hex()?, why: parts.rest.to_owned() }),
                    "read" => d.reads.push(Read {
                        offset: parts.hex()? as usize,
                        op: parts.word()?.to_owned(),
                        at: parts.hex()?,
                        len: parts.hex()?,
                        depth: parts.dec()? as u8,
                        lane: parts.dec()? != 0,
                        vec: parts.dec()? != 0,
                    }),
                    "branch" => d.branches.push((parts.hex()? as usize, parts.dec()? != 0)),
                    "note" => d.notes.push(parts.rest.to_owned()),
                    "groups" => d.groups = Some([parts.dec()? as u32, parts.dec()? as u32, parts.dec()? as u32]),
                    "after" => d.afters.push(Area { at: parts.hex()?, bytes: unhex(parts.word()?)?, what: parts.rest.to_owned() }),
                    "texels" => {
                        let view = parts.hex()?;
                        let after = parts.dec()? != 0;
                        let (level, slice, slices) = (parts.dec()? as u32, parts.dec()? as u32, parts.dec()? as u32);
                        let size = [parts.dec()? as u32, parts.dec()? as u32, parts.dec()? as u32];
                        let (format, texel) = (parts.dec()? as u32, parts.dec()? as u32);
                        let bytes = unhex(parts.word()?)?;
                        d.texels.push(Texels { view, after, level, slice, slices, size, format, texel, bytes, what: parts.rest.to_owned() });
                    }
                    other => return Err(format!("an unknown record `{other}`")),
                }
                Ok(())
            })();
            one.map_err(fail)?;
        }
        if !named {
            return Err("no `program` record".to_owned());
        }
        Ok(d)
    }
}

/// The fields left of a line.
struct Fields_<'a> {
    rest: &'a str,
}

impl<'a> Fields_<'a> {
    fn word(&mut self) -> Result<&'a str, String> {
        let text = self.rest.trim_start();
        if text.is_empty() {
            return Err("a field is missing".to_owned());
        }
        let (word, rest) = text.split_once(' ').unwrap_or((text, ""));
        self.rest = rest;
        Ok(word)
    }
    fn name(&mut self, want: &str) -> Result<(), String> {
        let got = self.word()?;
        if got == want { Ok(()) } else { Err(format!("`{got}` where `{want}` belongs")) }
    }
    fn dec(&mut self) -> Result<u64, String> {
        let w = self.word()?;
        w.parse().map_err(|_| format!("`{w}` is no number"))
    }
    fn hex(&mut self) -> Result<u64, String> {
        let w = self.word()?;
        u64::from_str_radix(w, 16).map_err(|_| format!("`{w}` is no hex number"))
    }
}

// ---------------------------------------------------------------------------------------------
// The follower
// ---------------------------------------------------------------------------------------------

/// The memory a draw is given, by console address.
pub trait Space {
    /// The dword at `at`, or why the follower must not take it (not readable, written by the
    /// card, in no range): the value then stays unknown and the refusal is logged.
    fn word(&mut self, at: u64) -> Result<u32, String>;
}

/// [`Space`] over captured areas.
pub struct AreaSpace<'a>(pub &'a [Area]);

impl Space for AreaSpace<'_> {
    fn word(&mut self, at: u64) -> Result<u32, String> {
        self.0
            .iter()
            .find_map(|a| {
                let from = usize::try_from(at.checked_sub(a.at)?).ok()?;
                let b = a.bytes.get(from..from.checked_add(4)?)?;
                Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
            .ok_or_else(|| "in no captured area".to_owned())
    }
}

/// What stands behind a draw-level value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Meta {
    /// Memory reads behind it.
    pub depth: u8,
    /// It went through a vector register.
    pub vec: bool,
    /// The logged reads behind it, a bit each (the 64th and later share the last bit).
    pub reads: u64,
    /// The start registers behind it, a bit each (by number modulo 64).
    pub roots: u64,
}

impl Meta {
    fn join(self, o: Meta) -> Meta {
        Meta { depth: self.depth.max(o.depth), vec: self.vec || o.vec, reads: self.reads | o.reads, roots: self.roots | o.roots }
    }
}

#[derive(Debug, Clone, Copy)]
struct Known {
    v: u32,
    m: Meta,
    /// The address the dword was read from, while it is that dword unchanged.
    origin: u64,
}

/// A branch on a draw-level condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Branch {
    pub offset: usize,
    pub taken: bool,
    pub meta: Meta,
}

/// A read the follower logged ([`Read`] without the name's allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seen {
    pub offset: usize,
    pub op: &'static str,
    pub at: u64,
    pub len: u64,
    pub lane: bool,
    pub store: bool,
    pub meta: Meta,
}

/// What one draw's follow found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Followed {
    pub reads: Vec<Seen>,
    /// Per draw-level read, its dwords: (index into `reads`, dword, value).
    pub values: Vec<(u32, u8, u32)>,
    pub branches: Vec<Branch>,
    /// Image instructions with a draw-level descriptor: offset, the address the descriptor's
    /// first dword was read from (0: built by the code), whether its sampler is draw-level too.
    pub images: Vec<(usize, u64, bool)>,
    pub refused: Vec<Refused>,
    /// Memory instructions whose address no draw-level value bounds (`global_*`).
    pub unbounded: Vec<usize>,
    /// Instructions seen, and those all of whose results are draw-level.
    pub insts: u32,
    pub known: u32,
}

impl Followed {
    /// The follow as [`Profile`] pairs: each draw-level read's address and dwords, each
    /// draw-level branch's outcome.
    pub fn pairs(&self, out: &mut Vec<(u64, u64)>) {
        for r in self.reads.iter().filter(|r| !r.lane && !r.store) {
            out.push((key(KEY_ADDR, r.offset, 0), r.at));
        }
        for &(read, k, value) in &self.values {
            out.push((key(KEY_READ, self.reads[read as usize].offset, k), value.into()));
        }
        for b in &self.branches {
            out.push((key(KEY_BRANCH, b.offset, 0), b.taken.into()));
        }
    }
}

/// A program made ready to follow: once a program, not once a draw.
pub struct Prepared {
    p: Program,
    order: Vec<usize>,
    values: usize,
    /// By value: the block and the phi that makes it.
    phis: Vec<Option<(u32, u32)>>,
    /// By value: a register as it was on entry.
    entry: Vec<bool>,
}

impl Prepared {
    pub fn of_program(p: Program) -> Result<Prepared, String> {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut max = 0u32;
        let mut see = |v: Value| {
            if v.0 != u32::MAX {
                max = max.max(v.0);
            }
        };
        p.inputs.iter().for_each(|&(_, v)| see(v));
        for b in &p.blocks {
            for phi in &b.phis {
                see(phi.value);
                phi.args.iter().for_each(|&a| see(a));
            }
            for i in &b.insts {
                i.reads.iter().chain(&i.writes).for_each(|&(_, v)| see(v));
            }
        }
        if max > 1 << 24 {
            return Err("more values than a follow holds".to_owned());
        }
        let values = max as usize + 1;
        let (mut phis, mut entry) = (vec![None; values], vec![false; values]);
        for &(_, v) in &p.inputs {
            if let Some(e) = entry.get_mut(v.0 as usize) {
                *e = true;
            }
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                if let Some(at) = phis.get_mut(phi.value.0 as usize) {
                    *at = Some((b as u32, i as u32));
                }
            }
        }
        Ok(Prepared { p, order, values, phis, entry })
    }

    /// Of machine code as a capture holds it.
    pub fn of_code(code: &[u8], wave64: bool, vgprs: u16) -> Result<Prepared, String> {
        Prepared::of_program(crate::ir::build(code, wave64, vgprs).map_err(|e| e.to_string())?)
    }

    /// Of a container's program, built as the translation builds it ([`crate::spill::build`]).
    pub fn of_native(native: &crate::NativeProgram) -> Result<Prepared, String> {
        Prepared::of_program(crate::spill::build(native).map_err(|e| e.to_string())?)
    }

    pub fn program(&self) -> &Program {
        &self.p
    }

    /// Follows the program from the scalar registers `start` (number, value) through `space`.
    pub fn follow(&self, start: &[(u8, u32)], space: &mut dyn Space) -> Followed {
        let mut f = Follow { vals: vec![None; self.values], out: Followed::default(), space, of: self };
        for &(reg, v) in &self.p.inputs {
            if let Reg::S(code) = reg
                && let Some(&(_, x)) = start.iter().find(|s| s.0 == code)
            {
                f.set(v, Known { v: x, m: Meta { roots: 1 << (code % 64), ..Meta::default() }, origin: 0 });
            }
        }
        for &b in &self.order {
            let block = &self.p.blocks[b];
            for phi in &block.phis {
                let mut args = phi.args.iter().map(|&a| f.get(a));
                let Some(Some(first)) = args.next() else { continue };
                let mut k = first;
                let mut same = true;
                for a in args {
                    match a {
                        Some(a) if a.v == k.v => {
                            k.m = k.m.join(a.m);
                            if a.origin != k.origin {
                                k.origin = 0;
                            }
                        }
                        _ => same = false,
                    }
                }
                if same {
                    f.set(phi.value, k);
                }
            }
            for inst in &block.insts {
                f.out.insts += 1;
                f.step(inst);
                if !inst.writes.is_empty() && inst.writes.iter().all(|&(_, v)| f.get(v).is_some()) {
                    f.out.known += 1;
                }
            }
            if let (Exit::Branch { .. }, Some(last)) = (block.exit, block.insts.last()) {
                let want = match last.name() {
                    "s_cbranch_scc0" => Some(0),
                    "s_cbranch_scc1" => Some(1),
                    _ => None,
                };
                if let (Some(want), Some(scc)) = (want, last.read(Reg::Scc).and_then(|v| f.get(v))) {
                    f.out.branches.push(Branch { offset: last.machine.offset, taken: scc.v == want, meta: scc.m });
                }
            }
        }
        f.out
    }
}

struct Follow<'a> {
    vals: Vec<Option<Known>>,
    out: Followed,
    space: &'a mut dyn Space,
    of: &'a Prepared,
}

/// A buffer descriptor's fields (the reference's `View::of`).
struct Buffer {
    base: u64,
    stride: u64,
    records: u64,
    bounds: u32,
}

impl Follow<'_> {
    fn get(&self, v: Value) -> Option<Known> {
        self.vals.get(v.0 as usize).copied().flatten()
    }
    fn set(&mut self, v: Value, k: Known) {
        if let Some(slot) = self.vals.get_mut(v.0 as usize) {
            *slot = Some(k);
        }
    }
    fn reg(&self, inst: &Inst, reg: Reg) -> Option<Known> {
        inst.read(reg).and_then(|v| self.get(v))
    }
    fn put(&mut self, inst: &Inst, reg: Reg, k: Known) {
        if let Some(v) = inst.write(reg) {
            self.set(v, k);
        }
    }

    /// The high half of an address after a join only some sides of which set it: the value
    /// those sides agree on, where every other side holds a register as it was on entry and the
    /// draw gave that register nothing. Marked as not proven for every lane ([`Meta::vec`]).
    fn joined_high(&self, v: Value, depth: u8) -> Option<Known> {
        let (b, i) = self.of.phis.get(v.0 as usize).copied().flatten()?;
        let mut found: Option<Known> = None;
        for &a in &self.of.p.blocks[b as usize].phis[i as usize].args {
            let k = match self.get(a) {
                Some(k) => k,
                None if self.of.entry.get(a.0 as usize).copied().unwrap_or(false) => continue,
                None if depth < 4 => self.joined_high(a, depth + 1)?,
                None => return None,
            };
            match &mut found {
                Some(f) if f.v == k.v => f.m = f.m.join(k.m),
                Some(_) => return None,
                None => found = Some(k),
            }
        }
        found.map(|k| Known { m: Meta { vec: true, ..k.m }, origin: 0, ..k })
    }

    /// A scalar source of up to two dwords, with the first dword's origin.
    fn scalar(&self, inst: &Inst, op: &Operand) -> Option<(u64, Meta, u64)> {
        Some(match *op {
            Operand::Scalar { code: NULL, .. } => (0, Meta::default(), 0),
            Operand::Scalar { code, dwords: 1 } => {
                let k = self.reg(inst, Reg::S(code))?;
                (k.v.into(), k.m, k.origin)
            }
            Operand::Scalar { code, dwords: 2 } => {
                let lo = self.reg(inst, Reg::S(code))?;
                let high = inst.read(Reg::S(code.checked_add(1)?))?;
                let hi = self.get(high).or_else(|| self.joined_high(high, 0))?;
                (u64::from(lo.v) | u64::from(hi.v) << 32, lo.m.join(hi.m), 0)
            }
            Operand::Literal(v) => (v.into(), Meta::default(), 0),
            Operand::Const(c @ 128..=192) => (u64::from(c) - 128, Meta::default(), 0),
            Operand::Const(c @ 193..=208) => ((192 - i64::from(c)) as u64, Meta::default(), 0),
            Operand::Const(253) => {
                let k = self.reg(inst, Reg::Scc)?;
                (k.v.into(), k.m, 0)
            }
            _ => return None,
        })
    }

    /// A vector instruction's source as one value for every lane.
    fn lanes(&self, inst: &Inst, op: &Operand) -> Option<(u32, Meta)> {
        match *op {
            Operand::Vector { reg, dwords: 1 } => self.reg(inst, Reg::V(reg)).map(|k| (k.v, Meta { vec: true, ..k.m })),
            Operand::Scalar { dwords: 1, .. } | Operand::Literal(_) | Operand::Const(128..=208) => {
                self.scalar(inst, op).map(|(v, m, _)| (v as u32, m))
            }
            _ => None,
        }
    }

    /// The four dwords of the buffer descriptor in `op`.
    fn buffer(&self, inst: &Inst, op: &Operand) -> Option<(Buffer, Meta, u64)> {
        let Operand::Scalar { code, .. } = *op else { return None };
        let mut d = [0u32; 4];
        let mut m = Meta::default();
        let mut origin = 0;
        for (k, d) in d.iter_mut().enumerate() {
            let x = self.reg(inst, Reg::S(code.checked_add(k as u8)?))?;
            *d = x.v;
            m = m.join(x.m);
            if k == 0 {
                origin = x.origin;
            }
        }
        // (a swizzled or lane-indexed buffer: the reference refuses it too)
        if d[1] >> 31 == 1 || d[3] >> 23 & 1 == 1 {
            return None;
        }
        let b = Buffer { base: u64::from(d[0]) | u64::from(d[1] & 0xffff) << 32, stride: (d[1] >> 16 & 0x3fff).into(), records: d[2].into(), bounds: d[3] >> 28 & 3 };
        Some((b, m, origin))
    }

    /// Reads `n` dwords at `at` for the instruction; logs the read, or its refusal.
    fn read(&mut self, inst: &Inst, at: u64, n: usize, m: Meta, store_into: impl Fn(usize) -> Reg, vec: bool) {
        let mut got = Vec::with_capacity(n);
        for k in 0..n {
            match self.space.word(at.wrapping_add(4 * k as u64)) {
                Ok(x) => got.push(x),
                Err(why) => {
                    self.out.refused.push(Refused { at, len: 4 * n as u64, why });
                    return;
                }
            }
        }
        let index = self.out.reads.len();
        let meta = Meta { depth: m.depth.saturating_add(1), vec: m.vec || vec, reads: m.reads | 1 << index.min(63), roots: m.roots };
        self.out.reads.push(Seen { offset: inst.machine.offset, op: inst.name(), at, len: 4 * n as u64, lane: false, store: false, meta });
        for (k, x) in got.into_iter().enumerate() {
            self.out.values.push((index as u32, k as u8, x));
            self.put(inst, store_into(k), Known { v: x, m: meta, origin: at.wrapping_add(4 * k as u64) });
        }
    }

    fn step(&mut self, inst: &Inst) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { dst, src, imm } => self.sop(inst, name, dst.as_ref(), src, *imm),
            Fields::Smem { data: Some(Operand::Scalar { code: to, .. }), base, offset, soffset, .. } => {
                let n = dwords(name);
                let Some((extra, m1, _)) = self.scalar(inst, soffset) else { return };
                let sum = extra.wrapping_add(*offset as i64 as u64);
                let to = *to;
                if name.starts_with("s_load_dword") {
                    let Some((base, m0, _)) = self.scalar(inst, base) else { return };
                    self.read(inst, base.wrapping_add(sum) & !3, n, m0.join(m1), |k| Reg::S(to.wrapping_add(k as u8)), false);
                } else if name.starts_with("s_buffer_load_dword") {
                    let Some((b, m0, _)) = self.buffer(inst, base) else { return };
                    let size = if b.stride == 0 { b.records } else { b.records * b.stride };
                    let at = sum & !3;
                    if at.checked_add(4 * n as u64).is_some_and(|end| end <= size) {
                        self.read(inst, (b.base & !3) + at, n, m0.join(m1), |k| Reg::S(to.wrapping_add(k as u8)), false);
                    }
                }
            }
            Fields::Buffer { data, addr: Operand::Vector { reg, .. }, rsrc, soffset, offset, offen, idxen, format, lds: false, .. } => {
                let Some((b, m0, _)) = self.buffer(inst, rsrc) else { return };
                let size = if b.stride == 0 { b.records } else { b.records * b.stride };
                let store = !name.contains("_load_");
                let exact = (|| {
                    if store || format.is_some() {
                        return None;
                    }
                    let (index, m1) = if *idxen { self.lanes(inst, &Operand::Vector { reg: *reg, dwords: 1 })? } else { (0, Meta::default()) };
                    let at = Operand::Vector { reg: reg.checked_add(u8::from(*idxen))?, dwords: 1 };
                    let (off, m2) = if *offen { self.lanes(inst, &at)? } else { (0, Meta::default()) };
                    let (extra, m3, _) = self.scalar(inst, soffset)?;
                    let n = dwords(name) as u64;
                    let (index, inner) = (u64::from(index), u64::from(off) + u64::from(*offset));
                    let out = match b.bounds {
                        0 => index >= b.records || inner + 4 * n > b.stride,
                        1 => index >= b.records,
                        2 => b.records == 0,
                        _ => inner + 4 * n > b.records.saturating_sub(extra),
                    };
                    let at = b.base.wrapping_add(extra).wrapping_add(index * b.stride).wrapping_add(inner);
                    (!out && at % 4 == 0).then_some((at, n as usize, m0.join(m1).join(m2).join(m3)))
                })();
                match (exact, data) {
                    (Some((at, n, m)), Some(Operand::Vector { reg: to, .. })) => {
                        let to = *to;
                        self.read(inst, at, n, m, |k| Reg::V(to.wrapping_add(k as u8)), true);
                    }
                    _ if size > 0 => {
                        let meta = Meta { depth: m0.depth.saturating_add(1), ..m0 };
                        self.out.reads.push(Seen { offset: inst.machine.offset, op: name, at: b.base, len: size, lane: true, store, meta });
                    }
                    _ => {}
                }
            }
            Fields::Image { rsrc, sampler, .. } if !name.starts_with("image_bvh") => {
                let first = |op: &Operand| match *op {
                    Operand::Scalar { code, .. } => self.reg(inst, Reg::S(code)),
                    _ => None,
                };
                if let Some(k) = first(rsrc) {
                    let sampled = sampler.as_ref().is_some_and(|s| first(s).is_some());
                    self.out.images.push((inst.machine.offset, k.origin, sampled));
                }
            }
            Fields::Flat { .. } if name.starts_with("global_") => self.out.unbounded.push(inst.machine.offset),
            Fields::Valu(v) => {
                if v.sdwa.is_some() || v.dpp.is_some() || v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 || v.opsel != 0 {
                    return;
                }
                let mut x = [0u32; 3];
                let mut m = Meta::default();
                if v.src.len() > 3 {
                    return;
                }
                for (i, s) in v.src.iter().enumerate() {
                    let Some((value, meta)) = self.lanes(inst, s) else { return };
                    x[i] = value;
                    m = m.join(meta);
                }
                let Some(r) = valu(name, &x[..v.src.len()]) else { return };
                let k = Known { v: r, m: Meta { vec: true, ..m }, origin: 0 };
                match v.dst {
                    Some(Operand::Vector { reg, dwords: 1 }) => self.put(inst, Reg::V(reg), k),
                    Some(Operand::Scalar { code, dwords: 1 }) if name == "v_readfirstlane_b32" => self.put(inst, Reg::S(code), k),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn sop(&mut self, inst: &Inst, name: &str, dst: Option<&Operand>, src: &[Operand], imm: Option<u16>) {
        let scc = self.reg(inst, Reg::Scc);
        let old = dst.and_then(|d| self.scalar(inst, d));
        let wide = matches!(dst, Some(Operand::Scalar { dwords: 2, .. }));
        let all = if wide { u64::MAX } else { u32::MAX.into() };
        let mut m = Meta::default();
        let mut origin = 0;
        let (r, flag): (Option<u64>, Option<bool>) = if inst.machine.encoding == Encoding::Sopk {
            let k = imm.unwrap_or(0) as i16 as i32;
            if let Some(test) = name.strip_prefix("s_cmpk_") {
                let Some((a, ma, _)) = src.first().and_then(|s| self.scalar(inst, s)).or(old) else { return };
                m = ma;
                let b = if test.ends_with("u32") { u64::from(imm.unwrap_or(0)) } else { k as u32 as u64 };
                (None, compare(test, a, b))
            } else {
                match name {
                    "s_movk_i32" => (Some(k as u32 as u64), None),
                    "s_addk_i32" | "s_mulk_i32" => {
                        let Some((a, ma, _)) = old else { return };
                        m = ma;
                        let a = a as i32;
                        if name == "s_addk_i32" { (Some(a.wrapping_add(k) as u32 as u64), Some(a.checked_add(k).is_none())) } else { (Some(a.wrapping_mul(k) as u32 as u64), None) }
                    }
                    _ => return,
                }
            }
        } else {
            let (first, second) = wide_sources(name);
            let mut get = |i: usize| -> Option<u64> {
                let op = src.get(i)?;
                let (v, meta, from) = self.scalar(inst, op)?;
                m = m.join(meta);
                if i == 0 {
                    origin = from;
                }
                let wide = if i == 0 { first } else { second };
                // (a negative inline constant of a 64-bit source is that number in 64 bits)
                let v = if wide && matches!(op, Operand::Const(193..=208)) { v as u32 as i32 as i64 as u64 } else { v };
                Some(v & if wide { u64::MAX } else { u32::MAX.into() })
            };
            let Some(a) = get(0) else { return };
            let bits = if matches!(src[0], Operand::Scalar { dwords: 2, .. }) || name.ends_with("64") { 64 } else { 32 };
            if src.len() == 1 {
                match name {
                    "s_mov_b32" | "s_mov_b64" => (Some(a), None),
                    "s_cmov_b32" | "s_cmov_b64" => {
                        let Some(scc) = scc else { return };
                        m = m.join(scc.m);
                        if scc.v != 0 {
                            (Some(a), None)
                        } else {
                            let Some((o, mo, _)) = old else { return };
                            m = m.join(mo);
                            origin = 0;
                            (Some(o), None)
                        }
                    }
                    _ => {
                        origin = 0;
                        match unary(name, a, all) {
                            Some((r, flag)) => (Some(r), flag),
                            None => return,
                        }
                    }
                }
            } else {
                let Some(b) = get(1) else { return };
                origin = 0;
                if let Some(test) = name.strip_prefix("s_cmp_") {
                    (None, compare(test, a, b))
                } else if let Some(bit) = name.strip_prefix("s_bitcmp") {
                    let at = b & if name.ends_with("64") { 63 } else { 31 };
                    (None, Some(a >> at & 1 == u64::from(bit.starts_with('1'))))
                } else {
                    let carry = match name {
                        "s_addc_u32" | "s_subb_u32" | "s_cselect_b32" | "s_cselect_b64" => {
                            let Some(scc) = scc else { return };
                            m = m.join(scc.m);
                            scc.v != 0
                        }
                        _ => false,
                    };
                    match binary(name, a, b, carry, bits, all) {
                        Some((r, flag)) => (Some(r), flag),
                        None => return,
                    }
                }
            }
        };
        if let (Some(r), Some(Operand::Scalar { code, dwords })) = (r, dst)
            && *code != NULL
        {
            for k in 0..*dwords {
                let k_origin = if k == 0 && !wide { origin } else { 0 };
                self.put(inst, Reg::S(code.wrapping_add(k)), Known { v: (r & all).checked_shr(32 * u32::from(k)).unwrap_or(0) as u32, m, origin: k_origin });
            }
        }
        if let Some(flag) = flag {
            self.put(inst, Reg::Scc, Known { v: flag.into(), m, origin: 0 });
        }
    }
}

/// Whether a scalar instruction's two sources are 64 bits (the decoder's `salu_dwords`, for the
/// operations followed here): a shift's count, a field's place and a bit's number are 32.
fn wide_sources(name: &str) -> (bool, bool) {
    let wide = name.ends_with("64");
    let narrow_second = ["s_lshl_", "s_lshr_", "s_ashr_", "s_bfe_", "s_bitcmp"].iter().any(|p| name.starts_with(p));
    (wide, wide && !narrow_second)
}

/// `dwordx4` and the like.
fn dwords(name: &str) -> usize {
    let tail = name.rsplit("dword").next().unwrap_or("");
    tail.strip_prefix('x').and_then(|n| n.parse().ok()).unwrap_or(1)
}

/// The scalar compares (the reference's `scalar::compare`); none for one it does not know.
fn compare(test: &str, a: u64, b: u64) -> Option<bool> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let (op, ty) = test.split_once('_')?;
    let o = match ty {
        "i32" => (a as i32).cmp(&(b as i32)),
        "u32" => (a as u32).cmp(&(b as u32)),
        "i64" => (a as i64).cmp(&(b as i64)),
        "u64" => a.cmp(&b),
        _ => return None,
    };
    Some(match op {
        "eq" => o == Equal,
        "lg" | "ne" => o != Equal,
        "gt" => o == Greater,
        "ge" => o != Less,
        "lt" => o == Less,
        "le" => o != Greater,
        _ => return None,
    })
}

/// Scalar operations of one source that are whole-number work: the result and SCC where the
/// operation sets it (the reference's `scalar::alu`, the mask operations left out).
fn unary(name: &str, a: u64, all: u64) -> Option<(u64, Option<bool>)> {
    Some(match name {
        "s_not_b32" | "s_not_b64" => (!a & all, Some(!a & all != 0)),
        "s_brev_b32" => ((a as u32).reverse_bits().into(), None),
        "s_brev_b64" => (a.reverse_bits(), None),
        "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => (a.count_ones().into(), Some(a != 0)),
        "s_ff1_i32_b32" | "s_ff1_i32_b64" => (if a == 0 { all } else { a.trailing_zeros().into() }, None),
        "s_flbit_i32_b32" => (if a == 0 { all } else { (a as u32).leading_zeros().into() }, None),
        "s_flbit_i32_b64" => (if a == 0 { all } else { a.leading_zeros().into() }, None),
        "s_sext_i32_i8" => (a as i8 as u32 as u64, Some(a as i8 != 0)),
        "s_sext_i32_i16" => (a as i16 as u32 as u64, Some(a as i16 != 0)),
        "s_abs_i32" => {
            let r = (a as i32).unsigned_abs();
            (r.into(), Some(r != 0))
        }
        _ => return None,
    })
}

/// Scalar operations of two sources (the reference's `scalar::alu`).
fn binary(name: &str, a: u64, b: u64, scc: bool, bits: u64, all: u64) -> Option<(u64, Option<bool>)> {
    let (x, y) = (a as u32, b as u32);
    let (i, j) = (x as i32, y as i32);
    let carry = u64::from(scc);
    let sh = b & (bits - 1);
    let logic = |r: u64| (r & all, Some(r & all != 0));
    Some(match name {
        "s_add_u32" => (a.wrapping_add(b), Some(a.wrapping_add(b) > u32::MAX.into())),
        "s_addc_u32" => (a + b + carry, Some(a + b + carry > u32::MAX.into())),
        "s_sub_u32" => (a.wrapping_sub(b), Some(b > a)),
        "s_subb_u32" => (a.wrapping_sub(b).wrapping_sub(carry), Some(b + carry > a)),
        "s_add_i32" => (i.wrapping_add(j) as u32 as u64, Some(i.checked_add(j).is_none())),
        "s_sub_i32" => (i.wrapping_sub(j) as u32 as u64, Some(i.checked_sub(j).is_none())),
        "s_min_i32" => (i.min(j) as u32 as u64, Some(i < j)),
        "s_max_i32" => (i.max(j) as u32 as u64, Some(i > j)),
        "s_min_u32" => (a.min(b), Some(a < b)),
        "s_max_u32" => (a.max(b), Some(a > b)),
        "s_cselect_b32" | "s_cselect_b64" => (if scc { a } else { b }, None),
        "s_and_b32" | "s_and_b64" => logic(a & b),
        "s_or_b32" | "s_or_b64" => logic(a | b),
        "s_xor_b32" | "s_xor_b64" => logic(a ^ b),
        "s_andn2_b32" | "s_andn2_b64" => logic(a & !b),
        "s_orn2_b32" | "s_orn2_b64" => logic(a | !b),
        "s_nand_b32" | "s_nand_b64" => logic(!(a & b)),
        "s_nor_b32" | "s_nor_b64" => logic(!(a | b)),
        "s_xnor_b32" | "s_xnor_b64" => logic(!(a ^ b)),
        "s_lshl_b32" | "s_lshl_b64" => logic(a << sh),
        "s_lshr_b32" | "s_lshr_b64" => logic(a >> sh),
        "s_ashr_i32" => logic((i >> sh) as u32 as u64),
        "s_ashr_i64" => logic(((a as i64) >> sh) as u64),
        "s_mul_i32" => (x.wrapping_mul(y).into(), None),
        "s_mul_hi_u32" => ((a * b) >> 32, None),
        "s_mul_hi_i32" => ((i64::from(i) * i64::from(j)) as u64 >> 32, None),
        "s_bfe_u32" | "s_bfe_u64" => {
            let (at, n) = (b & (bits - 1), b >> 16 & 127);
            logic(a >> at & if n >= 64 { u64::MAX } else { (1 << n) - 1 })
        }
        n => {
            let s = n.strip_prefix("s_lshl")?.strip_suffix("_add_u32")?.parse::<u32>().ok()?;
            let r = (a << s) + b;
            (r, Some(r > u32::MAX.into()))
        }
    })
}

/// Whole-number vector operations whose every lane computes alike from sources that are one
/// value in every lane. (Operations with a carry out, floats and lane crossings are not here.)
fn valu(name: &str, s: &[u32]) -> Option<u32> {
    let m24 = |x: u32| x & 0x00ff_ffff;
    Some(match (name, s) {
        ("v_mov_b32" | "v_readfirstlane_b32", &[a]) => a,
        ("v_not_b32", &[a]) => !a,
        ("v_add_nc_u32", &[a, b]) => a.wrapping_add(b),
        ("v_sub_nc_u32", &[a, b]) => a.wrapping_sub(b),
        ("v_subrev_nc_u32", &[a, b]) => b.wrapping_sub(a),
        ("v_and_b32", &[a, b]) => a & b,
        ("v_or_b32", &[a, b]) => a | b,
        ("v_xor_b32", &[a, b]) => a ^ b,
        ("v_lshlrev_b32", &[a, b]) => b << (a & 31),
        ("v_lshrrev_b32", &[a, b]) => b >> (a & 31),
        ("v_ashrrev_i32", &[a, b]) => ((b as i32) >> (a & 31)) as u32,
        ("v_mul_lo_u32", &[a, b]) => a.wrapping_mul(b),
        ("v_mul_u32_u24", &[a, b]) => m24(a).wrapping_mul(m24(b)),
        ("v_min_u32", &[a, b]) => a.min(b),
        ("v_max_u32", &[a, b]) => a.max(b),
        ("v_min_i32", &[a, b]) => (a as i32).min(b as i32) as u32,
        ("v_max_i32", &[a, b]) => (a as i32).max(b as i32) as u32,
        ("v_bfe_u32", &[a, b, c]) => {
            let n = c & 31;
            a >> (b & 31) & if n == 0 { 0 } else { u32::MAX >> (32 - n) }
        }
        ("v_mad_u32_u24", &[a, b, c]) => m24(a).wrapping_mul(m24(b)).wrapping_add(c),
        ("v_lshl_add_u32", &[a, b, c]) => (a << (b & 31)).wrapping_add(c),
        ("v_add3_u32", &[a, b, c]) => a.wrapping_add(b).wrapping_add(c),
        ("v_or3_b32", &[a, b, c]) => a | b | c,
        ("v_and_or_b32", &[a, b, c]) => a & b | c,
        ("v_lshl_or_b32", &[a, b, c]) => a << (b & 31) | c,
        ("v_xad_u32", &[a, b, c]) => (a ^ b).wrapping_add(c),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// The value profile
// ---------------------------------------------------------------------------------------------

pub const KEY_SGPR: u64 = 1;
pub const KEY_USER: u64 = 2;
pub const KEY_READ: u64 = 3;
pub const KEY_ADDR: u64 = 4;
pub const KEY_BRANCH: u64 = 5;

/// A profile key: a start register, a user-data dword, a draw-level read's dword or address, a
/// draw-level branch.
pub fn key(kind: u64, at: usize, k: u8) -> u64 {
    kind << 56 | (at as u64 & 0xffff_ffff) << 8 | u64::from(k)
}

/// The key as the report names it: `sgpr.9`, `user.3`, `read.1f4.2`, `addr.1f4`, `branch.2c0`.
pub fn key_name(key: u64) -> String {
    let (kind, at, k) = (key >> 56, key >> 8 & 0xffff_ffff, key & 0xff);
    match kind {
        KEY_SGPR => format!("sgpr.{at}"),
        KEY_USER => format!("user.{at}"),
        KEY_READ => format!("read.{at:x}.{k}"),
        KEY_ADDR => format!("addr.{at:x}"),
        KEY_BRANCH => format!("branch.{at:x}"),
        _ => format!("key.{key:x}"),
    }
}

/// How a key's value stands to one kind of bound state.
#[derive(Debug, Clone, Default)]
struct Relation {
    first: HashMap<u64, u64>,
    /// Two values were seen under one state.
    varies: bool,
    /// More states than are followed.
    full: bool,
}

impl Relation {
    fn observe(&mut self, state: u64, value: u64) {
        if self.varies || self.full {
            return;
        }
        match self.first.get(&state) {
            Some(&v) if v != value => {
                self.varies = true;
                self.first = HashMap::new();
            }
            Some(_) => {}
            None if self.first.len() >= STATES => {
                self.full = true;
                self.first = HashMap::new();
            }
            None => {
                self.first.insert(state, value);
            }
        }
    }
    fn word(&self) -> &'static str {
        if self.varies {
            "varies"
        } else if self.full {
            "?"
        } else {
            "fn"
        }
    }
}

/// One key over the draws observed.
#[derive(Debug, Clone, Default)]
pub struct Tally {
    pub seen: u64,
    /// The size of the draws it was seen in, where known.
    pub weight: u64,
    /// Value, draws, weight; at most [`TOP`], in the order first seen.
    pub top: Vec<(u64, u64, u64)>,
    /// Draws whose value was past [`TOP`].
    pub more: u64,
    relations: [Relation; 3],
}

impl Tally {
    fn observe(&mut self, value: u64, weight: u64, state: [u64; 3]) {
        self.seen += 1;
        self.weight += weight;
        match self.top.iter().position(|t| t.0 == value) {
            Some(i) => {
                self.top[i].1 += 1;
                self.top[i].2 += weight;
            }
            None if self.top.len() < TOP => self.top.push((value, 1, weight)),
            None => self.more += 1,
        }
        for (r, s) in self.relations.iter_mut().zip(state) {
            r.observe(s, value);
        }
    }
}

/// A program's value profile.
#[derive(Debug, Clone, Default)]
pub struct Profile {
    /// Draws of the program, and those of them observed (the rest were not sampled).
    pub draws: u64,
    pub observed: u64,
    /// Observed draws whose size is known.
    pub weighed: u64,
    pub keys: BTreeMap<u64, Tally>,
    /// Pairs dropped because the program already had [`KEYS`] keys.
    pub dropped: u64,
}

impl Profile {
    /// One observed draw: its bound state (as [`STATE_NAMES`]), its size if known, its pairs.
    pub fn observe(&mut self, state: [u64; 3], weight: Option<u64>, pairs: &[(u64, u64)]) {
        self.observed += 1;
        self.weighed += u64::from(weight.is_some());
        for &(key, value) in pairs {
            if !self.keys.contains_key(&key) && self.keys.len() >= KEYS {
                self.dropped += 1;
                continue;
            }
            self.keys.entry(key).or_default().observe(value, weight.unwrap_or(0), state);
        }
    }

    /// The profile as lines ([`ValueLine::parse`] reads them back).
    pub fn text(&self, hash: &str, stage: &str, rate: u64) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "values {} {} draws {} observed {} rate {rate} weighed {} keys {} dropped {}",
            word_of(hash),
            word_of(stage),
            self.draws,
            self.observed,
            self.weighed,
            self.keys.len(),
            self.dropped
        );
        for (&key, t) in &self.keys {
            let _ = write!(s, "value {} seen {} weight {} distinct {} more {}", key_name(key), t.seen, t.weight, t.top.len(), t.more);
            for (name, r) in STATE_NAMES.iter().zip(&t.relations) {
                let _ = write!(s, " {name} {}", r.word());
            }
            let mut top = t.top.clone();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let _ = write!(s, " top");
            for (value, draws, weight) in top {
                let _ = write!(s, " {value:x}:{draws}:{weight}");
            }
            s.push('\n');
        }
        s
    }
}

/// A `value` line of [`Profile::text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueLine {
    pub name: String,
    pub seen: u64,
    pub weight: u64,
    pub distinct: u64,
    pub more: u64,
    /// By [`STATE_NAMES`]: `fn`, `varies` or `?`.
    pub relations: [String; 3],
    /// Value, draws, weight; the most seen first.
    pub top: Vec<(u64, u64, u64)>,
}

impl ValueLine {
    /// The share of observed draws the most seen value had, in thousandths.
    pub fn share(&self) -> u64 {
        self.top.first().map_or(0, |t| t.1 * 1000 / self.seen.max(1))
    }
    /// One value in every observed draw.
    pub fn constant(&self) -> bool {
        self.distinct == 1 && self.more == 0
    }
    /// The states the value is a function of while it is not constant.
    pub fn follows(&self) -> Vec<&'static str> {
        if self.constant() {
            return Vec::new();
        }
        STATE_NAMES.iter().zip(&self.relations).filter(|(_, r)| r.as_str() == "fn").map(|(n, _)| *n).collect()
    }

    pub fn parse(line: &str) -> Result<ValueLine, String> {
        let mut f = Fields_ { rest: line };
        f.name("value")?;
        let name = f.word()?.to_owned();
        f.name("seen")?;
        let seen = f.dec()?;
        f.name("weight")?;
        let weight = f.dec()?;
        f.name("distinct")?;
        let distinct = f.dec()?;
        f.name("more")?;
        let more = f.dec()?;
        let mut relations = [String::new(), String::new(), String::new()];
        for (want, r) in STATE_NAMES.iter().zip(&mut relations) {
            f.name(want)?;
            *r = f.word()?.to_owned();
        }
        f.name("top")?;
        let mut top = Vec::new();
        for t in f.rest.split_whitespace() {
            let mut p = t.split(':');
            let mut next = |radix| p.next().and_then(|x| u64::from_str_radix(x, radix).ok()).ok_or_else(|| format!("`{t}` is no value:draws:weight"));
            top.push((next(16)?, next(10)?, next(10)?));
        }
        Ok(ValueLine { name, seen, weight, distinct, more, relations, top })
    }
}

/// The header of [`Profile::text`]: hash, stage, draws, observed, rate.
pub fn values_header(line: &str) -> Result<(String, String, u64, u64, u64), String> {
    let mut f = Fields_ { rest: line };
    f.name("values")?;
    let (hash, stage) = (f.word()?.to_owned(), f.word()?.to_owned());
    f.name("draws")?;
    let draws = f.dec()?;
    f.name("observed")?;
    let observed = f.dec()?;
    f.name("rate")?;
    Ok((hash, stage, draws, observed, f.dec()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Draw {
        Draw {
            hash: "00112233aabbccdd".to_owned(),
            stage: "mesh".to_owned(),
            wave64: true,
            vgprs: 9,
            frame: 77,
            serial: 3,
            state: vec![("pipeline".to_owned(), 0xabc), ("targets".to_owned(), 2)],
            weight: Some(("groups".to_owned(), 12)),
            shape: vec![("threads.x".to_owned(), 64), ("lds".to_owned(), 512)],
            code: vec![0, 0, 0x81, 0xbf],
            sgprs: vec![(8, 0x1000, "table of root 2".to_owned())],
            user: vec![(0, 0x20, "table".to_owned())],
            areas: vec![Area { at: 0x1000, bytes: vec![1, 2, 3, 4], what: "a table's entry".to_owned() }, Area { at: 0x2000, bytes: Vec::new(), what: String::new() }],
            views: vec![
                View { at: 0x1020, kind: ViewKind::Buffer { address: 0x12_3456_7890, len: 0x400, stride: 0, format: 0 }, what: "entry 1".to_owned() },
                View { at: 0x1040, kind: ViewKind::Texture { id: 0xfeed, format: 87, size: [256, 128, 1], mips: 9, dim: 1 }, what: String::new() },
                View { at: 0x1060, kind: ViewKind::Constants { address: 0x9000, len: 0x100 }, what: String::new() },
                View { at: 0x1080, kind: ViewKind::Null, what: String::new() },
                // (a typed view of the host's R32_UINT, and its words as a raw one's)
                View { at: 0x10a0, kind: ViewKind::Buffer { address: 0x8000, len: 0x40, stride: 0, format: 42 }, what: "view heap entry".to_owned() },
                View { at: 0x10c0, kind: ViewKind::Buffer { address: 0x8040, len: 0x40, stride: 0, format: 0 }, what: "f7 is the what's".to_owned() },
            ],
            refused: vec![Refused { at: 0x5000, len: 0x10000, why: "card-written: alias pool".to_owned() }],
            reads: vec![Read { offset: 0x1c, op: "s_load_dwordx4".to_owned(), at: 0x1020, len: 16, depth: 1, lane: false, vec: false }],
            branches: vec![(0x40, true)],
            notes: vec!["texels are not captured".to_owned()],
            groups: Some([120, 68, 1]),
            afters: vec![Area { at: 0x12_3456_7890, bytes: vec![9, 8, 7, 6], what: "written".to_owned() }],
            texels: vec![Texels { view: 0x1040, after: false, level: 1, slice: 0, slices: 1, size: [2, 1, 1], format: 10, texel: 8, bytes: (0..16).collect(), what: "read".to_owned() }],
        }
    }

    #[test]
    fn a_draw_reads_back_as_written() {
        let d = sample();
        assert_eq!(Draw::parse(&d.text()), Ok(d));
    }

    /// Must fail: a capture cut short, with a record it does not know, or with a number that is
    /// none is refused with its line, never read in part.
    #[test]
    fn a_damaged_draw_is_refused() {
        let text = sample().text();
        assert!(Draw::parse(&text.replacen(MAGIC, "shader-profile-draw 9", 1)).unwrap_err().contains("line 1"));
        assert!(Draw::parse(&text.replace("refused 5000", "refuzed 5000")).unwrap_err().contains("unknown record"));
        assert!(Draw::parse(&text.replace("area 1000 01020304", "area 1000 0102030")).unwrap_err().contains("hex"));
        assert!(Draw::parse(&text.replace("sgpr 8 00001000", "sgpr 8 zz")).unwrap_err().contains("no hex number"));
        assert!(Draw::parse(MAGIC).unwrap_err().contains("no `program`"));
    }

    #[test]
    fn a_views_words_are_the_consoles() {
        let raw = ViewKind::Buffer { address: 0x12_3456_7890, len: 0x400, stride: 0, format: 0 }.words();
        assert_eq!((raw[0], raw[1], raw[2], raw[3] >> 28), (0x3456_7890, 0x12, 0x400, 3));
        let rows = ViewKind::Buffer { address: 0x1000, len: 0x400, stride: 16, format: 0 }.words();
        assert_eq!((rows[1] >> 16, rows[2], rows[3] >> 28), (16, 0x40, 0));
        let constants = ViewKind::Constants { address: 0x9000, len: 0x100 }.words();
        assert_eq!((constants[1] >> 16, constants[2], constants[3] >> 28), (16, 0x10, 2));
        assert_eq!(ViewKind::Null.words(), [0; 8]);
    }

    #[test]
    fn a_tally_keeps_shares_and_bounds() {
        let mut p = Profile::default();
        // key 1: one value; key 2: follows the pipeline; key 3: differs under one pipeline.
        for draw in 0..100u64 {
            let pipeline = draw % 4;
            p.draws += 1;
            p.observe([pipeline, 0, 0], Some(10), &[(key(KEY_SGPR, 1, 0), 7), (key(KEY_SGPR, 2, 0), pipeline * 3), (key(KEY_SGPR, 3, 0), draw)]);
        }
        let text = p.text("abc", "mesh", 1);
        let lines: Vec<ValueLine> = text.lines().skip(1).map(|l| ValueLine::parse(l).unwrap()).collect();
        assert_eq!(values_header(text.lines().next().unwrap()).unwrap(), ("abc".to_owned(), "mesh".to_owned(), 100, 100, 1));
        let (same, by_state, wild) = (&lines[0], &lines[1], &lines[2]);
        assert!(same.constant() && same.share() == 1000 && same.follows().is_empty());
        assert_eq!((by_state.distinct, by_state.share(), by_state.follows()), (4, 250, vec!["pipeline"]));
        assert_eq!(by_state.top[0].2, 250, "the weight of 25 draws of size 10");
        // Bounded: 100 values, TOP kept, the rest counted; and it is no function of any state.
        assert_eq!((wild.distinct, wild.more), (TOP as u64, 100 - TOP as u64));
        assert_eq!(wild.relations, ["varies".to_owned(), "varies".to_owned(), "varies".to_owned()]);
        assert!(wild.follows().is_empty());
        // Must fail: a value line cut short does not parse.
        assert!(ValueLine::parse("value sgpr.1 seen 3").is_err());
    }

    #[test]
    fn keys_past_the_bound_are_counted_not_kept() {
        let mut p = Profile::default();
        let pairs: Vec<(u64, u64)> = (0..KEYS + 10).map(|i| (key(KEY_READ, i, 0), 1)).collect();
        p.observe([0; 3], None, &pairs);
        assert_eq!((p.keys.len(), p.dropped, p.weighed), (KEYS, 10, 0));
    }

    #[test]
    fn states_past_the_bound_are_said_not_guessed() {
        let mut t = Tally::default();
        for s in 0..STATES as u64 + 1 {
            t.observe(1, 0, [s, 0, 0]);
        }
        assert_eq!(t.relations[0].word(), "?");
        assert_eq!(t.relations[1].word(), "fn");
    }
}
