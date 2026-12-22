//! `LARP_TEX_CENSUS=1` (off by default, read once; measuring only, nothing is made or let go by it): the
//! texture objects' pool by what became of each texture since it was made. The holders' line
//! ([`super::holders`]) knows the last 10 s alone, so it cannot say which textures nothing used all
//! session: what a host copy made later (at a first write) or never would leave out.
//!
//! One record for each host texture of [`crate::hostmem::Pool::Textures`] (the title's texture objects and
//! the depth twins; not the buffers copies go through, nor the few textures placed in the alias pool's
//! heap), by the host resource's address: born as the memory account counts it
//! (`crate::hostmem::committed`), gone as the host destroys it (its tag's last release, ahead of the
//! address being free for another). A submission's lists say what they name ([`super::texture_named`]'s
//! hook in `Host`'s `Touch::of`), and apart what names it: the title's barriers alone, a command, a
//! command that writes. A host copy is made at the first of any of them (`crate::resource` `hosted`), so
//! the place that asked is noted too.
//!
//! Not seen: what a shader reads or writes through a view it picks from a heap by an index. A texture
//! its barriers alone name may be one of those; one no barrier named after its first 10 s hardly is.
//!
//! Every 30 s, a line of sums and one line a list of rows, each beginning `texture census`.

use std::collections::{BTreeMap, HashMap};
use std::panic::Location;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::vramaccount::{Class, Shape, class_of};

/// `LARP_TEX_CENSUS`, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::on_of(std::env::var("LARP_TEX_CENSUS").ok().as_deref());
        if on {
            tracing::info!("LARP_TEX_CENSUS on: what became of each texture object since it was made, every 30 s");
        }
        on
    })
}

/// How a list names a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's barriers alone.
    Barrier,
    /// A command that reads it.
    Read,
    /// A command that writes it.
    Write,
}

/// A host texture, times in ms ([`crate::host::now_ms`]).
#[derive(Clone, Copy, Debug)]
struct Record {
    shape: Shape,
    bytes: u64,
    made: u64,
    /// The first and the last time a submission named it, and a command of one used it.
    named: Option<[u64; 2]>,
    used: Option<[u64; 2]>,
    /// A command wrote it, or its contents went up from title memory.
    written: bool,
    /// Who had it made.
    maker: Option<&'static Location<'static>>,
}

/// The first seconds of a texture: what names it then is its set-up.
const SET_UP_MS: u64 = 10_000;

#[derive(Default)]
pub(crate) struct Census(HashMap<usize, Record>);

/// A leaf: nothing is called with it held. A texture's release ([`gone`]) comes from any call into the
/// host, whatever its caller holds.
static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// The census, for the names of one list; `None` with the switch off. The holder takes no other lock.
pub(crate) fn open() -> Option<MutexGuard<'static, Option<Census>>> {
    on().then(|| CENSUS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Host texture `key` (its address) of `shape` and `bytes` was made.
pub(crate) fn born(key: usize, shape: Shape, bytes: u64) {
    let now = crate::host::now_ms();
    if let Some(mut c) = open() {
        c.get_or_insert_default().born(key, shape, bytes, now);
    }
}

/// The host destroys texture `key`.
pub(crate) fn gone(key: usize) {
    if let Some(mut c) = open() {
        c.get_or_insert_default().0.remove(&key);
    }
}

/// Texture `key` was made because `site` asked for a title texture's host copy.
pub(crate) fn made_by(key: usize, site: &'static Location<'static>) {
    if let Some(mut c) = open()
        && let Some(r) = c.get_or_insert_default().0.get_mut(&key)
    {
        r.maker = Some(site);
    }
}

/// The lines, if 30 s passed since the last ones.
pub(crate) fn line() {
    const EVERY_MS: u64 = 30_000;
    static LAST: Mutex<Option<u64>> = Mutex::new(None);
    if !on() {
        return;
    }
    let now = crate::host::now_ms();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| now < at + EVERY_MS) {
            return;
        }
        *last = Some(now);
    }
    // (Copied out: the sums and the text are made with the lock let go.)
    let all: Vec<Record> = match open().as_deref() {
        Some(Some(c)) => c.0.values().copied().collect(),
        _ => return,
    };
    let (render, output) = crate::vramaccount::sizes();
    for text in lines(&all, now, render, output) {
        tracing::info!("texture census {text}");
    }
}

impl Census {
    fn born(&mut self, key: usize, shape: Shape, bytes: u64, now: u64) {
        self.0.insert(key, Record { shape, bytes, made: now, named: None, used: None, written: false, maker: None });
    }

    /// A submission names texture `key`; `filled`: its contents came from title memory.
    pub(crate) fn name(&mut self, key: usize, by: By, filled: bool, now: u64) {
        let Some(r) = self.0.get_mut(&key) else { return };
        let at = |t: &mut Option<[u64; 2]>| *t = Some([t.map_or(now, |t| t[0]), now]);
        at(&mut r.named);
        if by != By::Barrier {
            at(&mut r.used);
        }
        r.written |= by == By::Write || filled;
    }
}

/// How many, and their bytes.
type Sum = [u64; 2];

fn sum<'a>(of: impl Iterator<Item = &'a Record>) -> Sum {
    of.fold([0; 2], |[n, b], r| [n + 1, b + r.bytes])
}

fn text(s: Sum) -> String {
    format!("{} of {} MB", s[0], s[1] >> 20)
}

/// The rows of a list written out; the rest is summed up.
const ROWS: usize = 24;

/// `sums`' largest, then the others summed up.
fn largest(sums: BTreeMap<String, Sum>) -> String {
    let mut rows: Vec<_> = sums.into_iter().collect();
    rows.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
    let rest = rows.split_off(rows.len().min(ROWS));
    let mut out: Vec<String> = rows.iter().map(|(name, s)| format!("{name} {}", text(*s))).collect();
    if !rest.is_empty() {
        let s = rest.iter().fold([0; 2], |a: Sum, (_, s)| [a[0] + s[0], a[1] + s[1]]);
        out.push(format!("{} other kinds {}", rest.len(), text(s)));
    }
    out.join(", ")
}

fn grouped<'a>(of: impl Iterator<Item = &'a Record>, name: impl Fn(&Record) -> String) -> BTreeMap<String, Sum> {
    let mut sums: BTreeMap<String, Sum> = BTreeMap::new();
    for r in of {
        let s = sums.entry(name(r)).or_default();
        s[0] += 1;
        s[1] += r.bytes;
    }
    sums
}

/// The census of `all` at `now`, a text a line.
fn lines(all: &[Record], now: u64, render: Option<(u32, u32)>, output: Option<(u32, u32)>) -> Vec<String> {
    let of = |keep: &dyn Fn(&Record) -> bool| sum(all.iter().filter(|r| keep(r)));
    let never = |r: &Record| r.named.is_none();
    let barriers = |r: &Record| r.named.is_some() && r.used.is_none();
    let set_up = |r: &Record, t: Option<[u64; 2]>| t.is_some_and(|t| t[1] < r.made + SET_UP_MS) && now >= r.made + SET_UP_MS;
    let idle = |r: &Record, from: u64, to: u64| r.named.is_some_and(|t| (from..to).contains(&(now - t[1].min(now))));
    let late = |r: &Record, from: u64, to: u64| r.used.is_some_and(|t| (from..to).contains(&(t[0].saturating_sub(r.made))));
    let class = |r: &Record| match class_of(r.shape.size(), render, output) {
        Class::Render(1) | Class::Output(1) => "the picture's size",
        Class::Render(2) | Class::Output(2) => "1/2 of it",
        Class::Render(_) | Class::Output(_) => "smaller parts of it",
        Class::Else => "other sizes",
    };
    let (n, u) = (of(&never), of(&barriers));
    let mut out = vec![format!(
        "(LARP_TEX_CENSUS): {}; never named since made {}; named by the title's barriers alone {} (of them not after their first \
         10 s {}); so no command used {}: what a host copy made at its first command would leave out; used by a command but never \
         written {}; used by commands in their first 10 s alone {}; last named under 10 s ago {}, 10 to 60 s {}, 1 to 5 min {}, \
         over 5 min {}; first command under 1 s after it was made {}, 1 to 10 s {}, 10 to 60 s {}, over 60 s {}; no command, by \
         size: {}",
        text(sum(all.iter())),
        text(n),
        text(u),
        text(of(&|r| barriers(r) && set_up(r, r.named))),
        text([n[0] + u[0], n[1] + u[1]]),
        text(of(&|r| r.used.is_some() && !r.written)),
        text(of(&|r| set_up(r, r.used))),
        text(of(&|r| idle(r, 0, 10_000))),
        text(of(&|r| idle(r, 10_000, 60_000))),
        text(of(&|r| idle(r, 60_000, 300_000))),
        text(of(&|r| idle(r, 300_000, u64::MAX))),
        text(of(&|r| late(r, 0, 1_000))),
        text(of(&|r| late(r, 1_000, 10_000))),
        text(of(&|r| late(r, 10_000, 60_000))),
        text(of(&|r| late(r, 60_000, u64::MAX))),
        largest(grouped(all.iter().filter(|r| r.used.is_none()), |r| class(r).to_owned())),
    )];
    let kind = |r: &Record| r.shape.whole();
    let mut list = |what: &str, sums: BTreeMap<String, Sum>| {
        if !sums.is_empty() {
            out.push(format!("{what}: {}", largest(sums)));
        }
    };
    list("never named, the largest kinds", grouped(all.iter().filter(|r| never(r)), kind));
    list("named by barriers alone, the largest kinds", grouped(all.iter().filter(|r| barriers(r)), kind));
    list("used but never written by a command, the largest kinds", grouped(all.iter().filter(|r| r.used.is_some() && !r.written), kind));
    list("not named for over 5 min, the largest kinds", grouped(all.iter().filter(|r| idle(r, 300_000, u64::MAX)), kind));
    list(
        "of other sizes than the picture's and its parts, by format",
        grouped(all.iter().filter(|r| class_of(r.shape.size(), render, output) == Class::Else), |r| r.shape.words()),
    );
    let made_by = |r: &Record| match r.maker {
        Some(at) => format!("{}:{}", at.file().rsplit(['/', '\\']).next().unwrap_or_default(), at.line()),
        None => "the layer itself".to_owned(),
    };
    list("who had them made", grouped(all.iter(), made_by));
    list("who had those no command used made", grouped(all.iter().filter(|r| r.used.is_none()), made_by));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hostmem::Pool;
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAGS};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    const MB: u64 = 1 << 20;
    const PICTURE: Option<(u32, u32)> = Some((3440, 1440));

    fn shape(w: u64, h: u32, format: i32, flags: i32) -> Shape {
        let desc = D3D12_RESOURCE_DESC {
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(format),
            Flags: D3D12_RESOURCE_FLAGS(flags),
            ..Default::default()
        };
        Shape::of(&desc, Pool::Textures, 0)
    }

    fn of(c: &Census, now: u64) -> Vec<String> {
        let all: Vec<Record> = c.0.values().copied().collect();
        lines(&all, now, PICTURE, PICTURE)
    }

    /// Each texture is in the class of what named it, and its age by the last name.
    #[test]
    fn a_texture_is_told_by_what_named_it_and_when() {
        let mut c = Census::default();
        c.born(1, shape(3440, 1440, 10, 1), 40 * MB, 0); // never named
        c.born(2, shape(3840, 2160, 28, 1), 32 * MB, 0); // barriers at its set-up alone
        c.born(3, shape(1720, 720, 26, 4), 5 * MB, 0); // barriers alone, still named
        c.born(4, shape(3440, 1440, 10, 1), 40 * MB, 0); // read, never written
        c.born(5, shape(2048, 2048, 41, 4), 64 * MB, 0); // written once, idle since
        c.name(2, By::Barrier, false, 100);
        c.name(3, By::Barrier, false, 100);
        c.name(3, By::Barrier, false, 399_000);
        c.name(4, By::Read, false, 70_000);
        c.name(4, By::Read, false, 395_000);
        c.name(5, By::Write, false, 500);
        let text = of(&c, 400_000);
        let sums = &text[0];
        for part in [
            "(LARP_TEX_CENSUS): 5 of 181 MB; never named since made 1 of 40 MB",
            "barriers alone 2 of 37 MB (of them not after their first 10 s 1 of 32 MB)",
            "so no command used 3 of 77 MB",
            "never written 1 of 40 MB",
            "first 10 s alone 1 of 64 MB",
            "under 10 s ago 2 of 45 MB, 10 to 60 s 0 of 0 MB, 1 to 5 min 0 of 0 MB, over 5 min 2 of 96 MB",
            "under 1 s after it was made 1 of 64 MB, 1 to 10 s 0 of 0 MB, 10 to 60 s 0 of 0 MB, over 60 s 1 of 40 MB",
            "by size: the picture's size 1 of 40 MB, other sizes 1 of 32 MB, 1/2 of it 1 of 5 MB",
        ] {
            assert!(sums.contains(part), "{part:?} in {sums}");
        }
        assert!(text.iter().any(|t| t.starts_with("never named, the largest kinds: 3440x1440 R16G16B16A16_FLOAT render target 1 of 40 MB")), "{text:?}");
        assert!(text.iter().any(|t| t.starts_with("not named for over 5 min, the largest kinds: 2048x2048 R32_FLOAT shader-written 1 of 64 MB, 3840x2160")), "{text:?}");
        assert!(text.iter().any(|t| t.contains("by format: R32_FLOAT shader-written 1 of 64 MB, R8G8B8A8_UNORM render target 1 of 32 MB")), "{text:?}");
    }

    /// A texture whose contents came from title memory counts as written with no command that writes it.
    #[test]
    fn a_filled_texture_is_a_written_one() {
        let mut c = Census::default();
        c.born(1, shape(512, 512, 28, 0), MB, 0);
        c.name(1, By::Read, true, 10);
        assert!(of(&c, 20)[0].contains("never written 0 of 0 MB"));
    }

    /// Must fail: an address the host gives another texture later starts a record of its own, and a name
    /// of a texture not in the census makes none.
    #[test]
    fn an_address_used_again_starts_anew() {
        let mut c = Census::default();
        c.name(7, By::Write, false, 5);
        assert!(c.0.is_empty());
        c.born(7, shape(64, 64, 28, 1), MB, 10);
        c.name(7, By::Write, false, 20);
        c.0.remove(&7);
        c.born(7, shape(64, 64, 28, 1), 2 * MB, 30);
        assert!(of(&c, 40)[0].contains("never named since made 1 of 2 MB"));
    }

    /// More kinds than the rows written out are summed up, so a list always adds up to its class.
    #[test]
    fn the_rows_left_out_are_summed_up() {
        let mut c = Census::default();
        for i in 0..30u32 {
            c.born(i as usize, shape(64 + u64::from(i), 64, 28, 1), u64::from(i + 1) * MB, 0);
        }
        let text = of(&c, 1);
        assert!(text[1].ends_with("6 other kinds 6 of 21 MB"), "{}", text[1]);
    }

    /// Off (the tests' environment does not set it): no guard, so no record and no line.
    #[test]
    fn off_keeps_nothing() {
        if std::env::var_os("LARP_TEX_CENSUS").is_some() {
            return;
        }
        assert!(!on() && open().is_none());
        born(1, shape(64, 64, 28, 1), MB);
        made_by(1, Location::caller());
        gone(1);
        assert!(CENSUS.lock().unwrap_or_else(|e| e.into_inner()).is_none());
    }
}
