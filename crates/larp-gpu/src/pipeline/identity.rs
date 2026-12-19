//! `LARP_PSO_IDENTITY` (launch; default off: nothing here runs, no field is filled): one line per
//! host pipeline at its first bind on a list, saying what the card was given, so that a profile
//! (Nsight, PIX) can be matched to our shaders without DRED or object names:
//!
//! - each stage's final code as SHA-256: the bytes `CreateXxxPipelineState` was given, after
//!   `shader_replace` and a native graphics program (the translator's own save, `LARP_SHADER_SAVE`,
//!   is from before the replacement, so it cannot say this);
//! - the root signature's SHA-256 (its serialized bytes, as the driver gets them);
//! - the pipeline's name on disk (`super::blobs::name`: its kind, root signature, code and state,
//!   the fingerprint the blob store keys by) and its object name (what `LARP_NAME_OBJECTS` gives
//!   the object: its stages and their programs);
//! - per stage its program, the title's name for it, the form (its own translation, a quad mask,
//!   the 64/64 or split mesh form, `LARP_SPEC`, through the lists) and whether a replacement or
//!   a native program gave its code; and `LARP_RECOMPILE=best`'s chosen set where the program is
//!   listed, with whether that set is what was bound;
//! - whether the driver made it from our cached blob or compiled it.
//!
//! `LARP_PSO_IDENTITY=best` says only the pipelines with a program `LARP_RECOMPILE=best` lists:
//! the evidence that a listed program was really bound in play (its first bind, by frame).
//!
//! Cost: off, a host pipeline carries `None` and its bind looks at that once per pipeline
//! change; on, the root signature is hashed when a pipeline is made and each stage's code once per
//! program and form at the first bind of a pipeline with it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::Shader;
use super::blobs::Outcome;
use super::host::HostPipeline;

/// What `LARP_PSO_IDENTITY` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// Every host pipeline (`1`, `on`, `all`).
    All,
    /// Only the ones with a program `LARP_RECOMPILE=best` lists (`best`).
    Best,
}

pub(crate) fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "all") => Mode::All,
        Some("best") => Mode::Best,
        _ => Mode::Off,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var("LARP_PSO_IDENTITY").ok().as_deref());
        if m != Mode::Off {
            tracing::info!(mode = ?m, "LARP_PSO_IDENTITY: each host pipeline's final code, root signature and name said at its first bind");
        }
        m
    })
}

/// The program number `LARP_RECOMPILE=best` keys by: the first 16 hex digits of a shader's hash
/// (a variant's `-ms64` and the like left off).
fn program_number(hash: &str) -> Option<u64> {
    u64::from_str_radix(hash.get(..16)?, 16).ok()
}

fn best_set_of(hash: &str) -> Option<String> {
    program_number(hash).and_then(larp_shader::emit::xcost::best_set).map(|s| format!("{s:?}"))
}

/// Whether a pipeline of `shaders` is said ([`Mode`]); asked once while it is made.
pub(crate) fn wanted(shaders: &[Arc<Shader>]) -> bool {
    wanted_in(mode(), shaders.iter().map(|s| s.hash.as_str()), best_set_of)
}

fn wanted_in<'a>(mode: Mode, hashes: impl IntoIterator<Item = &'a str>, best: impl Fn(&str) -> Option<String>) -> bool {
    match mode {
        Mode::Off => false,
        Mode::All => true,
        Mode::Best => hashes.into_iter().any(|h| best(h).is_some()),
    }
}

/// SHA-256 (FIPS 180-4) of `data`: the digest profilers and `dxc` tools name code by.
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let block = |h: &mut [u32; 8], b: &[u8]| {
        let mut w = [0u32; 64];
        for (i, word) in b.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    };
    let mut chunks = data.chunks_exact(64);
    for c in &mut chunks {
        block(&mut h, c);
    }
    let rest = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let n = if rest.len() < 56 { 64 } else { 128 };
    tail[n - 8..n].copy_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for c in tail[..n].chunks_exact(64) {
        block(&mut h, c);
    }
    let mut out = [0u8; 32];
    for (o, x) in out.chunks_exact_mut(4).zip(h) {
        o.copy_from_slice(&x.to_be_bytes());
    }
    out
}

fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// What a host pipeline keeps for its identity line, filled only while it is made with
/// [`wanted`] true.
pub(crate) struct Seed {
    kind: &'static str,
    /// Its name on disk (`super::blobs::name`).
    disk: String,
    /// SHA-256 of its serialized root signature.
    root: [u8; 32],
    /// How the driver made it.
    from: Outcome,
    /// Code the description adds of its own: the split form's amplification stage, the
    /// rectangle geometry stage.
    extra: Vec<(&'static str, [u8; 32])>,
    /// Stages whose code is a native graphics program's (`crate::native::graphics_code`), by
    /// stage index, with that code's SHA-256.
    native: Vec<(usize, [u8; 32])>,
    said: AtomicBool,
}

impl Seed {
    pub(crate) fn new(
        kind: &'static str,
        disk: &str,
        root: [u8; 32],
        from: Outcome,
        extra: Vec<(&'static str, [u8; 32])>,
        native: Vec<(usize, [u8; 32])>,
    ) -> Box<Seed> {
        Box::new(Seed { kind, disk: disk.to_owned(), root, from, extra, native, said: AtomicBool::new(false) })
    }
}

/// A host pipeline bound on a list (`crate::draw::State::bind`, at a pipeline change): its line,
/// the first time. Off: one look at a `None`.
#[inline]
pub(crate) fn bound(p: &HostPipeline) {
    if let Some(seed) = p.identity.as_deref()
        && !seed.said.load(Ordering::Relaxed)
        && !seed.said.swap(true, Ordering::Relaxed)
    {
        say(p, seed);
    }
}

/// The digests of code already hashed, by the shader (kept alive here, so its address is not
/// reused) and the form of its translation: a program is hashed once for all its pipelines.
type Memo = HashMap<(usize, bool, bool), (Arc<Shader>, [u8; 32])>;
static MEMO: Mutex<Option<Memo>> = Mutex::new(None);

fn code_digest(shader: &Arc<Shader>, quad: bool, lists: bool, code: &[u8]) -> [u8; 32] {
    let key = (Arc::as_ptr(shader) as usize, quad, lists);
    if let Some((_, d)) = MEMO.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key)) {
        return *d;
    }
    let d = sha256(code);
    MEMO.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, (shader.clone(), d));
    d
}

/// The form a stage runs, from its shader's name (`super::decl64_shader` and the like name their
/// variants) and its translation's kind.
pub(crate) fn form_of(hash: &str, quad: bool, lists: bool) -> String {
    let tail = hash.get(16..).unwrap_or("");
    let mut form = match tail {
        "" => "own".to_owned(),
        "-ms64" => "64/64 (decl64)".to_owned(),
        "-meshloop" => "mesh loop".to_owned(),
        "-spec" => "spec (LARP_SPEC)".to_owned(),
        "-quad-mask" => "quad mask stage".to_owned(),
        t if t.starts_with("-split") => format!("split ({})", &t[1..]),
        t => format!("variant {t}"),
    };
    if quad {
        form.push_str(" +quad mask");
    }
    if lists {
        form.push_str(" +through the lists");
    }
    form
}

/// The title's name of a program (`PS_<name>_<hash>_Wrapped`) in its container.
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end].iter().rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_')).map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// What `LARP_RECOMPILE=best` says of a stage: `-` for a program it does not list; else its set
/// and whether the code bound is that set's translation (its own form, no replacement, no native
/// code).
pub(crate) fn best_verdict(set: Option<&str>, form: &str, replaced: bool, native: bool) -> String {
    match set {
        None => "-".to_owned(),
        Some(set) if form == "own" && !replaced && !native => format!("{set} BOUND"),
        Some(set) => format!(
            "{set} listed but NOT bound ({})",
            if replaced {
                "a replacement's code"
            } else if native {
                "native code"
            } else {
                form
            }
        ),
    }
}

/// Listed programs bound with their chosen set so far (distinct).
static BEST_BOUND: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static SAID: AtomicU64 = AtomicU64::new(0);

fn say(p: &HostPipeline, seed: &Seed) {
    static HEADER: std::sync::Once = std::sync::Once::new();
    HEADER.call_once(|| {
        tracing::info!(
            target: "larp_gpu::pso_identity",
            host_wave32 = larp_shader::emit::host_uses_wave32(),
            nvidia = larp_shader::emit::host_nvidia(),
            fp16_full = larp_shader::emit::native_fp16_enabled(),
            f16_native = larp_shader::emit::xcost::f16_native(),
            recompile_best = larp_shader::emit::xcost::recompile_best_on(),
            "pso identity: process (host wave width, vendor and both precision options, as the translations below were made)"
        );
    });
    let mut stages = Vec::with_capacity(p.stages.len());
    let mut best_any = false;
    for (i, st) in p.stages.iter().enumerate() {
        let t = st.translated();
        let native = seed.native.iter().find(|(n, _)| *n == i).map(|(_, d)| *d);
        let digest = native.unwrap_or_else(|| code_digest(&st.shader, st.quad, st.lists, &t.dxil()));
        let form = form_of(&st.shader.hash, st.quad, st.lists);
        let replaced = match (t.replaced, t.replaced_by) {
            (false, _) => "-".to_owned(),
            (true, Some(path)) => path.display().to_string(),
            (true, None) => "yes".to_owned(),
        };
        let set = best_set_of(&st.shader.hash);
        let best = best_verdict(set.as_deref(), &form, t.replaced, native.is_some());
        if best.ends_with("BOUND")
            && let Some(n) = program_number(&st.shader.hash)
        {
            best_any = true;
            let mut b = BEST_BOUND.lock().unwrap_or_else(|e| e.into_inner());
            if !b.contains(&n) {
                b.push(n);
            }
        }
        // A compute program with native code switched on: each dispatch chooses (`crate::native`),
        // so the PSO bound there may be the native one, not this.
        let native_compute = (p.compute)
            .then(|| crate::native::NATIVES.iter().position(|n| n.hash == st.shader.hash))
            .flatten()
            .map(|n| crate::native::mode(n))
            .filter(|m| *m != crate::native::Mode::Off);
        stages.push(format!(
            "{} {} [{}] form={} replaced={} native={} best={} dxil_sha256={}",
            st.shader.stage,
            st.shader.hash,
            entry_name(&st.shader.container.get()).unwrap_or("?"),
            form,
            replaced,
            match (native.is_some(), native_compute) {
                (true, _) => "graphics program".to_owned(),
                (false, Some(m)) => format!("compute {m:?} (a dispatch may bind the native PSO)"),
                _ => "-".to_owned(),
            },
            best,
            hex(&digest),
        ));
    }
    let extra: Vec<String> = seed.extra.iter().map(|(k, d)| format!("{k} {}", hex(d))).collect();
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    let best_bound = if best_any { BEST_BOUND.lock().unwrap_or_else(|e| e.into_inner()).len() } else { 0 };
    tracing::info!(
        target: "larp_gpu::pso_identity",
        nth = n,
        frame = crate::frame::current(),
        kind = seed.kind,
        pso = %seed.disk,
        object = %p.name,
        root_sha256 = %hex(&seed.root),
        made = seed.from.word(),
        extra = %extra.join("; "),
        best_programs_bound = best_bound,
        stages = %stages.join(" | "),
        "pso identity: first bind"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(s: &str) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, o) in out.iter_mut().enumerate() {
            *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    }

    /// FIPS 180-4 / NIST CAVP vectors, the padding edges (55, 56 and 64 bytes) against the same
    /// message hashed in two blocks' worth, and a planted one-byte change the digest must show.
    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(sha256(b""), h("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
        assert_eq!(sha256(b"abc"), h("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
        assert_eq!(
            sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            h("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
        );
        assert_eq!(
            sha256(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
            h("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1")
        );
        assert_eq!(sha256(&vec![b'a'; 1_000_000]), h("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
        // Must fail: one byte changed.
        assert_ne!(sha256(b"abd"), h("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    }

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("x")), Mode::Off);
        assert_eq!(parse_mode(Some(" 1 ")), Mode::All);
        assert_eq!(parse_mode(Some("ON")), Mode::All);
        assert_eq!(parse_mode(Some("best")), Mode::Best);
    }

    /// Off: no pipeline is said (nothing is hashed or kept); `best`: only one with a listed
    /// program (the variant's name keeps its program's number). Must fail: `all` says one that
    /// lists none, `best` does not.
    #[test]
    fn only_the_asked_pipelines_are_said() {
        let listed = |h: &str| (program_number(h) == Some(0x8bbc_bda6_008e_aa37)).then(|| "set".to_owned());
        let plain = ["0123456789abcdef"];
        let with = ["0123456789abcdef", "8bbcbda6008eaa37"];
        let variant = ["8bbcbda6008eaa37-spec"];
        assert!(!wanted_in(Mode::Off, with, listed));
        assert!(wanted_in(Mode::All, plain, listed));
        assert!(!wanted_in(Mode::Best, plain, listed));
        assert!(wanted_in(Mode::Best, with, listed));
        assert!(wanted_in(Mode::Best, variant, listed));
    }

    #[test]
    fn a_stage_names_its_form_and_whether_the_chosen_set_is_bound() {
        assert_eq!(form_of("89a622617919c92a", false, false), "own");
        assert_eq!(form_of("89a622617919c92a-ms64", false, false), "64/64 (decl64)");
        assert_eq!(form_of("89a622617919c92a-splitl2d1", false, false), "split (splitl2d1)");
        assert_eq!(form_of("6539386abadf88c7", true, true), "own +quad mask +through the lists");
        assert_eq!(best_verdict(None, "own", false, false), "-");
        assert_eq!(best_verdict(Some("S"), "own", false, false), "S BOUND");
        // Must fail to say BOUND: a replacement, native code or another form runs.
        assert!(best_verdict(Some("S"), "own", true, false).contains("NOT bound (a replacement"));
        assert!(best_verdict(Some("S"), "own", false, true).contains("NOT bound (native"));
        assert!(best_verdict(Some("S"), "spec (LARP_SPEC)", false, false).contains("NOT bound (spec"));
    }

    #[test]
    fn the_title_name_is_read_from_the_container() {
        assert_eq!(entry_name(b"\0\x01PS_Fog_915ed81e_Wrapped\0"), Some("PS_Fog_915ed81e_Wrapped"));
        assert_eq!(entry_name(b"no name here"), None);
    }
}
