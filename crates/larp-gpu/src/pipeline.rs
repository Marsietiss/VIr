//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use larp_shader::emit::ports::ExportRounding;

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Its bytes (MEM-PRO2 round 3, `LARP_RAM_SHADER_CONTAINERS`: shared with its variants, and
    /// let go and read again from the book after the hold; off, a copy of its own as before).
    pub(crate) container: bytes::ShaderBytes,
    /// Whether it is one of the structure builder's ([`of_builder`]), read once.
    builder: OnceLock<bool>,
    translated: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// Its translation that reads every table constant view through the lists
    /// ([`Shader::lists_translated`]).
    lists: OnceLock<Option<Translated>>,
    /// Upstream #6005: its own translation without the replacement, made once if a pipeline
    /// with the replacement's code is refused by the host ([`Shader::translate_unreplaced`]).
    unreplaced: OnceLock<Option<Translated>>,
    /// `LARP_EXPORT_HALF`: the render targets whose colours its translations round
    /// ([`rounded_shader`]); none for every shader of [`SHADERS`].
    pub(crate) rounding: ExportRounding,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// The shared container for `bytes`.
pub(crate) fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    shader_placed(stage, bytes, full, None)
}

/// [`shader_hashed`] for a container read from the pipeline book at `place` (MEM-PRO2 round 3,
/// `LARP_RAM_SHADER_CONTAINERS`: its bytes may be let go and read again from there).
pub(super) fn shader_placed(stage: &'static str, bytes: &[u8], full: blake3::Hash, place: Option<bytes::Place>) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes::ShaderBytes::stored(bytes, place, *full.as_bytes()),
                builder: OnceLock::new(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                lists: OnceLock::new(),
                unreplaced: OnceLock::new(),
                rounding: ExportRounding::default(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// The replacement's file, where one was applied (`LARP_PSO_IDENTITY` names it).
    pub(crate) replaced_by: Option<&'static std::path::Path>,
    /// MEMORY-1 (`LARP_SHADER_DXIL_EVICT`, [`code`]): the host code when it can be let go and
    /// read again (then `host.dxil` is empty); `None`: it stays in `host.dxil`.
    pub(crate) code: Option<code::Code>,
}

impl Translated {
    /// Its host code (DXIL), read again if it was let go ([`code`]). Off: borrowed.
    pub(crate) fn dxil(&self) -> code::CodeRef<'_> {
        match &self.code {
            None => code::CodeRef::Borrowed(&self.host.dxil),
            // (FIRSTDRAW-1: a replacement's own bytes, there for the run.)
            Some(c) => match c.replacement() {
                Some(bytes) => code::CodeRef::Borrowed(bytes),
                None => code::CodeRef::Shared(c.get(|full, how| reload_code_rounded(full, how, c.rounding()))),
            },
        }
    }

    /// The size of its host code, without reading it again.
    pub(crate) fn dxil_len(&self) -> usize {
        self.code.as_ref().map_or(self.host.dxil.len(), code::Code::len)
    }
}

/// [`code`]: moves a translation's host code into a [`code::Code`] (switch on, default export
/// rounding, made by `how` from `container`). Off: as it was. Called by the thread that made `t`,
/// right after: where its code came from is that thread's last note ([`code_source`]).
fn evictable(mut t: Translated, how: code::How, container: &bytes::ShaderBytes, rounding: ExportRounding) -> Translated {
    if t.host.dxil.is_empty() || container.is_empty() {
        return t;
    }
    if code::on() && rounding.is_none() {
        let source = code_source(&t);
        t.code = Some(code::Code::new(std::mem::take(&mut t.host.dxil), how, container.hash()).with_source(source));
    } else if code::rounded_on() {
        // MEM-PRO2 round 3 (`LARP_RAM_DXIL_EVICT_ROUNDED`): a rounded form's, made again through
        // its own table by its rounding ([`reload_code_rounded`]).
        let source = code_source(&t);
        t.code = Some(code::Code::rounded(std::mem::take(&mut t.host.dxil), how, container.hash(), rounding).with_source(source));
    }
    t
}

/// FIRSTDRAW-1 (`LARP_SHADER_CODE_DIRECT`): where the code of `t`, which this thread just made, can
/// be read again without making the translation again.
fn code_source(t: &Translated) -> code::Source {
    let (place, replacement) = (larp_pipeline::take_place(), crate::shader_replace::take_applied());
    if !code::direct_on() {
        return code::Source::Translate;
    }
    if t.replaced {
        return replacement.filter(|r| *r == &t.host.dxil[..]).map_or(code::Source::Translate, code::Source::Replacement);
    }
    place.map_or(code::Source::Translate, |p| code::Source::kept(p, &t.host.dxil))
}

/// [`code`]: the host code of the table's container `full`, made again `how` it was first made
/// (the same `translate` through the shader cache; for the base, then its replacement).
fn reload_code(full: [u8; 32], how: code::How) -> Option<Vec<u8>> {
    let s = SHADERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&full)?.clone();
    reload_code_of(&s, how)
}

/// [`reload_code`] for the form of `rounding`: the table's container for the default, else its
/// rounded form's shader (MEM-PRO2 round 3, `LARP_RAM_DXIL_EVICT_ROUNDED`), made again the same way.
fn reload_code_rounded(full: [u8; 32], how: code::How, rounding: ExportRounding) -> Option<Vec<u8>> {
    if rounding.is_none() {
        return reload_code(full, how);
    }
    let s = ROUNDED_SHADERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&(full, rounding))?.clone();
    reload_code_of(&s, how)
}

/// The host code of `s`'s translation `how`, made again as it was first made.
fn reload_code_of(s: &Shader, how: code::How) -> Option<Vec<u8>> {
    let t = match how {
        code::How::Base => {
            let mut done = translate(&s.container.get(), false, s.through_lists(), s.rounding);
            if done.is_err()
                && let Some(t) = untranslated(&s.container.get(), &s.hash, s.stage)
            {
                done = Ok(t);
            }
            let mut t = done.ok()?;
            crate::shader_replace::apply_rounded(&s.hash, s.stage, s.rounding, &mut t.host);
            t
        }
        code::How::Quad => translate(&s.container.get(), true, false, s.rounding).ok()?,
        code::How::Lists => translate(&s.container.get(), false, true, s.rounding).ok()?,
        code::How::Unreplaced => translate(&s.container.get(), false, false, s.rounding).ok()?,
    };
    Some(t.host.dxil)
}

/// [`bytes`]' sweep (MEM-PRO2 round 3, `LARP_RAM_SHADER_CONTAINERS`): the container of every
/// shader of the table and of its variants' tables.
pub(crate) fn visit_containers(f: &mut dyn FnMut(&bytes::ShaderBytes)) {
    fn values<K>(table: &Mutex<Option<HashMap<K, Arc<Shader>>>>) -> Vec<Arc<Shader>> {
        table.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|m| m.values().cloned().collect()).unwrap_or_default()
    }
    fn made<K>(table: &Mutex<Option<HashMap<K, Option<Arc<Shader>>>>>) -> Vec<Arc<Shader>> {
        table.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|m| m.values().flatten().cloned().collect()).unwrap_or_default()
    }
    let mut all = values(&SHADERS);
    all.extend(values(&ROUNDED_SHADERS));
    all.extend(made(&SPEC_SHADERS));
    all.extend(made(&DECL64_SHADERS));
    all.extend(made(&SPLIT_SHADERS));
    for s in &all {
        f(&s.container);
    }
}

/// [`code`]'s sweep: every [`code::Code`] of the shader table's translations.
pub(crate) fn visit_codes(f: &mut dyn FnMut(&code::Code)) {
    let mut all: Vec<Arc<Shader>> =
        SHADERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|m| m.values().cloned().collect()).unwrap_or_default();
    // MEM-PRO2 round 3 (`LARP_RAM_DXIL_EVICT_ROUNDED`): and the rounded forms. Off: none.
    if code::rounded_on() {
        all.extend(ROUNDED_SHADERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().into_iter().flat_map(|m| m.values().cloned()));
    }
    for s in &all {
        for cell in [&s.translated, &s.quad, &s.lists, &s.unreplaced] {
            if let Some(Some(t)) = cell.get()
                && let Some(c) = &t.code
            {
                f(c);
            }
        }
    }
}

impl Shader {
    /// TRANSLATOR-2 1b (`crate::cachefill`): whether a pipeline takes this shader's code from a
    /// replacement, whose views are read through the lists ([`Shader::translated`]).
    pub(crate) fn through_lists(&self) -> bool {
        // (ROOT-VIEWS-GATE: or this program alone, `LARP_ROOT_VIEWS_FOR`.)
        (larp_shader::emit::direct_views() || larp_shader::emit::root_views_for_hash(&self.hash))
            && crate::shader_replace::has(&self.hash, self.stage)
    }

    /// Read only a finished translation. The census must never start a compile.
    pub(crate) fn cached_mesh_threads(&self) -> Option<u32> {
        let dxil = self.translated.get()?.as_ref()?.dxil();
        let c = larp_shader::Container::parse(&dxil).ok()?;
        let data = c.part(larp_shader::FourCC::PSV0)?.data;
        crate::mesh_batch::threads(data)
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        timed(
            &self.translated,
            || {
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                // A program with a replacement: its views read as the replacement's code reads
                // them, through the lists (`shader_replace::has`).
                // (PERF-PORT-1: only with `LARP_ROOT_VIEWS=1`; off, every program's one translation
                // reads them so, and no `shader-lists.dxil` entry is made.)
                // (ROOT-VIEWS-FIX-1: or any direct views, `larp_shader::emit::direct_views`; the same
                // as before with `LARP_DIRECT_ALONE` off.)
                let lists = self.through_lists();
                let mut done = translate(&self.container.get(), false, lists, self.rounding);
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&self.container.get(), &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("LARP_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let mut stem = format!("{}.{}", self.hash, self.stage);
                    if !self.rounding.is_none() {
                        stem += &format!(".round-{:02x}-{:02x}", self.rounding.cut, self.rounding.half);
                    }
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container.get());
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        // (RECOMP-1: a rewrite made for this pipeline's rounding of its colours alone)
                        let applied = crate::shader_replace::apply_rounded(&self.hash, self.stage, self.rounding, &mut t.host);
                        t.replaced = applied.is_some();
                        t.replaced_by = applied;
                        if without && applied.is_none() {
                            done = Err("it does not translate, and its replacement was refused".to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    // One of the title's known ones (#81): counted, and said in one line for all.
                    Err(e) if known::harmless(self.stage, &self.hash, e) => {
                        tracing::debug!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            "shader: does not translate, its pipelines' draws are dropped (known, harmless, see #81)"
                        );
                        known::met();
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&self.container.get());
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&self.container.get()).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok().map(|t| evictable(t, code::How::Base, &self.container, self.rounding))
            },
        )
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.container.get(), true, false, self.rounding);
                drop(zone);
                match done {
                    Ok(t) => {
                        let first = depth_first(&self.container.get());
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(evictable(t, code::How::Quad, &self.container, self.rounding))
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }

    /// Upstream #6005: the program's own translation without its replacement (as a program
    /// with none is translated), made once on first use and shared by every pipeline whose
    /// replacement's code the host refused (`host::HostPipeline::new`). None for a program
    /// that has no replacement or does not translate. (Ours has no quad mask variant of a
    /// replaced program, [`Shader::quad_translated`], so there is no variant of this.)
    pub(crate) fn translate_unreplaced(&self) -> Option<&Translated> {
        if !self.translated()?.replaced {
            return None;
        }
        timed(&self.unreplaced, || {
            let zone = larp_tracy::zone!("shader translation (PSO fallback)", "{} {}", self.stage, self.hash);
            let done = translate(&self.container.get(), false, false, self.rounding);
            drop(zone);
            match done {
                Ok(t) => {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    Some(evictable(t, code::How::Unreplaced, &self.container, self.rounding))
                }
                Err(error) => {
                    tracing::warn!(stage = self.stage, hash = %self.hash, %error, "shader fallback translation: does not translate");
                    None
                }
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        stage: &'static str,
        hash: &str,
        translated: Translated,
        unreplaced: Option<Translated>,
    ) -> Arc<Self> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        let fallback = OnceLock::new();
        if let Some(unreplaced) = unreplaced {
            let _ = fallback.set(Some(unreplaced));
        }
        Arc::new(Shader {
            stage,
            hash: hash.to_owned(),
            container: bytes::ShaderBytes::default(),
            builder: OnceLock::new(),
            translated: cell,
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: fallback,
            rounding: ExportRounding::default(),
        })
    }

    /// The translation that reads every table constant view through the lists
    /// (`larp_shader::emit::translate_with_lists`), made on first use: for a
    /// pipeline whose stages' root SRVs of those views pass the root signature's
    /// 64 dwords (`host::bindings`).
    pub(crate) fn lists_translated(&self) -> Option<&Translated> {
        timed(&self.lists, || {
            translate(&self.container.get(), false, true, self.rounding)
                .inspect_err(|e| tracing::warn!(hash = %self.hash, error = %e, "shader: no translation through the lists"))
                .ok()
                .map(|t| evictable(t, code::How::Lists, &self.container, self.rounding))
        })
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The translation [`quad_mask_stage`] makes its pixel stage from: `first`'s own, or with
/// `fallback` the one without its replacement (upstream #6005).
fn quad_mask_source(first: &Shader, fallback: bool) -> Option<&Translated> {
    if fallback { first.translate_unreplaced() } else { first.translated() }
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing. On a replacement fallback,
/// `fallback` makes its input signature from the same original translation
/// that the first stage will use (upstream #6005).
pub(crate) fn quad_mask_stage(first: &Shader, fallback: bool) -> Option<Arc<Shader>> {
    let source = quad_mask_source(first, fallback)?;
    let host = match larp_shader::emit::quad_mask_ps(&source.dxil()) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        replaced_by: None,
        code: None,
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask{}", first.hash, if fallback { "-fallback" } else { "" }),
        container: bytes::ShaderBytes::default(),
        builder: OnceLock::new(),
        translated,
        quad: OnceLock::new(),
        lists: OnceLock::new(),
        unreplaced: OnceLock::new(),
        rounding: ExportRounding::default(),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`), or with `lists` the one that
/// reads every table constant view through the lists
/// (`larp_shader::emit::translate_with_lists`); its colours rounded as `rounding` says.
fn translate(container: &[u8], quad_masked: bool, lists: bool, rounding: ExportRounding) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    // (FIRSTDRAW-1: no note of an earlier translation is taken for this one's, [`code_source`].)
    let _ = (larp_pipeline::take_place(), crate::shader_replace::take_applied());
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if quad_masked {
        crate::shader_cache::host_shader_quad_masked(container, rounding)?
    } else if lists {
        crate::shader_cache::host_shader_with_lists(container, rounding)?
    } else {
        crate::shader_cache::host_shader(container, rounding)?
    };
    Ok(native_half(host, programs))
}

/// The specialization variant of `container`'s translation (DC-SPEC-1): the
/// user-data dwords in `facts` folded to constants (`translate_spec`), the
/// console resources and stores flags as [`translate`] gives them.
///
/// (The kept entries hold no rounding in their key, so a program whose colours are rounded,
/// `LARP_EXPORT_HALF`, is translated each run.)
fn translate_spec(container: &[u8], facts: &[(u32, u32)], rounding: ExportRounding) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if rounding.is_none() {
        crate::shader_cache::host_shader_spec(container, facts)?
    } else {
        larp_shader::emit::ports::with_export_rounding(rounding, || larp_shader::emit::translate_spec(container, facts)).map_err(|e| e.to_string())?
    };
    Ok(native_half(host, programs))
}

/// The pixel programs whose colours are rounded for their pipelines' targets
/// ([`rounded_shader`]), by (container hash, rounding).
static ROUNDED_SHADERS: Mutex<Option<HashMap<([u8; 32], ExportRounding), Arc<Shader>>>> = Mutex::new(None);

/// `LARP_EXPORT_HALF` (TRANSLATOR-2, plan row A9k): the `Shader` a pipeline with these targets
/// runs in place of its pixel program `base`: the same container, stage and name, its
/// translations (its own, through the lists, quad masked) made on first use with the colours of
/// the targets `rounding` names rounded as the console's half form rounds them. `None` (the
/// program as it is) where no target is named, for other stages, for a variant of another kind,
/// and for a program whose code is a replacement's, which is written for the 32-bit form.
pub(crate) fn rounded_shader(base: &Arc<Shader>, rounding: ExportRounding) -> Option<Arc<Shader>> {
    if rounding.is_none()
        || base.stage != "pixel"
        || base.hash.len() != 16
        || !base.rounding.is_none()
        || crate::shader_replace::has(&base.hash, base.stage)
    {
        return None;
    }
    Some(rounded_once(base, rounding))
}

/// [`rounded_shader`] where one is due: one shader for a program and rounding.
fn rounded_once(base: &Arc<Shader>, rounding: ExportRounding) -> Arc<Shader> {
    let key = (base.container.hash(), rounding);
    let mut made = ROUNDED_SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let shader = made.get_or_insert_with(HashMap::new).entry(key).or_insert_with(|| {
        Arc::new(Shader {
            stage: base.stage,
            hash: base.hash.clone(),
            container: base.container.derived(),
            builder: OnceLock::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding,
        })
    });
    shader.clone()
}

/// Spec variant shaders made, by (container hash, facts digest, rounding): the shared
/// `Shader` whose translation is the folded one, so every pipeline with the
/// same program and the same invariant values reuses it and its disk entry.
/// `None` cached: the program does not translate with the facts, or comes out as
/// it is (the general program is used, and it is not tried again every draw).
static SPEC_SHADERS: Mutex<Option<HashMap<([u8; 32], [u8; 32], ExportRounding), Option<Arc<Shader>>>>> = Mutex::new(None);

/// The `Shader` a specialization variant binds in place of `base`: the same
/// container and stage, its translation the folded one ([`translate_spec`]), a
/// hash of its own (`-spec`) so logs and card times name it apart from the
/// general program. Its user-data list is the general program's (the folded
/// dwords stay bound), so it is a drop-in for the same root signature. `None`
/// for a replacement's code (no translation to fold) or one that does not
/// translate with the facts.
pub(crate) fn spec_shader(base: &Arc<Shader>, facts: &[(u32, u32)]) -> Option<Arc<Shader>> {
    let general = base.translated()?;
    if general.replaced {
        return None;
    }
    let key = (
        base.container.hash(),
        crate::shader_cache::spec_facts_digest(facts),
        base.rounding,
    );
    let mut made = SPEC_SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(hit) = made.get(&key) {
        return hit.clone();
    }
    let out = match translate_spec(&base.container.get(), facts, base.rounding) {
        Ok(t) if t.host.dxil[..] == *general.dxil() => {
            tracing::info!(hash = %base.hash, "spec: the program is the same with its facts folded, no variant is made");
            None
        }
        Ok(t) => {
            tracing::info!(hash = %base.hash, facts = facts.len(), dxil = t.host.dxil.len(), general = general.dxil_len(), "spec: variant translated");
            KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Some(Arc::new(Shader {
                stage: base.stage,
                hash: format!("{}-spec", base.hash),
                container: base.container.derived(),
                builder: OnceLock::new(),
                translated: OnceLock::from(Some(t)),
                quad: OnceLock::new(),
                // PERF-PORT-1 (LARP_ROOT_VIEWS): the general program's translation through the lists,
                // made on first use: a drop-in for the same root signature, as `quad` is.
                lists: OnceLock::new(),
                unreplaced: OnceLock::new(),
                rounding: base.rounding,
            }))
        }
        Err(e) => {
            tracing::warn!(hash = %base.hash, error = %e, "spec: program does not translate with its facts, the general program is used");
            None
        }
    };
    made.insert(key, out.clone());
    out
}

/// FORM-ALT-1 (`crate::formalt`): the `Shader` that stands in `base`'s place in a pipeline's second
/// form: the same program under the same name, its translation `host` (and `lists`, through the
/// lists), made with other switches. What was read from the console code is `base`'s. It has no
/// quad mask variant and no translation without its replacement: neither is ever asked of it.
pub(crate) fn form_shader(
    base: &Shader,
    host: larp_shader::emit::HostShader,
    lists: Option<larp_shader::emit::HostShader>,
    replaced: bool,
) -> Option<Arc<Shader>> {
    let of = |t: &Translated, host, replaced| Translated {
        host,
        used: t.used.clone(),
        stores: t.stores,
        stores_by_address: t.stores_by_address,
        stores_images: t.stores_images,
        threads: t.threads,
        replaced,
        replaced_by: t.replaced_by.filter(|_| replaced),
        code: None,
    };
    let own = base.translated()?;
    Some(Arc::new(Shader {
        stage: base.stage,
        hash: base.hash.clone(),
        container: base.container.derived(),
        builder: OnceLock::new(),
        translated: OnceLock::from(Some(of(own, host, replaced))),
        quad: OnceLock::from(None),
        lists: OnceLock::from(lists.map(|l| of(own, l, false))),
        unreplaced: OnceLock::from(None),
        rounding: base.rounding,
    }))
}

/// 64/64 variant shaders made (`LARP_MESH_REPACK=variant`, GPU-RECOMPILE-2), by container hash;
/// `None` cached: the program does not translate as the variant (the program's own is used).
static DECL64_SHADERS: Mutex<Option<HashMap<[u8; 32], Option<Arc<Shader>>>>> = Mutex::new(None);

/// The `Shader` the 64/64 variant binds in place of mesh program `base`: the same container
/// and stage, its translation `larp_shader::emit::translate_decl64`, hash `<hash>-ms64` (its
/// own pipeline key, blob and card-time rows). `None` for a replacement's code, a program the
/// variant does not change (the repack's admission refuses it: nothing to gain), or one that
/// does not translate.
pub(crate) fn decl64_shader(base: &Arc<Shader>) -> Option<Arc<Shader>> {
    let general = base.translated()?;
    if general.replaced {
        return None;
    }
    let key = base.container.hash();
    let mut made = DECL64_SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(hit) = made.get(&key) {
        return hit.clone();
    }
    let out = (|| {
        use larp_shader::{Container, FourCC};
        crate::descriptor::host::probe_view_limit();
        let container = base.container.get();
        let c = Container::parse(&container).map_err(|e| e.to_string())?;
        let programs = match c.part(FourCC::DXIL) {
            Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
            None => Vec::new(),
        };
        let host = crate::shader_cache::host_shader_decl64(&container)?;
        Ok::<_, String>(native_half(host, programs))
    })();
    let out = match out {
        Ok(t) if t.host.dxil[..] == *general.dxil() => {
            tracing::info!(hash = %base.hash, "mesh_repack variant: the 64/64 translation equals the program's own (not admitted): none made");
            None
        }
        Ok(t) => Some(Arc::new(Shader {
            stage: base.stage,
            hash: format!("{}-ms64", base.hash),
            container: base.container.derived(),
            builder: OnceLock::new(),
            translated: OnceLock::from(Some(t)),
            quad: OnceLock::new(),
            // PERF-PORT-1 (LARP_ROOT_VIEWS): none. The general program read through the lists is not
            // this variant (another group size); `host::bindings` keeps such a stage's root views.
            lists: OnceLock::from(None),
            unreplaced: OnceLock::new(),
            rounding: ExportRounding::default(),
        })),
        Err(e) => {
            tracing::warn!(hash = %base.hash, error = %e, "mesh_repack variant: the program does not translate at 64/64, its own is used");
            None
        }
    };
    made.insert(key, out.clone());
    out
}

/// Split-form shaders made (`LARP_MESH_REPACK=split|split-loop`, GPU-RECOMPILE-3 route 1), by
/// (container hash, K, loop); `None` cached: the program does not translate in the split form.
static SPLIT_SHADERS: Mutex<Option<HashMap<([u8; 32], u32, bool, u32), Option<Arc<Shader>>>>> = Mutex::new(None);

/// The `Shader` the split form binds in place of mesh program `base` for a draw whose records
/// were cut into `k` runs each: the same container and stage, its translation
/// `larp_shader::emit::translate_split64` (64 threads; `loop_passes`: 32 looping twice), hash
/// `<hash>-split<K>` / `<hash>-splitl<K>`, which names the amplification stage the pipeline
/// takes (`host::split_amp`). `None` for a replacement's code or one that does not translate.
/// `d` > 0: the instance-packed form (K = 2^d; hash `<hash>-split<K>d<d>`).
pub(crate) fn split_shader(base: &Arc<Shader>, k: u32, loop_passes: bool, d: u32) -> Option<Arc<Shader>> {
    let general = base.translated()?;
    if general.replaced || !(1..=4).contains(&k) {
        return None;
    }
    let key = (base.container.hash(), k, loop_passes, d);
    let mut made = SPLIT_SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if let Some(hit) = made.get(&key) {
        return hit.clone();
    }
    // The translation is the same for every K (K is the stage before it); the disk cache
    // (`host_shader_split64`) holds it once.
    let out = (|| {
        use larp_shader::{Container, FourCC};
        crate::descriptor::host::probe_view_limit();
        let container = base.container.get();
        let c = Container::parse(&container).map_err(|e| e.to_string())?;
        let programs = match c.part(FourCC::DXIL) {
            Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
            None => Vec::new(),
        };
        let host = crate::shader_cache::host_shader_split64(&container, loop_passes, d)?;
        Ok::<_, String>(native_half(host, programs))
    })();
    let out = match out {
        Ok(t) => Some(Arc::new(Shader {
            stage: base.stage,
            // route 2 alone: no "-split" in the name, so `host::split_amp` gives no amplification stage
            hash: if d == crate::mesh_repack::LOOP_D {
                format!("{}-meshloop", base.hash)
            } else {
                format!(
                    "{}-split{}{k}{}",
                    base.hash,
                    if loop_passes { "l" } else { "" },
                    if d == crate::mesh_repack::WAVE_D { "w".to_owned() } else if d > 0 { format!("d{d}") } else { String::new() }
                )
            },
            container: base.container.derived(),
            builder: OnceLock::new(),
            translated: OnceLock::from(Some(t)),
            quad: OnceLock::new(),
            // PERF-PORT-1 (LARP_ROOT_VIEWS): none, as for the 64/64 variant (the general program is
            // not the split form its amplification stage feeds).
            lists: OnceLock::from(None),
            unreplaced: OnceLock::new(),
            rounding: ExportRounding::default(),
        })),
        Err(e) => {
            tracing::warn!(hash = %base.hash, error = %e, "mesh_repack split: the program does not translate in the split form, its own is used");
            None
        }
    };
    made.insert(key, out.clone());
    out
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    use larp_shader::HwStage;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let stores_images = programs.is_empty() || programs.iter().any(stores_images);
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated { host, used, stores, stores_by_address, stores_images, threads, replaced: false, replaced_by: None, code: None }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use larp_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    *shader.builder.get_or_init(|| {
        let container = shader.container.get();
        let Ok(c) = Container::parse(&container) else {
            return false;
        };
        c.part(FourCC::DXIL)
            .and_then(|part| larp_shader::native_programs(part.data).ok())
            .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
    })
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
fn stores(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to a texture through unordered
/// access: an image store or atomic, or code that does not decode. With
/// [`stores`] these are all of a program's unordered-access writes.
fn stores_images(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Mimg) && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

/// `LARP_AMORTIZE`: whether a program may reach a view through an index no
/// bind can evaluate (one it reads from memory, computes, or takes from a
/// per-lane fetch; an address from no root parameter): the views it can store
/// to are then not all named by the layer, so the program is not skipped.
/// Made once per program from its console code with the translator's own
/// resource tracing (`larp_shader::resource::track`; the translation is
/// untouched, so no translated shader on disk changes), and kept. A program
/// that does not build, trace or parse counts as picking.
pub(crate) fn picks_by_memory(shader: &Shader) -> bool {
    let known = PICKS_KEPT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&shader.hash).copied());
    if let Some(known) = known {
        return known;
    }
    // `LARP_FRAME_GRAPH_PICKS_ASYNC=1`: not traced on this (recording) thread; queued for a
    // thread of its own and answered as picking (the conservative answer every caller
    // already gives a program that does not build) until that thread has kept it.
    if picks_async() {
        queue_picks(shader);
        return true;
    }
    let picks = container_picks_by_memory(&shader.container.get());
    PICKS_KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(shader.hash.clone(), picks);
    picks
}

/// [`picks_by_memory`]'s answers, by program hash, once traced.
static PICKS_KEPT: Mutex<Option<HashMap<String, bool>>> = Mutex::new(None);

/// `LARP_FRAME_GRAPH_PICKS_ASYNC=1` (PRO6 CPU-SPIKES, off unless set; read once): the
/// console-code trace behind [`picks_by_memory`] (build, structure, resource tracking:
/// 20-250 ms a program) leaves the thread that records lists. Measured (pc5-st-tracy,
/// LARP_FRAME_GRAPH=1, 18 Dec): `framegraph_note` asks it at every draw and dispatch while
/// armed, so the first use of each program ran the trace on the list-translating threads,
/// four of them at once on the same program, and the frame waited for them (337 and
/// 473 ms frames; a 20 s freeze while threads 1-4 traced ~27 s of programs). With it on, a
/// program not traced yet is answered as picking (its views not all named: the census,
/// the frame graph and LARP_AMORTIZE then call their verdict incomplete, as for a program
/// that does not build), and one thread of ours traces it once for the next ask.
/// Runtime-only (`LARP_FRAME_GRAPH` prefix in the warm manifest): no pipeline changes.
fn picks_async() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_PICKS_ASYNC.with(std::cell::Cell::get) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FRAME_GRAPH_PICKS_ASYNC").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_PICKS_ASYNC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Queues `shader` for the tracing thread once (programs queued or kept are not queued
/// again); starts the thread at the first.
fn queue_picks(shader: &Shader) {
    static QUEUED: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    static SEND: OnceLock<Option<Mutex<std::sync::mpsc::Sender<(String, Vec<u8>)>>>> = OnceLock::new();
    if !QUEUED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(shader.hash.clone()) {
        return;
    }
    let send = SEND.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<(String, Vec<u8>)>();
        std::thread::Builder::new()
            .name("larp-picks".into())
            .spawn(move || {
                while let Ok((hash, container)) = receive.recv() {
                    let picks = container_picks_by_memory(&container);
                    PICKS_KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(hash, picks);
                }
            })
            .map_err(|e| tracing::warn!(error = %e, "LARP_FRAME_GRAPH_PICKS_ASYNC: no thread to trace programs; they stay picking"))
            .ok()
            .map(|_| Mutex::new(send))
    });
    if let Some(send) = send {
        let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send((shader.hash.clone(), shader.container.get().to_vec()));
    }
}

fn container_picks_by_memory(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return true;
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return true;
    };
    match larp_shader::native_programs(part.data) {
        Ok(programs) if !programs.is_empty() => programs.iter().any(program_picks_by_memory),
        _ => true,
    }
}

fn program_picks_by_memory(program: &larp_shader::NativeProgram) -> bool {
    let Ok(p) = larp_shader::spill::build(program) else {
        return true;
    };
    let st = larp_shader::structure::structure(&p);
    match larp_shader::resource::track(&p, &program.layout, program.stage, st.as_ref().ok()) {
        Ok(res) => has_unresolved_views(&res),
        Err(_) => true,
    }
}

/// Whether every view program `shader` reaches is one a
/// bind names by its table entry or root view: none picked by an index no bind evaluates (as
/// [`picks_by_memory`]) and none indexed by a root constant (`root_indexed_views`: a table entry
/// is named by its first view alone, which would hide the others). A program that does not
/// build, trace or parse does not. Known only once made: `None` hands it to a worker thread of
/// its own (a program's trace takes tens to hundreds of milliseconds, never on a recording
/// thread) and the caller counts the program's views as not all seen until then.
pub(crate) fn views_named(shader: &Arc<Shader>) -> Option<bool> {
    /// Per program: made (`Some`), or handed to the worker (`None`).
    static KEPT: Mutex<Option<HashMap<String, Option<bool>>>> = Mutex::new(None);
    static WORKER: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Arc<Shader>>>>> = OnceLock::new();
    {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        let map = kept.get_or_insert_with(HashMap::new);
        if let Some(known) = map.get(&shader.hash) {
            return *known;
        }
        map.insert(shader.hash.clone(), None);
    }
    let worker = WORKER.get_or_init(|| {
        let (send, take) = std::sync::mpsc::channel::<Arc<Shader>>();
        std::thread::Builder::new()
            .name("larp widen views".into())
            .spawn(move || {
                for s in take {
                    let named = container_views_named(&s.container.get());
                    KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(s.hash.clone(), Some(named));
                }
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match worker {
        Some(send) => {
            let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send(shader.clone());
        }
        None => {
            KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(shader.hash.clone(), Some(false));
        }
    }
    None
}

fn container_views_named(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return false;
    };
    match larp_shader::native_programs(part.data) {
        Ok(programs) if !programs.is_empty() => programs.iter().all(program_views_named),
        _ => false,
    }
}

fn program_views_named(program: &larp_shader::NativeProgram) -> bool {
    let Ok(p) = larp_shader::spill::build(program) else {
        return false;
    };
    let st = larp_shader::structure::structure(&p);
    match larp_shader::resource::track(&p, &program.layout, program.stage, st.as_ref().ok()) {
        Ok(res) => !has_unresolved_views(&res) && res.root_indexed_views.is_empty(),
        Err(_) => false,
    }
}

/// Whether some resource descriptor of `res` is reached through an index
/// that is not a root constant of the bind (`root_indexed_views` are those,
/// each from one such descriptor): a loaded one at a computed address, a
/// per-lane fetched one, one built around an address no root parameter gives.
pub(crate) fn has_unresolved_views(res: &larp_shader::resource::Resources) -> bool {
    res.descriptors.iter().filter(|d| picked_view(res, d)).count() > res.root_indexed_views.len()
}

/// Whether `d` is a resource of `res` reached through a computed index or address (a root
/// constant's too: [`has_unresolved_views`]).
fn picked_view(res: &larp_shader::resource::Resources, d: &larp_shader::resource::Descriptor) -> bool {
    use larp_shader::resource::{MEMORY, Role, Source};
    d.role == Role::Resource
        && d.source.leaves().into_iter().any(|leaf| match leaf {
            Source::Loaded { load, .. } => match res.scalar.binary_search_by_key(load, |(site, _)| *site) {
                Ok(i) => res.scalar[i].1.param == MEMORY || res.scalar[i].1.dynamic.is_some(),
                Err(_) => true,
            },
            Source::Fetched { .. } => true,
            Source::Built { address, .. } => address.param == MEMORY,
            _ => false,
        })
}

/// `LARP_AMORTIZE`: [`picks_by_memory`] for the views a program stores into alone: whether one
/// of them is reached by an index no bind can evaluate. What a program only reads by such an
/// index is no output of it, and a program that reads so can still be skipped. Made once a
/// program on the thread that asks (the listed programs only), and kept.
pub(crate) fn stores_by_picked_view(shader: &Shader) -> bool {
    static KEPT: Mutex<Option<HashMap<String, bool>>> = Mutex::new(None);
    let known = KEPT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&shader.hash).copied());
    known.unwrap_or_else(|| {
        let picks = container_stores_by_picked_view(&shader.container.get());
        KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(shader.hash.clone(), picks);
        picks
    })
}

/// (what does not build, trace or parse counts as storing so)
fn container_stores_by_picked_view(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC};
    let programs = Container::parse(container).ok().and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok());
    programs.filter(|p| !p.is_empty()).is_none_or(|programs| {
        programs.iter().any(|program| {
            let Ok(p) = larp_shader::spill::build(program) else { return true };
            let st = larp_shader::structure::structure(&p);
            let Ok(res) = larp_shader::resource::track(&p, &program.layout, program.stage, st.as_ref().ok()) else { return true };
            // (a pick by a root constant is evaluated at the bind; with every pick one of those none is unknown)
            has_unresolved_views(&res)
                && res.descriptors.iter().filter(|d| picked_view(&res, d)).any(|d| {
                    let name = p.blocks[d.site.0].insts[d.site.1].name();
                    name.is_empty() || name.contains("store") || name.contains("atomic")
                })
        })
    })
}

/// Whether a console program can store through a raw address (title
/// memory by address, `memory.rs`): a flat, global or scalar-memory store
/// or atomic, or code that is not all known. A program that reads by
/// address and stores only through its views writes no copy of title
/// memory by address.
fn stores_by_address(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
            }
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
    /// Its mesh prepass pipelines ([`prepass_pipelines`]), made when a draw first asks.
    prepass: OnceLock<Option<(Arc<make::Pending>, Arc<make::Pending>, Arc<PrepassForms>)>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// WARMFIRST (`LARP_LOAD_AHEAD`, on unless `0`): the title's list set `this` (on the title's
/// thread, at the call, while threads of ours translate the list later): its host pipeline, if it
/// is not made nor queued, is queued on the workers now, ahead of the draw that asks for it.
/// Off: one load.
pub(crate) fn load_ahead(this: This) {
    if this.is_null() || !make::load_ahead_on() {
        return;
    }
    make::load_ahead(&pipeline(this).host);
}

/// The base pending of a title pipeline by its address (DC-SPEC-1: the spec
/// variant is built from it, `make::Pending::spec_of`). `None` for a null
/// address. The pending is kept for the process lifetime (`Pipeline.host`).
pub(crate) fn pending(this: usize) -> Option<Arc<make::Pending>> {
    if this == 0 {
        return None;
    }
    Some(pipeline(this as This).host.clone())
}

/// Non-blocking peek of a title pipeline's host pipeline: returns `Some` only
/// if it is already made, without queuing, waiting, or advancing drop tracking.
/// Used by read-only draw probes so a single draw call never invokes
/// [`make::ready`] twice before `prepare`.
pub(crate) fn peek_host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::peek(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// `LARP_MESH_PREPASS=<hash>+<hash>...` (or `all`; ported from `vfrcp/Larp-vfrcp` `d66754e0`
/// and `4dc383f5`, GPL-3.0-or-later): the mesh programs (each named by the start of its hash,
/// as the log prints it) whose draws run as a prepass: their compute form over the draw's
/// groups, then their thin mesh form (`larp_shader::emit::translate_mesh_prepass`). `1`:
/// [`PREPASS_DEFAULT`]. Unset, empty or `0`: none (a release run set `1` until 21 Dec).
fn prepass_listed(hash: &str) -> bool {
    prepass_list().iter().any(|h| h == "all" || hash.starts_with(h.as_str()))
}

/// [`prepass_listed`]'s list.
fn prepass_list() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        let list = prepass_list_of(&std::env::var("LARP_MESH_PREPASS").unwrap_or_default());
        if list.is_empty() {
            tracing::info!("mesh prepass: off (LARP_MESH_PREPASS=0){}", larp_core::switch::default_note("LARP_MESH_PREPASS"));
        }
        list
    })
}

/// What `LARP_MESH_PREPASS=1` names: the two programs whose prepass pays in the port's source
/// (vfrcp's own measurement: the others it tried gained nothing).
const PREPASS_DEFAULT: [&str; 2] = ["df4b2c77", "a6a6702e"];

/// [`prepass_list`] of the variable's text. A hash is named by its first 4 to 16 hex digits
/// (as in `LARP_MESH_LOOP_SKIP`: a `0` or `1` is the switch's word, not a hash); an item that is
/// none of these names nothing.
fn prepass_list_of(text: &str) -> Vec<String> {
    let mut list = Vec::new();
    for item in text.split(['+', ',', ' ']).map(|h| h.trim().to_ascii_lowercase()) {
        match item.as_str() {
            "1" | "on" | "true" | "yes" => list.extend(PREPASS_DEFAULT.map(str::to_owned)),
            "all" => list.push(item),
            h if (4..=16).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit()) => list.push(item),
            _ => {}
        }
    }
    list
}

/// FIRSTDRAW-1: what reading host code again costs, on a player's own shaders.
#[cfg(test)]
mod reload_bench {
    use super::*;
    use std::time::{Duration, Instant};

    /// `LARP_BENCH_BOOK=<created-shaders.bin> LARP_CACHE_RECORDS=1 LARP_TEST_NO_HOST=1
    /// LARP_SHADER_REPLACE=0 cargo test -p larp-gpu --lib reload_bench -- --ignored --nocapture`
    /// (no replacement shaders lie beside a test program): the book is only read, the
    /// translations go to a folder of the test's own. Translates [`PROGRAMS`] of the book, lets
    /// their code go and reads it again: straight from the cache's file, and the way before
    /// (the console container from the book, then the whole translation call), and checks that
    /// both give the same bytes.
    #[test]
    #[ignore = "needs a player's pipeline book (LARP_BENCH_BOOK)"]
    fn reading_host_code_again_both_ways() {
        const PROGRAMS: usize = 48;
        let book = std::path::PathBuf::from(std::env::var_os("LARP_BENCH_BOOK").expect("LARP_BENCH_BOOK"));
        let dir = std::env::temp_dir().join(format!("larp-reload-bench-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::shader_replace::open("").unwrap();
        crate::shader_cache::use_shader_cache(dir.clone());
        let bytes = std::fs::read(&book).unwrap();
        let mut all = Vec::new();
        created::visit_shaders(&bytes, |hash, container| {
            all.push((hash, container, container.as_ptr() as u64 - bytes.as_ptr() as u64 - 4));
        });
        let file: Arc<std::path::Path> = Arc::from(book.as_path());
        let step = (all.len() / PROGRAMS).max(1);
        let mut shaders = Vec::new();
        let (mut left_out, mut other) = (0, 0);
        for &(hash, container, at) in all.iter().step_by(step) {
            let s = shader_placed("compute", container, hash, Some(bytes::Place { file: file.clone(), at }));
            match s.translated().map(|t| t.code.as_ref().is_some_and(code::Code::is_direct)) {
                Some(true) => shaders.push(s),
                Some(false) => other += 1,
                None => left_out += 1,
            }
        }
        println!("{} programs of {}; not translated {left_out}, without a place {other}", shaders.len(), all.len());
        assert_eq!(other, 0, "a translation without its place in the cache");
        assert!(shaders.len() > PROGRAMS / 2);
        drop(all);
        drop(bytes);
        let (mut before, mut direct) = ([Duration::ZERO; 2], [Duration::ZERO; 2]);
        let (mut n, mut size) = (0u32, 0usize);
        for round in 0..4 {
            for s in &shaders {
                let c = s.translated().unwrap().code.as_ref().unwrap();
                let mut old = |spent: &mut [Duration; 2]| {
                    s.container.evict_if_cold(u32::MAX);
                    let t = Instant::now();
                    let code = reload_code_of(s, code::How::Base).expect("made again");
                    let t = t.elapsed();
                    *spent = [spent[0] + t, spent[1].max(t)];
                    code
                };
                let mut new = |spent: &mut [Duration; 2]| {
                    s.container.evict_if_cold(u32::MAX);
                    c.evict_if_cold(u32::MAX);
                    let t = Instant::now();
                    let code = s.translated().unwrap().dxil().to_vec();
                    let t = t.elapsed();
                    *spent = [spent[0] + t, spent[1].max(t)];
                    code
                };
                // each way first in turn, so that neither has the files read for it by the other
                let (a, b) = if round % 2 == 0 { let a = old(&mut before); (a, new(&mut direct)) } else { let b = new(&mut direct); (old(&mut before), b) };
                assert_eq!(a, b, "{}", s.hash);
                n += 1;
                size += a.len();
            }
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!(
            "host code read again {n} times, {} KB each: the way before {:.2} ms each (longest {:.1}), from its file {:.3} ms each (longest {:.1})",
            size / n as usize / 1024,
            ms(before[0]) / f64::from(n),
            ms(before[1]),
            ms(direct[0]) / f64::from(n),
            ms(direct[1])
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert!(direct[0] < before[0]);
    }
}

// Process-wide counters and cached switches need a fresh test process.
#[cfg(test)]
pub(crate) fn isolated_pipeline_test(env: &[(&str, &str)], check: impl FnOnce()) {
    const CHILD: &str = "TEST_LARP_PIPELINE";
    let thread = std::thread::current();
    let name = thread.name().expect("named libtest thread");
    if std::env::var(CHILD).as_deref() == Ok(name) {
        check();
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--test-threads=1"])
        .env(CHILD, name)
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("test result: ok. 1 passed;"),
        "{stdout}\n{}", String::from_utf8_lossy(&out.stderr)
    );
}

#[cfg(test)]
mod prepass_list_tests {
    use super::prepass_list_of;

    #[test]
    fn a_prepass_list_is_off_words_the_default_two_or_hashes() {
        for off in ["", " ", "0", "off", "false", "no", "abc", "df4b2c7z", "0123456789abcdef0"] {
            assert!(prepass_list_of(off).is_empty(), "{off:?} names a program");
        }
        for on in ["1", "on", " ON "] {
            assert_eq!(prepass_list_of(on), ["df4b2c77", "a6a6702e"], "{on:?}");
        }
        assert_eq!(prepass_list_of("DF4B2C77+c89489af,fe66"), ["df4b2c77", "c89489af", "fe66"]);
        assert_eq!(prepass_list_of("all"), ["all"]);
    }
}

/// Whether `LARP_MESH_PREPASS` names any program and runs are held (`crate::list::thin`; off
/// by default because `LARP_MESH_PREPASS` is off by default; when `LARP_MESH_PREPASS` names
/// programs, `LARP_MESH_PREPASS_RUNS=0` disables held runs so each prepass waits alone).
pub(crate) fn prepass_on() -> bool {
    static RUNS: OnceLock<bool> = OnceLock::new();
    !prepass_list().is_empty()
        && *RUNS.get_or_init(|| {
            std::env::var("LARP_MESH_PREPASS_RUNS")
                .map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        })
}

/// A mesh program's prepass forms: the compute form and the thin mesh form as shaders of
/// their own (their translations made), and the layout of a group's record.
pub(crate) struct PrepassForms {
    compute: Arc<Shader>,
    thin: Arc<Shader>,
    pub(crate) layout: larp_shader::emit::PrepassLayout,
    /// The title's program they were made of.
    pub(crate) hash: String,
}

/// Each listed mesh program's prepass forms, by hash; `None` where they do not translate.
static PREPASS_FORMS: Mutex<Option<HashMap<String, Option<Arc<PrepassForms>>>>> = Mutex::new(None);

/// Whether a mesh program's prepass forms are known ([`prepass_forms`]).
enum Forms {
    /// Being translated by a worker: its draws run as before meanwhile.
    Pending,
    /// Made (`None`: it has none).
    Known(Option<Arc<PrepassForms>>),
}

/// Mesh programs whose prepass forms a worker translates now, by hash.
static PREPASS_PENDING: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
/// The workers' queue ([`prepass_forms`]).
static PREPASS_QUEUE: Mutex<Option<std::sync::mpsc::Sender<Arc<Shader>>>> = Mutex::new(None);
/// Threads that translate prepass forms (in the background: a draw never waits for them).
const PREPASS_WORKERS: usize = 2;

/// The prepass forms of `mesh` if [`prepass_listed`] names it: translated by a worker the
/// first time a draw asks ([`Forms::Pending`] until then).
fn prepass_forms(mesh: &Arc<Shader>) -> Forms {
    if mesh.stage != "mesh" || !prepass_listed(&mesh.hash) {
        return Forms::Known(None);
    }
    if let Some(known) = PREPASS_FORMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .get(&mesh.hash)
    {
        return Forms::Known(known.clone());
    }
    {
        let mut pending = PREPASS_PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.get_or_insert_with(Default::default).insert(mesh.hash.clone()) {
            return Forms::Pending;
        }
    }
    let mut queue = PREPASS_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let queue = queue.get_or_insert_with(|| {
        let (send, receive) = std::sync::mpsc::channel::<Arc<Shader>>();
        let receive = Arc::new(Mutex::new(receive));
        for k in 0..PREPASS_WORKERS {
            let receive = receive.clone();
            let _ = std::thread::Builder::new().name(format!("larp mesh prepass {k}")).spawn(move || {
                loop {
                    let next = receive.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(mesh) = next else { return };
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make_prepass_forms(&mesh)))
                        .unwrap_or_else(|_| {
                            tracing::warn!(hash = %mesh.hash, "mesh prepass: its translation panicked, its draws run as before");
                            None
                        });
                    PREPASS_FORMS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert_with(HashMap::new)
                        .insert(mesh.hash.clone(), made);
                    if let Some(pending) = PREPASS_PENDING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                        pending.remove(&mesh.hash);
                    }
                }
            });
        }
        send
    });
    let _ = queue.send(mesh.clone());
    Forms::Pending
}

/// [`prepass_forms`]'s translation (on a worker).
fn make_prepass_forms(mesh: &Shader) -> Option<Arc<PrepassForms>> {
    let base = mesh.translated()?;
    if base.replaced {
        tracing::warn!(hash = %mesh.hash, "mesh prepass: none for a replaced program");
        return None;
    }
    let (cs, thin, layout) = match larp_shader::emit::translate_mesh_prepass(&mesh.container.get()) {
        Ok(forms) => forms,
        Err(e) => {
            tracing::warn!(hash = %mesh.hash, error = %e, "mesh prepass: does not translate, its draws run as before");
            return None;
        }
    };
    let threads = layout.threads;
    let form = |stage: &'static str, suffix: &str, host, used, stores, threads| {
        let translated = OnceLock::new();
        let _ = translated.set(Some(Translated {
            host,
            used,
            stores,
            stores_by_address: stores && base.stores_by_address,
            stores_images: stores && base.stores_images,
            threads,
            replaced: false,
            replaced_by: None,
            code: None,
        }));
        Arc::new(Shader {
            stage,
            // (not a program's hash: nothing is found by it)
            hash: format!("{}-prepass-{suffix}", mesh.hash),
            container: bytes::ShaderBytes::default(),
            builder: OnceLock::new(),
            translated,
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding: ExportRounding::default(),
        })
    };
    let compute = form("compute", "cs", cs, base.used.clone(), base.stores, Some([threads, 1, 1]));
    let thin = form("mesh", "ms", thin, Vec::new(), false, None);
    tracing::info!(
        hash = %mesh.hash,
        group_bytes = layout.group_bytes(),
        vertices = layout.max_vertices,
        primitives = layout.max_primitives,
        threads,
        "mesh prepass: its compute and thin mesh forms translated"
    );
    Some(Arc::new(PrepassForms { compute, thin, layout, hash: mesh.hash.clone() }))
}

/// The mesh prepass pipelines of a title pipeline (`LARP_MESH_PREPASS`): the compute form
/// of its mesh program as a compute pipeline, the pipeline with the thin mesh form in place
/// of the program, and the forms themselves. Queued when a draw first asks; `None` while
/// they are being made, or for a pipeline whose mesh program is not listed or has none.
pub(crate) fn prepass_pipelines<'a>(
    this: This,
) -> Option<(&'a host::HostPipeline, &'a host::HostPipeline, &'a PrepassForms)> {
    if this.is_null() {
        return None;
    }
    let p: &'a Pipeline = pipeline(this);
    let made = match p.prepass.get() {
        Some(made) => made,
        None => {
            let forms = match p.shaders.iter().find(|s| s.stage == "mesh") {
                Some(mesh) => match prepass_forms(mesh) {
                    // (asked again at the next draw)
                    Forms::Pending => return None,
                    Forms::Known(forms) => forms,
                },
                None => None,
            };
            p.prepass.get_or_init(|| {
                let forms = forms?;
                let compute = make::shared(make::Pending::new(vec![forms.compute.clone()], None));
                let stages = p
                    .shaders
                    .iter()
                    .map(|s| if s.stage == "mesh" { forms.thin.clone() } else { s.clone() })
                    .collect();
                let thin = make::shared(make::Pending::new(stages, p.host.graphics.clone()));
                Some((compute, thin, forms))
            })
        }
    }
    .as_ref()?;
    // Prepass is an optional pair: queue both without a render-thread wait.
    // Until both are resident, the original mesh draw is the correct path.
    let compute = make::ready_prepass(&made.0);
    let thin = make::ready_prepass(&made.1);
    Some((compute?, thin?, &made.2))
}

/// The title's rasterizer state and sample count of a graphics pipeline (`crate::cullcount`).
pub(crate) fn raster_of(this: This) -> Option<(windows::Win32::Graphics::Direct3D12::D3D12_RASTERIZER_DESC, u32)> {
    if this.is_null() {
        return None;
    }
    pipeline(this).host.graphics.as_ref().map(|g| g.raster())
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skip_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    })
}

/// First shader matching a listed hash.
pub(crate) fn named_in<'a>(
    shaders: &'a [Arc<Shader>],
    hashes: &[String],
) -> Option<&'a str> {
    if hashes.is_empty() {
        return None;
    }
    shaders.iter().find(|shader| hashes.contains(&shader.hash)).map(|shader| shader.hash.as_str())
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    named_in(shaders, skip_hashes())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// The program hashes of a live pipeline of the title's (none for null).
pub(crate) fn hashes<'a>(this: This) -> impl Iterator<Item = &'a str> {
    (!this.is_null()).then(|| pipeline(this)).into_iter().flat_map(|p| p.shaders.iter().map(|s| s.hash.as_str()))
}

/// `LARP_AMORTIZE` (`crate::amortize`): whether this dispatch or draw of
/// `this` is not to be recorded this frame. False at once, before anything
/// else is looked at, when the switch is off. `outputs` names what the
/// bound program stores into (asked only when it is not skipped).
#[inline]
pub(crate) fn is_amortized(this: This, compute: bool, query_open: bool, outputs: &mut dyn FnMut() -> crate::amortize::Seen) -> bool {
    if this.is_null() {
        return false;
    }
    // `LARP_ABLATE` (measuring): the group that is out now.
    if crate::ablate::on() && crate::ablate::leaves_out(pipeline(this).shaders.iter().map(|s| s.hash.as_str()), compute) {
        return true;
    }
    if !crate::amortize::on() {
        return false;
    }
    crate::amortize::skip(pipeline(this).shaders.iter().map(|s| s.hash.as_str()), query_open, outputs)
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    // `LARP_AMORTIZE`: a listed program's outputs are traced now, not mid-frame.
    if crate::amortize::on() {
        for s in shaders.iter().filter(|s| crate::amortize::lists(&s.hash)) {
            let _ = picks_by_memory(s);
        }
    }
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        prepass: OnceLock::new(),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: `subobject_end` checked that the 24-byte shader
            // subobject fits in `desc.stream`, with its `Bytecode` at +8.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod created;
/// The pipeline book's containers (`created-shaders.bin`), for the filling of the shader cache.
pub(crate) use created::{container_bytes_in as book, visit_shaders as visit_book};
pub(crate) use make::listed_shaders;
/// MEM-PRO2 round 3: `LARP_RAM_SHADER_CONTAINERS` (off: a container is its bytes, as before).
pub(crate) mod bytes;
pub(crate) mod code;
pub(crate) mod host;
pub(crate) mod identity;
mod known;
pub(crate) mod make;
mod manifest;

/// Whether a start with the variable `name` changed keeps the warm manifest
/// of the starts before it: true for a variable that reaches no title
/// pipeline's description.
pub fn keeps_warm_manifest(name: &str) -> bool {
    !manifest::affects_blobs(std::ffi::OsStr::new(name))
}
pub(crate) mod optional;
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub use make::configure_graphics_pipeline_residency;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// The detour that calls [`wait_until_all_made`] is placed
/// (`make::render_phases_hooked`).
pub fn render_phases_hooked() {
    make::render_phases_hooked();
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

/// `LARP_ASYNC_PIPELINES` (#2673): the Meter's per-second window notes the
/// gameplay frames (>= 500 draws) or a low-draw window, so the world-load
/// gate knows when a world is loaded and when a menu/reload resets it.
pub(crate) fn note_gameplay_frames(frames: u64) {
    make::note_gameplay_frames(frames);
}

pub(crate) fn note_non_gameplay_window() {
    make::note_non_gameplay_window();
}

pub(crate) fn async_pipelines_on() -> bool {
    make::async_pipelines_on()
}

pub(crate) fn async_pipelines_report(frames: f64) {
    make::async_pipelines_report(frames);
}

#[cfg(test)]
mod stream_tests {
    use super::{PIPELINE_IIDS, StreamDesc, create_stream, release, subobject_data_size, subobject_end};

    #[test]
    fn create_stream_reads_unaligned_shader_bytecode_without_ub() {
        // Place a 24-byte vertex shader subobject (kind = 1, empty Bytecode at +8)
        // at unaligned offsets (+1 and +4) inside an aligned backing buffer.
        #[repr(align(8))]
        struct Backing([u8; 32]);

        for offset in [1usize, 4usize] {
            let mut backing = Backing([0u8; 32]);
            let subobject = &mut backing.0[offset..offset + 24];
            subobject[0..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader

            let desc = StreamDesc { size: 24, stream: subobject.as_ptr() };
            let mut out = std::ptr::null();
            let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out);
            assert_eq!(hr, 0, "offset {offset}: expected S_OK");
            assert!(!out.is_null());
            assert_eq!(release(out), 0);
        }
    }

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }
}

/// Test only: a compute pipeline of one shader made from `bytes`, whose
/// host pipeline is never made (the title's pipeline object, leaked), and
/// the shader's hash as `LARP_AMORTIZE` names it.
#[cfg(test)]
pub(crate) fn test_compute_pipeline(bytes: &[u8]) -> (This, String) {
    let shader = shader("compute", bytes);
    let hash = shader.hash.clone();
    let shaders = vec![shader];
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host: Arc::new(make::Pending::new(shaders.clone(), None)),
        quad: OnceLock::new(),
        builder: false,
        prepass: OnceLock::new(),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    (Box::into_raw(pipeline).cast(), hash)
}

#[cfg(test)]
mod picks_async_tests {
    use super::{PICKS_KEPT, Shader, TEST_PICKS_ASYNC, picks_by_memory};
    use std::sync::OnceLock;

    fn shader(hash: &str) -> Shader {
        Shader {
            stage: "compute",
            hash: hash.to_owned(),
            // Not a container: it does not parse, so its trace says picking.
            container: super::bytes::ShaderBytes::from_vec(vec![1, 2, 3]),
            builder: OnceLock::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            unreplaced: OnceLock::new(),
            rounding: Default::default(),
        }
    }

    fn kept(hash: &str) -> Option<bool> {
        PICKS_KEPT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(hash).copied())
    }

    /// PRO6 CPU-SPIKES: `LARP_FRAME_GRAPH_PICKS_ASYNC` on answers picking at once and has
    /// the program traced and kept by the thread of its own; off, the trace is made and kept
    /// on the asking thread before the answer (the old path).
    #[test]
    fn picks_async_on_and_off() {
        TEST_PICKS_ASYNC.with(|c| c.set(Some(true)));
        let on = shader("pro6-picks-async-on");
        assert!(picks_by_memory(&on), "not traced yet: picking");
        let mut got = None;
        for _ in 0..500 {
            got = kept(&on.hash);
            if got.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(got, Some(true), "the tracing thread kept it");
        assert!(picks_by_memory(&on), "kept: answered from the kept trace");

        TEST_PICKS_ASYNC.with(|c| c.set(Some(false)));
        let off = shader("pro6-picks-async-off");
        assert_eq!(kept(&off.hash), None);
        assert!(picks_by_memory(&off));
        assert_eq!(kept(&off.hash), Some(true), "off: traced and kept before the answer");
        TEST_PICKS_ASYNC.with(|c| c.set(None));
    }
}

#[cfg(test)]
mod picks_tests {
    use super::has_unresolved_views;
    use larp_shader::ir::Value;
    use larp_shader::resource::{Address, Descriptor, MEMORY, Resources, RootIndexedView, Role, Source};

    fn loaded(site: (usize, usize)) -> Descriptor {
        Descriptor { site, role: Role::Resource, source: Source::Loaded { load: site, first: 0 } }
    }

    fn at(param: usize, dynamic: Option<u32>) -> Address {
        Address { param, offset: 0, dynamic: dynamic.map(Value) }
    }

    fn indexed() -> RootIndexedView {
        RootIndexedView { table_slot: 0, constant_slot: 1, constant_dword: 0, byte_offset: 0, shift: 5 }
    }

    /// A rule that only looks for per-lane fetches: misses every other kind.
    fn blind(res: &Resources) -> bool {
        res.descriptors.iter().any(|d| matches!(d.source, Source::Fetched { .. }))
    }

    /// The title's programs of the `LARP_AMORTIZE` presets (`LARP_AMORTIZE_DIR`: a folder of
    /// <hash16>.cdxil): which read by a picked view, and which store into one.
    #[test]
    #[ignore = "needs the title's programs: run by hand"]
    fn which_preset_programs_store_by_a_picked_view() {
        let dir = std::path::PathBuf::from(std::env::var_os("LARP_AMORTIZE_DIR").expect("LARP_AMORTIZE_DIR"));
        let mut seen = 0;
        for hash in crate::amortize::FOG.iter().chain(crate::amortize::GI) {
            let Ok(c) = std::fs::read(dir.join(format!("{hash}.cdxil"))) else { continue };
            let (any, stores) = (super::container_picks_by_memory(&c), super::container_stores_by_picked_view(&c));
            assert!(any || !stores, "{hash}: a stored pick is a pick");
            eprintln!("PICKS {hash} any {any} stores {stores}");
            seen += 1;
        }
        assert!(seen > 0, "no program found");
        assert!(super::container_stores_by_picked_view(&[]), "what does not parse counts as storing so");
    }

    #[test]
    fn views_reached_by_an_index_no_bind_can_evaluate_are_found() {
        // fixed table entry: resolved
        let fixed = Resources { scalar: vec![((0, 1), at(0, None))], descriptors: vec![loaded((0, 1))], ..Resources::default() };
        assert!(!has_unresolved_views(&fixed));
        // an entry picked by a root constant: resolved (the bind evaluates it)
        let by_constant = Resources {
            scalar: vec![((0, 1), at(0, Some(5)))],
            descriptors: vec![loaded((0, 1))],
            root_indexed_views: vec![indexed()],
            ..Resources::default()
        };
        assert!(!has_unresolved_views(&by_constant));
        // an entry picked by a value the program computes or reads from memory: unresolved
        let by_memory = Resources { scalar: vec![((0, 1), at(0, Some(5)))], descriptors: vec![loaded((0, 1))], ..Resources::default() };
        assert!(has_unresolved_views(&by_memory));
        // one resolved and one not, with the same table: unresolved (the count of resolved ones is not enough)
        let mixed = Resources {
            scalar: vec![((0, 1), at(0, Some(5))), ((0, 2), at(0, Some(6)))],
            descriptors: vec![loaded((0, 1)), loaded((0, 2))],
            root_indexed_views: vec![indexed()],
            ..Resources::default()
        };
        assert!(has_unresolved_views(&mixed));
        // a per-lane fetch, and a descriptor built around an address no root parameter gives
        let fetched = Resources {
            descriptors: vec![Descriptor { site: (0, 1), role: Role::Resource, source: Source::Fetched { load: (0, 1), first: 0 } }],
            ..Resources::default()
        };
        assert!(has_unresolved_views(&fetched));
        let built = |param| Resources {
            descriptors: vec![Descriptor {
                site: (0, 1),
                role: Role::Resource,
                source: Source::Built { address: at(param, None), bits: 0, words: [0, 0] },
            }],
            ..Resources::default()
        };
        assert!(has_unresolved_views(&built(MEMORY)));
        assert!(!has_unresolved_views(&built(2)), "a root descriptor's own address is a root view the layer names");
        // a phi of two fixed entries is resolved; a phi with a computed one is not
        let phi = |dynamic| Resources {
            scalar: vec![((0, 1), at(0, None)), ((0, 2), at(0, dynamic))],
            descriptors: vec![Descriptor {
                site: (0, 3),
                role: Role::Resource,
                source: Source::Phi {
                    block: 1,
                    args: vec![Source::Loaded { load: (0, 1), first: 0 }, Source::Loaded { load: (0, 2), first: 0 }],
                },
            }],
            ..Resources::default()
        };
        assert!(!has_unresolved_views(&phi(None)));
        assert!(has_unresolved_views(&phi(Some(9))));
        // samplers pick nothing a program stores to
        let sampler = Resources {
            scalar: vec![((0, 1), at(0, Some(5)))],
            descriptors: vec![Descriptor { site: (0, 1), role: Role::Sampler, source: Source::Loaded { load: (0, 1), first: 0 } }],
            ..Resources::default()
        };
        assert!(!has_unresolved_views(&sampler));
        // must fail: a rule blind to all but per-lane fetches misses the memory-read index
        assert!(!blind(&by_memory) && has_unresolved_views(&by_memory), "the planted blind rule was not caught");
    }
}
