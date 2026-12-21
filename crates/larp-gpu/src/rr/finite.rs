//! RT-WAVE: values that are no number, counted and kept out. Both off by default.
//!
//! `LARP_FINITE_COUNT` (diagnostic): `1` (or `rr`) counts, on the card and over the whole image, the
//! texels that are not finite (NaN or infinite), negative or zero in what an upscaler evaluation is
//! given and returns: colour, depth, motion, for Ray Reconstruction also its guides. Views of the
//! title's are named as `LARP_READ_PIXELS` names them, without a part: `<program>:<table>:<byte>`,
//! separated by `;` (the upscaler's are counted too). Such an image is counted right after the
//! program's dispatch, at the level and in all slices its view names.
//!
//! `LARP_RR_FINITE=1` (guard): Ray Reconstruction is given a copy of the colour in which a texel whose
//! red, green or blue is not finite is 0 and a negative channel is 0 (-0 too); every other value is the
//! same to the bit. Off, the title's own image is handed over.
//!
//! One line a second (every ten with the guard alone) says what was found, a line for each
//! `LARP_ABLATE` phase in it. The counts are added into memory the CPU reads once the list that holds
//! the pass has run, so nothing waits for the card. No shader of the title's changes.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::barriers::{ACCESS_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS, around, record_textures, srv_to_uav_around};
use crate::host::HostList;

pub(crate) const COUNT: &str = "LARP_FINITE_COUNT";
pub(crate) const GUARD: &str = "LARP_RR_FINITE";

const SOURCE: &str = include_str!("finite.hlsl");
const GROUP: u32 = 8;
/// Passes whose lists have not run yet, at most.
const SLOTS: usize = 512;
/// Dwords of a slot's counters.
const DWORDS: usize = 8;
/// Descriptors of a slot: the image, and the guard's copy.
const VIEWS: usize = 2;

/// A view of the title's whose image is counted.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Item {
    program: String,
    /// The console user-data dword of the table.
    pub(crate) table: u32,
    /// The view's byte in the table.
    pub(crate) byte: u32,
    /// As the log names it.
    name: String,
}

/// The items of the switch's value (none: the upscaler's images alone), or none when it is off; the
/// first part that is not understood, as an error.
fn parse(value: Option<&str>) -> Result<Option<Vec<Item>>, &str> {
    let value = value.unwrap_or("").trim();
    if matches!(value.to_ascii_lowercase().as_str(), "" | "0" | "off" | "false" | "no") {
        return Ok(None);
    }
    let mut items = Vec::new();
    for text in value.split(';').map(str::trim).filter(|t| !t.is_empty()) {
        if matches!(text.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes" | "rr") {
            continue;
        }
        let (program, table, byte) = crate::readpixels::program_view(text).ok_or(text)?;
        let name = format!("{program}:{table}:{byte:#x}");
        items.push(Item { program, table, byte, name });
    }
    Ok(Some(items))
}

fn counted() -> Option<&'static [Item]> {
    static ITEMS: OnceLock<Option<Vec<Item>>> = OnceLock::new();
    ITEMS
        .get_or_init(|| {
            let value = std::env::var(COUNT).ok();
            match parse(value.as_deref()) {
                Ok(items) => {
                    if let Some(items) = &items {
                        let names: Vec<&str> = items.iter().map(|i| i.name.as_str()).collect();
                        tracing::info!(
                            "{COUNT}: COUNTING values that are no number in the upscaler's images and {names:?}, one line a second; no picture changes"
                        );
                    }
                    items
                }
                Err(bad) => {
                    tracing::warn!("{COUNT}: NOTHING COUNTED, not understood: {bad:?}");
                    None
                }
            }
        })
        .as_deref()
}

fn guards() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on(GUARD))
}

/// Whether either switch is on.
pub(crate) fn on() -> bool {
    guards() || counted().is_some()
}

/// The views to count after a dispatch of the program `hash`.
pub(crate) fn of(hash: &str) -> impl Iterator<Item = &'static Item> {
    counted().unwrap_or(&[]).iter().filter(move |i| hash.starts_with(i.program.as_str()))
}

/// `item` could not be counted: said once for each reason.
pub(crate) fn refused(item: &Item, why: &str) {
    not_counted(&item.name, why);
}

fn not_counted(name: &str, why: &str) {
    static SAID: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
    let mut said = held(&SAID);
    if said.len() < 64 && !said.iter().any(|(n, w)| n == name && w == why) {
        said.push((name.to_owned(), why.to_owned()));
        tracing::warn!("{COUNT}: {name} NOT COUNTED: {why}");
    }
}

fn held<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

/// Formats whose values a shader takes as whole numbers.
fn whole_numbers(format: u32) -> bool {
    matches!(format, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 22 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 47 | 50 | 52 | 57 | 59 | 62 | 64)
}

/// The format to read a texture of format `own` in, whose view names `view` (0: none) and which may be
/// cast to `casts`; or why its values cannot be counted.
fn read_as(own: u32, view: u32, casts: &[u32]) -> Result<DXGI_FORMAT, String> {
    use crate::resource::{DEPTH_FORMATS, family};
    if DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        return Err(format!("a depth image of format {own}, which shaders cannot read"));
    }
    let same = super::typeless(own) && family(view) == family(own) && !super::typeless(view);
    let format = if view != 0 && (same || casts.contains(&view)) {
        view
    } else {
        crate::mvfg::read_format(DXGI_FORMAT(own as i32)).0 as u32
    };
    // (21 and 46, the depth of a depth and stencil format, are not among `typeless`.)
    if super::typeless(format) {
        return Err(format!("format {own} names no kind of number"));
    }
    if whole_numbers(format) {
        return Err(format!("format {format} holds whole numbers (name a view that reads it as floats)"));
    }
    Ok(DXGI_FORMAT(format as i32))
}

/// What of a texture is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    volume: bool,
    level: u32,
    /// The first slice (or depth of a volume) and how many.
    first: u32,
    count: u32,
}

const WHOLE: Part = Part { volume: false, level: 0, first: 0, count: 1 };

/// The part of a texture of `levels` levels and `layers` slices or depths that a view described by
/// `desc` names (none: its first level), written or only read.
fn part_of(desc: Option<&[u32; 10]>, written: bool, dimension: D3D12_RESOURCE_DIMENSION, levels: u32, layers: u32) -> Option<Part> {
    let volume = match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => false,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => true,
        _ => return None,
    };
    // (the words of `D3D12_UNORDERED_ACCESS_VIEW_DESC` and `D3D12_SHADER_RESOURCE_VIEW_DESC`)
    let (level, first, count) = match desc {
        None => (0, 0, u32::MAX),
        Some(d) if written => match D3D12_UAV_DIMENSION(d[1] as i32) {
            D3D12_UAV_DIMENSION_UNKNOWN => (0, 0, u32::MAX),
            D3D12_UAV_DIMENSION_TEXTURE2D if !volume => (d[2], 0, 1),
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY if !volume => (d[2], d[3], d[4]),
            D3D12_UAV_DIMENSION_TEXTURE3D if volume => (d[2], d[3], d[4]),
            _ => return None,
        },
        Some(d) => match D3D12_SRV_DIMENSION(d[1] as i32) {
            D3D12_SRV_DIMENSION_UNKNOWN => (0, 0, u32::MAX),
            D3D12_SRV_DIMENSION_TEXTURE2D if !volume => (d[4], 0, 1),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY if !volume => (d[4], d[6], d[7]),
            D3D12_SRV_DIMENSION_TEXTURE3D if volume => (d[4], 0, u32::MAX),
            _ => return None,
        },
    };
    let layers = if volume { (layers >> level.min(31)).max(1) } else { layers };
    (level < levels && first < layers && count > 0).then(|| Part { volume, level, first, count: count.min(layers - first) })
}

/// The passes, the memory they count in and the descriptors they read through: a slot is one pass's
/// from its recording until its list has run.
struct Kit {
    /// Of 2D images, of volumes, and the guard, each with its root signature.
    passes: [(ID3D12RootSignature, ID3D12PipelineState); 3],
    heap: ID3D12DescriptorHeap,
    step: usize,
    buffer: ID3D12Resource,
    /// `buffer`, mapped for as long as it lives.
    data: *mut u32,
    free: Mutex<Vec<usize>>,
}
// SAFETY: free-threaded D3D12 objects; a slot's counters are touched by its holder alone.
unsafe impl Send for Kit {}
// SAFETY: as above.
unsafe impl Sync for Kit {}

const PLAIN: usize = 0;
const VOLUME: usize = 1;
const GUARDED: usize = 2;

const SHARED: D3D12_HEAP_PROPERTIES = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_CUSTOM,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
    CreationNodeMask: 0,
    VisibleNodeMask: 0,
};

/// One pass: what is read, how, over how many texels, and where the guard stores it.
struct Work<'a> {
    texture: &'a ID3D12Resource,
    format: DXGI_FORMAT,
    part: Part,
    size: [u32; 2],
    copy: Option<&'a ID3D12Resource>,
}

impl Kit {
    fn new(device: &ID3D12Device, source: &str) -> Result<Kit, String> {
        let pass = |defines: &str| -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
            let code = crate::host::compile(&format!("{defines}\n{source}"), windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| format!("compile: {e}"))?;
            // SAFETY: compiled code that holds its root signature, alive through the calls.
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).map_err(|e| format!("root signature: {e}"))?;
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                };
                let pipeline = device.CreateComputePipelineState(&desc).map_err(|e| format!("pipeline: {e}"))?;
                Ok((root, pipeline))
            }
        };
        let passes = [pass("")?, pass("#define VOLUME 1")?, pass("#define GUARD 1")?];
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (SLOTS * DWORDS * 4) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: (SLOTS * VIEWS) as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let memory = |e: windows::core::Error| format!("memory: {e}");
        let (mut buffer, mut data) = (None::<ID3D12Resource>, std::ptr::null_mut());
        // SAFETY: plain creation; a buffer of this heap may stay mapped.
        unsafe {
            device
                .CreateCommittedResource(&SHARED, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .map_err(memory)?;
            let buffer = buffer.ok_or("memory: no buffer")?;
            buffer.Map(0, None, Some(&mut data)).map_err(memory)?;
            Ok(Kit {
                passes,
                heap: device.CreateDescriptorHeap(&heap_desc).map_err(memory)?,
                step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                buffer,
                data: data.cast(),
                free: Mutex::new((0..SLOTS).rev().collect()),
            })
        }
    }

    /// A slot with its counters at 0.
    fn take(&self) -> Option<usize> {
        let slot = held(&self.free).pop()?;
        // SAFETY: inside the mapped buffer; the slot is no one else's and no list that will run names it.
        unsafe { std::ptr::write_bytes(self.data.add(slot * DWORDS), 0, DWORDS) };
        Some(slot)
    }

    /// The counters of `slot`, whose list has run or never will; the slot is free again.
    fn give_back(&self, slot: usize) -> [u32; DWORDS] {
        // SAFETY: inside the mapped buffer, where the card no longer writes.
        let found = std::array::from_fn(|k| unsafe { std::ptr::read_volatile(self.data.add(slot * DWORDS + k)) });
        held(&self.free).push(slot);
        found
    }

    /// Records the pass `work`: its texture is in a layout shaders read, its copy in unordered access.
    /// The list is left with our heap, root signature and pipeline.
    ///
    /// # Safety
    /// An open list; the work's textures and the kit live until it has run.
    unsafe fn record(&self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList, slot: usize, work: &Work<'_>) {
        let &Work { texture, format, part, size, copy } = work;
        let pass = if copy.is_some() {
            GUARDED
        } else if part.volume {
            VOLUME
        } else {
            PLAIN
        };
        let (root, pipeline) = &self.passes[pass];
        let (dimension, view) = if part.volume {
            let view = D3D12_TEX3D_SRV { MostDetailedMip: part.level, MipLevels: 1, ResourceMinLODClamp: 0.0 };
            (D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: view })
        } else {
            let view = D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: part.level,
                MipLevels: 1,
                FirstArraySlice: part.first,
                ArraySize: part.count,
                ..Default::default()
            };
            (D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2DArray: view })
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: dimension,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: view,
        };
        let words = [size[0], size[1], part.count, if part.volume { part.first } else { 0 }];
        let at = slot * VIEWS * self.step;
        // SAFETY: the caller's; the descriptors and counters are the slot's, which is this pass's.
        unsafe {
            let cpu = self.heap.GetCPUDescriptorHandleForHeapStart().ptr + at;
            let gpu = self.heap.GetGPUDescriptorHandleForHeapStart().ptr + at as u64;
            let seen = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu };
            device.CreateShaderResourceView(texture, Some(&desc), seen);
            crate::shows::wrote(seen, Some(texture), "as the view of the pass that counts values that are no number");
            if let Some(copy) = copy {
                let stored = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu + self.step };
                device.CreateUnorderedAccessView(copy, None::<&ID3D12Resource>, None, stored);
                crate::shows::wrote(stored, Some(copy), "as Ray Reconstruction's guarded colour");
            }
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(root);
            list.SetPipelineState(pipeline);
            list.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
            list.SetComputeRootUnorderedAccessView(2, self.buffer.GetGPUVirtualAddress() + (slot * DWORDS * 4) as u64);
            list.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), part.count);
        }
    }
}

static KIT: OnceLock<Option<Kit>> = OnceLock::new();

/// The passes, made at the first use.
fn kit() -> Option<&'static Kit> {
    KIT.get_or_init(|| {
        let host = crate::host::host()?;
        match Kit::new(&host.device, SOURCE) {
            Ok(kit) => {
                crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &SHARED, &kit.buffer);
                Some(kit)
            }
            Err(why) => {
                tracing::warn!("{COUNT}, {GUARD}: NOTHING COUNTED OR CHANGED, the pass was not made: {why}");
                None
            }
        }
    })
    .as_ref()
}

/// A pass's slot, held by its list until that has run: then its counts are taken.
struct Landing {
    kit: &'static Kit,
    slot: usize,
    name: &'static str,
    size: [u32; 3],
    phase: Option<&'static str>,
    present: u64,
}

impl Drop for Landing {
    fn drop(&mut self) {
        let found = self.kit.give_back(self.slot);
        let every = Duration::from_secs(if counted().is_some() { 1 } else { 10 });
        let lines = {
            let mut tally = held(&TALLY);
            tally.add(self.phase, self.name, self.size, self.present, found);
            tally.due(every)
        };
        for line in lines {
            tracing::info!("{line}");
        }
    }
}

/// Records one pass into `list`, which holds its slot until it has run. Whether it was.
fn pass(list: &HostList, name: &'static str, work: &Work<'_>) -> bool {
    let (Some(host), Some(kit)) = (crate::host::host(), kit()) else { return false };
    let Some(slot) = kit.take() else {
        held(&TALLY).full += 1;
        return false;
    };
    list.keep(work.texture);
    if let Some(copy) = work.copy {
        list.keep(copy);
    }
    // SAFETY: an open list, which keeps both textures; the kit lives as long as the process.
    unsafe { kit.record(&host.device, &list.list, slot, work) };
    list.hold(Box::new(Landing {
        kit,
        slot,
        name,
        size: [work.size[0], work.size[1], work.part.count],
        phase: crate::ablate::phase_name(),
        present: crate::queue::presented() + 1,
    }));
    true
}

fn desc_of(texture: &ID3D12Resource) -> Result<D3D12_RESOURCE_DESC, String> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if d.SampleDesc.Count != 1 || d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0 {
        return Err("shaders cannot read it, or it has several samples".to_owned());
    }
    Ok(d)
}

/// How the first level of an upscaler's 2D image is read, over `size` at most.
fn plain_work(texture: &ID3D12Resource, size: [u32; 2]) -> Result<Work<'_>, String> {
    let d = desc_of(texture)?;
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err("it is no 2D image".to_owned());
    }
    let format = read_as(d.Format.0 as u32, 0, &[])?;
    Ok(Work { texture, format, part: WHOLE, size: [size[0].min(d.Width as u32), size[1].min(d.Height)], copy: None })
}

/// `LARP_FINITE_COUNT`: counts images of an upscaler evaluation, each over its size at most. They are
/// in a layout shaders read, or (`written`) in unordered access, and are left in it. Whether something
/// was recorded: the caller then sets the title's state again. Off, nothing is.
pub(crate) fn upscaler(list: &HostList, written: bool, images: &[(&'static str, Option<&ID3D12Resource>, [u32; 2])]) -> bool {
    let mut recorded = false;
    if counted().is_none() {
        return recorded;
    }
    for &(name, texture, size) in images {
        let Some(texture) = texture else { continue };
        let work = match plain_work(texture, size) {
            Ok(work) => work,
            Err(why) => {
                not_counted(name, &why);
                continue;
            }
        };
        let bracket = written.then(|| around(texture, [0; 6], LAYOUT_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE));
        if let Some([there, _]) = bracket {
            record_textures(&list.list, &[there]);
        }
        recorded |= pass(list, name, &work);
        if let Some([_, back]) = bracket {
            record_textures(&list.list, &[back]);
        }
    }
    recorded
}

/// `LARP_FINITE_COUNT=<program>:<table>:<byte>`: counts `item`'s image behind the dispatch that wrote
/// it through a view described by `desc`, or only read it. Whether something was recorded: the
/// title's state is then to be set again.
pub(crate) fn image(
    list: &HostList,
    item: &'static Item,
    copy: &crate::resource::HostTexture,
    desc: Option<&[u32; 10]>,
    written: bool,
) -> bool {
    if copy.rest().is_some() {
        refused(item, "an image of the layer's own");
        return false;
    }
    let texture = &copy.texture;
    let work = || -> Result<(Work<'_>, u32), String> {
        let d = desc_of(texture)?;
        let levels = u32::from(d.MipLevels);
        let part = part_of(desc, written, d.Dimension, levels, u32::from(d.DepthOrArraySize))
            .ok_or("the view is of no 2D or 3D image")?;
        let format = read_as(d.Format.0 as u32, desc.map_or(0, |d| d[0]), copy.casts())?;
        let size = [(d.Width as u32 >> part.level).max(1), (d.Height >> part.level).max(1)];
        Ok((Work { texture, format, part, size, copy: None }, levels))
    };
    let (work, levels) = match work() {
        Ok(work) => work,
        Err(why) => {
            refused(item, &why);
            return false;
        }
    };
    // (an image the program only reads is in a layout shaders of its kind read)
    let bracket: Vec<_> = subresources(work.part, levels)
        .filter(|_| written)
        .map(|sub| around(texture, [sub, 0, 0, 0, 0, 0], LAYOUT_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE))
        .collect();
    crate::barriers::loom_work(list);
    record_textures(&list.list, &bracket.iter().map(|[there, _]| *there).collect::<Vec<_>>());
    let recorded = pass(list, &item.name, &work);
    record_textures(&list.list, &bracket.iter().map(|[_, back]| *back).collect::<Vec<_>>());
    recorded
}

/// The subresources `part` lies in, of a texture of `levels` levels.
fn subresources(part: Part, levels: u32) -> impl Iterator<Item = u32> {
    let slices = if part.volume { 0..1 } else { part.first..part.first + part.count };
    slices.map(move |slice| part.level + slice * levels)
}

/// Whether the guard's copy (RGBA16F) holds every value of a colour of `format`.
fn copy_holds(format: DXGI_FORMAT) -> bool {
    matches!(format, DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R11G11B10_FLOAT)
}

/// The guard's counts in the log.
const GUARD_NAME: &str = "rr colour guard (put to 0)";

/// `LARP_RR_FINITE`: the copy of `color` Ray Reconstruction is given in its place, in the same layout.
/// None with the switch off (nothing is recorded or made) or where there can be no copy (said once).
pub(crate) fn guard(list: &HostList, color: Option<&ID3D12Resource>, render: [u32; 2]) -> Option<ID3D12Resource> {
    guard_if(guards(), || {
        let color = color.ok_or("the colour has no host texture")?;
        let mut work = plain_work(color, render)?;
        if !copy_holds(work.format) {
            return Err(format!("a copy does not hold the colour's format {} to the bit", work.format.0));
        }
        let copy = guard_copy(color)?;
        work.copy = Some(&copy);
        let [there, back] = srv_to_uav_around(&copy);
        record_textures(&list.list, &[there]);
        let recorded = pass(list, GUARD_NAME, &work);
        record_textures(&list.list, &[back]);
        if recorded { Ok(copy) } else { Err("the pass was not recorded".to_owned()) }
    })
}

/// The guard's texture, of the colour's size: the one there is, else a new one.
fn guard_copy(color: &ID3D12Resource) -> Result<ID3D12Resource, String> {
    static COPY: Mutex<Option<([u32; 2], ID3D12Resource)>> = Mutex::new(None);
    let d = desc_of(color)?;
    let size = [d.Width as u32, d.Height];
    let mut made = held(&COPY);
    if let Some((of, copy)) = made.as_ref()
        && *of == size
    {
        return Ok(copy.clone());
    }
    let host = crate::host::host().ok_or("no host device")?;
    let copy = super::convert::create_texture(&host.device, size, DXGI_FORMAT_R16G16B16A16_FLOAT).map_err(|e| format!("no copy: {e}"))?;
    tracing::info!(?size, "{GUARD}: CHANGED: Ray Reconstruction is given the colour without values that are negative or no number");
    *made = Some((size, copy.clone()));
    Ok(copy)
}

/// What `make` gives with the switch on; why it gives nothing is said once for each reason.
fn guard_if<T>(on: bool, make: impl FnOnce() -> Result<T, String>) -> Option<T> {
    if !on {
        return None;
    }
    match make() {
        Ok(made) => Some(made),
        Err(why) => {
            static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
            let mut said = held(&SAID);
            if said.len() < 16 && !said.contains(&why) {
                tracing::warn!("{GUARD}: NOTHING CHANGED, the title's colour is handed over: {why}");
                said.push(why);
            }
            None
        }
    }
}

/// What an image's passes found since the last line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sum {
    passes: u64,
    size: [u32; 3],
    not_finite: u64,
    worst: u32,
    nan: u64,
    fourth: u64,
    negative: u64,
    negative_worst: u32,
    zero: u64,
}

/// An `LARP_ABLATE` phase (none without the switch) and its images, in the order they came.
type Phase = (Option<&'static str>, Vec<(&'static str, Sum)>);

struct Tally {
    since: Option<Instant>,
    phases: Vec<Phase>,
    /// The first present of the run at which an image had a value that is not finite.
    first: Vec<(&'static str, u64)>,
    /// Passes whose list did not run, and passes not recorded for want of a slot.
    unread: u64,
    full: u64,
}

static TALLY: Mutex<Tally> = Mutex::new(Tally::new());

impl Tally {
    const fn new() -> Tally {
        Tally { since: None, phases: Vec::new(), first: Vec::new(), unread: 0, full: 0 }
    }

    fn add(&mut self, phase: Option<&'static str>, name: &'static str, size: [u32; 3], present: u64, found: [u32; DWORDS]) {
        self.since.get_or_insert_with(Instant::now);
        let [texels, not_finite, nan, fourth, negative, zero, ..] = found;
        if texels == 0 {
            self.unread += 1;
            return;
        }
        if not_finite != 0 {
            match self.first.iter_mut().find(|(n, _)| *n == name) {
                Some((_, at)) => *at = present.min(*at),
                None => self.first.push((name, present)),
            }
        }
        let at = self.phases.iter().position(|(p, _)| *p == phase).unwrap_or_else(|| {
            self.phases.push((phase, Vec::new()));
            self.phases.len() - 1
        });
        let images = &mut self.phases[at].1;
        let at = images.iter().position(|(n, _)| *n == name).unwrap_or_else(|| {
            images.push((name, Sum::default()));
            images.len() - 1
        });
        let s = &mut images[at].1;
        s.passes += 1;
        s.size = size;
        s.not_finite += u64::from(not_finite);
        s.worst = s.worst.max(not_finite);
        s.nan += u64::from(nan);
        s.fourth += u64::from(fourth);
        s.negative += u64::from(negative);
        s.negative_worst = s.negative_worst.max(negative);
        s.zero += u64::from(zero);
    }

    /// The lines of what was counted, once `every` has gone by since the first of it.
    fn due(&mut self, every: Duration) -> Vec<String> {
        let Some(seconds) = self.since.map(|s| s.elapsed()).filter(|s| *s >= every) else {
            return Vec::new();
        };
        self.since = None;
        self.lines(seconds.as_secs_f64())
    }

    fn lines(&mut self, seconds: f64) -> Vec<String> {
        let mut lines: Vec<String> = std::mem::take(&mut self.phases)
            .iter()
            .map(|(phase, images)| {
                let images: Vec<String> = images.iter().map(|(name, s)| self.said(name, s)).collect();
                let phase = phase.map_or(String::new(), |p| format!(" [{p}]"));
                format!("finite:{phase} {seconds:.1} s: {}", images.join(" | "))
            })
            .collect();
        let (unread, full) = (std::mem::take(&mut self.unread), std::mem::take(&mut self.full));
        if unread + full > 0 {
            lines.push(format!("finite: {unread} passes whose list did not run, {full} not recorded (no room)"));
        }
        lines
    }

    fn said(&self, name: &str, s: &Sum) -> String {
        let [w, h, d] = s.size;
        let deep = if d > 1 { format!("x{d}") } else { String::new() };
        let mut text = format!("{name} {w}x{h}{deep}, {} passes: not finite {}", s.passes, s.not_finite);
        if s.not_finite > 0 {
            text += &format!(" (worst {}, NaN {}, fourth channel alone {})", s.worst, s.nan, s.fourth);
        }
        text += &format!(", negative {}", s.negative);
        if s.negative > 0 {
            text += &format!(" (worst {})", s.negative_worst);
        }
        text += &format!(", zero {} a pass", s.zero / s.passes.max(1));
        if let Some((_, at)) = self.first.iter().find(|(n, _)| *n == name) {
            text += &format!(", FIRST NOT FINITE at present {at}");
        }
        text
    }
}

#[cfg(test)]
#[path = "finite_tests.rs"]
mod tests;
