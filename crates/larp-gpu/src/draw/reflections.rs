//! `LARP_REFLECTION_QUALITY` (`crate::reflections`): what a dispatch's bindings say of the title's reflections.
//! After Darner's `draw.rs` (GPL-3.0, (c) its authors, mirror of 2026-12-15 c179e25).

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT};

use super::{Root, State};
use crate::askwhy::{Ask, Who};
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::reflections::{self, energy, word_format};

/// The opaque ray set-ups, and the dword of their table 1 that holds the rays' words.
const SET_UPS: [&str; 2] = ["fd8393c7f4e0e3da", "7168dd781ca7efb9"];
const SET_UP_RAYS: u64 = 136;
/// The opaque resolve: the dwords of its table 1 with the samples, the material, and the image it stores to twice;
/// those of the scene's table 0 with the exposure, the reflection scales and the frame's constants.
const RESOLVE: &str = "4031c6c05fa7ec48";
const SAMPLES: u64 = 48;
const MATERIAL: u64 = 96;
const OUTPUTS: [u64; 2] = [120, 136];
const EXPOSURE: u64 = 688;
const SCALES: u64 = 176;
const FRAME: u64 = 1032;
/// The other resolves' table 1: the samples, the rays' words, the outputs.
const LAYER: [u64; 4] = [72, 40, 80, 88];

/// Says `why` once, up to a few of them.
fn refused(what: &str, why: &str) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let line = format!("{}: NOTHING CHANGED in {what}: {why}", reflections::SWITCH);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 16 && !said.contains(&line) {
        tracing::warn!("{line}");
        said.push(line);
    }
}

fn desc_of(resource: usize) -> Option<D3D12_RESOURCE_DESC> {
    // SAFETY: a live host copy.
    crate::resource::host_resource(resource as This).map(|r| unsafe { r.GetDesc() })
}

/// The size both images have, as the programs take it.
fn packed(d: &D3D12_RESOURCE_DESC) -> Option<u32> {
    let (w, h) = (u16::try_from(d.Width).ok()?, u16::try_from(d.Height).ok()?);
    (w != 0 && h != 0 && d.DepthOrArraySize == 1 && d.SampleDesc.Count == 1 && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D)
        .then_some(u32::from(w) | u32::from(h) << 16)
}

/// Whether an unordered view (its words) shows the whole of an image as 32-bit words.
fn whole_words(words: &Option<[u32; 10]>) -> bool {
    words.as_ref().is_none_or(|w| {
        let d = crate::descriptor::host::uav_desc(w);
        // SAFETY: the dimension selects Texture2D.
        d.Format == DXGI_FORMAT_R32_UINT
            && d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D
            && unsafe { d.Anonymous.Texture2D.MipSlice == 0 && d.Anonymous.Texture2D.PlaneSlice == 0 }
    })
}

impl State {
    fn reflection_table(&self, slot: usize) -> Option<u64> {
        match self.roots_ref(true).get(slot) {
            Some(&Root::Table(t)) => Some(t),
            _ => None,
        }
    }

    /// The size word of the resolve about to be dispatched (`opaque`, or the glass's and the water's): 0 where its
    /// images are not those the programs' own store is made for, and then they store the title's result.
    pub(super) fn reflection_size(&self, opaque: bool) -> u32 {
        if !reflections::routed() {
            return 0;
        }
        let fit = if opaque { self.opaque_resolve() } else { self.layer_resolve() };
        fit.unwrap_or_else(|why| {
            refused(if opaque { "the opaque resolve" } else { "the glass's and the water's resolve" }, why);
            0
        })
    }

    fn opaque_resolve(&self) -> Result<u32, &'static str> {
        let table = self.reflection_table(1).ok_or("it has no table")?;
        let view = |at: u64| crate::descriptor::view(table + at * 4);
        let (Some(View::Shader(samples, srv)), Some(View::Unordered(lit, 0, a)), Some(View::Unordered(alias, 0, b))) =
            (view(SAMPLES), view(OUTPUTS[0]), view(OUTPUTS[1]))
        else {
            return Err("its views are of other kinds");
        };
        if samples == lit || lit != alias || !whole_words(&a) || !whole_words(&b) {
            return Err("its output is not one image of words");
        }
        let plain = srv.as_ref().is_none_or(|w| {
            let d = crate::descriptor::host::srv_desc(w);
            // SAFETY: the dimension selects Texture2D.
            d.Format == DXGI_FORMAT_R11G11B10_FLOAT
                && d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D
                && unsafe { d.Anonymous.Texture2D.MostDetailedMip == 0 && d.Anonymous.Texture2D.PlaneSlice == 0 }
        });
        let (from, to) = desc_of(samples).zip(desc_of(lit)).ok_or("an image has no host texture")?;
        if !plain || from.Format != DXGI_FORMAT_R11G11B10_FLOAT || !word_format(to.Format) {
            return Err("its samples are not R11G11B10F or its output is not R32");
        }
        match (packed(&from), packed(&to)) {
            (Some(a), Some(b)) if a == b => Ok(b),
            _ => Err("its samples have another size than its output: the rays are not at the full size"),
        }
    }

    fn layer_resolve(&self) -> Result<u32, &'static str> {
        let table = self.reflection_table(1).ok_or("it has no table")?;
        let views = LAYER.map(|at| crate::descriptor::view(table + at * 4));
        let [Some(View::Shader(samples, _)), Some(View::Shader(rays, _)), Some(View::Unordered(lit, _, a)), Some(View::Unordered(alias, _, b))] = views
        else {
            return Err("its views are of other kinds");
        };
        if lit != alias || !whole_words(&a) || !whole_words(&b) {
            return Err("its output is not one image of words");
        }
        let sizes = [samples, rays, lit].map(desc_of);
        let [Some(from), Some(words), Some(to)] = sizes else { return Err("an image has no host texture") };
        if !word_format(to.Format) || !word_format(words.Format) {
            return Err("its output or its rays' words are not R32");
        }
        match (packed(&from), packed(&words), packed(&to)) {
            (Some(a), Some(b), Some(c)) if a == c && b == c => Ok(c),
            _ => Err("its samples or rays have another size than its output: the rays are not at the full size"),
        }
    }

    /// Before the dispatch of `p`: where the opaque rays' words are.
    pub(super) fn note_reflection_rays(&self, p: &HostPipeline) {
        if reflections::routed()
            && p.stages.first().is_some_and(|s| SET_UPS.contains(&s.shader.hash.as_str()))
            && let Some(table) = self.reflection_table(1)
            && let Some(View::Unordered(rays, _, _)) = crate::descriptor::view(table + SET_UP_RAYS * 4)
        {
            energy::note_rays(rays);
        }
    }

    /// After the dispatch of `p`: the weight pass over the opaque resolve's samples (`crate::reflections::energy`).
    /// Whether a dispatch of `p` has its weights pass recorded behind it ([`State::reflection_energy`]):
    /// work of the layer's in the dispatch's list (`crate::widen` keeps it on the graphics list).
    pub(super) fn reflection_weighs(&self, p: &HostPipeline) -> bool {
        reflections::routed() && p.stages.first().is_some_and(|s| s.shader.hash == RESOLVE)
    }

    pub(super) fn reflection_energy(&mut self, list: &HostList, p: &HostPipeline) {
        if !reflections::routed() || p.stages.first().is_none_or(|s| s.shader.hash != RESOLVE) {
            return;
        }
        match self.reflection_energy_of(list) {
            Ok(()) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::info!("{}: CHANGED: the opaque reflections' samples are weighted as the title's filters do", reflections::SWITCH));
                self.after_foreign(list);
            }
            Err(why) => refused("the opaque reflections' weights", why),
        }
    }

    fn reflection_energy_of(&self, list: &HostList) -> Result<(), &'static str> {
        // (the samples the pass weighs are those the resolve stored as they are)
        self.opaque_resolve()?;
        let (scene, table) = self.reflection_table(0).zip(self.reflection_table(1)).ok_or("it has no tables")?;
        let view = |table: u64, at: u64| crate::descriptor::view(table + at * 4);
        let (Some(View::Shader(samples, _)), Some(View::Shader(material, mat)), Some(View::Unordered(lit, ..))) =
            (view(table, SAMPLES), view(table, MATERIAL), view(table, OUTPUTS[0]))
        else {
            return Err("its views are of other kinds");
        };
        let Some(View::Shader(exposure, exp)) = view(scene, EXPOSURE) else { return Err("the exposure is not where it was") };
        // Where the card holds the title's constants the pass reads them there, else here.
        let place = |view: Option<View>, needed: u64| -> Option<(Option<energy::Slice>, u64)> {
            let (address, size) = match view.as_ref()? {
                View::Constant(address, size) => (*address, u64::from(*size)),
                buffer => {
                    let (_, address, size) = crate::descriptor::host::buffer_copy(buffer)?;
                    (address, size)
                }
            };
            if size < needed {
                return None;
            }
            let on_card = crate::shadow::find(address, needed).and_then(|shadow| {
                let offset = shadow.offset_in(address).filter(|o| o.is_multiple_of(4) && shadow.left(address) >= needed)?;
                shadow.refresh(list, address, needed, Ask::sized(Who::TableCbv, needed));
                Some(energy::Slice { buffer: shadow.buffer.clone(), offset, size: needed as u32 })
            });
            Some((on_card, address))
        };
        let read = |address: u64| {
            let mut bytes = [0u8; 4];
            if crate::host::read_into(address as *const u8, &mut bytes) { f32::from_le_bytes(bytes) } else { f32::NAN }
        };
        let (scales, scales_at) = place(view(scene, SCALES), 8).ok_or("the reflection scales are not where they were")?;
        let (frame, frame_at) = place(view(scene, FRAME), 0x194).ok_or("the frame's constants are not where they were")?;
        let inputs = energy::Inputs {
            scales: scales.ok_or_else(|| [read(scales_at), read(scales_at + 4)]),
            frame: frame.ok_or_else(|| [read(frame_at + 0x190), read(frame_at + 0x90), read(frame_at + 0x74)]),
        };
        crate::cardzones::own(list, "layer: reflection weights");
        let srv = |words: Option<[u32; 10]>| words.map(|w| crate::descriptor::host::srv_desc(&w));
        energy::apply(list, samples, (material, srv(mat)), (exposure, srv(exp)), lit, &inputs)
    }
}
