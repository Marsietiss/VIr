//! UPSCALER-TIME: what NVIDIA's part of the upscaler costs by itself on the card, outside the game:
//! NGX's evaluation alone, on inputs of noise at the sizes of quality at 3440x1440.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::*;
use crate::rr::bench::{Rig, noise};

const RENDER: [u32; 2] = [2288, 960];
const OUTPUT: [u32; 2] = [3440, 1440];
const ROUNDS: usize = 160;

/// The card's time in one evaluation, with everything Ray Reconstruction is given in the game and
/// with each optional guide left out, and Super Resolution's beside it; the same loop without an
/// evaluation is the control. `LARP_RR_PRESET` names another model:
/// `LARP_DLSS_PATH=<bin\dlss> <larp-gpu test binary> --ignored --exact --nocapture
/// dlss::bench::the_evaluation_alone_on_the_card`, with no game running.
#[test]
#[ignore = "requires an NVIDIA card and LARP_DLSS_PATH; a measurement"]
fn the_evaluation_alone_on_the_card() {
    println!("{}", prepare().expect("NGX"));
    let ngx = NGX.get().unwrap();
    let host = crate::host::host().expect("the host device");
    let rig = Rig::new(host.device.clone().into());
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
    let float = |v: f32| half(v).to_le_bytes();
    // Halves between `from` and `to` in the first three channels and 1 in the fourth.
    let halves = |size, seed, from: f32, to: f32| {
        let mut next = noise(seed);
        rig.texture(size, DXGI_FORMAT_R16G16B16A16_FLOAT, READ, true, move |t| {
            for (i, h) in t.chunks_exact_mut(2).enumerate() {
                let v = from + (to - from) * (next() >> 8) as f32 / (1u32 << 24) as f32;
                h.copy_from_slice(&float(if i == 3 { 1.0 } else { v }));
            }
        })
    };
    let color = halves(RENDER, 1, 0.0, 6.0);
    let (albedo, specular) = (halves(RENDER, 2, 0.0, 1.0), halves(RENDER, 3, 0.0, 0.2));
    let normals = rig.texture(RENDER, DXGI_FORMAT_R16G16B16A16_FLOAT, READ, true, |t| {
        for (h, v) in t.chunks_exact_mut(2).zip([0.0, 0.6, 0.8, 0.4]) {
            h.copy_from_slice(&float(v));
        }
    });
    let mut next = noise(4);
    let depth = rig.texture(RENDER, DXGI_FORMAT_R32_FLOAT, READ, false, |t| {
        t.copy_from_slice(&(0.01 + (next() >> 8) as f32 / (1u32 << 30) as f32).to_le_bytes());
    });
    let vectors = rig.texture(RENDER, DXGI_FORMAT_R16G16_FLOAT, READ, false, |t| t.fill(0));
    let hit = rig.texture(RENDER, DXGI_FORMAT_R16_FLOAT, READ, true, |t| t.copy_from_slice(&float(5.0)));
    let mask = rig.texture(RENDER, DXGI_FORMAT_R8_UNORM, READ, true, |t| t.fill(0));
    let out = rig.texture(OUTPUT, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true, |t| t.fill(0));
    let ctx = Context {
        flags: FFX_HDR | FFX_DEPTH_INVERTED | FFX_AUTO_EXPOSURE,
        max_render: RENDER,
        max_upscale: OUTPUT,
        feature: Mutex::new(None),
        dispatches: AtomicU64::new(0),
        refused: Mutex::new(None),
        rr_feature: Mutex::new(None),
        rr_refused: Mutex::new(None),
        fsr: None,
    };
    let identity: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
    let projection = view_to_clip([0.1, 5000.0], 0.8, RENDER[0] as f32 / RENDER[1] as f32, true);
    for (name, packed, with_hit, with_mask, evaluate) in [
        ("Ray Reconstruction as in the game", Some(true), true, true, true),
        ("Ray Reconstruction without the hit distance", Some(true), false, true, true),
        ("Ray Reconstruction without the bias mask", Some(true), true, false, true),
        ("Super Resolution", None, false, false, true),
        ("control: no evaluation", Some(true), true, true, false),
    ] {
        let mut made = None;
        rig.run(|list| made = make_feature(ngx, &ctx, list.as_raw(), RENDER, OUTPUT, true, packed));
        let feature = made.unwrap_or_else(|| panic!("{name}: no feature"));
        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
        let mut took = Vec::new();
        for batch in 0..ROUNDS / 8 {
            let of_batch = rig.timed(9, |list, stamp| {
                stamp(0);
                for i in 0..8 {
                    let frame = (batch * 8 + i) as i32;
                    if evaluate {
                        let jitter = [halton(frame % 18 + 1, 2) - 0.5, halton(frame % 18 + 1, 3) - 0.5];
                        let [color, out, depth, vectors] = [&color, &out, &depth, &vectors].map(Interface::as_raw);
                        set_eval_common(&map, color, out, depth, vectors, None, jitter, [1.0; 2], RENDER, 20.0, 1.0, frame == 0);
                        if packed.is_some() {
                            let given = |on: bool, t: &ID3D12Resource| if on { t.as_raw() } else { std::ptr::null_mut() };
                            map.set_resource(c"DLSS.Input.DiffuseAlbedo", albedo.as_raw());
                            map.set_resource(c"DLSS.Input.SpecularAlbedo", specular.as_raw());
                            map.set_resource(c"GBuffer.Normals", normals.as_raw());
                            map.set_resource(c"GBuffer.Roughness", std::ptr::null_mut());
                            map.set_resource(c"DLSSD.SpecularHitDistance", given(with_hit, &hit));
                            map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", given(with_mask, &mask));
                            map.set_pointer(c"WorldToViewMatrix", identity.as_ptr().cast());
                            map.set_pointer(c"ViewToClipMatrix", projection.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()));
                        }
                        // SAFETY: an open list, a live feature and its map; every texture lives on.
                        let result = unsafe { (ngx.evaluate)(list.as_raw(), feature.handle as *const c_void, map.params, std::ptr::null()) };
                        assert!(succeeded(result), "{name}: {}", result_text(result));
                    }
                    stamp(i as u32 + 1);
                }
            });
            // (The first batches warm the card and fill the history.)
            if batch >= 4 {
                took.extend(of_batch);
            }
        }
        took.sort_by(f64::total_cmp);
        let at = |tenth: usize| took[took.len() * tenth / 10];
        println!("{name}, preset {}: {:.3} ms (median of {}; 10 % {:.3}, 90 % {:.3})", crate::rr::preset(), at(5), took.len(), at(1), at(9));
    }
}

/// `v` as a half, for values between 0 and 65504 (smaller than the least normal one: 0).
pub(super) fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    let exponent = (bits >> 23) as i32 - 127 + 15;
    if exponent <= 0 { 0 } else { ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16 }
}

#[test]
fn halves_are_written_as_they_are_read() {
    for (v, h) in [(0.0, 0), (1.0, 0x3c00), (0.5, 0x3800), (2.0, 0x4000), (6.0, 0x4600), (65504.0, 0x7bff)] {
        assert_eq!(half(v), h, "{v}");
    }
}
