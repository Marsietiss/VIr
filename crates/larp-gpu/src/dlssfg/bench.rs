//! UPSCALER-TIME: NVIDIA's frame generation on a compute queue, outside the game: whether NGX takes
//! a compute list at all, whether the picture is the graphics queue's, and the card's time in both.

use windows::Win32::Graphics::Dxgi::Common::*;

use super::*;
use crate::rr::bench::Rig;

const RENDER: [u32; 2] = [2288, 960];
const PICTURE: [u32; 2] = [3440, 1440];
const FRAMES: u32 = 24;

/// Three features made and first evaluated on a graphics list, as the game's is
/// ([`Presenting::present`]); then one goes on there, one on a compute queue's lists, and the third
/// on graphics lists again, which says how far two runs of the same thing agree. With
/// `LARP_DLSS_PATH` and no game running:
/// `<larp-gpu test binary> --ignored --exact --nocapture
/// dlssfg::bench::a_generation_on_the_compute_queue_makes_the_same_picture_on_the_card`.
#[test]
#[ignore = "requires an NVIDIA card with frame generation and LARP_DLSS_PATH"]
fn a_generation_on_the_compute_queue_makes_the_same_picture_on_the_card() {
    println!("{}", crate::dlss::prepare().expect("NGX"));
    let host = crate::host::host().expect("the host device");
    let graphics = Rig::new(host.device.clone().into());
    let compute = Rig::of(host.device.clone().into(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let format = DXGI_FORMAT_R10G10B10A2_UNORM;
    let depth = graphics.texture(RENDER, DXGI_FORMAT_R32_FLOAT, INPUT_REST, false, |t| t.copy_from_slice(&0.001f32.to_le_bytes()));
    let vectors = graphics.texture(RENDER, DXGI_FORMAT_R16G16_FLOAT, INPUT_REST, false, |t| t.fill(0));
    let camera = |x: f32| Camera {
        matrix: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 2.0, 0.0, 1.0]],
        near: 0.1,
        far: 5000.0,
        fov_degrees: 45.0,
        aspect: PICTURE[0] as f32 / PICTURE[1] as f32,
    };
    let view = |frame: u32| View::of_dispatch(&camera(frame as f32 * 0.5), [0.1, 5000.0], 45f32.to_radians(), true).expect("a camera");
    let inputs = Inputs {
        copies: Arc::new(InputCopies { depth: depth.clone(), vectors: vectors.clone(), made_for: Default::default() }),
        render: RENDER,
        vectors_size: RENDER,
        vectors_scale: [1.0; 2],
        jitter: [0.0; 2],
        reset: false,
        planes: [0.1, 5000.0],
        fov: 45f32.to_radians(),
        depth_inverted: true,
        vectors_jittered: false,
        vectors_at_output: false,
        camera: None,
    };
    // Bars that move to the right, over a slope that stays.
    let texel = |frame: u32| {
        let mut i = 0u32;
        move |t: &mut [u8]| {
            let (x, y) = (i % PICTURE[0], i / PICTURE[0]);
            i += 1;
            let bar = if (x + 4000 - 12 * frame) % 240 < 90 { 700 } else { 150 };
            t.copy_from_slice(&(bar | (y * 1023 / PICTURE[1]) << 10 | (x * 1023 / PICTURE[0]) << 20 | 3 << 30).to_le_bytes());
        }
    };
    let pictures = |_| Pictures {
        kept: graphics.texture(PICTURE, format, PICTURE_REST_COMPUTE, true, |t| t.fill(0)),
        generated: vec![graphics.texture(PICTURE, format, PICTURE_REST_COMPUTE, true, |t| t.fill(0))],
        over: Vec::new(),
        made_for: (PICTURE[0], PICTURE[1], format.0),
        over_for: Vec::new(),
        rest: PICTURE_REST_COMPUTE,
    };
    let sides = [("the graphics queue", &graphics), ("the compute queue", &compute), ("the graphics queue again", &graphics)];
    let sets = [0, 1, 2].map(pictures);
    let features = [0, 1, 2].map(|_| {
        let mut made = None;
        graphics.run(|list| made = make_ngx(list, (PICTURE[0], PICTURE[1], format.0), RENDER));
        made.expect("a feature")
    });
    let mut took = [const { Vec::new() }; 3];
    let mut most_off = [0u32; 2];
    let (mut compared, mut unlike_the_title) = (0u64, 0u64);
    for frame in 0..FRAMES {
        let (now, earlier) = (view(frame), view(frame.saturating_sub(1)));
        for (i, (name, rig)) in sides.iter().enumerate() {
            let set = &sets[i];
            graphics.fill(&set.kept, set.rest, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &mut texel(frame));
            // SAFETY: an open list and a live texture at rest.
            graphics.run(|list| unsafe {
                list.ResourceBarrier(&[transition(&set.generated[0], set.rest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            });
            let evaluation = Evaluation {
                feature: &features[i],
                pictures: set,
                inputs: &inputs,
                depth: &depth,
                vectors: &vectors,
                view: &now,
                clip_to_earlier: single(&now.clip_to_clip_of(&earlier)),
                earlier_to_clip: single(&earlier.clip_to_clip_of(&now)),
                reset: super::FrameReset(frame == 0),
                count: 1,
                hudless: None,
            };
            let rig = if frame == 0 { &graphics } else { *rig };
            let ms = rig.timed(2, |list, stamp| {
                stamp(0);
                let failure = evaluate_all(list, &evaluation);
                assert!(failure.is_none(), "{name}, frame {frame}: {failure:?}");
                stamp(1);
                // SAFETY: an open list; the pictures are as the generation had them.
                unsafe { back_to_rest(list, set, None) };
            });
            if frame >= 4 {
                took[i].extend(ms);
            }
        }
        if frame % 6 == 5 {
            let made = sets.each_ref().map(|s| graphics.read(&s.generated[0], s.rest));
            let channels = |t: &[u8]| {
                let v = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
                [v & 1023, (v >> 10) & 1023, (v >> 20) & 1023]
            };
            let mut title = texel(frame);
            for (i, t) in made[0].chunks_exact(4).enumerate() {
                let mut of_title = [0u8; 4];
                title(&mut of_title);
                let here = channels(t);
                for (off, other) in most_off.iter_mut().zip(&made[1..]) {
                    let there = channels(&other[i * 4..i * 4 + 4]);
                    *off = here.iter().zip(there).map(|(a, b)| a.abs_diff(b)).fold(*off, u32::max);
                }
                compared += 1;
                unlike_the_title += u64::from(here[0].abs_diff(channels(&of_title)[0]) > 100);
            }
        }
    }
    for ((name, _), ms) in sides.iter().zip(&mut took) {
        ms.sort_by(f64::total_cmp);
        println!("{name}: {:.3} ms a generation (median of {}; most {:.3})", ms[ms.len() / 2], ms.len(), ms[ms.len() - 1]);
    }
    println!(
        "furthest from the graphics queue's picture, of 1023: the compute queue's {}, the graphics queue's second {}; \
         {unlike_the_title} of {compared} texels are not the title's own picture",
        most_off[0], most_off[1]
    );
    assert!(unlike_the_title > 0, "nothing was generated: the picture is the title's own");
    assert!(most_off[0] <= most_off[1].max(1), "the compute queue's picture is another one");
}
