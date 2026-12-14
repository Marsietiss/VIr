//! `LARP_GLASS_HISTORY` (`by_hash::GLASS`): the replaced stretches of the two programs that
//! resolve the reflections on glass over time.
//!
//! The stretch's own words are run on the card between loads of the registers they read and a
//! store of one they leave, against a model of them, and then over time: a still surface under
//! noisy samples, a light that changes, a surface that moves. The title's code is outside the
//! tree: the ignored test takes its two containers from the folder `LARP_GLASS_CONTAINERS` names
//! (`<hash>.compute.cdxil`), holds the model of the title's blend against the title's own words
//! and translates both programs whole, with the switch off and in both its modes.

use super::super::super::by_hash::{GLASS, TEST_GLASS, parse_glass};
use super::*;

const MERGED: usize = 0;
const STEADY: usize = 1;

/// A pixel as the blend finds it: luma first, then the two chromas.
#[derive(Clone, Copy, Debug, Default)]
struct Pixel {
    now: [f32; 3],
    mean: [f32; 3],
    dev: [f32; 3],
    history: [f32; 3],
    /// How far the history lies, of the picture.
    way: f32,
    /// Whether `now` is a sample of this frame.
    fresh: bool,
}

#[derive(Clone, Copy, Debug)]
struct Constants {
    /// +0x80: the frames of a whole history.
    frames: i32,
    /// +0x88: the width of the clamp.
    width: f32,
    /// +0x98: the second program's weight of the history.
    weight: f32,
    /// +0xa0: whether the title clamps.
    clamps: bool,
}

const USUAL: Constants = Constants { frames: 16, width: 1.25, weight: 0.9, clamps: true };

fn held(x: f32, mean: f32, range: f32) -> f32 {
    x.max(mean - range).min(mean + range)
}

/// What a program leaves in the pixel; `mode` is an index of [`GLASS`], `None` the title's blend.
fn model(program: usize, mode: Option<usize>, c: Constants, p: &Pixel) -> [f32; 3] {
    let width = if c.clamps { c.width } else { 2.0 };
    let clamps = c.clamps || mode.is_some();
    let (like, weight, width) = if program == MERGED {
        // 1 up to two deviations, 0 from four.
        let off = (p.history[0] - p.mean[0]).abs();
        let alike = if off == 0.0 { 1.0 } else { (2.0 - off / (2.0 * p.dev[0])).clamp(0.0, 1.0) };
        let still = (1.0 - 50.0 * p.way).clamp(0.0, 1.0);
        let least = match mode {
            None => 0.25,
            Some(0) => 0.25 + 0.5 * still,
            Some(_) => 0.25 + 0.71 * still,
        };
        let n = c.frames.min(31) as f32;
        let weight = if p.fresh { (alike * (1.0 - 1.0 / n)).max(least) } else { 0.98 };
        (alike * still, weight, width)
    } else {
        let weight = match (p.fresh, mode) {
            (false, _) => 1.0,
            (true, Some(1)) => c.weight.sqrt(),
            (true, _) => c.weight,
        };
        (0.0, weight, width * (1.0 - 0.5 * (100.0 * p.way).clamp(0.0, 1.0)))
    };
    std::array::from_fn(|i| {
        let range = width * p.dev[i];
        let within = held(p.history[i], p.mean[i], range);
        let history = if clamps { within + (p.history[i] - within) * like } else { p.history[i] };
        let now = if mode.is_some() { held(p.now[i], p.mean[i], range) } else { p.now[i] };
        now + (history - now) * weight
    })
}

const PIXELS_AT: u32 = 0x400;
const PIXEL: u32 = 64;

fn bytes_of(c: Constants, pixels: &[Pixel]) -> Vec<u8> {
    let mut b = vec![0u8; PIXELS_AT as usize + pixels.len() * PIXEL as usize];
    let mut put = |at: usize, v: u32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put(0x80, c.frames as u32);
    put(0x88, c.width.to_bits());
    put(0x98, c.weight.to_bits());
    put(0xa0, c.clamps.into());
    for (i, p) in pixels.iter().enumerate() {
        let at = PIXELS_AT as usize + i * PIXEL as usize;
        let floats = p.now.iter().chain(&p.mean).chain(&p.dev).chain(&p.history).chain([&p.way]);
        for (k, v) in floats.enumerate() {
            put(at + 4 * k, v.to_bits());
        }
        put(at + 52, p.fresh.into());
    }
    b.resize(b.len().next_multiple_of(256), 0);
    b
}

/// The program around `stretch`: a pixel's values (its byte in `s0`) to the registers the
/// stretch reads, and `channel` of what it leaves to the buffer.
fn around(program: usize, stretch: &[u32], channel: usize) -> HostShader {
    let mut body = Vec::new();
    let view = if program == MERGED { 60 } else { 48 };
    body.extend(smem(S_LOAD_DWORDX4, view, 4, 32, NO_SOFFSET));
    for k in 0..14u8 {
        body.extend(smem(S_BUFFER_LOAD_DWORD, 12 + k, view, PIXELS_AT + 4 * u32::from(k), 0));
    }
    if program == STEADY {
        body.extend(smem(S_BUFFER_LOAD_DWORD, 58, view, 0x98, NO_SOFFSET));
        body.extend(smem(S_BUFFER_LOAD_DWORD, 57, view, 0xa0, NO_SOFFSET));
    }
    // now, mean, deviation, history; each luma, then the two chromas
    let (to, out): ([u8; 12], [u16; 3]) = if program == MERGED {
        ([10, 11, 12, 9, 7, 8, 13, 14, 15, 20, 19, 18], [9, 7, 8])
    } else {
        ([8, 0, 7, 17, 16, 11, 12, 13, 14, 22, 21, 15], [8, 0, 7])
    };
    for (k, &v) in to.iter().enumerate() {
        body.push(vop1(0x001, v, sgpr(12 + k as u8)));
    }
    body.push(vop1(0x001, 30, sgpr(25)));
    if program == MERGED {
        // The pixel at (0, 0), its history `way` to the side; s[2:3] = fresh.
        body.extend([vop1(0x001, 4, 0x80), vop1(0x001, 5, 0x80), vop1(0x001, 16, 0x80), vop1(0x001, 17, sgpr(24))]);
        body.extend([0xD4C5_0002, 0x80 | u32::from(vgpr(30)) << 9]);
    } else {
        // v28 = 100 * way; VCC = fresh.
        body.extend([vop1(0x001, 28, sgpr(24)), vop2(0x08, 28, 28, 255), 100f32.to_bits()]);
        body.push(0x7D8A_0000 | 30 << 9 | 0x80);
    }
    body.extend_from_slice(stretch);
    body.push(vop1(0x001, 0, 256 + out[channel]));
    // (the first stretch writes s8 and s9, which hold the buffer's descriptor here)
    body.extend(s_load_dwordx4(8, 4));
    let was = VGPRS.replace(32);
    let (shader, _) = lower::with_lists(|| {
        (build_cs_full(&body, false, [1, 1, 1], true, true, Some((8, ResourceType::Cbv)), |_| {}), ())
    });
    VGPRS.set(was);
    shader
}

/// The three channels' programs of a stretch.
fn programs(program: usize, stretch: &[u32]) -> [HostShader; 3] {
    std::array::from_fn(|c| around(program, stretch, c))
}

fn on_the_card(host: &Host, programs: &[HostShader; 3], c: Constants, pixels: &[Pixel]) -> Vec<[f32; 3]> {
    let bytes = bytes_of(c, pixels);
    let size = bytes.len() as u32;
    let bound = Bound { list: vec![0, 5], raw: Some((5, bytes, size)), ..Default::default() };
    let cases: Vec<[u32; 4]> = (0..pixels.len() as u32).map(|i| [i * PIXEL, 0, 0, 0]).collect();
    let [a, b, d] = std::array::from_fn(|k| run_bound(host, &programs[k], &cases, None, &bound).expect("run"));
    (0..pixels.len()).map(|i| [a[i], b[i], d[i]].map(f32::from_bits)).collect()
}

/// A stretch with the `s_nop`s `replace_code` fills it up with.
fn stretch(mode: usize, program: usize) -> Vec<u32> {
    let code = &GLASS[mode][program];
    let mut words = code.words.to_vec();
    assert!(words.len() * 4 <= code.to - code.from, "longer than what it replaces");
    words.resize((code.to - code.from) / 4, 0xBF80_0000);
    words
}

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn any_pixels(n: usize) -> Vec<Pixel> {
    let mut r = Noise(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|i| {
            let mean = [r.next(), r.next() - 0.5, r.next() - 0.5];
            let dev = if i % 11 == 0 { [0.0; 3] } else { [0.2 * r.next() + 1e-3, 0.1 * r.next() + 1e-3, 0.1 * r.next() + 1e-3] };
            let mut near = |reach: f32| std::array::from_fn(|k| mean[k] + dev[k] * reach * (2.0 * r.next() - 1.0));
            let (now, history) = (near(3.0), near(6.0));
            let way = [0.0, 0.0, 0.004 * r.next(), 0.03 * r.next()][i % 4];
            Pixel { now, mean, dev, history, way, fresh: i % 3 != 0 }
        })
        .collect()
}

fn agree(what: &str, got: &[[f32; 3]], program: usize, mode: Option<usize>, c: Constants, pixels: &[Pixel]) {
    for (g, p) in got.iter().zip(pixels) {
        let want = model(program, mode, c, p);
        for k in 0..3 {
            assert!((g[k] - want[k]).abs() < 2e-5, "{what}, {c:?}: channel {k} is {} for {} of {p:?}", g[k], want[k]);
        }
    }
}

const SETTINGS: [Constants; 4] = [
    USUAL,
    Constants { frames: 4, width: 0.5, weight: 0.5, clamps: true },
    Constants { frames: 64, width: 3.0, weight: 0.97, clamps: true },
    Constants { frames: 8, width: 0.0, weight: 0.8, clamps: false },
];

#[test]
fn switch_values() {
    assert_eq!(["careful", " Strong ", "", "0", "off", "1"].map(parse_glass), [Some(0), Some(1), None, None, None, None]);
}

/// The new blends do on the card what the model says, which differs from the title's.
#[test]
fn the_stretches_blend_as_the_model() {
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = device(false).or_else(|_| device(true)).expect("an SM 6.6 device");
    let pixels = any_pixels(512);
    for program in [MERGED, STEADY] {
        for mode in 0..GLASS.len() {
            let shaders = programs(program, &stretch(mode, program));
            for c in SETTINGS {
                let got = on_the_card(&host, &shaders, c, &pixels);
                agree(&format!("program {program}, mode {mode}"), &got, program, Some(mode), c, &pixels);
                let title = got.iter().zip(&pixels).filter(|(g, p)| (g[0] - model(program, None, c, p)[0]).abs() > 1e-3).count();
                assert!(title > 8, "must fail: the title's blend would pass too ({title} differ)");
            }
        }
    }
}

/// Frames of a surface, the history of each what the last left: [`COUNT`] pixels, each with nine
/// samples about it, one its own every fourth frame (the title traces one of four).
const COUNT: usize = 48;
fn frame(r: &mut Noise, f: usize, history: &[f32], way: f32, sample: &mut dyn FnMut(&mut Noise) -> f32) -> Vec<Pixel> {
    (0..COUNT)
        .map(|i| {
            let s: [f32; 9] = std::array::from_fn(|_| sample(r));
            let mean = s.iter().sum::<f32>() / 9.0;
            let dev = (s.iter().map(|v| v * v).sum::<f32>() / 9.0 - mean * mean).abs().sqrt();
            let fresh = (f + i) % 4 == 0;
            let now = if fresh { s[4] } else { mean };
            let one = |v: f32| [v, 0.0, 0.0];
            Pixel { now: one(now), mean: one(mean), dev: one(dev), history: one(history[i]), way, fresh }
        })
        .collect()
}

/// A glint in one ray of six on a dim surface, weighed down as the title weighs its colours.
fn glints(r: &mut Noise) -> f32 {
    let dim = 0.1 + 0.05 * r.next();
    if r.next() < 1.0 / 6.0 { 0.8 } else { dim }
}

type Blend<'a> = &'a mut dyn FnMut(&[Pixel]) -> Vec<f32>;

/// The rms step from frame to frame of a still surface under [`glints`], and its mean light.
fn shimmer(blend: Blend) -> (f32, f32) {
    let mut r = Noise(77);
    let mut history = vec![0.2; COUNT];
    let (mut steps, mut light, mut n) = (0.0, 0.0, 0.0);
    for f in 0..60 {
        let out = blend(&frame(&mut r, f, &history, 0.0, &mut glints));
        if f >= 20 {
            for (a, b) in out.iter().zip(&history) {
                steps += (a - b).powi(2);
                light += a;
                n += 1.0;
            }
        }
        history = out;
    }
    ((steps / n).sqrt(), light / n)
}

/// The farthest a pixel is from a new light of 0.7 `frames` after it took the place of one of
/// 0.1, `way` a frame.
fn lag(blend: Blend, way: f32, frames: usize) -> f32 {
    let mut r = Noise(5);
    let mut history = vec![0.1; COUNT];
    for f in 0..frames {
        history = blend(&frame(&mut r, f, &history, way, &mut |r| 0.7 + 0.02 * (r.next() - 0.5)));
    }
    history.iter().map(|h| (h - 0.7).abs()).fold(0.0, f32::max)
}

/// On the card: a still surface under noisy samples is steadier than with the title's blend, in
/// `strong` more than in `careful`, and no light trails: neither where it changes on a still
/// surface nor on one that moves.
#[test]
fn a_still_surface_is_steadier_and_a_changed_one_does_not_trail() {
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = device(false).or_else(|_| device(true)).expect("an SM 6.6 device");
    for program in [MERGED, STEADY] {
        let mut title = |p: &[Pixel]| p.iter().map(|p| model(program, None, USUAL, p)[0]).collect::<Vec<_>>();
        let was = shimmer(&mut title);
        let mut steps = vec![was.0];
        for mode in 0..GLASS.len() {
            let shader = around(program, &stretch(mode, program), 0);
            let mut card = |p: &[Pixel]| {
                let bytes = bytes_of(USUAL, p);
                let size = bytes.len() as u32;
                let bound = Bound { list: vec![0, 5], raw: Some((5, bytes, size)), ..Default::default() };
                let cases: Vec<[u32; 4]> = (0..p.len() as u32).map(|i| [i * PIXEL, 0, 0, 0]).collect();
                run_bound(&host, &shader, &cases, None, &bound).expect("run").into_iter().map(f32::from_bits).collect::<Vec<_>>()
            };
            let now = shimmer(&mut card);
            let (changed, moved) = (lag(&mut card, 0.0, 2), lag(&mut card, 0.03, 2));
            eprintln!(
                "program {program}, mode {mode}: step {:.4} of {:.4}, light {:.4} of {:.4}; two frames after a change {changed:.4} still, {moved:.4} moving",
                now.0, was.0, now.1, was.1
            );
            steps.push(now.0);
            assert!(changed < 0.03 && moved < 0.03, "a trail: {changed}, {moved}");
        }
        assert!(steps[1] < 0.9 * steps[0], "careful is no steadier: {steps:?}");
        assert!(steps[2] < 0.97 * steps[1], "strong is no steadier than careful: {steps:?}");
    }
    // Must fail: a history kept as it is, unclamped, trails.
    let mut kept = |p: &[Pixel]| p.iter().map(|p| p.now[0] + (p.history[0] - p.now[0]) * 0.9).collect::<Vec<_>>();
    assert!(lag(&mut kept, 0.0, 2) > 0.3);
}

/// The title's two programs: the model of its blend against its own words on the card; off, not a
/// byte or key of them changes; in both modes they change where [`GLASS`] says, translate, and
/// make a pipeline on the card.
#[test]
#[ignore = "the title's programs, in the folder LARP_GLASS_CONTAINERS names"]
fn the_titles_two_programs() {
    use super::super::super::{rules_for, translate, translated_program};
    let set_glass_for_tests = |mode: Option<usize>| TEST_GLASS.set(Some(mode));
    let dir = std::path::PathBuf::from(std::env::var_os("LARP_GLASS_CONTAINERS").expect("LARP_GLASS_CONTAINERS"));
    let _one = super::super::super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let host = device(false).expect("an SM 6.6 device");
    let pixels = any_pixels(512);
    // As the layer tells the translator of a card of 32-lane waves; with the waves of 64 it takes
    // for granted otherwise, such a card refuses the title's programs as they are.
    super::super::super::set_host_max_wave(32);
    for (program, hash) in [(MERGED, "34992f2b65a789a5"), (STEADY, "1069ceb574bc92ca")] {
        let container = std::fs::read(dir.join(format!("{hash}.compute.cdxil"))).expect("container");
        let native = translated_program(&crate::dxbc::Container::parse(&container).unwrap()).unwrap();
        set_glass_for_tests(None);
        assert_eq!(native.patched_code(), native.code, "{hash}: off, the code is the title's");
        let (key, dxil) = (rules_for(&container), translate(&container).expect("translate").dxil);
        host.compute_pipeline(&translate(&container).unwrap()).expect("off: a pipeline");
        if let Some(to) = std::env::var_os("LARP_GLASS_DUMP") {
            std::fs::write(std::path::Path::new(&to).join(format!("{hash}.off.dxil")), &dxil).unwrap();
        }
        let at = &GLASS[0][program];
        for mode in 0..GLASS.len() {
            set_glass_for_tests(Some(mode));
            let code = native.patched_code();
            assert_eq!(code.len(), native.code.len());
            assert!(code[..at.from] == native.code[..at.from] && code[at.to..] == native.code[at.to..], "{hash}: changed outside");
            assert_ne!(code, native.code, "{hash}: mode {mode} changes nothing");
            assert_ne!(rules_for(&container), key, "{hash}: mode {mode} has the key of off");
            let on = translate(&container).expect("translate");
            assert_ne!(on.dxil, dxil);
            validate_dxil(&on.dxil, hash);
            host.compute_pipeline(&on).expect("a pipeline");
        }
        set_glass_for_tests(None);
        assert!(rules_for(&container) == key && translate(&container).unwrap().dxil == dxil);
        eprintln!("{hash}: off as the title's, both modes translate and make a pipeline");
        let mut own: Vec<u32> = native.code[at.from..at.to].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        if program == STEADY {
            // Its last word takes EXEC back from s[22:23], which nothing here has set.
            assert_eq!(own.pop(), Some(0xBEFE_0416));
        }
        let shaders = programs(program, &own);
        for c in SETTINGS {
            agree(&format!("{hash}, the title's"), &on_the_card(&host, &shaders, c, &pixels), program, None, c, &pixels);
        }
    }
    TEST_GLASS.set(None);
}
