//! EXACT-PORTS: natives of DC-NATIVE-2 and ports of VODKA-PORT-1 held to their translations bit for bit, on the card.
//!
//! `LARP_NATIVE_DIR=<folder of <hash16>.cdxil>`, `cargo test -p larp-shader --lib exact_natives --
//! --ignored --nocapture --test-threads=1`. `LARP_EXACT_ONLY=<hash8>,...` names some of the programs;
//! `LARP_EXACT_CASES` the input sets of each (default 24); `LARP_EXACT_OLD=<folder of <hash16>.compute.hlsl>`
//! a second form of each (the file before a fix), compiled the way its own text asks, which must fail; more
//! folders after a `;` are only timed.
//!
//! The sets are the cases of `native_dc2_tests` (history kept, packed, disoccluded, clear, no history yet)
//! with constants that are no longer 0 and 1 ([`vary`]), on pictures whose last column and row leave a group
//! partly filled; in one set of three every sixteenth float read from a texture is one of [`SPECIAL`].

use std::collections::BTreeMap;

use super::host::Host;
use super::native_dc2_tests::{
    Case, Data, Out, Rng, SENTINEL, Ty, case_34fb, case_gi, dumpbin, native_at, native_from, run, set_raw, set_tex, translate_as_launched, typed_entries,
};
use super::native_vodka_tests::{case_a25, case_f0c, oct24};

type Key = (u32, u32);
type CaseFn = fn(&BTreeMap<Key, Ty>, u32, u32, u64, u32) -> Case;

struct Program {
    hash: &'static str,
    /// Its folder under `shaders/`.
    folder: &'static str,
    /// Picture sizes, by turns after each round of the cases.
    sizes: [(u32, u32); 3],
    /// Size of the timed dispatch, and its cases.
    big: (u32, u32),
    timed: &'static [u32],
    case: CaseFn,
    modes: u32,
    /// Texture and buffer entries that hold integers: no special float goes in.
    ints: &'static [Key],
    /// Constants and raw dwords that stay as the case sets them (sizes, counts, switches).
    keep: &'static [(Key, &'static [usize])],
    /// Floats the case leaves 0 (or 1): `(entry, dword, low, high)`.
    set: &'static [(Key, usize, f32, f32)],
}

const PROGRAMS: [Program; 5] = [
    Program {
        hash: "34fb51b8a0312e82",
        folder: "native",
        // (the last column and row of the second and third sizes leave groups partly filled)
        sizes: [(64, 32), (61, 29), (33, 18)],
        big: (512, 256),
        timed: &[0],
        case: case_34fb,
        modes: 5,
        ints: &[(0, 56), (0, 58), (1, 4), (1, 6), (1, 8), (1, 10), (1, 12)],
        keep: &[((1, 28), &[4, 5, 6, 7, 8, 11, 33, 34]), ((0, 120), &[168]), ((0, 123), &[630, 631])],
        set: &[
            ((1, 0), 5, -0.05, 0.05),
            ((1, 0), 6, -0.05, 0.05),
            ((1, 0), 8, -0.05, 0.05),
            ((1, 0), 9, -0.05, 0.05),
            ((1, 0), 10, -0.05, 0.05),
            ((1, 0), 11, -0.05, 0.05),
            ((1, 27), 105, -0.002, 0.002),
            ((1, 27), 108, -0.002, 0.002),
            ((1, 27), 112, -0.002, 0.002),
            ((1, 27), 113, -0.002, 0.002),
            ((1, 27), 115, -0.002, 0.002),
            ((1, 28), 46, 0.3, 0.6),
            ((1, 28), 47, -0.2, 0.2),
            ((1, 28), 85, -0.05, 0.05),
            ((1, 28), 86, -0.05, 0.05),
            ((1, 28), 88, -0.05, 0.05),
            ((1, 28), 90, -0.05, 0.05),
            ((1, 28), 92, -0.05, 0.05),
            ((1, 28), 93, -0.05, 0.05),
            ((1, 28), 130, 0.0, 0.5),
        ],
    },
    Program {
        hash: "940c2635dc1312f4",
        folder: "native",
        sizes: [(64, 48), (61, 29), (40, 50)],
        big: (512, 256),
        timed: &[GATHER_CALM],
        case: case_gather,
        modes: 8,
        ints: INTS_GI,
        keep: KEEP_GI,
        set: &[],
    },
    Program {
        hash: "2dc364df5d3278b8",
        folder: "native",
        sizes: [(64, 48), (61, 29), (40, 50)],
        big: (512, 256),
        timed: &[GATHER_CALM],
        case: case_gather,
        modes: 8,
        ints: INTS_GI,
        keep: KEEP_GI,
        set: &[],
    },
    Program {
        hash: "f0c91b4d2578f5bf",
        folder: "replace-vodka",
        sizes: [(64, 64), (56, 40), (24, 72)],
        big: (512, 256),
        timed: &[1, MASKS_CALM],
        case: case_masks,
        modes: 8,
        ints: &[(0, 13), (0, 52), (0, 54), (0, 61), (0, 127)],
        keep: KEEP_MASKS,
        set: &[],
    },
    Program {
        hash: "a25ed0e3d4d521ba",
        folder: "replace-vodka",
        sizes: [(16, 1), (4, 1), (24, 1)],
        big: (64, 1),
        timed: &[0],
        case: case_fluid,
        modes: 4,
        ints: &[],
        keep: &[((1, 0), &[usize::MAX])],
        set: &[],
    },
];

const INTS_GI: &[Key] = &[(0, 56), (0, 58), (1, 8), (1, 1), (0, 48), (0, 46), (1, 0), (1, 4)];
// (`case_gather` draws every constant itself)
const KEEP_GI: &[(Key, &[usize])] = &[
    ((1, 3), &[usize::MAX]),
    ((1, 17), &[usize::MAX]),
    ((1, 18), &[usize::MAX]),
    ((0, 23), &[usize::MAX]),
    ((0, 28), &[usize::MAX]),
    ((0, 31), &[usize::MAX]),
    ((0, 33), &[usize::MAX]),
    ((0, 35), &[usize::MAX]),
    ((0, 51), &[usize::MAX]),
    ((0, 123), &[usize::MAX]),
];

const KEEP_MASKS: &[(Key, &[usize])] = &[
    ((1, 0), &[usize::MAX]),
    ((1, 8), &[usize::MAX]),
    ((0, 2), &[usize::MAX]),
    ((0, 15), &[usize::MAX]),
    ((0, 22), &[usize::MAX]),
    ((0, 24), &[usize::MAX]),
    ((0, 31), &[usize::MAX]),
    ((0, 42), &[usize::MAX]),
    ((0, 172), &[usize::MAX]),
    ((0, 174), &[usize::MAX]),
    ((0, 177), &[usize::MAX]),
    ((0, 178), &[usize::MAX]),
];

/// The values at the limits, as `equiv_tests` has them.
const SPECIAL: [u32; 16] = [
    0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0000, 0x7F7F_FFFF, 0xFF7F_FFFF,
    0x0080_0000, 0x3F80_0000, 0xBF80_0000, 0x3F7F_FFFF, 0x7F80_0001,
];

const GATHER_CALM: u32 = 8;

/// The final gathers over a scene of flat pieces of 16x16 pixels, each a plane before the camera, with the
/// probes on those planes: the reservoir loop finds some, many or none (`case_gi` sets no probe layer, so
/// its loop never runs). All 32 material codes, the sky, the half-resolution output and both packings.
/// Modes: 0 plain, 1 packed, 2 every other pixel, 3 the other depth, no sky and a mask over tiles, 4 probes
/// behind the surface (the fallback), 5 bent normals near and at length 0, 6 constants at the limits, 7 all
/// translucent. Only timed: 8, materials by piece.
fn case_gather(typed: &BTreeMap<Key, Ty>, w: u32, h: u32, seed: u64, mode: u32) -> Case {
    let mut c = case_gi(typed, w.next_multiple_of(16), h.next_multiple_of(16), seed, u32::from(mode == 1));
    let mut rng = Rng::new(seed ^ 0x6A7E_E200);
    let f = |v: f32| v.to_bits();
    let calm = mode == GATHER_CALM;
    let n = (w * h) as usize;
    let (tw, th) = (w.div_ceil(16), h.div_ceil(16));
    let tiles = (tw * th) as usize;

    // The camera.
    let mut cam = vec![0u32; 1024];
    let (near, far) = (rng.f(0.5, 1.5), rng.f(0.001, 0.05));
    let ray = [
        [rng.f(0.6, 0.9), rng.f(-0.1, 0.1), rng.f(-0.1, 0.1)],
        [rng.f(-0.1, 0.1), rng.f(0.1, 0.2), rng.f(0.8, 1.0)],
        [rng.f(-0.05, 0.05), rng.f(0.4, 0.6), rng.f(-0.3, 0.1)],
    ];
    cam[2] = f(near);
    cam[3] = f(far);
    for (i, v) in ray.iter().flatten().enumerate() {
        cam[4 + i] = f(*v);
    }
    cam[17] = f(w as f32);
    cam[18] = f(h as f32);
    cam[19] = f(1.0 / w as f32);
    cam[20] = f(1.0 / h as f32);
    set_raw(&mut c, (1, 3), cam);
    let ray_at = |x: u32, y: u32| -> [f32; 3] {
        let (a, b) = ((x as f32 + 0.5) * 2.0 / w as f32 - 1.0, 1.0 - (y as f32 + 0.5) * 2.0 / h as f32);
        std::array::from_fn(|i| ray[i][0] * a + ray[i][1] * b + ray[i][2])
    };

    // The surface: plane normals towards the camera or not, and a depth each.
    let unit = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / l)
    };
    let planes: Vec<([f32; 3], f32)> = (0..tiles)
        .map(|_| (unit([rng.f(-0.7, 0.7), rng.f(-1.0, -0.3), rng.f(-0.9, 0.9)]), rng.f(1.0, 12.0)))
        .collect();
    let same = rng.u() as usize % tiles;
    let piece = |x: u32, y: u32| {
        let t = (y / 16 * tw + x / 16) as usize;
        // (a third of the pieces share one plane)
        planes[if t % 3 == 0 { same } else { t }]
    };
    let mid = ray_at(w / 2, h / 2);
    let z_at = |x: u32, y: u32| -> f32 {
        let (p, z) = piece(x, y);
        let r = ray_at(x, y);
        let dot = |a: [f32; 3]| a[0] * p[0] + a[1] * p[1] + a[2] * p[2];
        (z * dot(mid) / dot(r)).clamp(0.6, 50.0)
    };
    let oct24 = |v: [f32; 3]| -> [u32; 3] {
        let l = v[0].abs() + v[1].abs() + v[2].abs();
        let (mut x, mut y) = (v[0] / l, v[1] / l);
        if v[2] < 0.0 {
            (x, y) = ((1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y));
        }
        let q = |v: f32| ((v * 0.5 + 0.5) * 4095.0).round() as u32;
        let n = q(x) | q(y) << 12;
        [0, 8, 16].map(|s| (((n >> s & 255) as f32 + 0.25) / 255.0).to_bits())
    };
    let texels = |rng: &mut Rng, t: &mut dyn FnMut(&mut Rng, u32, u32) -> [u32; 4]| -> Vec<[u32; 4]> {
        (0..n as u32).map(|i| t(rng, i % w, i / w)).collect()
    };
    // (depth 0 is the sky: never reached by the first depth in mode 3)
    let depth = texels(&mut rng, &mut |rng, x, y| {
        let d = 1.0 + far - near / z_at(x, y);
        [if !calm && rng.u() % 32 == 0 { 0 } else { f(d) }, 0, 0, 0]
    });
    set_tex(&mut c, (0, 86), w, h, depth.clone());
    set_tex(&mut c, (0, 94), w, h, depth.iter().enumerate().map(|(i, d)| [if i % 5 == 0 { d[0] ^ 1 << 31 } else { d[0] }, 0, 0, 0]).collect());
    set_tex(&mut c, (0, 56), tw, th, (0..tiles).map(|t| [u32::from(t % 4 == 1), 0, 0, 0]).collect());
    for (k, spread) in [((1, 5), 0.01), ((1, 10), 0.3)] {
        let t = texels(&mut rng, &mut |rng, x, y| {
            let p = piece(x, y).0.map(|v| v + rng.f(-spread, spread) * f32::from(rng.u() % 4 == 0));
            let v = if rng.u() % 24 == 0 { [rng.f(-1.0, 1.0), rng.f(-1.0, 1.0), rng.f(-1.0, 1.0)] } else { p };
            let o = oct24(v);
            [o[0], o[1], o[2], f(rng.f(0.0, 1.0))]
        });
        set_tex(&mut c, k, w, h, t);
    }
    let bent = match mode {
        5 => 0.05,
        _ => 1.0,
    };
    let t = texels(&mut rng, &mut |rng, x, y| {
        let l = bent * rng.f(0.2, 1.05);
        let p = piece(x, y).0.map(|v| f((v + rng.f(-0.4, 0.4)) * l * 0.5 + 0.5));
        let flat = mode == 5 && (x / 8 + y / 8) % 2 == 0;
        if flat { [f(0.5), f(0.5), f(0.5), 0] } else { [p[0], p[1], p[2], 0] }
    });
    set_tex(&mut c, (0, 100), w, h, t);

    // The materials: all 32 codes by the pixel (by the piece when timed), their thickness and profile.
    let code = |rng: &mut Rng, x: u32, y: u32| match mode {
        GATHER_CALM => [5, 7, 18, 19, 19, 20, 27, 2][((y / 32 * 7 + x / 32) % 8) as usize],
        7 => [5, 7, 18, 19, 20, 27, 28, 19][(rng.u() % 8) as usize],
        _ => (y * w + x + rng.u() % 3) % 32,
    };
    let t = texels(&mut rng, &mut |rng, x, y| [0, 0, 0, f(((code(rng, x, y) + rng.u() % 8 * 32) as f32 + 0.25) / 255.0)]);
    set_tex(&mut c, (0, 70), w, h, t);
    let t = texels(&mut rng, &mut |rng, _, _| [rng.u() & 255, if calm || mode == 7 { [0, 2, 3, 6, 7, 11][rng.u() as usize % 6] } else { rng.u() & 255 }, 0, 0]);
    set_tex(&mut c, (0, 58), w, h, t);
    let t = texels(&mut rng, &mut |rng, _, _| [0, 0, 0, if rng.u() % 4 == 0 { 0 } else { f(rng.f(0.0, 1.0)) }]);
    set_tex(&mut c, (0, 78), w, h, t);
    let t = texels(&mut rng, &mut |rng, _, _| [0, if rng.u() % 4 == 0 { 0 } else { f(rng.f(0.0, 1.0)) }, 0, 0]);
    set_tex(&mut c, (0, 95), w, h, t);
    let t = texels(&mut rng, &mut |rng, _, _| [f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0))]);
    set_tex(&mut c, (0, 113), w, h, t);
    let profiles: Vec<u32> = (0..64)
        .flat_map(|p| {
            let rgb = [0, 1, 2].map(|i| if p % 4 == i { 0.0 } else { rng.f(50.0, 4000.0) });
            let v = [0.0, 0.0, 0.0, 0.0, rgb[0], rgb[1], rgb[2], 0.0, 0.0, rng.f(0.0, 4.0), rng.f(0.0, 3.0), rng.f(0.0, 3.0)];
            v.map(f32::to_bits)
        })
        .collect();
    set_raw(&mut c, (0, 51), profiles);
    let t = texels(&mut rng, &mut |rng, _, _| [rng.u() & 255, rng.u() & 15, 0, 0]);
    set_tex(&mut c, (1, 8), w, h, t);

    // The probes: three layers of cells, on the pieces' planes, some empty, some elsewhere.
    let layers = 3usize;
    let mut probes = vec![0u32; (tiles * layers + 16) * 3];
    for i in 0..tiles * layers {
        let (cx, cy) = ((i % tiles) as u32 % tw, (i % tiles) as u32 / tw);
        let (x, y) = ((cx * 16 + rng.u() % 16).min(w - 1), (cy * 16 + rng.u() % 16).min(h - 1));
        let mut z = z_at(x, y);
        if mode == 4 || rng.u() % 8 == 0 {
            z *= rng.f(1.2, 3.0);
        }
        if rng.u() % 12 == 0 {
            z = -1.0;
        }
        let v = piece(x, y).0.map(|v| ((v * 127.5 + 127.5).round() as u32).min(255));
        let v = if rng.u() % 8 == 0 { [rng.u() & 255, rng.u() & 255, rng.u() & 255] } else { v };
        probes[i * 3] = x | y << 13 | u32::from(rng.u() % 4 != 0) << 31;
        probes[i * 3 + 1] = f(z);
        probes[i * 3 + 2] = v[0] | v[1] << 8 | v[2] << 16 | rng.u() << 24;
    }
    set_raw(&mut c, (0, 35), probes);
    let half = |v: f32| {
        let b = v.to_bits();
        let e = (b >> 23 & 255) as i32 - 112;
        let s = b >> 16 & 0x8000;
        if e <= 0 { s } else { s | (e as u32).min(30) << 10 | b >> 13 & 0x3FF }
    };
    let sh = (0..(tiles * layers + 16) * 14)
        .map(|i| {
            let mut one = |base: bool| half(if base { rng.f(0.2, 4.0) } else { rng.f(-0.8, 0.8) });
            let (a, b) = (one(i % 14 < 2), one(i % 14 == 0));
            let odd = if !calm && seed % 3 == 0 && i % 97 == 5 { [0x7C00, 0x7E01, 0x8001, 0xFC00][i % 4] } else { a };
            odd | b << 16
        })
        .collect();
    set_raw(&mut c, (0, 33), sh);
    let mut buf = |k: Key, len: usize, v: &mut dyn FnMut(&mut Rng, usize) -> [u32; 4]| {
        if let Some((_, Data::Buf(b))) = c.views.get_mut(&k) {
            *b = (0..len).map(|i| v(&mut rng, i)).collect();
        }
    };
    // (the first gather reads the second half of the list)
    buf((1, 1), tiles * 2, &mut |_, i| [(i % tiles) as u32 % tw * 16 | (i % tiles) as u32 / tw * 16 << 16, 0, 0, 0]);
    buf((1, 0), tiles * layers + 16, &mut |r, _| [r.u() & 0xFFFF, 0, 0, 0]);
    buf((0, 46), tiles * layers + 16, &mut |r, _| [0, [0, 255, r.u() & 255, r.u() & 255][r.u() as usize % 4], 0, 0]);
    buf((1, 4), tiles * layers + 16, &mut |r, _| [(16 + r.u() % 12) << 27 | r.u() & 0x07FF_FFFF, 0, 0, 0]);
    buf((0, 48), 128 * 128 * 8, &mut |r, _| [r.u(), 0, 0, 0]);

    // The constants.
    let mut gi = vec![0u32; 1024];
    (gi[449], gi[450], gi[451]) = (tw, th, 16);
    for i in 453..455 {
        gi[i] = f(rng.f(0.005, 0.02));
    }
    gi[465] = if mode == 3 { f(0.0) } else { f(rng.f(0.2, 1.5)) };
    gi[467] = f(rng.f(0.3, 4.0));
    gi[486] = f(rng.f(-0.2, 0.2));
    gi[487] = f(rng.f(0.0, 0.8));
    gi[488] = f(rng.f(0.5, 4.0));
    gi[489] = f(rng.f(0.3, 2.0));
    for i in 490..496 {
        gi[i] = f(rng.f(0.1, 1.6));
    }
    gi[497] = f(rng.f(-0.5, 0.5));
    for i in 504..507 {
        gi[i] = f(rng.f(0.0, 0.4));
    }
    let mut env = vec![0u32; 1024];
    for i in 319..322 {
        env[i] = f(rng.f(0.2, 2.0));
    }
    (env[376], env[377]) = (rng.u() % 64, rng.u() % 64);
    env[436] = f(rng.f(-2.0, 0.0));
    env[439] = f(rng.f(1.0, 4.0));
    for i in [440, 441, 443, 444] {
        env[i] = f(rng.f(-0.1, 0.1));
    }
    let mut exposure = vec![f(rng.f(0.1, 3.0)), f(rng.f(0.1, 3.0))];
    let mut main = vec![0u32; 1024];
    for (i, v) in [(4, w as f32), (5, h as f32), (6, 1.0 / w as f32), (7, 1.0 / h as f32)] {
        main[i] = f(v);
    }
    main[10] = rng.u() % 64;
    main[11] = u32::from(mode == 1);
    main[26] = f(rng.f(0.3, 2.0));
    main[32] = f(rng.f(0.3, 4.0));
    for i in 55..63 {
        main[i] = f(rng.f(0.2, 2.5));
    }
    main[55] = f(rng.f(0.2, 1.0));
    main[65] = f(rng.f(0.1, 2.0));
    main[81] = u32::from(mode == 3) | rng.u() << 1;
    for i in [104, 106] {
        main[i] = f(rng.f(-0.2, 0.3));
        main[i + 1] = f(rng.f(0.0, 1.0));
    }
    main[108] = f(rng.f(-0.3, 0.3));
    main[109] = f(rng.f(0.2, 0.8));
    main[118] = f(rng.f(0.0, 1.0));
    main[124] = 1;
    main[125] = if calm { 2 } else { rng.u() % layers as u32 + 1 };
    main[126] = u32::from(mode == 2);
    main[127] = f(rng.f(0.3, 4.0));
    let mut cb_cam = vec![0u32; 1024];
    cb_cam[21] = f(rng.f(0.2, 3.0));
    for i in 48..51 {
        cb_cam[i] = f(rng.f(-3.0, 3.0));
    }
    let mut tile = vec![0u32; 1024];
    tile[555] = f(rng.f(0.0, 2.0));
    for i in 556..560 {
        tile[i] = f(rng.f(-0.3, 0.3));
    }
    for i in 564..566 {
        tile[i] = f(rng.f(-3.0, 3.0));
    }
    tile[566] = if mode % 3 == 1 { f(-1.0) } else { f(rng.f(0.05, 0.4)) };
    tile[567] = f(rng.f(-0.2, 0.6));
    (tile[630], tile[631]) = (1, u32::from(mode == 3));
    tile[691] = f(rng.f(0.5, 8.0));
    for i in 721..724 {
        tile[i] = f(rng.f(0.0, 0.3));
    }
    if mode == 6 {
        let odd = |r: &mut Rng| [0, 1 << 31, 0x7F80_0000, 0x7FC0_0000, 0xFF80_0000, 1][r.u() as usize % 6];
        // Two or three of these, another choice in each set.
        for _ in 0..2 + rng.u() % 2 {
            let v = odd(&mut rng);
            match rng.u() % 12 {
                0 => gi[465] = v,
                1 => gi[467] = v,
                2 => gi[488] = v,
                3 => gi[489] = v,
                4 => exposure[0] = v,
                5 => exposure[1] = v,
                6 => main[26] = v,
                7 => main[32] = v,
                8 => main[58] = v,
                9 => tile[691] = v,
                10 => cb_cam[21] = v,
                _ => tile[566] = v,
            }
        }
    }
    set_raw(&mut c, (0, 28), gi);
    set_raw(&mut c, (0, 31), env);
    set_raw(&mut c, (0, 23), exposure);
    c.heap_consts.insert((1, 18), main);
    c.heap_consts.insert((1, 17), cb_cam);
    c.heap_consts.insert((0, 123), tile);
    c.groups = (tiles as u32 * if mode == 2 { 4 } else { 8 }, 1, 1);
    c
}

/// The fluid step over w^3 cells (w a multiple of 4): the cases of `case_a25` with any grid spacing, and a
/// fourth whose divergence and every fifth pressure are 0 or -0.
fn case_fluid(typed: &BTreeMap<Key, Ty>, w: u32, _h: u32, seed: u64, mode: u32) -> Case {
    let mut c = case_a25(typed, w / 4, seed, mode % 3);
    let mut rng = Rng::new(seed ^ 0xF1_0D);
    set_one(&mut c, (1, 0), 42, [1.0, rng.f(0.1, 3.0), rng.f(-2.0, 2.0)][(seed % 3) as usize]);
    if let (3, Some((_, Data::Tex3D { texels, .. }))) = (mode, c.views.get_mut(&(1, 2))) {
        for (i, t) in texels.iter_mut().enumerate() {
            t[1] = if i % 2 == 0 { 0 } else { 0x8000_0000 };
            if i % 5 == 0 {
                t[0] = t[1];
            }
        }
    }
    c
}

/// Puts a float into a constant or raw view.
fn set_one(c: &mut Case, k: Key, dword: usize, v: f32) {
    set_word(c, k, dword, v.to_bits());
}
fn set_word(c: &mut Case, k: Key, dword: usize, v: u32) {
    if let Some(w) = c.heap_consts.get_mut(&k) {
        w[dword] = v;
    } else if let Some((_, Data::Raw(w))) = c.views.get_mut(&k) {
        w[dword] = v;
    } else {
        panic!("{k:?} is no constant view");
    }
}

const MASKS_CALM: u32 = 8;

/// The material masks over every material and every direction of the normals, with wetness, water, eyes,
/// the mirrors' plane test and the ray choice each on in some of the modes and some of the pixels.
fn case_masks(typed: &BTreeMap<Key, Ty>, w: u32, h: u32, seed: u64, mode: u32) -> Case {
    let mut c = case_f0c(typed, w, h, seed, if mode == 2 { 2 } else { 1 });
    let mut rng = Rng::new(seed ^ 0x3A5C);
    let n = (w * h) as usize;
    let f = |v: f32| v.to_bits();
    let unit = |rng: &mut Rng| {
        let v = [rng.f(-1.0, 1.0), rng.f(-1.0, 1.0), rng.f(-1.0, 1.0)];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-3);
        oct24(v.map(|x| x / l))
    };
    let smooth = mode % 2 == 1;
    let gb0 = (0..n)
        .map(|_| [f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0)), f(((rng.u() % 256) as f32 + 0.25) / 255.0)])
        .collect();
    set_tex(&mut c, (0, 73), w, h, gb0);
    let wet = (0..n)
        .map(|_| {
            let t = unit(&mut rng);
            let dry = [1.0, rng.f(0.0, 1.0), rng.f(0.2, 0.6)][(rng.u() % 3) as usize];
            [t[0], t[1], t[2], f(dry)]
        })
        .collect();
    set_tex(&mut c, (0, 109), w, h, wet);
    let normal = (0..n)
        .map(|_| {
            let t = unit(&mut rng);
            [f(if smooth { rng.f(0.94, 1.0) } else { rng.f(0.0, 1.0) }), t[0], t[1], t[2]]
        })
        .collect();
    set_tex(&mut c, (0, 146), w, h, normal);
    let colour = (0..n)
        .map(|_| {
            let last = [0.0, 1.0, rng.f(0.0, 1.0), rng.f(0.0, 1.0)][(rng.u() % 4) as usize];
            [f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0)), f(rng.f(0.0, 1.0)), f(last)]
        })
        .collect();
    set_tex(&mut c, (0, 94), w, h, colour);
    set_tex(&mut c, (0, 54), w, h, (0..n).map(|_| [0, rng.u() & 255, 0, 0]).collect());
    let aux = (0..n)
        .map(|_| {
            let cut = [0.0, rng.f(0.0, 1.0)][(rng.u() % 2) as usize];
            let row = [1.0, (rng.u() % 40) as f32 / 255.0][(rng.u() % 8).min(1) as usize];
            [f(rng.f(0.0, 1.0)), f(cut), f(row), f(if row == 1.0 { 1.0 } else { 0.0 })]
        })
        .collect();
    set_tex(&mut c, (0, 125), w, h, aux);
    let ext = (0..n).map(|_| [0; 4].map(|_: u32| f([rng.f(0.0, 1.0), (rng.u() % 9) as f32 / 8.0][(rng.u() % 8 == 0) as usize]))).collect();
    set_tex(&mut c, (0, 158), w, h, ext);

    // Water: its two masks and two depths, and the plane it falls back to.
    let water = mode != 0 && mode != 5;
    set_tex(&mut c, (0, 61), w, h, (0..n).map(|_| [if water { rng.u() & 0xffff } else { 0 }, 0, 0, 0]).collect());
    set_tex(&mut c, (0, 127), w, h, (0..n).map(|_| [rng.u() & 0xffff, 0, 0, 0]).collect());
    for k in [(0, 164), (0, 83)] {
        set_tex(&mut c, k, w, h, (0..n).map(|_| [f([0.0, rng.f(0.0, 1.0)][(rng.u() % 2) as usize]), 0, 0, 0]).collect());
    }
    set_one(&mut c, (1, 8), 50, rng.f(-3.0, 3.0));
    set_one(&mut c, (0, 24), 220, rng.f(-3.0, 3.0));
    set_one(&mut c, (0, 177), 588, [-1.0, rng.f(-3.0, 3.0)][(mode % 2) as usize]);
    set_one(&mut c, (0, 177), 467, rng.f(-3.0, 3.0));
    // The other depth, the 16x16 tiles left out, the class offsets.
    set_word(&mut c, (0, 172), 98, mode >> 1 & 1);
    set_tex(&mut c, (0, 124), w, h, (0..n).map(|_| [f(rng.f(-1.0, 1.0)), 0, 0, 0]).collect());
    set_word(&mut c, (0, 177), 630, u32::from(mode == 6));
    set_tex(&mut c, (0, 52), w, h, (0..n).map(|_| [u32::from(rng.u() % 4 == 0), 0, 0, 0]).collect());
    set_word(&mut c, (0, 178), 15, [0, 2][(mode % 4 != 0) as usize]);
    set_one(&mut c, (0, 24), 402, [0.5, 1.0][(mode % 2) as usize]);
    set_one(&mut c, (0, 24), 403, rng.f(0.0, 0.002));

    // The rays, near and far.
    for d in 4..13 {
        set_one(&mut c, (1, 0), d, rng.f(-1.0, 1.0));
    }
    set_one(&mut c, (1, 0), 13, rng.f(0.05, 0.3));
    set_one(&mut c, (1, 0), 14, rng.f(50.0, 500.0));
    // The material limits.
    set_word(&mut c, (0, 22), 126, 0x2c00_0000 + (rng.u() % 0x800 << 16));
    set_word(&mut c, (0, 22), 112, (0x3800 + rng.u() % 0x400) << 16 | 0x3000 + rng.u() % 0x400);
    for d in [78, 79, 80, 107] {
        set_one(&mut c, (0, 22), d, rng.f(0.0, 1.0));
    }
    set_one(&mut c, (0, 24), 397, rng.f(-0.2, 0.2));
    set_one(&mut c, (0, 24), 398, rng.f(0.0, 1.0));
    set_one(&mut c, (0, 24), 399, [0.0, rng.f(0.0, 1.0)][(mode % 2) as usize]);
    set_word(&mut c, (0, 24), 380, rng.u() & 255);
    // The mirror's plane and the four planes around it.
    set_one(&mut c, (0, 24), 88, 1.0);
    for (p, wide) in [(131, 0.02), (189, 0.1), (193, 0.1), (197, 0.1), (201, 0.1)] {
        for d in 0..3 {
            set_one(&mut c, (0, 24), p + d, rng.f(-wide, wide));
        }
    }
    set_one(&mut c, (0, 24), 135, rng.f(-0.05, 0.05));
    for d in [192, 196, 200, 204] {
        set_one(&mut c, (0, 24), d, rng.f(0.0, 0.1));
    }
    // Eyes: the frame of each, its wetness, its iris.
    let eyes = (0..16384).map(|_| f(rng.f(-1.0, 1.0))).collect();
    set_raw(&mut c, (0, 31), eyes);
    for d in [7, 8, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22] {
        set_one(&mut c, (0, 174), d, rng.f(0.1, 1.5));
    }
    // The car's blend, found through two tables.
    let rows = (0..4096u32).map(|_| (rng.u() % 8) << 16).collect();
    set_raw(&mut c, (0, 42), rows);
    set_raw(&mut c, (0, 2), (0..4096u32).map(|_| rng.u() % 64).collect());
    set_raw(&mut c, (0, 15), (0..4096).map(|_| f(rng.f(0.0, 1.0))).collect());
    // The ray choice: its curves around the noise it is held against.
    set_word(&mut c, (0, 172), 127, u32::from(mode != 3));
    set_word(&mut c, (0, 172), 174, mode >> 1 & 1);
    set_word(&mut c, (0, 172), 96, rng.u() & 255);
    set_one(&mut c, (0, 172), 104, rng.f(-0.02, if smooth { 0.0 } else { 0.1 }));
    for d in [48, 50, 76, 78, 64, 66, 184, 186] {
        set_one(&mut c, (0, 172), d, rng.f(-1.0, 1.5));
    }
    for d in [49, 51, 77, 79, 65, 67, 185, 187] {
        set_one(&mut c, (0, 172), d, rng.f(-0.3, 0.6));
    }
    // Only timed: what a frame mostly is, one material over 32x32 pixels, dry, no water.
    if mode == MASKS_CALM {
        let tiles: Vec<u32> = (0..n as u32 / 1024 + 64).map(|_| [0, 0, 0, 1, 2, 7, 16, 18][(rng.u() % 8) as usize]).collect();
        let id = |i: usize| tiles[i / w as usize / 32 * w.div_ceil(32) as usize + i % w as usize / 32];
        set_tex(&mut c, (0, 73), w, h, (0..n).map(|i| [f(0.5), f(0.4), f(0.3), f((id(i) as f32 + 0.25) / 255.0)]).collect());
        set_tex(&mut c, (0, 109), w, h, (0..n).map(|_| [0, 0, 0, f(1.0)]).collect());
        for k in [(0, 61), (0, 52)] {
            set_tex(&mut c, k, w, h, vec![[0; 4]; n]);
        }
        set_tex(&mut c, (0, 54), w, h, vec![[0; 4]; n]);
    }
    // (ud[1].z: 1 = the material counts as 30)
    if mode == 7 {
        c.ud.push((6, 1));
    }
    c
}

/// A float a constant holds on purpose, not an integer or an empty place.
fn plain(v: u32) -> bool {
    let f = f32::from_bits(v).abs();
    (1e-4..1e5).contains(&f)
}

/// Set `n` of a program: its case by turns, its constants moved off 0 and 1, and in one set of three the
/// special values.
fn vary(p: &Program, c: &mut Case, n: u32) {
    let mut rng = Rng::new(0xE8AC_7000 + u64::from(n));
    for (k, v) in c.heap_consts.iter_mut().chain(c.views.iter_mut().filter_map(|(k, (_, d))| match d {
        Data::Raw(v) => Some((k, v)),
        _ => None,
    })) {
        let keep = p.keep.iter().find(|(e, _)| e == k).map_or(&[][..], |(_, d)| d);
        if keep == [usize::MAX] {
            continue;
        }
        for (i, w) in v.iter_mut().enumerate() {
            if plain(*w) && !keep.contains(&i) {
                *w = (f32::from_bits(*w) * rng.f(0.8, 1.2)).to_bits();
            }
        }
        for &(_, i, low, high) in p.set.iter().filter(|(e, ..)| e == k) {
            v[i] = rng.f(low, high).to_bits();
        }
    }
    if n % 3 != 1 {
        return;
    }
    for (k, (ty, d)) in &mut c.views {
        if p.ints.contains(k) || !matches!(ty, Ty::TexF | Ty::TexArrF | Ty::BufF | Ty::RwTex3F) {
            continue;
        }
        let texels = match d {
            Data::Tex { texels, .. } | Data::Tex3D { texels, .. } => texels,
            Data::Buf(v) => v,
            _ => continue,
        };
        for w in texels.iter_mut().flatten() {
            let x = rng.u();
            if x >> 27 == 0 {
                *w = SPECIAL[(x >> 20 & 15) as usize];
            }
        }
    }
}

/// Written dwords that differ: in all, those that are NaN on both sides, the largest distance in last
/// places, the first (its entry, dword, and the two values), by entry.
#[derive(Default)]
struct Diff {
    written: u64,
    differ: u64,
    nan_only: u64,
    ulp: u32,
    first: Option<(Key, usize, u32, u32)>,
    by: BTreeMap<Key, u64>,
}

fn diff(a: &Out, b: &Out) -> Diff {
    let mut d = Diff::default();
    for (k, va) in &a.written {
        for (i, (&x, &y)) in va.iter().zip(&b.written[k]).enumerate() {
            d.written += u64::from(x != SENTINEL || y != SENTINEL);
            if x == y {
                continue;
            }
            d.differ += 1;
            let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
            d.nan_only += u64::from(fx.is_nan() && fy.is_nan() && x != SENTINEL && y != SENTINEL);
            if fx.is_finite() && fy.is_finite() && (x ^ y) >> 31 == 0 {
                d.ulp = d.ulp.max(x.abs_diff(y));
            }
            d.first = d.first.or(Some((*k, i, x, y)));
            *d.by.entry(*k).or_default() += 1;
        }
    }
    d
}

/// PROGRAMS-1: the define of a native's form for the layout of translation `t` (`shaders/native/native_root.hlsli`).
fn root_form(t: &crate::emit::HostShader) -> &'static [&'static str] {
    if t.root_cbvs.is_empty() { &[] } else { &["NATIVE_ROOT"] }
}

/// PROGRAMS-1: forms of one program side by side, over the sets of [`exact_natives_on_the_device`].
/// `LARP_ARMS=<name>[=<source folder>][+<define>...];...`: sources compiled as the build compiles them, for the layout of
/// the launch's translation; no folder = the program's own. A name that starts with `planted` must differ in some set,
/// every other one in none. Then each is timed against the translation and against the translation's own bytes made
/// again (`control`), in turns, over `LARP_ARMS_TIMED` (`<mode>:<w>x<h>,...`).
#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand on the device"]
fn native_arms_on_the_device() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let env = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let only = env("LARP_EXACT_ONLY").expect("LARP_EXACT_ONLY");
    let sets: u32 = env("LARP_EXACT_CASES").map_or(24, |c| c.parse().expect("cases"));
    let rounds: usize = env("LARP_ARMS_ROUNDS").map_or(9, |c| c.parse().expect("rounds"));
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(32, |r| r.parse().expect("reps"));
    let dir = std::path::PathBuf::from(env("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR"));
    let host = Host::new().expect("device");
    let mut bad = Vec::new();
    for p in PROGRAMS.iter().filter(|p| only.split(',').any(|h| p.hash.starts_with(h))) {
        let hash = p.hash;
        let container = std::fs::read(dir.join(format!("{hash}.cdxil"))).expect("container");
        let t = translate_as_launched(&container);
        eprintln!("{hash}: user data {:?}; root srvs {:?} cbvs {:?}; constant views {:?}", t.user_data, t.root_srvs, t.root_cbvs, t.direct_constants);
        let typed = typed_entries(&dumpbin(&t.dxil));
        let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
        let again = host.compute_pipeline_with(&root, &t.dxil).expect("the translation again");
        let own = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders").join(p.folder);
        let mut arms = vec![("translation".to_string(), t_pso), ("control".to_string(), again)];
        for a in env("LARP_ARMS").expect("LARP_ARMS").split(';') {
            let mut parts = a.split('+');
            let (name, folder) = match parts.next().expect("an arm").split_once('=') {
                Some((n, f)) => (n, std::path::PathBuf::from(f)),
                None => (a.split('+').next().expect("a name"), own.clone()),
            };
            let defines: Vec<&str> = root_form(&t).iter().copied().chain(parts).collect();
            let dxil = native_at(&folder.join(format!("{hash}.compute.hlsl")), &defines);
            arms.push((name.to_string(), host.compute_pipeline_with(&root, &dxil).expect("an arm's pipeline")));
        }
        let mut wrong = vec![(0u32, 0u64, None); arms.len()];
        let mut written = 0;
        for n in 0..sets {
            let (w, h) = p.sizes[(n / p.modes % 3) as usize];
            let mut c = (p.case)(&typed, w, h, 1000 + u64::from(n), n % p.modes);
            if hash.starts_with("34fb") {
                c.groups = (w.div_ceil(8), h.div_ceil(4), 1);
            }
            vary(p, &mut c, n);
            let a = run(&host, &root, &t, &[&arms[0].1], &c, 1, None);
            for (arm, bad) in arms.iter().zip(&mut wrong).skip(1) {
                let d = diff(&a, &run(&host, &root, &t, &[&arm.1], &c, 1, None));
                assert!(d.written > 0, "{hash} set {n}: nothing written");
                written += d.written;
                if d.differ > 0 {
                    *bad = (bad.0 + 1, bad.1 + d.differ, bad.2.or(d.first));
                }
            }
        }
        for ((name, _), (n, values, first)) in arms.iter().zip(&wrong).skip(1) {
            let ok = (*n > 0) == name.starts_with("planted");
            let say = if *n == 0 { "EQUAL" } else { "DIFFERS" };
            eprintln!("{hash} {name}: {say}: {n} of {sets} sets, {values} values, first {first:x?}{}", if ok { "" } else { " <-- NOT AS IT MUST BE" });
            if !ok {
                bad.push(format!("{hash} {name}"));
            }
        }
        eprintln!("{hash}: {} values compared an arm", written / (arms.len() as u64 - 1));
        arms.retain(|a| !a.0.starts_with("planted"));
        for m in env("LARP_ARMS_TIMED").unwrap_or_default().split(',').filter(|m| !m.is_empty()) {
            let (mode, size) = m.split_once(':').expect("<mode>:<w>x<h>");
            let (w, h) = size.split_once('x').expect("<w>x<h>");
            let (mode, w, h): (u32, u32, u32) = (mode.parse().expect("mode"), w.parse().expect("w"), h.parse().expect("h"));
            let big = (p.case)(&typed, w, h, 900, mode);
            let mut us = vec![Vec::new(); arms.len()];
            for r in 0..=rounds {
                for k in 0..arms.len() {
                    let k = (k + r) % arms.len();
                    let t = run(&host, &root, &t, &[&arms[k].1], &big, reps, None).us;
                    // (the first round warms the card)
                    if r > 0 {
                        us[k].push(t);
                    }
                }
            }
            us.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
            let base = us[0][rounds / 2];
            for ((name, _), v) in arms.iter().zip(&us) {
                let m = v[rounds / 2];
                eprintln!("{hash} time, case {mode} {w}x{h}: {name:<12} {m:8.2} us ({:.2}..{:.2}) {:+6.1} %", v[0], v[rounds - 1], (m / base - 1.0) * 100.0);
            }
        }
    }
    assert!(bad.is_empty(), "not as they must be: {bad:?}");
}

#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand on the device"]
fn exact_natives_on_the_device() {
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let env = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let only = env("LARP_EXACT_ONLY");
    let sets: u32 = env("LARP_EXACT_CASES").map_or(24, |c| c.parse().expect("cases"));
    let reps: u32 = env("LARP_NATIVE_REPS").map_or(16, |r| r.parse().expect("reps"));
    let dir = std::path::PathBuf::from(env("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR"));
    let host = Host::new().expect("device");
    let mut bad = Vec::new();
    for p in &PROGRAMS {
        let hash = p.hash;
        if only.as_ref().is_some_and(|o| !o.split(',').any(|h| hash.starts_with(h))) {
            continue;
        }
        let container = std::fs::read(dir.join(format!("{hash}.cdxil"))).expect("container");
        let t = translate_as_launched(&container);
        if let Some(to) = env("LARP_EXACT_DUMP") {
            std::fs::write(std::path::Path::new(&to).join(format!("{hash}.t.dxil")), &t.dxil).expect("dump");
        }
        let typed = typed_entries(&dumpbin(&t.dxil));
        eprintln!("{hash}: user data {:?}; root srvs {:?} cbvs {:?}; constant views {:?}", t.user_data, t.root_srvs, t.root_cbvs, t.direct_constants);
        let (root, t_pso) = host.compute_pipeline(&t).expect("the translation's pipeline");
        let ours = host.compute_pipeline_with(&root, &native_from(p.folder, hash, root_form(&t))).expect("our pipeline");
        let old: Vec<_> = env("LARP_EXACT_OLD")
            .iter()
            .flat_map(|o| o.split(';'))
            .map(|o| std::path::Path::new(o).join(format!("{hash}.compute.hlsl")))
            .filter(|src| src.exists())
            .map(|src| host.compute_pipeline_with(&root, &native_at(&src, root_form(&t))).expect("the old pipeline"))
            .collect();
        // LARP_EXACT_DXIL=<folder>;<folder>: ready made `<hash>.dxil`, each only counted against the translation
        // and against the first of them.
        let made: Vec<_> = env("LARP_EXACT_DXIL")
            .iter()
            .flat_map(|o| o.split(';'))
            .map(|o| (o.to_string(), std::path::Path::new(o).join(format!("{hash}.dxil"))))
            .filter(|(_, f)| f.exists())
            .map(|(o, f)| {
                let pso = host.compute_pipeline_with(&root, &std::fs::read(f).expect("dxil")).expect("a made pipeline");
                (o, pso)
            })
            .collect();
        // LARP_EXACT_SETS=<set>;<set>: translator switch sets (as `recompile_best.txt` writes them) on top of the
        // launch's switches, over the same scenes: each equal in every set, its planted form not, and timed.
        let switched: Vec<_> = env("LARP_EXACT_SETS")
            .iter()
            .flat_map(|s| s.split(';'))
            .map(|s| {
                use super::xcost::{Override, SPEC_PLANT, SPEC_PLANT_KEEP_CUTS, Set, SpecOverride, launch_set, on_top, parse_set};
                let of = |set: Set| {
                    let (_o, _s) = (Override::set(set.0, set.1, set.2), SpecOverride::set(set.3));
                    translate_as_launched(&container).dxil
                };
                let base = launch_set();
                let set = on_top(base, parse_set(s, false).expect("a set"));
                assert!(of(base) == t.dxil, "{hash}: the launch's switches as a set translate it otherwise");
                let (on, plant) = (of(set), of((set.0, set.1, set.2, set.3 | SPEC_PLANT | SPEC_PLANT_KEEP_CUTS)));
                eprintln!("{hash}: {s}: {} -> {} bytes{}", t.dxil.len(), on.len(), if on == t.dxil { ", NO EVENT" } else { "" });
                let pso = |dxil: &[u8]| host.compute_pipeline_with(&root, dxil).expect("a switched pipeline");
                (s.to_string(), pso(&on), pso(&plant), on != plant)
            })
            .collect();
        let mut sets_differ = vec![(0u32, 0u32); switched.len()];
        let mut counts = vec![(0, 0, 0, 0); made.len()];
        let (mut wrong, mut old_wrong, mut old_sets) = (0, 0, 0);
        let mut reached: BTreeMap<Key, u64> = BTreeMap::new();
        let mut bits = [[0u64; 2]; 8];
        for n in 0..sets {
            let (w, h) = p.sizes[(n / p.modes % 3) as usize];
            let mut c = (p.case)(&typed, w, h, 1000 + u64::from(n), n % p.modes);
            if hash.starts_with("34fb") {
                c.groups = (w.div_ceil(8), h.div_ceil(4), 1);
            }
            vary(p, &mut c, n);
            let a = run(&host, &root, &t, &[&t_pso], &c, 1, None);
            let again = run(&host, &root, &t, &[&t_pso], &c, 1, None);
            assert_eq!(diff(&a, &again).differ, 0, "{hash} set {n}: the translation differs from itself");
            for (k, v) in &a.written {
                *reached.entry(*k).or_default() += v.iter().filter(|&&x| x != SENTINEL).count() as u64;
            }
            if let (true, Some(v)) = (hash.starts_with("f0c9"), a.written.get(&(1, 6))) {
                for x in v.iter().step_by(4).filter(|&&x| x != SENTINEL) {
                    (0..8).for_each(|b| bits[b][(x >> b & 1) as usize] += 1);
                }
            }
            let b = run(&host, &root, &t, &[&ours], &c, 1, None);
            let d = diff(&a, &b);
            if d.differ > 0 {
                wrong += 1;
                eprintln!(
                    "{hash} set {n} (case {}, {w}x{h}): {} of {} differ ({} NaN bits only), largest {} last places, first {:x?}, by entry {:?}",
                    n % p.modes, d.differ, d.written, d.nan_only, d.ulp, d.first, d.by
                );
            } else {
                assert!(d.written > 0, "{hash} set {n}: nothing written");
            }
            if let Some(old) = old.first() {
                let d = diff(&a, &run(&host, &root, &t, &[old], &c, 1, None));
                old_sets += u32::from(d.differ > 0);
                old_wrong += d.differ;
            }
            for ((_, on, plant, _), n2) in switched.iter().zip(&mut sets_differ) {
                n2.0 += u32::from(diff(&a, &run(&host, &root, &t, &[on], &c, 1, None)).differ > 0);
                n2.1 += u32::from(diff(&a, &run(&host, &root, &t, &[plant], &c, 1, None)).differ > 0);
            }
            let mut first = None;
            for ((_, pso), c4) in made.iter().zip(&mut counts) {
                let m = run(&host, &root, &t, &[pso], &c, 1, None);
                let d = diff(&a, &m);
                let e = first.as_ref().map_or(0, |f| diff(f, &m).differ);
                *c4 = (c4.0 + d.differ, c4.1 + u32::from(d.differ > 0), c4.2.max(d.ulp), c4.3 + e);
                first.get_or_insert(m);
            }
        }
        eprintln!("{hash}: values written over the sets, by entry: {reached:?}");
        if hash.starts_with("f0c9") {
            eprintln!("{hash}: the mask's bits 0 to 7, (clear, set): {bits:?}");
            // (the program never sets bit 6)
            assert!(bits.iter().enumerate().all(|(i, b)| i == 6 || b[0] > 0 && b[1] > 0), "{hash}: a bit of the mask never changes");
        }
        for ((name, _), c4) in made.iter().zip(&counts) {
            eprintln!("{hash}: {name}: {} values differ from the translation in {} sets, largest {} last places; {} from the first", c4.0, c4.1, c4.2, c4.3);
        }
        for ((name, _, _, planted), n2) in switched.iter().zip(&sets_differ) {
            let say = if n2.0 == 0 && n2.1 > 0 { "EQUAL" } else { "NOT SHOWN EQUAL" };
            eprintln!("{hash}: set {name}: {say}: {} of {sets} scenes differ; planted ({planted}): {} differ", n2.0, n2.1);
            if n2.0 > 0 {
                bad.push(hash);
            }
        }
        let say = if wrong == 0 { "EQUAL" } else { "NOT EQUAL" };
        eprintln!("{hash}: {say}: {wrong} of {sets} sets differ; the old form: {old_wrong} values in {old_sets} sets");
        assert!(old.is_empty() || old_wrong > 0, "{hash}: the old form passes: the sets do not see what was wrong");
        if wrong > 0 {
            bad.push(hash);
        }
        for &mode in p.timed {
            let big = (p.case)(&typed, p.big.0, p.big.1, 900, mode);
            let med = |q| {
                let mut v: Vec<f64> = (0..7).map(|_| run(&host, &root, &t, &[q], &big, reps, None).us).collect();
                v.sort_by(f64::total_cmp);
                (v[3], v[0], v[6])
            };
            eprintln!(
                "{hash} card time, case {mode}, {}x{}, (median, least, most) of 7 x {reps} us: translation {:.2?}, ours {:.2?}, the old form {:.2?}",
                p.big.0, p.big.1, med(&t_pso), med(&ours), old.iter().map(med).collect::<Vec<_>>()
            );
            for (name, on, ..) in &switched {
                eprintln!("{hash} card time, case {mode}: set {name} {:.2?}, the translation again {:.2?}", med(on), med(&t_pso));
            }
        }
    }
    assert!(bad.is_empty(), "not equal to their translation: {bad:?}");
}

/// COMPUTE-1: table entries and view shifts in user data (`LARP_TABLE_WORDS_FOR`, `LARP_VIEW_SHIFTS_FOR`) against the
/// launch's translation without them, over the sets of [`exact_natives_on_the_device`]: every form equal in every set,
/// its planted fault (another view of the same type, a shift of 4) seen in some; then timed in turns beside the
/// translation made twice. The clean-up passes of `LARP_VODKA_PASSES` run beside them (`trees`: the select trees, what
/// `LARP_VODKA_FOR` gives; `passes`: all three), each against its own planted wrong form.
#[test]
#[ignore = "the title's programs, named by LARP_NATIVE_DIR: run by hand on the device"]
fn table_entries_on_the_real_scenes() {
    use super::lower::{with_table_words_for, with_view_shifts_for};
    use super::native_dc2_tests::PLANT_WORDS;
    use super::ports::{VODKA_ALL, VODKA_SELECT_TREES, with_vodka_passes};
    let _one = super::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::set_host_nvidia(true);
    super::set_host_native_fp16(true);
    let env = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let number = |n: &str, d: u32| env(n).map_or(d, |v| v.parse().expect("a number"));
    let (sets, rounds) = (number("LARP_EXACT_CASES", 24), number("LARP_ARMS_ROUNDS", 9) as usize);
    let only = env("LARP_EXACT_ONLY");
    let dir = std::path::PathBuf::from(env("LARP_NATIVE_DIR").expect("LARP_NATIVE_DIR"));
    let host = Host::new().expect("device");
    let mut bad = Vec::new();
    for p in PROGRAMS.iter().filter(|p| only.as_ref().is_none_or(|o| o.split(',').any(|h| p.hash.starts_with(h)))) {
        let hash = p.hash;
        let container = std::fs::read(dir.join(format!("{hash}.cdxil"))).expect("container");
        let made = |tw: bool, vs: bool, bits: u32, plant: u32| {
            let on = |b: bool| b.then_some("1");
            let t = || with_table_words_for(on(tw), || with_view_shifts_for(on(vs), || translate_as_launched(&container)));
            with_vodka_passes(bits, plant, t)
        };
        let off = made(false, false, 0, 0);
        let typed = typed_entries(&dumpbin(&off.dxil));
        let mut forms = Vec::new();
        for (name, tw, vs, bits) in [
            ("base", false, false, 0),
            ("control", false, false, 0),
            ("tw", true, false, 0),
            ("vs", false, true, 0),
            ("tw+vs", true, true, 0),
            ("trees", false, false, VODKA_SELECT_TREES),
            ("passes", false, false, VODKA_ALL),
            ("tw+vs+trees", true, true, VODKA_SELECT_TREES),
        ] {
            let t = made(tw, vs, bits, 0);
            if (tw || vs || bits != 0) && t.dxil == off.dxil || bits != 0 && t.dxil == made(tw, vs, 0, 0).dxil {
                eprintln!("{hash} {name}: the translation is the same");
                continue;
            }
            let (root, pso) = host.compute_pipeline(&t).expect("a pipeline");
            // A pass plants its fault in the translation, the table entries in what the host fills in.
            let planted = (bits != 0).then(|| {
                let t = made(tw, vs, bits, bits);
                let (root, pso) = host.compute_pipeline(&t).expect("a planted pipeline");
                (t, root, pso)
            });
            forms.push((name, t, root, pso, planted));
        }
        let mut wrong = vec![(0u32, 0u32); forms.len()];
        for n in 0..sets {
            let (w, h) = p.sizes[(n / p.modes % 3) as usize];
            let mut c = (p.case)(&typed, w, h, 1000 + u64::from(n), n % p.modes);
            if hash.starts_with("34fb") {
                c.groups = (w.div_ceil(8), h.div_ceil(4), 1);
            }
            vary(p, &mut c, n);
            let go = |k: usize| run(&host, &forms[k].2, &forms[k].1, &[&forms[k].3], &c, 1, None);
            let a = go(0);
            for k in 1..forms.len() {
                let d = diff(&a, &go(k));
                assert!(d.written > 0, "{hash} set {n}: nothing written");
                wrong[k].0 += u32::from(d.differ > 0);
                if let Some((t, root, pso)) = &forms[k].4 {
                    wrong[k].1 += u32::from(diff(&a, &run(&host, root, t, &[pso], &c, 1, None)).differ > 0);
                } else if k > 1 {
                    PLANT_WORDS.set(true);
                    wrong[k].1 += u32::from(diff(&a, &go(k)).differ > 0);
                    PLANT_WORDS.set(false);
                }
            }
        }
        for (k, (name, t, ..)) in forms.iter().enumerate().skip(1) {
            eprintln!("{hash} {name}: {} of {sets} sets differ, planted seen in {}; {} -> {} bytes, {} user dwords", wrong[k].0, wrong[k].1, off.dxil.len(), t.dxil.len(), t.user_data_dwords());
            if wrong[k].0 > 0 || k > 1 && wrong[k].1 == 0 {
                bad.push(format!("{hash} {name}"));
            }
        }
        for &mode in p.timed.iter().filter(|_| rounds > 0) {
            let big = (p.case)(&typed, p.big.0, p.big.1, 900, mode);
            let mut us = vec![Vec::new(); forms.len()];
            for r in 0..=rounds {
                for k in 0..forms.len() {
                    let k = (k + r) % forms.len();
                    let t = run(&host, &forms[k].2, &forms[k].1, &[&forms[k].3], &big, 32, None).us;
                    if r > 0 {
                        us[k].push(t);
                    }
                }
            }
            us.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
            let base = us[0][rounds / 2];
            for ((name, ..), v) in forms.iter().zip(&us) {
                let m = v[rounds / 2];
                eprintln!("{hash} time, case {mode}: {name:<8} {m:8.2} us ({:.2}..{:.2}) {:+6.2} %", v[0], v[rounds - 1], (m / base - 1.0) * 100.0);
            }
        }
    }
    assert!(bad.is_empty(), "not as they must be: {bad:?}");
}
