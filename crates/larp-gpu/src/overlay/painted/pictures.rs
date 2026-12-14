//! Pictures of the new panel's forms and of the slowdown card with planted counters, painted off
//! the screen by the same code the game runs (`forms::paint`, `card::paint`, the same GDI text) and
//! laid over a picture as the overlay's blend pass lays them (straight alpha over the frame, in
//! display values), written as PNG files where `LARP_PANEL_PICTURES` says; nothing without it.
//! `LARP_PANEL_BACKDROP` names an 8-bit RGB PNG to lay them over (a frame saved by `LARP_CAPTURE`,
//! scaled to the output); without it, a plain gradient. What a PNG cannot show: the HDR10 output,
//! where the blend pass puts these display values at the menu's paper white.

use super::board::{self, Board, Facts, Why};
use super::card::{self, Card, View};
use super::forms::{self, Form};
use super::{look, straight};

const GIB: u64 = 1 << 30;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

/// `pixels` (`w` x `h` RGB) as a PNG file's bytes.
pub(crate) fn png(w: u32, h: u32, pixels: &[[u8; 3]]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for row in pixels.chunks_exact(w as usize) {
        raw.push(0);
        raw.extend(row.iter().flatten());
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut out, b"IDAT", idat);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// An 8-bit RGB PNG (not interlaced) as its size and pixels; `None` for any other.
pub(crate) fn unpng(bytes: &[u8]) -> Option<(u32, u32, Vec<[u8; 3]>)> {
    let mut at = 8;
    let (mut w, mut h, mut data) = (0u32, 0u32, Vec::new());
    while at + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().ok()?) as usize;
        let kind = &bytes[at + 4..at + 8];
        let body = bytes.get(at + 8..at + 8 + len)?;
        match kind {
            b"IHDR" => {
                w = u32::from_be_bytes(body[0..4].try_into().ok()?);
                h = u32::from_be_bytes(body[4..8].try_into().ok()?);
                if body[8..13] != [8, 2, 0, 0, 0] {
                    return None;
                }
            }
            b"IDAT" => data.extend_from_slice(body),
            _ => {}
        }
        at += 12 + len;
    }
    let stride = w as usize * 3;
    let want = (stride + 1) * h as usize;
    let mut raw = vec![0u8; want];
    let (got, rc) = zlib_rs::decompress_slice(&mut raw, &data, zlib_rs::InflateConfig::default());
    if rc != zlib_rs::ReturnCode::Ok || got.len() != want {
        return None;
    }
    let mut out = vec![0u8; stride * h as usize];
    for y in 0..h as usize {
        let filter = raw[y * (stride + 1)];
        for x in 0..stride {
            let v = raw[y * (stride + 1) + 1 + x];
            let a = if x >= 3 { out[y * stride + x - 3] } else { 0 };
            let b = if y > 0 { out[(y - 1) * stride + x] } else { 0 };
            let c = if x >= 3 && y > 0 { out[(y - 1) * stride + x - 3] } else { 0 };
            let p = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                4 => {
                    let p = i16::from(a) + i16::from(b) - i16::from(c);
                    let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
                    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                }
                _ => return None,
            };
            out[y * stride + x] = v.wrapping_add(p);
        }
    }
    Some((w, h, out.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()))
}

/// The backdrop: `LARP_PANEL_BACKDROP` scaled to `w` x `h` (bilinear), or a gradient.
fn backdrop(w: u32, h: u32) -> Vec<[u8; 3]> {
    let found = std::env::var_os("LARP_PANEL_BACKDROP").and_then(|p| std::fs::read(p).ok()).and_then(|b| unpng(&b));
    let Some((sw, sh, src)) = found else {
        return (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                [(150.0 - 90.0 * y + 40.0 * x) as u8, (140.0 - 80.0 * y) as u8, (120.0 - 60.0 * y) as u8]
            })
            .collect();
    };
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let fy = ((y as f32 + 0.5) * sh as f32 / h as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let (y0, ty) = (fy.floor() as u32, fy.fract());
        let y1 = (y0 + 1).min(sh - 1);
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * sw as f32 / w as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let (x0, tx) = (fx.floor() as u32, fx.fract());
            let x1 = (x0 + 1).min(sw - 1);
            let p = |x: u32, y: u32| src[(y * sw + x) as usize];
            out.push(std::array::from_fn(|n| {
                let top = f32::from(p(x0, y0)[n]) * (1.0 - tx) + f32::from(p(x1, y0)[n]) * tx;
                let bottom = f32::from(p(x0, y1)[n]) * (1.0 - tx) + f32::from(p(x1, y1)[n]) * tx;
                (top * (1.0 - ty) + bottom * ty).round() as u8
            }));
        }
    }
    out
}

/// `canvas` laid over `frame` (`w` wide) at (`x0`, `y0`) as the blend pass lays it.
fn lay(frame: &mut [[u8; 3]], w: u32, canvas: &super::canvas::Canvas, (x0, y0): (u32, u32)) {
    let shown = straight(&canvas.px);
    let h = frame.len() as u32 / w;
    for y in 0..canvas.h.min(h.saturating_sub(y0)) {
        for x in 0..canvas.w.min(w.saturating_sub(x0)) {
            let [r, g, b, a] = shown[(y * canvas.w + x) as usize];
            let d = &mut frame[((y0 + y) * w + x0 + x) as usize];
            let mix = |o: u8, c: u8| ((u32::from(c) * u32::from(a) + u32::from(o) * (255 - u32::from(a)) + 127) / 255) as u8;
            *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
        }
    }
}

/// A board as a session in play gives it: smooth with a few hitches.
fn planted() -> Board {
    let mut graph = [0.0f32; board::SLICES];
    for (i, g) in graph.iter_mut().enumerate() {
        *g = 15.9 + ((i * 7) % 5) as f32 * 0.5 + if i % 23 == 0 { 3.0 } else { 0.0 };
    }
    graph[38] = 58.0;
    graph[39] = 24.0;
    graph[97] = 36.0;
    graph[121] = 118.0;
    let identity = board::Identity {
        // The release's name; a test build without the `vir` feature would say LarpCity.
        build: "VIr 0.1.0".into(),
        commit: Some("7a4555ea12ab".into()),
        switches: vec!["LARP_HDR=1".into(), "LARP_NATIVE_AHEAD=1".into(), "LARP_RECOMPILE=best".into()],
    };
    Board {
        frames: board::Frames {
            fps: 61.8,
            frame_ms: 16.2,
            screen_fps: 61.8,
            generated: (0, ""),
            lows: Some([21.3, 41.0, 118.0]),
            hitches: [3, 1],
            graph,
        },
        facts: Facts::default(),
        work: board::Work {
            busy: Some(92.0),
            draws: Some(4812.0),
            submit_ms: Some(3.1),
            card_wait_ms: Some(9.8),
            copied_mb: Some(42.0),
            upscaler: Some("DLSS"),
            render: Some((2293, 960)),
            output: (3440, 1440),
            rr: true,
            hdr: true,
        },
        memory: board::Memory {
            card: Some((10_952_000_000, 13_636_000_000)),
            target: Some(12_784_000_000),
            shared: Some((1_100_000_000, 17_000_000_000)),
            ram: Some((14 * GIB, 32 * GIB)),
            commit: 14_300_000_000,
            system_commit: Some((38_100_000_000, 63_900_000_000)),
            pools: vec![
                board::Pool { name: "streamed textures", bytes: 4_300_000_000 },
                board::Pool { name: "texture objects", bytes: 2_100_000_000 },
                board::Pool { name: "title memory copies", bytes: 1_900_000_000 },
                board::Pool { name: "heaps' free space", bytes: 1_200_000_000 },
                board::Pool { name: "geometry pieces", bytes: 900_000_000 },
                board::Pool { name: "ray tracing", bytes: 400_000_000 },
                board::Pool { name: "named by no pool", bytes: 150_000_000 },
            ],
        },
        pipelines: [84_251, 0, 0],
        identity,
    }
}

/// The card `facts` give after they have held five seconds, with `peak` pipelines at most.
fn card_of(facts: &Facts, peak: Option<Facts>) -> Option<View> {
    // The cause held for a while already (or rose from `peak`): past the delay before a card.
    let mut card = Card::default();
    let first = peak.unwrap_or_else(|| facts.clone());
    card.step(0.0, &board::reasons(&first), &first);
    card.step(5.0, &board::reasons(facts), facts)
}

/// Writes the pictures: the forms in the corner at 3440 x 1440 (the user's screen), with and
/// without a card, each card cause, and the panel and card at 1:1 crops.
#[test]
fn new_panel_pictures() {
    let Some(dir) = std::env::var_os("LARP_PANEL_PICTURES") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("folder");
    larp_core::i18n::set_language(Some("en"));
    let quiet = Facts {
        card: Some((10_952_000_000, 13_636_000_000)),
        ram_free: Some(14 * GIB),
        ram_total: Some(32 * GIB),
        commit_left: Some(25 * GIB),
        commit_limit: Some(64 * GIB),
        ..Facts::default()
    };
    let building = Facts { making: 16, queued: 43_347, ..quiet.clone() };
    let building_peak = Facts { making: 16, queued: 61_200, ..quiet.clone() };
    let card_full = Facts { card: Some((13_528_000_000, 13_636_000_000)), ram_free: Some(1_288_490_189), ..quiet.clone() };
    let causes: Vec<(&str, Facts, Option<Facts>)> = vec![
        ("building", building.clone(), Some(building_peak)),
        ("card-full", card_full.clone(), None),
        ("ram-low", Facts { ram_free: Some(1_288_490_189), ..quiet.clone() }, None),
        ("commit-low", Facts { commit_left: Some(GIB * 3 / 2), ..quiet.clone() }, None),
        ("waited", Facts { waited_ms: 2400.0, making: 4, queued: 120, ..quiet.clone() }, None),
        ("translating", Facts { translated: 42, ..quiet.clone() }, None),
        ("dropped", Facts { dropped: 12.0, ..quiet.clone() }, None),
    ];
    let (w, h) = (3440u32, 1440u32);
    let save = |name: &str, frame: &[[u8; 3]], fw: u32| {
        let fh = frame.len() as u32 / fw;
        std::fs::write(dir.join(name), png(fw, fh, frame)).expect("written");
    };
    // A form in the corner, and a card at the top, as the overlay places them.
    let scene = |form: Option<Form>, b: &Board, view: Option<&View>, (w, h): (u32, u32)| {
        let mut frame = backdrop(w, h);
        if let Some(form) = form {
            let c = forms::paint_with(form, b, h, look::PANEL, 0.62 + 0.33 * 0.5);
            let at = crate::overlay::panels::place((c.w, c.h), (w, h), (14 * h).div_ceil(941));
            lay(&mut frame, w, &c, at);
        }
        if let Some(view) = view {
            let c = card::paint(view, h);
            lay(&mut frame, w, &c, ((w - c.w) / 2, (14 * h).div_ceil(941)));
        }
        frame
    };
    let mut b = planted();
    save("01-minimal.png", &scene(Some(Form::Minimal), &b, None, (w, h)), w);
    save("02-standard.png", &scene(Some(Form::Standard), &b, None, (w, h)), w);
    let mut fg = planted();
    fg.frames.generated = (2, "DLSS");
    fg.frames.screen_fps = 123.6;
    save("03-details.png", &scene(Some(Form::Details), &fg, None, (w, h)), w);
    // The first minutes after a new build: the card, and the panel's numbers with it.
    b.pipelines = [8_420, 16, 43_347];
    b.facts = building.clone();
    let view = card_of(&building, Some(Facts { making: 16, queued: 61_200, ..quiet.clone() })).expect("a card");
    save("04-standard-with-card-building.png", &scene(Some(Form::Standard), &b, Some(&view), (w, h)), w);
    let mut full = planted();
    full.memory.card = card_full.card;
    full.memory.ram = Some((1_288_490_189, 32 * GIB));
    full.facts = card_full.clone();
    let view = card_of(&card_full, None).expect("a card");
    save("05-minimal-with-card-memory.png", &scene(Some(Form::Minimal), &full, Some(&view), (w, h)), w);
    save("06-standard-1920x1080.png", &scene(Some(Form::Standard), &planted(), None, (1920, 1080)), 1920);
    // Every cause's card, one under the other, at 1:1 over the top of the frame.
    let mut views = Vec::new();
    for (name, facts, peak) in &causes {
        let view = card_of(facts, peak.clone()).unwrap_or_else(|| panic!("{name}: a card"));
        views.push(card::paint(&view, h));
    }
    let sheet_w = views.iter().map(|c| c.w).max().unwrap_or(1) + 80;
    let sheet_h: u32 = views.iter().map(|c| c.h + 24).sum::<u32>() + 24;
    let mut sheet = backdrop(sheet_w, sheet_h);
    let mut y = 24;
    for c in &views {
        lay(&mut sheet, sheet_w, c, ((sheet_w - c.w) / 2, y));
        y += c.h + 24;
    }
    save("07-cards-1to1.png", &sheet, sheet_w);
    // The forms at 1:1, side by side.
    let shots = [
        forms::paint_with(Form::Minimal, &planted(), h, look::PANEL, 0.785),
        forms::paint_with(Form::Standard, &b, h, look::PANEL, 0.785),
        forms::paint_with(Form::Details, &fg, h, look::PANEL, 0.785),
    ];
    let sw: u32 = shots.iter().map(|c| c.w + 40).sum::<u32>() + 40;
    let sh = shots.iter().map(|c| c.h).max().unwrap_or(1) + 80;
    let mut sheet = backdrop(sw, sh);
    let mut x = 40;
    for c in &shots {
        lay(&mut sheet, sw, c, (x, 40));
        x += c.w + 40;
    }
    save("08-forms-1to1.png", &sheet, sw);
}

#[test]
fn a_png_written_reads_back() {
    let pixels: Vec<[u8; 3]> = (0..12u8 * 7).map(|i| [i, i.wrapping_mul(3), 255 - i]).collect();
    let bytes = png(12, 7, &pixels);
    assert_eq!(unpng(&bytes), Some((12, 7, pixels.clone())));
    // Negative control: a changed byte in the data fails its read or its pixels.
    let mut bad = bytes.clone();
    let at = bad.len() - 20;
    bad[at] ^= 0x55;
    assert_ne!(unpng(&bad).map(|p| p.2), Some(pixels));
}

#[test]
fn the_forms_and_cards_paint_at_the_screens_sizes() {
    larp_core::i18n::set_language(Some("en"));
    let b = planted();
    for h in [720u32, 1080, 1440, 2160] {
        let k = look::scale(h);
        let minimal = forms::paint_with(Form::Minimal, &b, h, look::PANEL, 0.8);
        let standard = forms::paint_with(Form::Standard, &b, h, look::PANEL, 0.8);
        let details = forms::paint_with(Form::Details, &b, h, look::PANEL, 0.8);
        assert!(minimal.w < standard.w && minimal.h < standard.h, "{h}");
        assert!(standard.h < details.h, "{h}");
        assert_eq!(standard.w, (340.0 * k).ceil() as u32);
        // Something is drawn: the text is lighter than the backdrop somewhere.
        assert!(standard.px.chunks_exact(4).any(|p| p[0] > 200 && p[3] > 200), "{h}: no light text");
        let view = card_of(&Facts { ram_free: Some(GIB), ram_total: Some(32 * GIB), ..Facts::default() }, None).expect("card");
        let c = card::paint(&view, h);
        assert!(c.w > 0 && c.h > 0 && c.w < 1920 * h / 1080, "{h}: the card fits the screen");
    }
    // The card's text is the cause's.
    let view = card_of(&Facts { card: Some((13 * GIB, 13 * GIB)), ..Facts::default() }, None).expect("card");
    assert_eq!(view.text, Why::CardFull { used: 13 * GIB, budget: 13 * GIB }.text());
}
