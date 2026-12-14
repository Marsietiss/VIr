//! The new performance panel's three forms, painted in the launcher's look ([`super::look`]):
//! minimal (the rate and the frame time), standard (is it smooth: the rate, a graph of the last
//! 15 s with the 60 and 30 fps lines, the 1 % low, the longest frame and the hitches; where the
//! frame goes; memory as two bars; what was running) and details (all of that, the submission
//! thread, the pipelines and translations, every pool of the card's memory and the switches
//! set). Laid out as rows ([`rows`]: which rows a form has, from the board's figures), then
//! painted ([`paint`]). Why the game is slow is the card's to say (`card.rs`), not the panel's.

use larp_core::i18n;

use super::board::{self, Board, GRAPH_LINES_MS, HITCH_MS, SLICES};
use super::canvas::{Align, Canvas, Face};
use super::look;

/// The panel's forms, F9's sizes in the new style.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    Minimal,
    Standard,
    Details,
}

/// A value's colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tone {
    Text,
    Accent,
    Warn,
}

impl Tone {
    fn rgb(self) -> [u8; 3] {
        match self {
            Tone::Text => look::TEXT,
            Tone::Accent => look::ACCENT,
            Tone::Warn => look::WARN,
        }
    }
}

/// A row of a form.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Row {
    /// What was running, small and dim.
    Identity(String),
    /// The rate, large, and the frame time; frame generation's rate under it while it runs.
    Head { fps: String, ms: String, generated: Option<String> },
    /// The frame-time graph, and its caption.
    Graph { caption: String },
    /// Figures side by side, each its label over its value.
    Stats(Vec<(String, String, Tone)>),
    /// A section's name.
    Section(String),
    /// A label and its value.
    Pair(String, String, Tone),
    /// A label, its value and a bar under them, with a mark (the layer's target) on it.
    Meter { label: String, value: String, share: f32, mark: Option<f32>, tone: Tone },
    /// A pool of the card's memory: its name, size and share of the card's budget.
    Pool { name: String, value: String, share: f32 },
    /// A small line of text.
    Note(String),
}

impl Row {
    /// Its height, in reference units.
    fn height(&self) -> f32 {
        match self {
            Row::Identity(_) => 18.0,
            Row::Head { generated: Some(_), .. } => 58.0,
            Row::Head { .. } => 42.0,
            Row::Graph { .. } => 84.0,
            Row::Stats(_) => 38.0,
            Row::Section(_) => 26.0,
            Row::Pair(..) => 20.0,
            Row::Meter { .. } => 32.0,
            Row::Pool { .. } => 21.0,
            Row::Note(_) => 16.0,
        }
    }
}

/// A form's width, in reference units (minimal: as wide as its line).
fn width(form: Form) -> f32 {
    match form {
        Form::Minimal => 0.0,
        Form::Standard => 340.0,
        Form::Details => 384.0,
    }
}

fn t(key: &str) -> String {
    i18n::text(key).to_owned()
}

/// The rate (whole) and the frame time, "-" before any frame counts.
fn head(b: &Board) -> (String, String, Option<String>) {
    let f = &b.frames;
    let fps = if f.fps > 0.0 { format!("{:.0}", f.fps) } else { "-".into() };
    let ms = if f.frame_ms > 0.0 { format!("{} ms", board::frame_ms(f.frame_ms as f32)) } else { "-".into() };
    let generated = (f.generated.0 > 1).then(|| {
        i18n::format("perf.generated", &[&f.generated.1, &f.generated.0, &format!("{:.0}", f.screen_fps)])
    });
    (fps, ms, generated)
}

/// What the layer upscales with and the picture's sizes: "2293×960 → 3440×1440", "DLSS · RR".
fn picture(b: &Board) -> (String, String) {
    let w = &b.work;
    let sizes = match w.render {
        Some((rw, rh)) if (rw, rh) != w.output && rw > 0 => {
            format!("{rw}\u{d7}{rh} \u{2192} {}\u{d7}{}", w.output.0, w.output.1)
        }
        _ => format!("{}\u{d7}{}", w.output.0, w.output.1),
    };
    let sizes = if w.hdr { format!("{sizes} \u{b7} HDR") } else { sizes };
    let mut how = match w.upscaler {
        Some(name) => {
            let scale = w.render.filter(|r| r.0 > 0 && w.output.0 > 0).map(|r| r.0 as f32 / w.output.0 as f32);
            match scale {
                Some(s) => format!("{name} {:.0}%", s * 100.0),
                None => name.to_owned(),
            }
        }
        None => t("perf.upscaler_title"),
    };
    if w.rr {
        how.push_str(" \u{b7} ");
        how.push_str(i18n::text("perf.rr"));
    }
    (sizes, how)
}

/// The rows of `form` for `b`.
pub(crate) fn rows(form: Form, b: &Board) -> Vec<Row> {
    let (fps, ms, generated) = head(b);
    if form == Form::Minimal {
        return vec![Row::Head { fps, ms, generated: None }];
    }
    let details = form == Form::Details;
    let mut out = Vec::new();
    // What was running: a screenshot of the panel says it.
    let id = &b.identity;
    let mut line = id.build.clone();
    if let Some(commit) = &id.commit {
        line.push_str(" \u{b7} ");
        line.push_str(commit);
    }
    line.push_str(" \u{b7} ");
    line.push_str(&i18n::format("perf.switches_set", &[&id.switches.len()]));
    out.push(Row::Identity(line));
    out.push(Row::Head { fps, ms, generated });
    // Is it smooth.
    let (top, cut) = board::graph_scale(&b.frames.graph);
    let seconds = SLICES as f64 * board::SLICE_MS / 1000.0;
    out.push(Row::Graph {
        caption: if cut == 0 {
            i18n::format("perf.graph_caption", &[&seconds, &top])
        } else {
            i18n::format("perf.graph_caption_cut", &[&seconds, &top, &cut])
        },
    });
    let lows = b.frames.lows;
    let low = |i: usize| lows.map_or("-".into(), |l| format!("{} fps", board::rate(l[i])));
    let hitches = |i: usize| {
        let n = b.frames.hitches[i];
        (format!("{n}"), if n > 0 { Tone::Warn } else { Tone::Text })
    };
    let (h50, t50) = hitches(0);
    let (h100, t100) = hitches(1);
    let mut stats = vec![(t("perf.1pct_low"), low(0), Tone::Text)];
    if details {
        stats.push((t("perf.01pct_low"), low(1), Tone::Text));
    }
    stats.push((
        t("perf.longest"),
        lows.map_or("-".into(), |l| format!("{} ms", board::frame_ms(l[2]))),
        Tone::Text,
    ));
    stats.push((i18n::format("perf.hitches_over", &[&HITCH_MS[0]]), h50, t50));
    stats.push((i18n::format("perf.hitches_over", &[&HITCH_MS[1]]), h100, t100));
    out.push(Row::Stats(stats));
    // Where the frame goes.
    out.push(Row::Section(t("perf.section.frame")));
    let w = &b.work;
    let opt = |v: Option<f32>, f: &dyn Fn(f32) -> String| v.filter(|v| v.is_finite()).map_or("-".into(), f);
    let mut work = vec![
        (t("perf.gpu_busy"), opt(w.busy, &|v| format!("{v:.0}%")), Tone::Text),
        (t("perf.draws"), opt(w.draws, &|v| board::group(v as u64)), Tone::Text),
    ];
    let waited = b.facts.waited_ms;
    work.push((
        i18n::format("perf.waits", &[&board::WAIT_WINDOW_S]),
        board::duration(waited),
        if waited >= board::WAITED_LEAST_MS { Tone::Warn } else { Tone::Text },
    ));
    out.push(Row::Stats(work));
    let (sizes, how) = picture(b);
    out.push(Row::Pair(t("perf.picture"), sizes, Tone::Text));
    out.push(Row::Pair(t("perf.upscaling"), how, Tone::Text));
    let fg = if b.frames.generated.0 > 1 {
        format!("{} \u{d7}{}", b.frames.generated.1, b.frames.generated.0)
    } else {
        t("perf.off")
    };
    out.push(Row::Pair(t("perf.frame_generation"), fg, Tone::Text));
    let [ready, making, queued] = b.pipelines;
    if making + queued > 0 {
        let v = i18n::format("perf.pipelines_building", &[&board::group(making), &board::group(queued)]);
        out.push(Row::Pair(t("perf.pipelines_label"), v, Tone::Warn));
    } else {
        let v = i18n::format("perf.pipelines_ready", &[&board::group(ready)]);
        out.push(Row::Pair(t("perf.pipelines_label"), v, Tone::Text));
    }
    if details {
        out.push(Row::Pair(
            t("perf.submission"),
            match (w.submit_ms, w.card_wait_ms) {
                (Some(p), Some(c)) if p.is_finite() && c.is_finite() => {
                    i18n::format("perf.submission_detail", &[&format!("{p:.1}"), &format!("{c:.1}")])
                }
                _ => "-".into(),
            },
            Tone::Text,
        ));
        out.push(Row::Pair(t("perf.copied"), opt(w.copied_mb, &|v| format!("{v:.0} MB")), Tone::Text));
        out.push(Row::Pair(
            t("perf.translated"),
            i18n::format("perf.translated_detail", &[&board::group(b.facts.translated), &board::TRANSLATE_WINDOW_S]),
            if b.facts.translated > 0 { Tone::Accent } else { Tone::Text },
        ));
        if b.facts.dropped >= board::DROPPED_LEAST {
            out.push(Row::Pair(t("perf.skipped"), format!("{:.0}", b.facts.dropped), Tone::Warn));
        }
    }
    // Memory: the card's and the PC's, as two bars.
    out.push(Row::Section(t("perf.section.memory")));
    let m = &b.memory;
    let share = |part: u64, whole: u64| if whole == 0 { 0.0 } else { (part as f64 / whole as f64).min(1.0) as f32 };
    if let Some((used, budget)) = m.card {
        let full = budget > 0 && u128::from(used) * 100 >= u128::from(budget) * u128::from(board::CARD_FULL_PERCENT);
        out.push(Row::Meter {
            label: t("perf.card_memory"),
            value: i18n::format("perf.of_gb", &[&board::gb(used), &board::gb(budget)]),
            share: share(used, budget),
            mark: if details { m.target.map(|target| share(target, budget)) } else { None },
            tone: if full { Tone::Warn } else { Tone::Accent },
        });
    }
    if let Some((free, total)) = m.ram {
        out.push(Row::Meter {
            label: t("perf.ram"),
            value: i18n::format("perf.ram_free", &[&board::gb(free), &board::gb(total)]),
            share: share(total.saturating_sub(free), total),
            mark: None,
            tone: if free < board::RAM_LOW { Tone::Warn } else { Tone::Accent },
        });
    }
    out.push(Row::Pair(t("perf.commit"), format!("{} GB", board::gb(m.commit)), Tone::Text));
    if details {
        if let Some((used, budget)) = m.shared {
            out.push(Row::Pair(t("perf.shared_memory"), i18n::format("perf.of_gb", &[&board::gb(used), &board::gb(budget)]), Tone::Text));
        }
        if let Some((total, limit)) = m.system_commit {
            out.push(Row::Pair(t("perf.system_commit"), i18n::format("perf.of_gb", &[&board::gb(total), &board::gb(limit)]), Tone::Text));
        }
        let whole = m.card.map_or(1, |c| c.1.max(c.0)).max(1);
        for pool in &m.pools {
            out.push(Row::Pool { name: pool.name.to_owned(), value: board::size(pool.bytes), share: share(pool.bytes, whole) });
        }
        // The switches set, a few to a line.
        if !id.switches.is_empty() {
            out.push(Row::Section(t("perf.section.switches")));
            const MOST_LINES: usize = 6;
            let mut lines: Vec<String> = Vec::new();
            for s in &id.switches {
                let fits = lines.last().is_some_and(|l| l.chars().count() + s.chars().count() + 2 <= 52);
                match lines.last_mut().filter(|_| fits) {
                    Some(l) => {
                        l.push_str("  ");
                        l.push_str(s);
                    }
                    None => lines.push(s.clone()),
                }
            }
            if lines.len() > MOST_LINES {
                let rest: usize = lines[MOST_LINES - 1..].iter().map(|l| l.split("  ").count()).sum();
                lines.truncate(MOST_LINES - 1);
                lines.push(i18n::format("perf.and_more", &[&rest]));
            }
            out.extend(lines.into_iter().map(Row::Note));
        }
        out.extend(wrap(&t("perf.not_measured"), NOTE_CHARS).into_iter().map(Row::Note));
    }
    out
}

/// Text sizes, reference units.
const LABEL: f32 = 11.5;
const VALUE: f32 = 13.0;
const PAD: f32 = 14.0;

/// The panel's backdrop: the launcher's panel colour (or the one chosen in the menu), as solid
/// as the menu's "Panel background" asks; the text's halo where it is faint.
fn backdrop() -> ([u8; 3], f32) {
    let opacity = crate::overlay::panels::opacity();
    let strength = if opacity <= 0.0 { 0.0 } else { 0.62 + 0.33 * opacity };
    let colour = match crate::overlay::panels::colour() {
        0 => look::PANEL,
        i => crate::overlay::panels::COLOURS[i].1[0].map(|v| v as u8),
    };
    (colour, strength)
}

/// `form` of `b`, for a screen `height` high: premultiplied RGBA.
pub(crate) fn paint(form: Form, b: &Board, height: u32) -> Canvas {
    let (colour, strength) = backdrop();
    paint_with(form, b, height, colour, strength)
}

pub(crate) fn paint_with(form: Form, b: &Board, height: u32, colour: [u8; 3], strength: f32) -> Canvas {
    let k = look::scale(height);
    let rows = rows(form, b);
    let mut c = Canvas::new(1, 1);
    c.face = Face::Ui;
    c.k = k;
    let w = if form == Form::Minimal {
        let Some(Row::Head { fps, ms, .. }) = rows.first() else { unreachable!("a minimal form is its head") };
        PAD + c.measure(22.0 * k, 600, fps) / k + 4.0 + c.measure(LABEL * k, 400, "fps") / k + 14.0
            + c.measure(VALUE * k, 600, ms) / k + PAD
    } else {
        width(form)
    };
    let h = if form == Form::Minimal { 34.0 } else { 2.0 * PAD + rows.iter().map(Row::height).sum::<f32>() };
    let (pw, ph) = ((w * k).ceil() as u32, (h * k).ceil() as u32);
    let mut c = Canvas::new(pw, ph);
    c.face = Face::Ui;
    c.k = k;
    c.halo = strength < 0.5;
    look::rounded(&mut c, 0.0, 0.0, pw as f32, ph as f32, 8.0 * k, colour, strength, (strength > 0.0).then_some(look::BORDER));
    let px = |v: f32| v * k;
    if form == Form::Minimal {
        let Some(Row::Head { fps, ms, .. }) = rows.first() else { unreachable!() };
        let mut x = PAD;
        x += c.text(px(x), px(3.0), 22.0 * k, 600, look::TEXT, 1.0, Align::Left, fps) / k + 4.0;
        x += c.text(px(x), px(12.0), LABEL * k, 400, look::MUTED, 1.0, Align::Left, "fps") / k + 14.0;
        c.text(px(x), px(9.5), VALUE * k, 600, look::TEXT, 1.0, Align::Left, ms);
        return c;
    }
    let (left, right) = (PAD, w - PAD);
    let mut y = PAD;
    for row in &rows {
        match row {
            Row::Identity(text) => {
                c.text(px(left), px(y), 10.5 * k, 400, look::MUTED, 1.0, Align::Left, text);
            }
            Row::Head { fps, ms, generated } => {
                let used = c.text(px(left), px(y - 2.0), 32.0 * k, 600, look::TEXT, 1.0, Align::Left, fps) / k;
                c.text(px(left + used + 4.0), px(y + 17.0), LABEL * k, 400, look::MUTED, 1.0, Align::Left, "fps");
                c.text(px(right), px(y + 9.0), 18.0 * k, 600, look::TEXT, 1.0, Align::Right, ms);
                if let Some(g) = generated {
                    c.text(px(left), px(y + 40.0), LABEL * k, 400, look::ACCENT, 1.0, Align::Left, g);
                }
            }
            Row::Graph { caption } => graph(&mut c, b, k, (left, right), y, caption),
            Row::Stats(cells) => {
                let each = (right - left) / cells.len().max(1) as f32;
                for (i, (label, value, tone)) in cells.iter().enumerate() {
                    let x = left + each * i as f32;
                    c.text(px(x), px(y), 10.5 * k, 400, look::MUTED, 1.0, Align::Left, label);
                    c.text(px(x), px(y + 15.0), 14.0 * k, 600, tone.rgb(), 1.0, Align::Left, value);
                }
            }
            Row::Section(name) => {
                c.rect(px(left), px(y + 6.0), px(right), px(y + 6.0) + k.max(1.0), look::BORDER, 1.0);
                c.text(px(left), px(y + 9.0), 11.0 * k, 600, look::ACCENT, 1.0, Align::Left, name);
            }
            Row::Pair(label, value, tone) => {
                c.text(px(left), px(y), 12.0 * k, 400, look::MUTED, 1.0, Align::Left, label);
                c.text(px(right), px(y), 12.0 * k, 400, tone.rgb(), 1.0, Align::Right, value);
            }
            Row::Meter { label, value, share, mark, tone } => {
                c.text(px(left), px(y), 12.0 * k, 400, look::TEXT, 1.0, Align::Left, label);
                c.text(px(right), px(y), 12.0 * k, 600, look::TEXT, 1.0, Align::Right, value);
                let top = px(y + 19.0);
                look::bar(&mut c, px(left), top, px(right), 6.0 * k, *share, tone.rgb());
                if let Some(mark) = mark {
                    let x = px(left + (right - left) * mark.clamp(0.0, 1.0));
                    c.rect(x - k * 0.75, top - 2.0 * k, x + k * 0.75, top + 8.0 * k, look::TEXT, 0.9);
                }
            }
            Row::Pool { name, value, share } => {
                c.text(px(left), px(y), 11.0 * k, 400, look::MUTED, 1.0, Align::Left, name);
                c.text(px(right), px(y), 11.0 * k, 400, look::TEXT, 1.0, Align::Right, value);
                look::bar(&mut c, px(left), px(y + 15.5), px(right), 3.0 * k, *share, look::ACCENT);
            }
            Row::Note(text) => {
                c.text(px(left), px(y), 10.5 * k, 400, look::MUTED, 1.0, Align::Left, text);
            }
        }
        y += row.height();
    }
    c
}

/// How many characters of a note's proportional text fit on a line of the details.
const NOTE_CHARS: usize = 62;

/// `text` in lines of at most `most` characters, broken between words (a longer word alone).
fn wrap(text: &str, most: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        match lines.last_mut() {
            Some(l) if l.chars().count() + 1 + word.chars().count() <= most => {
                l.push(' ');
                l.push_str(word);
            }
            _ => lines.push(word.to_owned()),
        }
    }
    lines
}

/// The graph: a bar for each slice of a tenth of a second (its longest frame), the newest at the
/// right, the 60 and 30 fps lines across, its caption under it. A bar past the top is cut there
/// and marked with a light cap over it.
fn graph(c: &mut Canvas, b: &Board, k: f32, (left, right): (f32, f32), y: f32, caption: &str) {
    let px = |v: f32| v * k;
    let (top_y, high) = (y + 2.0, 62.0);
    look::rounded(c, px(left), px(top_y), px(right), px(top_y + high), 4.0 * k, look::GROUND, 1.0, None);
    let slices = &b.frames.graph;
    let (top, _) = board::graph_scale(slices);
    let inner = (left + 3.0, right - 3.0, top_y + 4.0, top_y + high - 3.0);
    let gh = inner.3 - inner.2;
    let each = (inner.1 - inner.0) / SLICES as f32;
    for &line in &GRAPH_LINES_MS {
        let ly = inner.3 - board::bar_height(line, top, gh);
        c.rect(px(inner.0), px(ly), px(inner.1), px(ly) + k.max(1.0) * 0.8, look::LINE, 1.0);
    }
    for (i, &ms) in slices.iter().enumerate() {
        if ms <= 0.0 {
            continue;
        }
        let hgt = board::bar_height(ms, top, gh).max(1.0);
        let x0 = inner.0 + each * i as f32;
        let colour = if ms >= HITCH_MS[1] {
            look::BAD
        } else if ms >= HITCH_MS[0] {
            look::WARN
        } else {
            look::ACCENT
        };
        c.rect(px(x0 + each * 0.12), px(inner.3 - hgt), px(x0 + each * 0.88), px(inner.3), colour, 0.95);
        if ms > top {
            // Cut: a cap a little wider than the bar, in the graph's top margin.
            c.rect(px(x0 - each * 0.4), px(top_y + 1.0), px(x0 + each * 1.4), px(inner.2 + 0.5), look::TEXT, 0.95);
        }
    }
    c.text(px(left), px(top_y + high + 4.0), 9.5 * k, 400, look::MUTED, 1.0, Align::Left, caption);
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::board::{Frames, Identity, Memory, Pool, Work};

    const GIB: u64 = 1 << 30;

    pub(crate) fn planted() -> Board {
        let mut graph = [0.0f32; SLICES];
        for (i, g) in graph.iter_mut().enumerate() {
            *g = 15.5 + ((i * 7) % 5) as f32 * 0.6;
        }
        graph[40] = 62.0;
        graph[41] = 21.0;
        graph[112] = 118.0;
        Board {
            frames: Frames {
                fps: 61.8,
                frame_ms: 16.2,
                screen_fps: 61.8,
                generated: (0, ""),
                lows: Some([21.3, 41.0, 118.0]),
                hitches: [3, 1],
                graph,
            },
            facts: board::Facts { waited_ms: 0.0, ..Default::default() },
            work: Work {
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
            memory: Memory {
                card: Some((10_952_000_000, 13_636_000_000)),
                target: Some(12_784_000_000),
                shared: Some((1_100_000_000, 17_000_000_000)),
                ram: Some((14 * GIB, 32 * GIB)),
                commit: 14_300_000_000,
                system_commit: Some((38_100_000_000, 63_900_000_000)),
                pools: vec![
                    Pool { name: "streamed textures", bytes: 4_300_000_000 },
                    Pool { name: "texture objects", bytes: 2_100_000_000 },
                    Pool { name: "title memory copies", bytes: 1_900_000_000 },
                    Pool { name: "geometry pieces", bytes: 900_000_000 },
                ],
            },
            pipelines: [84_251, 0, 0],
            identity: Identity {
                build: "VIr 0.1.0-dev.1".into(),
                commit: Some("7a4555ea12ab".into()),
                switches: vec!["LARP_HDR=1".into(), "LARP_RECOMPILE=best".into(), "LARP_NATIVE_AHEAD=1".into()],
            },
        }
    }

    fn kinds(rows: &[Row]) -> Vec<&'static str> {
        rows.iter()
            .map(|r| match r {
                Row::Identity(_) => "identity",
                Row::Head { .. } => "head",
                Row::Graph { .. } => "graph",
                Row::Stats(_) => "stats",
                Row::Section(_) => "section",
                Row::Pair(..) => "pair",
                Row::Meter { .. } => "meter",
                Row::Pool { .. } => "pool",
                Row::Note(_) => "note",
            })
            .collect()
    }

    #[test]
    fn the_minimal_form_is_its_head_alone() {
        larp_core::i18n::set_language(Some("en"));
        let rows = rows(Form::Minimal, &planted());
        assert_eq!(rows, [Row::Head { fps: "62".into(), ms: "16.2 ms".into(), generated: None }]);
    }

    #[test]
    fn the_standard_form_has_the_smoothness_the_frame_and_memory_but_no_pools() {
        larp_core::i18n::set_language(Some("en"));
        let rows = rows(Form::Standard, &planted());
        assert_eq!(
            kinds(&rows),
            ["identity", "head", "graph", "stats", "section", "stats", "pair", "pair", "pair", "pair", "section", "meter", "meter", "pair"]
        );
        assert_eq!(rows[0], Row::Identity("VIr 0.1.0-dev.1 \u{b7} 7a4555ea12ab \u{b7} 3 switches set".into()));
        // The two spikes (62 and 118 ms) are cut at 50 ms, not raising the top to 200.
        assert_eq!(rows[2], Row::Graph { caption: "Last 15 s, scale to 50 ms, 2 cut; lines at 60 and 30 fps".into() });
        let mut smooth = planted();
        smooth.frames.graph = [16.7; SLICES];
        assert_eq!(super::rows(Form::Standard, &smooth)[2], Row::Graph { caption: "Last 15 s, scale to 50 ms; lines at 60 and 30 fps".into() });
        let Row::Stats(smooth) = &rows[3] else { panic!() };
        let cells: Vec<_> = smooth.iter().map(|(l, v, _)| (l.as_str(), v.as_str())).collect();
        assert_eq!(cells, [("1% low", "47 fps"), ("longest", "118 ms"), ("over 50 ms", "3"), ("over 100 ms", "1")]);
        assert_eq!(rows[6], Row::Pair("Picture".into(), "2293\u{d7}960 \u{2192} 3440\u{d7}1440 \u{b7} HDR".into(), Tone::Text));
        assert_eq!(rows[7], Row::Pair("Upscaling".into(), "DLSS 67% \u{b7} ray reconstruction".into(), Tone::Text));
        assert_eq!(rows[9], Row::Pair("Pipelines".into(), "84,251 ready".into(), Tone::Text));
        let Row::Meter { value, mark, tone, .. } = &rows[11] else { panic!() };
        assert_eq!((value.as_str(), *mark, *tone), ("10.2 of 12.7 GB", None, Tone::Accent));
        let Row::Meter { value, share, .. } = &rows[12] else { panic!() };
        assert_eq!((value.as_str(), *share), ("14.0 GB free of 32.0 GB", 18.0 / 32.0));
    }

    #[test]
    fn the_details_add_what_the_standard_form_leaves_out() {
        larp_core::i18n::set_language(Some("en"));
        let standard = rows(Form::Standard, &planted());
        let details = rows(Form::Details, &planted());
        assert!(details.len() > standard.len());
        assert_eq!(kinds(&details).iter().filter(|k| **k == "pool").count(), 4);
        let Some(Row::Meter { mark, .. }) = details.iter().find(|r| matches!(r, Row::Meter { .. })) else { panic!() };
        assert!(mark.is_some(), "the target's mark in the details");
        // A few to a line, as many as fit in 52 characters: these three fit on one.
        assert!(details.contains(&Row::Note("LARP_HDR=1  LARP_RECOMPILE=best  LARP_NATIVE_AHEAD=1".into())));
        let mut long = planted();
        long.identity.switches.push("LARP_X=1".into());
        let notes: Vec<Row> = rows(Form::Details, &long).into_iter().filter(|r| matches!(r, Row::Note(_))).collect();
        assert_eq!(notes[..2], [Row::Note("LARP_HDR=1  LARP_RECOMPILE=best  LARP_NATIVE_AHEAD=1".into()), Row::Note("LARP_X=1".into())]);
        let Row::Stats(smooth) = &details[3] else { panic!() };
        assert_eq!(smooth[1].0, "0.1% low");
    }

    #[test]
    fn rows_follow_the_counters() {
        larp_core::i18n::set_language(Some("en"));
        let mut b = planted();
        b.pipelines = [84_251, 16, 43_347];
        b.frames.generated = (2, "DLSS");
        b.frames.screen_fps = 123.6;
        b.memory.card = Some((13_528_000_000, 13_636_000_000));
        b.memory.ram = Some((GIB, 32 * GIB));
        b.facts.waited_ms = 2400.0;
        b.frames.hitches = [0, 0];
        b.frames.lows = None;
        let rows = rows(Form::Standard, &b);
        assert_eq!(rows[1], Row::Head { fps: "62".into(), ms: "16.2 ms".into(), generated: Some("DLSS \u{d7}2: 124 fps shown".into()) });
        assert!(rows.contains(&Row::Pair("Pipelines".into(), "16 building, 43,347 queued".into(), Tone::Warn)));
        assert!(rows.contains(&Row::Pair("Frame generation".into(), "DLSS \u{d7}2".into(), Tone::Text)));
        let Row::Stats(smooth) = &rows[3] else { panic!() };
        assert_eq!(smooth[0].1, "-", "no low before 100 frames");
        assert!(smooth[2..].iter().all(|c| c.2 == Tone::Text), "no hitch, no amber");
        let Row::Stats(work) = &rows[5] else { panic!() };
        assert_eq!((work[2].1.as_str(), work[2].2), ("2.4 s", Tone::Warn));
        let tones: Vec<Tone> = rows.iter().filter_map(|r| if let Row::Meter { tone, .. } = r { Some(*tone) } else { None }).collect();
        assert_eq!(tones, [Tone::Warn, Tone::Warn], "a full card and low RAM turn their bars amber");
        // Unknown figures say "-", not 0.
        let mut b = planted();
        b.work.busy = None;
        b.work.draws = Some(f32::NAN);
        let Row::Stats(work) = &rows_of(&b)[5] else { panic!() };
        assert_eq!((work[0].1.as_str(), work[1].1.as_str()), ("-", "-"));
    }

    fn rows_of(b: &Board) -> Vec<Row> {
        rows(Form::Standard, b)
    }

    #[test]
    fn notes_break_between_words() {
        assert_eq!(wrap("a bb ccc dddd", 6), ["a bb", "ccc", "dddd"]);
        assert_eq!(wrap("  ", 6), Vec::<String>::new());
        // A word longer than a line stays whole on its own line.
        assert_eq!(wrap("x LARP_CARD_TIMES y", 6), ["x", "LARP_CARD_TIMES", "y"]);
        // The English note takes more than one line of the details.
        larp_core::i18n::set_language(Some("en"));
        let lines = wrap(&larp_core::i18n::text("perf.not_measured"), NOTE_CHARS);
        assert!(lines.len() > 1 && lines.iter().all(|l| l.chars().count() <= NOTE_CHARS), "{lines:?}");
    }

    #[test]
    fn the_switches_are_cut_after_six_lines() {
        larp_core::i18n::set_language(Some("en"));
        let mut b = planted();
        b.identity.switches = (0..40).map(|i| format!("LARP_SWITCH_{i:02}=1")).collect();
        let rows = rows(Form::Details, &b);
        let notes: Vec<&str> = rows.iter().filter_map(|r| if let Row::Note(n) = r { Some(n.as_str()) } else { None }).collect();
        // Six lines of switches, then the note of what is not measured.
        assert_eq!(notes.len(), 6 + wrap(&larp_core::i18n::text("perf.not_measured"), NOTE_CHARS).len());
        assert!(notes[5].starts_with("and ") && notes[5].ends_with(" more"), "{}", notes[5]);
        let shown: usize = notes[..5].iter().map(|l| l.split("  ").count()).sum();
        assert_eq!(notes[5], format!("and {} more", 40 - shown));
    }
}
