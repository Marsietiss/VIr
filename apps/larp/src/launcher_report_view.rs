//! How a run's report is shown: a line on how it went, one row of numbers, one graph, one short
//! list, and the run's facts beside it.
use crate::launcher::{BORDER, ERROR, MUTED, PANEL, TEXT, WARN};
use crate::launcher_report::{End, Hitch, Point, Report, Stats};
use eframe::egui::{self, Color32, RichText};

// The two series: told apart with any colour vision on the panel's colour (checked against it:
// lightness, contrast, and their distance under protan, deutan and tritan vision).
const TYPICAL: Color32 = Color32::from_rgb(0x33, 0x8c, 0xed);
const LONGEST: Color32 = Color32::from_rgb(0xe7, 0x66, 0x24);
// Draws a frame: a plot of its own under the frame times, so no second scale on one graph.
const DRAWS: Color32 = Color32::from_rgb(0x00, 0xa8, 0x88);
/// The height of the draws plot with its heading.
const DRAWS_HEIGHT: f32 = 70.;
// How a run went: said in words, the colour only beside them.
const GOOD: Color32 = Color32::from_rgb(0x0a, 0xac, 0x23);
const SERIOUS: Color32 = Color32::from_rgb(0xf1, 0x8a, 0x59);

/// `m:ss`, or `h:mm:ss` from an hour.
fn clock(seconds: f32) -> String {
    let s = seconds.max(0.) as u32;
    match s / 3600 {
        0 => format!("{}:{:02}", s / 60, s % 60),
        h => format!("{h}:{:02}:{:02}", s % 3600 / 60, s % 60),
    }
}
/// `12 345`.
pub(crate) fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(' ');
        }
        out.push(c);
    }
    out
}
fn panel() -> egui::Frame {
    egui::Frame::new()
        .fill(PANEL)
        .stroke(egui::Stroke::new(1.0_f32, BORDER))
}
fn small(text: impl Into<String>) -> RichText {
    RichText::new(text).size(12.).color(MUTED)
}

/// Shows the report in `width`. Answers whether the log was asked for.
pub fn show(ui: &mut egui::Ui, width: f32, r: &Report, capture_possible: bool) -> bool {
    let mut open_log = false;
    ui.set_width(width);
    ui.set_max_width(width);
    // How it went, when, how long, how it ended.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.;
        if let Some(verdict) = r.verdict() {
            let colour = match verdict {
                "Smooth" | "Mostly smooth" => GOOD,
                "Hitchy" => WARN,
                "Rough" => SERIOUS,
                _ => MUTED,
            };
            let (dot, _) = ui.allocate_exact_size(egui::vec2(10., 18.), egui::Sense::hover());
            ui.painter().circle_filled(dot.center(), 5., colour);
            ui.label(RichText::new(verdict).size(18.).strong());
        }
        let mut parts = Vec::new();
        if let Some(started) = r.started {
            let utc = chrono::DateTime::from_timestamp(started as i64, 0).unwrap_or_default();
            parts.push(
                utc.with_timezone(&chrono::Local)
                    .format("%d %b %Y, %H:%M")
                    .to_string(),
            );
        }
        if r.seconds > 0. {
            parts.push(format!("ran {}", clock(r.seconds)));
        }
        parts.push(
            match &r.end {
                End::Closed(_) => "closed normally",
                End::Stopped => "did not close normally",
                End::Running => "still running",
            }
            .to_owned(),
        );
        ui.label(RichText::new(parts.join("  ·  ")).size(14.).color(MUTED));
    });
    if let (Some(remark), End::Closed(_)) = (r.remark(), &r.end) {
        ui.label(RichText::new(remark).size(14.).color(TEXT));
    }
    match &r.end {
        End::Stopped => {
            ui.label(RichText::new("The log stops without the game's closing line: the game crashed, was ended from outside, or the PC went down.").color(WARN));
            if let Some(error) = &r.first_error {
                ui.label(small(format!("The first error in the log: {error}")));
            }
        }
        End::Running => {
            ui.label(small("This page follows the log: it is read again every 5 seconds."));
        }
        End::Closed(_) => {}
    }
    ui.add_space(8.);
    let Some(stats) = &r.stats else {
        ui.label(RichText::new("This run showed no frame, so there is nothing to draw.").size(16.));
        ui.label(small("The log has what the game said before it ended."));
        ui.add_space(8.);
        panel().inner_margin(14).show(ui, |ui| {
            ui.set_width((width - 30.).max(1.));
            open_log = facts(ui, r);
        });
        return open_log;
    };
    tiles(ui, width, stats, r.draws.map(|draws| (draws, r.draws_most)));
    ui.add_space(4.);
    ui.label(small(scope(r, stats, capture_possible)));
    ui.add_space(8.);
    panel().show(ui, |ui| {
        // What is left of the window once the numbers and the list have their room.
        let height = (ui.ctx().screen_rect().height() - 520.).clamp(240., 420.);
        let draws = if r.draws_over_time.is_empty() { 0. } else { DRAWS_HEIGHT };
        chart(ui, (width - 2.).max(1.), height + draws, r);
    });
    ui.add_space(10.);
    let gap = 10.;
    let left = ((width - gap) * 0.58).floor();
    let right = width - gap - left;
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        ui.allocate_ui_with_layout(
            egui::vec2(left, 0.),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                panel().inner_margin(14).show(ui, |ui| {
                    ui.set_width((left - 30.).max(1.));
                    hitches(ui, r);
                });
            },
        );
        ui.allocate_ui_with_layout(
            egui::vec2(right, 0.),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                panel().inner_margin(14).show(ui, |ui| {
                    ui.set_width((right - 30.).max(1.));
                    open_log = facts(ui, r);
                });
            },
        );
    });
    open_log
}

/// What the numbers are of, and from what they were made.
fn scope(r: &Report, stats: &Stats, capture_possible: bool) -> String {
    let of = if stats.of_play {
        format!(
            "Counted: {} in the world. Menus, loads and the first 10 s in the world are left out.",
            clock(stats.seconds)
        )
    } else {
        "This run never got into the world: the numbers are of its menus and loads.".to_owned()
    };
    let from = match (stats.exact, r.captured) {
        (true, Some(frames)) if r.clocks_matched => {
            format!("Every frame counted: {} in the capture.", grouped(frames))
        }
        (true, Some(frames)) => format!(
            "Every frame counted: {} in the capture. Its clock could not be matched to the log's, so times here may be off by seconds.",
            grouped(frames)
        ),
        (_, Some(_)) => "The capture of this run has no frames: the numbers are put together from the log's 5-second lines.".to_owned(),
        _ if capture_possible => "Put together from the log's 5-second lines, so approximate (~). For every frame, tick \"Record every frame\" under Play before the next run.".to_owned(),
        _ => "Put together from the log's 5-second lines, so approximate (~). A frame capture (PresentMon) would count every frame.".to_owned(),
    };
    format!("{of} {from}")
}

/// The headline numbers, one row.
fn tiles(ui: &mut egui::Ui, width: f32, s: &Stats, draws: Option<(u32, Option<u32>)>) {
    let about = if s.exact { "" } else { "~" };
    let third = match s.low_1_fps {
        Some(low) => (
            "1% low",
            format!("{low:.0} fps"),
            format!("99th percentile {:.1} ms", s.p99_ms),
        ),
        None => (
            "99th percentile",
            format!("~{:.1} ms", s.p99_ms),
            "of a typical 5 s".to_owned(),
        ),
    };
    let mut all = vec![
        (
            "Average",
            format!("{about}{:.0} fps", s.average_fps),
            format!("{:.1} ms a frame", 1000. / s.average_fps.max(0.001)),
        ),
        (
            "Median frame",
            format!("{about}{:.1} ms", s.median_ms),
            format!("{:.0} fps", 1000. / s.median_ms.max(0.001)),
        ),
        third,
        (
            "Longest frame",
            format!("{:.0} ms", s.longest_ms),
            if s.longest_ms >= 1000. {
                format!("{:.1} s without a picture", s.longest_ms / 1000.)
            } else {
                String::new()
            },
        ),
        (
            "Over 33 / 50 / 100 ms",
            format!("{} / {} / {}", s.over[0], s.over[1], s.over[2]),
            if s.exact {
                format!("of {} frames", grouped(s.frames))
            } else {
                "at least: 5 s spans with one".to_owned()
            },
        ),
    ];
    // What the game asked the card to draw: typical in the world, and the most of any 5 s.
    if let Some((typical, most)) = draws {
        all.push((
            "Draws a frame",
            grouped(typical as u64),
            most.map_or(String::new(), |most| format!("at most {}", grouped(most as u64))),
        ));
    }
    // The widest value has to fit its tile.
    let size = if width / all.len() as f32 >= 168. { 22. } else { 18. };
    // One row of equal tiles, each painted in its own place: a name, the number, a note.
    let gap = 10.;
    let each = ((width - gap * (all.len() - 1) as f32) / all.len() as f32).floor();
    let (row, _) = ui.allocate_exact_size(egui::vec2(width, 78.), egui::Sense::hover());
    for (i, (label, value, note)) in all.into_iter().enumerate() {
        let tile = egui::Rect::from_min_size(
            egui::pos2(row.left() + i as f32 * (each + gap), row.top()),
            egui::vec2(each, row.height()),
        );
        ui.painter()
            .rect(tile, 0., PANEL, egui::Stroke::new(1.0_f32, BORDER), egui::StrokeKind::Inside);
        let paint = ui.painter_at(tile.shrink(1.));
        let left = tile.left() + 13.;
        paint.text(
            egui::pos2(left, tile.top() + 10.),
            egui::Align2::LEFT_TOP,
            label,
            egui::FontId::proportional(12.),
            MUTED,
        );
        // The number as large as its tile lets it be.
        let fits = [size, 18., 15., 13.].into_iter().find(|size| {
            paint
                .layout_no_wrap(value.clone(), egui::FontId::proportional(*size), TEXT)
                .size()
                .x
                <= each - 24.
        });
        paint.text(
            egui::pos2(left, tile.top() + 40.),
            egui::Align2::LEFT_CENTER,
            value,
            egui::FontId::proportional(fits.unwrap_or(13.)),
            TEXT,
        );
        paint.text(
            egui::pos2(left, tile.top() + 56.),
            egui::Align2::LEFT_TOP,
            note,
            egui::FontId::proportional(11.),
            MUTED,
        );
    }
}

/// A small name on the graph with the panel's colour behind it, so that a line under it does not
/// cross its letters.
fn note(paint: &egui::Painter, at: egui::Pos2, anchor: egui::Align2, text: String, font: &egui::FontId) {
    let galley = paint.layout_no_wrap(text, font.clone(), MUTED);
    let rect = anchor.anchor_size(at, galley.size());
    paint.rect_filled(rect.expand2(egui::vec2(3., 1.)), 2., PANEL.gamma_multiply(0.85));
    paint.galley(rect.min, galley, MUTED);
}

/// The top of the frame-time axis and the step of its lines, for these points.
fn axis(points: &[Point]) -> (f32, f32) {
    let high = |value: fn(&Point) -> f32, part: usize| {
        let mut all: Vec<f32> = points.iter().map(value).collect();
        all.sort_by(f32::total_cmp);
        all.get((all.len() * part / 100).min(all.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0.)
    };
    let typical = high(|p| p.typical, 95);
    // Room above the typical frame, and for most of the longest ones: a few very long frames
    // run off the top (the list has them) rather than flatten everything else. Both marks, 16.7
    // and 33.3 ms, are on the graph whatever the run.
    let want = (typical * 1.5)
        .max((high(|p| p.longest, 90) * 1.1).min(typical * 6.))
        .max(40.);
    const STEPS: [(f32, f32); 9] = [
        (40., 10.),
        (60., 20.),
        (80., 20.),
        (100., 25.),
        (150., 50.),
        (200., 50.),
        (300., 100.),
        (500., 100.),
        (1000., 250.),
    ];
    STEPS
        .into_iter()
        .find(|(top, _)| *top >= want)
        .unwrap_or((1000., 250.))
}
/// The next round number at or above `value`: 1, 1.5, 2, 3, 4, 5, 7.5 or 10 times a power of
/// ten.
fn round_up(value: f32) -> f32 {
    let power = 10f32.powf(value.max(1.).log10().floor());
    [1., 1.5, 2., 3., 4., 5., 7.5, 10.]
        .into_iter()
        .map(|step| (step * power).ceil())
        .find(|round| *round >= value)
        .unwrap_or(10. * power)
}
/// The seconds between the time axis's marks: at most eight of them.
fn time_step(seconds: f32) -> f32 {
    const STEPS: [f32; 12] = [
        1., 2., 5., 10., 15., 30., 60., 120., 300., 600., 1800., 3600.,
    ];
    STEPS
        .into_iter()
        .find(|step| seconds / step <= 8.)
        .unwrap_or(7200.)
}

/// Frame time over the run: the typical frame and the longest of each interval.
fn chart(ui: &mut egui::Ui, width: f32, height: f32, r: &Report) {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let paint = ui.painter_at(rect);
    let font = egui::FontId::proportional(11.);
    // Under the frame times, on the same time axis: draws a frame.
    let below = if r.draws_over_time.is_empty() { 0. } else { DRAWS_HEIGHT };
    let plot = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 46., rect.top() + 34.),
        egui::pos2(rect.right() - 16., rect.bottom() - 42. - below),
    );
    let draws_plot = egui::Rect::from_min_max(
        egui::pos2(plot.left(), plot.bottom() + 24.),
        egui::pos2(plot.right(), rect.bottom() - 42.),
    );
    // The scale fits the time in the world: the long frames of a load before it run off the top.
    let played = r
        .world
        .map_or(0, |world| r.points.partition_point(|p| p.at < world));
    let (top, step) = axis(if r.points.len() - played >= 4 { &r.points[played..] } else { &r.points });
    let last = r.points.last().map_or(0., |p| p.at);
    let seconds = r.seconds.max(last).max(1.);
    let x = |at: f32| plot.left() + at / seconds * plot.width();
    let y = |ms: f32| plot.bottom() - ms.min(top) / top * plot.height();
    let hair = egui::Stroke::new(1.0_f32, BORDER);

    // What is measured, and the two lines' names: at the top, out of the plot.
    paint.text(
        egui::pos2(rect.left() + 12., rect.top() + 17.),
        egui::Align2::LEFT_CENTER,
        "Frame time, ms",
        egui::FontId::proportional(12.),
        MUTED,
    );
    let interval = if r.point_seconds >= 1. {
        format!("{:.0} s", r.point_seconds)
    } else {
        format!("{:.1} s", r.point_seconds)
    };
    let mut right = plot.right();
    for (name, colour) in [
        (format!("Longest frame in each {interval}"), LONGEST),
        ("Typical frame (median)".to_owned(), TYPICAL),
    ] {
        let text = paint.text(
            egui::pos2(right, rect.top() + 17.),
            egui::Align2::RIGHT_CENTER,
            name,
            egui::FontId::proportional(12.),
            TEXT,
        );
        paint.hline(
            text.left() - 22.0..=text.left() - 6.,
            rect.top() + 17.,
            egui::Stroke::new(2.0_f32, colour),
        );
        right = text.left() - 40.;
    }

    // The frame-time axis.
    let mut ms = 0.;
    while ms <= top + 0.01 {
        paint.hline(plot.x_range(), y(ms), hair);
        paint.text(
            egui::pos2(plot.left() - 8., y(ms)),
            egui::Align2::RIGHT_CENTER,
            format!("{ms:.0}"),
            font.clone(),
            MUTED,
        );
        ms += step;
    }
    // Draws a frame, from 0 to a round number above the most.
    let draws_top = round_up(r.draws_most.unwrap_or(0).max(1) as f32);
    let draws_y = |draws: u32| {
        draws_plot.bottom() - (draws as f32).min(draws_top) / draws_top * draws_plot.height()
    };
    if below > 0. {
        paint.text(
            egui::pos2(rect.left() + 12., draws_plot.top() - 12.),
            egui::Align2::LEFT_CENTER,
            "Draws a frame (one value every 5 s)",
            egui::FontId::proportional(12.),
            MUTED,
        );
        for (value, at) in [(0., draws_plot.bottom()), (draws_top, draws_plot.top())] {
            paint.hline(draws_plot.x_range(), at, hair);
            paint.text(
                egui::pos2(draws_plot.left() - 8., at),
                egui::Align2::RIGHT_CENTER,
                grouped(value as u64),
                font.clone(),
                MUTED,
            );
        }
        let line: Vec<egui::Pos2> = r
            .draws_over_time
            .iter()
            .map(|&(at, draws)| egui::pos2(x(at), draws_y(draws)))
            .collect();
        match line.len() {
            1 => {
                paint.circle_filled(line[0], 2.5, DRAWS);
            }
            _ => {
                paint.add(egui::Shape::line(line, egui::Stroke::new(2.0_f32, DRAWS)));
            }
        }
    }
    // The time axis, under whichever plot is the lowest.
    let axis_y = if below > 0. { draws_plot.bottom() } else { plot.bottom() };
    let every = time_step(seconds);
    let mut at = 0.;
    while at <= seconds {
        paint.vline(
            x(at),
            axis_y..=axis_y + 4.,
            egui::Stroke::new(1.0_f32, MUTED),
        );
        paint.text(
            egui::pos2(x(at), axis_y + 7.),
            egui::Align2::CENTER_TOP,
            clock(at),
            font.clone(),
            MUTED,
        );
        at += every;
    }
    paint.text(
        egui::pos2(plot.center().x, rect.bottom() - 8.),
        egui::Align2::CENTER_BOTTOM,
        "Time since the game started, min:sec",
        egui::FontId::proportional(12.),
        MUTED,
    );
    // The two rates a frame time stands for. Their names come after the lines of the run.
    let rates: Vec<(f32, &str)> = [(1000. / 60., "60 fps"), (1000. / 30., "30 fps")]
        .into_iter()
        .filter(|(ms, _)| *ms < top)
        .collect();
    for (ms, _) in &rates {
        paint.extend(egui::Shape::dashed_line(
            &[egui::pos2(plot.left(), y(*ms)), egui::pos2(plot.right(), y(*ms))],
            egui::Stroke::new(1.5_f32, MUTED.gamma_multiply(0.7)),
            6.,
            4.,
        ));
    }
    // Where the world begins: before it are menus and loads.
    let world = r.world.filter(|w| *w > 0. && *w < seconds);
    if let Some(world) = world {
        paint.vline(x(world), plot.y_range(), egui::Stroke::new(1.0_f32, MUTED));
    }

    // The lines. A stretch without frames (a point missing) is a gap, not a slope.
    let inside = paint.with_clip_rect(plot.expand2(egui::vec2(1., 2.)));
    for (colour, thick, value) in [
        (LONGEST, 1.5_f32, (|p: &Point| p.longest) as fn(&Point) -> f32),
        (TYPICAL, 2.0_f32, |p: &Point| p.typical),
    ] {
        let mut run: Vec<egui::Pos2> = Vec::new();
        let mut before = f32::NEG_INFINITY;
        let draw = |run: &mut Vec<egui::Pos2>| {
            match run.len() {
                0 => {}
                1 => {
                    inside.circle_filled(run[0], thick + 0.5, colour);
                }
                _ => {
                    inside.add(egui::Shape::line(
                        std::mem::take(run),
                        egui::Stroke::new(thick, colour),
                    ));
                }
            }
            run.clear();
        };
        for p in &r.points {
            if p.at - before > r.point_seconds * 2.5 {
                draw(&mut run);
            }
            before = p.at;
            run.push(egui::pos2(x(p.at), y(value(p))));
        }
        draw(&mut run);
    }
    let cut = r.points.iter().filter(|p| p.longest > top).count();
    if cut > 0 {
        paint.text(
            egui::pos2(plot.left(), rect.bottom() - 8.),
            egui::Align2::LEFT_BOTTOM,
            format!("Longer than {top:.0} ms runs off the top"),
            font.clone(),
            MUTED,
        );
    }

    // The names on the graph, over the run's lines. One name for both rates where the scale
    // puts their lines on top of each other.
    let near = rates.len() == 2 && (y(rates[0].0) - y(rates[1].0)).abs() < 14.;
    let names: Vec<(f32, String)> = if near {
        vec![(rates[1].0, "60 and 30 fps".to_owned())]
    } else {
        rates
            .iter()
            .map(|(ms, name)| (*ms, format!("{name} · {ms:.1} ms")))
            .collect()
    };
    for (ms, name) in names {
        note(
            &paint,
            egui::pos2(plot.right() - 4., y(ms) - 3.),
            egui::Align2::RIGHT_BOTTOM,
            name,
            &font,
        );
    }
    if let Some(world) = world {
        note(
            &paint,
            egui::pos2(x(world) + 5., plot.top() + 2.),
            egui::Align2::LEFT_TOP,
            "in the world".to_owned(),
            &font,
        );
    }
    // Under the pointer: the interval's two values.
    let pointed = response
        .hover_pos()
        .filter(|pos| plot.union(draws_plot).expand(4.).contains(*pos))
        .and_then(|pos| {
            let at = (pos.x - plot.left()) / plot.width() * seconds;
            r.points
                .iter()
                .min_by(|a, b| (a.at - at).abs().total_cmp(&(b.at - at).abs()))
        });
    if let Some(p) = pointed {
        paint.vline(x(p.at), plot.y_range(), egui::Stroke::new(1.0_f32, MUTED));
        for (value, colour) in [(p.longest, LONGEST), (p.typical, TYPICAL)] {
            let at = egui::pos2(x(p.at), y(value));
            paint.circle_filled(at, 5., PANEL);
            paint.circle_filled(at, 3.5, colour);
        }
        // The draws of the 5 s that time lies in.
        let draws = r
            .draws_over_time
            .iter()
            .min_by(|a, b| (a.0 - p.at).abs().total_cmp(&(b.0 - p.at).abs()))
            .filter(|_| below > 0.);
        if let Some(&(at, draws)) = draws {
            paint.vline(x(p.at), draws_plot.y_range(), egui::Stroke::new(1.0_f32, MUTED));
            let at = egui::pos2(x(at), draws_y(draws));
            paint.circle_filled(at, 5., PANEL);
            paint.circle_filled(at, 3.5, DRAWS);
        }
        response.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(clock(p.at)).strong());
            ui.label(format!("Typical frame {:.1} ms", p.typical));
            ui.label(format!("Longest frame {:.1} ms", p.longest));
            if let Some((_, draws)) = draws {
                ui.label(format!("Draws a frame {}", grouped(*draws as u64)));
            }
        });
    }
}

/// The short list: what held frames up, the longest first.
fn hitches(ui: &mut egui::Ui, r: &Report) {
    ui.label(RichText::new("Longest hitches").size(17.).strong());
    ui.label(small(if r.captured.is_some_and(|n| n > 0) {
        "Frames of 100 ms and more, with what the log names at that time."
    } else {
        "What the log names, and 5 s spans with a frame of 100 ms or more."
    }));
    ui.add_space(6.);
    if r.hitches.is_empty() {
        ui.label(RichText::new("None. Not one long frame, and nothing in the log that held frames up.").color(MUTED));
        return;
    }
    let row = |ui: &mut egui::Ui, h: &Hitch| {
        let width = ui.available_width();
        let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 24.), egui::Sense::hover());
        let paint = ui.painter_at(rect);
        let font = egui::FontId::proportional(13.);
        paint.text(
            egui::pos2(rect.left() + 44., rect.center().y),
            egui::Align2::RIGHT_CENTER,
            clock(h.at),
            font.clone(),
            MUTED,
        );
        paint.text(
            egui::pos2(rect.left() + 122., rect.center().y),
            egui::Align2::RIGHT_CENTER,
            format!("{} ms", grouped(h.ms as u64)),
            font.clone(),
            TEXT,
        );
        let mut cause = if h.cause.is_empty() {
            "no cause named in the log".to_owned()
        } else {
            h.cause.clone()
        };
        if !h.in_play {
            cause.push_str("  ·  before play");
        }
        paint.text(
            egui::pos2(rect.left() + 138., rect.center().y),
            egui::Align2::LEFT_CENTER,
            cause,
            font,
            if h.cause.is_empty() || !h.in_play { MUTED } else { TEXT },
        );
    };
    egui::ScrollArea::vertical()
        .id_salt("hitch-list")
        .max_height(125.)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.;
            for h in &r.hitches {
                row(ui, h);
            }
            if r.hitches_more > 0 {
                ui.label(small(format!("and {} shorter ones", r.hitches_more)));
            }
        });
}

/// The run's facts, a name and a value each. Answers whether the log was asked for.
fn facts(ui: &mut egui::Ui, r: &Report) -> bool {
    let mut open_log = false;
    ui.label(RichText::new("This run").size(17.).strong());
    ui.add_space(6.);
    let after = |t: Option<f32>| match t {
        Some(t) => format!("after {}", clock(t)),
        None => "never".to_owned(),
    };
    let mut rows: Vec<(&str, String, Option<String>)> = vec![
        (
            "First frames",
            after(r.first_frames),
            Some("To within 5 s: the game's log counts frames every 5 seconds.".into()),
        ),
        (
            "In the world",
            after(r.world),
            Some("The first 5 s span with a world's worth of draws, to within those 5 s.".into()),
        ),
    ];
    if let Some(draws) = r.draws {
        rows.push((
            "Draws a frame",
            match r.draws_most {
                Some(most) => format!("{} typical, {} at most", grouped(draws as u64), grouped(most as u64)),
                None => grouped(draws as u64),
            },
            Some("Typical: the median of the 5 s spans in the world. At most: the highest 5 s span of the run.".into()),
        ));
    }
    if let Some((used, budget)) = r.card_mb {
        rows.push((
            "Card memory, most",
            format!("{} of {} MB", grouped(used as u64), grouped(budget as u64)),
            Some("The most of the graphics card's own memory in use, and what Windows allowed the game then.".into()),
        ));
    }
    if let Some(free) = r.free_ram_mb {
        rows.push((
            "Free RAM, least",
            format!("{} MB{}", grouped(free as u64), if free < 1024 { " (low)" } else { "" }),
            None,
        ));
    }
    let h = &r.header;
    if !h.build.is_empty() {
        rows.push(("Build", h.build.clone(), None));
    }
    if !h.profile.is_empty() || h.switches > 0 {
        let switches = format!("{} switches", h.switches);
        rows.push((
            "Started with",
            if h.profile.is_empty() { switches } else { format!("{}, {switches}", h.profile) },
            None,
        ));
    }
    let picture: Vec<&str> = [h.console.as_str(), h.resolution.as_str(), h.gpu.as_str()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect();
    if !picture.is_empty() {
        rows.push(("Picture", picture.join(", "), None));
    }
    if !h.settings.is_empty() {
        rows.push((
            "Game settings",
            format!("{} set in the game's file", h.settings.len()),
            Some(h.settings.join("\n")),
        ));
    }
    let name_width = 124.;
    for (name, value, more) in rows {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.;
            ui.allocate_ui_with_layout(
                egui::vec2(name_width, 20.),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_width(name_width);
                    ui.label(RichText::new(name).size(13.).color(MUTED));
                },
            );
            crate::launcher::hover_label(
                ui,
                egui::Label::new(RichText::new(&value).size(13.)).truncate(),
                more.as_deref(),
            );
        });
    }
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.;
        ui.allocate_ui_with_layout(
            egui::vec2(name_width, 20.),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(name_width);
                ui.label(RichText::new("Log").size(13.).color(MUTED));
            },
        );
        let plural = |n: u32, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
        ui.label(
            RichText::new(format!(
                "{}, {}",
                plural(r.errors, "error"),
                plural(r.warnings, "warning")
            ))
            .size(13.)
            .color(if r.errors > 0 { ERROR } else { TEXT }),
        );
        ui.add_space(10.);
        open_log = ui.link(RichText::new("open the log").size(13.)).clicked();
    });
    open_log
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn times_and_counts_read_well() {
        assert_eq!(clock(0.), "0:00");
        assert_eq!(clock(191.4), "3:11");
        assert_eq!(clock(3725.), "1:02:05");
        assert_eq!(grouped(7), "7");
        assert_eq!(grouped(1291), "1 291");
        assert_eq!(grouped(154204), "154 204");
    }
    #[test]
    fn the_axes_fit_the_run() {
        let at = |typical: f32| Point {
            at: 0.,
            typical,
            longest: 2500.,
        };
        // 60 and 30 fps are on the graph of a fast run; long frames stretch it only so far.
        assert_eq!(axis(&[at(1.), at(1.2)]), (40., 10.));
        assert_eq!(axis(&[at(24.), at(25.)]), (150., 50.));
        assert_eq!(axis(&[at(40.), at(45.)]), (300., 100.));
        assert_eq!(axis(&[]), (40., 10.));
        // The longest frames of most intervals are on it.
        let run = |typical: f32, longest: f32| Point {
            at: 0.,
            typical,
            longest,
        };
        assert_eq!(axis(&[run(25., 31.), run(24., 70.), run(26., 45.)]), (80., 20.));
        assert_eq!(axis(&[run(16., 18.), run(17., 19.)]), (40., 10.));
        assert_eq!(round_up(10197.), 15000.);
        assert_eq!(round_up(9400.), 10000.);
        assert_eq!(round_up(2300.), 3000.);
        assert_eq!(round_up(6.), 8.);
        assert_eq!(round_up(1.), 1.);
        assert_eq!(time_step(40.), 5.);
        assert_eq!(time_step(191.), 30.);
        assert_eq!(time_step(1400.), 300.);
    }
}
