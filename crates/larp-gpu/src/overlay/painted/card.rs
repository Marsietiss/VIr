//! The card at the top of the screen that says why the game is slow or hitching now, in plain
//! words with a number, and nothing when nothing is wrong: by default while one of F9's panels
//! shows (any size, new or classic style), or always if asked ([`Mode`]). After Darner's
//! explainer at the top of the picture (`host/panel.rs`, `Advisor`, by the Darner fork's author,
//! commit e6245bf): the idea of a box at the top middle that names what limits the game and what
//! helps, and its commit-left warning (under 2 GB of RAM and page file left, free disk for the
//! page file). Nothing of its code is taken; the card here differs: it shows only while a cause
//! holds, one cause at a time, with a bar where a whole is known.
//!
//! A thread of its own ([`start`]) looks twice a second at counts kept elsewhere (atomics, two
//! memory queries of the system and two of the card's: `gather`), decides with [`Card::step`]
//! and paints the card only when what it says changed; the presenting thread does nothing for it
//! but blend the picture while it shows (`overlay.rs`, the card's place).
//!
//! The settings menu's "Slowdown card" (F10; `LARP_PANEL_CARD=panel|always|off`) says when:
//! with the panel (the default), always, or never; off by default while `LARP_CAPTURE` saves
//! frames for picture tests (an asked `panel` or `always` shows it then; the captured frames are
//! read before the overlay is drawn anyway). Shift+F9 dismisses it until another cause comes.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use super::board::{Facts, Why};
use super::canvas::{Align, Canvas, Face};
use super::look;

/// A cause of work in hand (not a fault of the moment) is told once it has held this long, so
/// that a few pipelines made in play do not flash the card.
pub(crate) const APPEAR_S: f64 = 3.0;
/// The card stays this long after its cause ended, so that a cause that comes and goes does not
/// blink it.
pub(crate) const LINGER_S: f64 = 3.0;

/// What the card says.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct View {
    pub(crate) text: String,
    pub(crate) help: &'static str,
    /// The bar's share, where a whole is known.
    pub(crate) share: Option<f32>,
    /// A fault of the moment (amber) or work in hand (the accent).
    pub(crate) severe: bool,
    /// Other causes that hold too.
    pub(crate) more: usize,
}

/// The card's state from one look to the next.
#[derive(Default)]
pub(crate) struct Card {
    /// When each kind of cause began to hold, while it holds.
    since: [Option<f64>; 7],
    /// The last view shown and when its cause last held.
    shown: Option<(View, f64)>,
    /// The kinds that held when the card was dismissed: hidden while no other comes.
    dismissed: Option<u8>,
    /// The most pipelines left since the queue was last empty: the bar's whole.
    peak: u64,
}

impl Card {
    /// The card at `now` (seconds), with `reasons` of `facts` holding: what it shows, or none.
    pub(crate) fn step(&mut self, now: f64, reasons: &[Why], facts: &Facts) -> Option<View> {
        let mut held = 0u8;
        for why in reasons {
            held |= 1 << why.kind();
        }
        for kind in 0..7 {
            if held & 1 << kind == 0 {
                self.since[kind] = None;
            } else if self.since[kind].is_none() {
                self.since[kind] = Some(now);
            }
        }
        let left = facts.making + facts.queued;
        self.peak = if left == 0 { 0 } else { self.peak.max(left) };
        let ready: Vec<&Why> = reasons
            .iter()
            .filter(|w| w.severe() || self.since[usize::from(w.kind())].is_some_and(|at| now - at >= APPEAR_S))
            .collect();
        let ready_kinds = ready.iter().fold(0u8, |k, w| k | 1 << w.kind());
        match self.dismissed {
            Some(_) if ready_kinds == 0 => self.dismissed = None,
            Some(gone) if ready_kinds & !gone == 0 => return None,
            Some(_) => self.dismissed = None,
            None => {}
        }
        if let Some(first) = ready.first() {
            let view = View {
                text: first.text(),
                help: first.help(),
                share: first.share(facts, self.peak),
                severe: first.severe(),
                more: ready.len() - 1,
            };
            self.shown = Some((view.clone(), now));
            return Some(view);
        }
        // Nothing ready: the last card a little longer, as it was.
        match &self.shown {
            Some((view, at)) if now - at < LINGER_S => Some(view.clone()),
            _ => {
                self.shown = None;
                None
            }
        }
    }

    /// The card begins to look again at `now` (the panel shown again, the card going with it): the
    /// causes that hold count as held long enough already, so that what the player opened the
    /// panel to see is told at once, not after [`APPEAR_S`]. What came before is forgotten.
    pub(crate) fn resume(&mut self, now: f64, reasons: &[Why], facts: &Facts) -> Option<View> {
        *self = Card::default();
        self.step(now - APPEAR_S, reasons, facts);
        self.step(now, reasons, facts)
    }

    /// Shift+F9: hidden until a cause that does not hold now comes.
    pub(crate) fn dismiss(&mut self) {
        let held = self.since.iter().enumerate().filter(|(_, s)| s.is_some()).fold(0u8, |k, (i, _)| k | 1 << i);
        self.dismissed = Some(held);
        self.shown = None;
    }
}

/// The card's picture for a screen `height` high: premultiplied RGBA.
pub(crate) fn paint(view: &View, height: u32) -> Canvas {
    let k = look::scale(height);
    let (pad, gap) = (14.0 * k, 4.0 * k);
    let (big, small) = (15.0 * k, 12.5 * k);
    let more = (view.more > 0).then(|| larp_core::i18n::format("perf.card.more", &[&view.more]));
    let mut measure = Canvas::new(1, 1);
    measure.face = Face::Ui;
    let text_w = measure.measure(big, 600, &view.text)
        + more.as_ref().map_or(0.0, |m| 16.0 * k + measure.measure(small, 400, m));
    let help_w = measure.measure(small, 400, view.help);
    let strip = 4.0 * k;
    let w = (text_w.max(help_w).max(300.0 * k) + 2.0 * pad + strip).ceil();
    let bar_h = 4.0 * k;
    let h = (pad + big * 1.35 + gap + small * 1.35 + view.share.map_or(0.0, |_| 8.0 * k + bar_h) + pad).ceil();
    let mut c = Canvas::new(w as u32, h as u32);
    c.face = Face::Ui;
    c.k = k;
    c.halo = false;
    let tone = if view.severe { look::WARN } else { look::ACCENT };
    look::rounded(&mut c, 0.0, 0.0, w, h, 8.0 * k, look::PANEL, 0.94, Some(look::BORDER));
    // A strip of the cause's tone down the left side.
    look::rounded(&mut c, 8.0 * k, pad, 8.0 * k + strip * 0.75, h - pad, strip * 0.375, tone, 1.0, None);
    let x = strip + pad;
    let mut y = pad;
    c.text(x, y, big, 600, look::TEXT, 1.0, Align::Left, &view.text);
    if let Some(more) = &more {
        c.text(w - pad, y + (big - small) * 0.6, small, 400, look::MUTED, 1.0, Align::Right, more);
    }
    y += big * 1.35 + gap;
    c.text(x, y, small, 400, look::MUTED, 1.0, Align::Left, view.help);
    y += small * 1.35;
    if let Some(share) = view.share {
        y += 8.0 * k;
        look::bar(&mut c, x, y, w - pad, bar_h, share, tone);
    }
    c
}

/// When the card shows (while a cause holds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Mode {
    /// Never.
    Off = 0,
    /// While one of F9's panels shows, any size of either style: the default.
    Panel = 1,
    /// Whether a panel shows or not.
    Always = 2,
}

impl Mode {
    /// The mode as `LARP_PANEL_CARD` (or the menu) says it, with frames captured or not: `panel`,
    /// `always` (`1`, `on`, `true`: the on of the setting's first form) or `off` (`0`, `false`);
    /// unset or unknown, with the panel, but off while frames are captured.
    pub(crate) fn of(asked: Option<&str>, capture: bool) -> Mode {
        match asked.map(str::trim) {
            Some("off" | "0" | "false") => Mode::Off,
            Some("always" | "1" | "on" | "true") => Mode::Always,
            Some("panel") => Mode::Panel,
            _ if capture => Mode::Off,
            _ => Mode::Panel,
        }
    }

    /// Whether the card may show, a panel showing or not.
    pub(crate) fn shows(self, panel: bool) -> bool {
        match self {
            Mode::Off => false,
            Mode::Panel => panel,
            Mode::Always => true,
        }
    }
}

/// The card's mode (`u8::MAX` unread).
static MODE: AtomicU8 = AtomicU8::new(u8::MAX);

/// The card's mode: `LARP_PANEL_CARD` (the menu's "Slowdown card") until the menu changes it.
pub(crate) fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => Mode::Off,
        1 => Mode::Panel,
        2 => Mode::Always,
        _ => {
            let asked = std::env::var("LARP_PANEL_CARD").ok();
            let capture = std::env::var_os("LARP_CAPTURE").is_some_and(|v| !v.is_empty());
            let m = Mode::of(asked.as_deref(), capture);
            MODE.store(m as u8, Ordering::Relaxed);
            m
        }
    }
}

/// Whether the card may show now: its mode, and whether F9 shows a panel. Read by the card's
/// thread at each look and by the presenting thread before it blends the card (two atomics), so
/// that the card goes with the panel at once.
pub(crate) fn wanted() -> bool {
    mode().shows(super::super::perf::size() != super::super::perf::Size::Off)
}

/// The menu changed the card's mode.
pub(crate) fn set(value: &str) {
    MODE.store(Mode::of(Some(value), false) as u8, Ordering::Relaxed);
}

/// Shift+F9 was pressed: the card the thread shows is dismissed at its next look.
pub(crate) static DISMISS: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn facts() -> Facts {
        Facts { card: Some((8 * GIB, 12 * GIB)), ram_free: Some(12 * GIB), ram_total: Some(32 * GIB), ..Facts::default() }
    }

    fn step(card: &mut Card, now: f64, f: &Facts) -> Option<View> {
        card.step(now, &super::super::board::reasons(f), f)
    }

    #[test]
    fn no_card_when_nothing_is_wrong() {
        let mut card = Card::default();
        for t in 0..20 {
            assert_eq!(step(&mut card, f64::from(t) * 0.5, &facts()), None);
        }
    }

    #[test]
    fn a_fault_shows_at_once_and_lingers_after_it_ends() {
        let mut card = Card::default();
        let mut low = facts();
        low.ram_free = Some(GIB);
        let v = step(&mut card, 0.0, &low).expect("RAM low shows at once");
        assert!(v.severe);
        assert_eq!(v.share, Some(31.0 / 32.0));
        assert!(step(&mut card, 2.0, &facts()).is_some(), "still there just after");
        assert_eq!(step(&mut card, 3.5, &facts()), None, "gone once it lingered");
    }

    #[test]
    fn work_in_hand_shows_only_once_it_lasts() {
        let mut card = Card::default();
        let mut building = facts();
        (building.making, building.queued) = (16, 984);
        assert_eq!(step(&mut card, 0.0, &building), None);
        assert_eq!(step(&mut card, 2.5, &building), None);
        let v = step(&mut card, 3.0, &building).expect("after three seconds");
        assert!(!v.severe);
        assert_eq!(v.share, Some(0.0), "nothing made yet of the most queued");
        (building.making, building.queued) = (16, 484);
        assert_eq!(step(&mut card, 3.5, &building).and_then(|v| v.share), Some(0.5));
        // Negative control: a burst shorter than APPEAR_S never shows.
        let mut card = Card::default();
        assert_eq!(step(&mut card, 0.0, &building), None);
        assert_eq!(step(&mut card, 1.0, &facts()), None);
        assert_eq!(step(&mut card, 2.5, &building), None);
        assert_eq!(step(&mut card, 5.0, &building), None, "the clock started again at 2.5 s");
    }

    #[test]
    fn the_worst_cause_leads_and_the_others_are_counted() {
        larp_core::i18n::set_language(Some("en"));
        let mut card = Card::default();
        let mut f = facts();
        f.ram_free = Some(GIB);
        f.card = Some((12 * GIB, 12 * GIB));
        let v = step(&mut card, 0.0, &f).expect("shown");
        assert!(v.text.starts_with("Card memory full"), "{}", v.text);
        assert_eq!(v.more, 1);
    }

    #[test]
    fn dismissed_until_another_cause_comes() {
        let mut card = Card::default();
        let mut f = facts();
        f.ram_free = Some(GIB);
        assert!(step(&mut card, 0.0, &f).is_some());
        card.dismiss();
        assert_eq!(step(&mut card, 0.5, &f), None, "dismissed");
        assert_eq!(step(&mut card, 10.0, &f), None, "for as long as it holds");
        f.card = Some((12 * GIB, 12 * GIB));
        assert!(step(&mut card, 10.5, &f).is_some(), "a new cause shows again");
        // Once everything ended, the same cause shows again when it comes back.
        let mut card = Card::default();
        let mut low = facts();
        low.ram_free = Some(GIB);
        step(&mut card, 0.0, &low);
        card.dismiss();
        assert_eq!(step(&mut card, 1.0, &facts()), None);
        assert!(step(&mut card, 2.0, &low).is_some());
    }

    #[test]
    fn the_setting_and_captured_frames() {
        assert_eq!(Mode::of(None, false), Mode::Panel, "with the panel by default");
        assert_eq!(Mode::of(None, true), Mode::Off, "off while frames are captured");
        assert_eq!(Mode::of(Some("panel"), true), Mode::Panel, "unless asked for");
        assert_eq!(Mode::of(Some(" always "), true), Mode::Always);
        assert_eq!(Mode::of(Some("off"), false), Mode::Off);
        assert_eq!(Mode::of(Some("junk"), false), Mode::Panel);
        // The first form's values: on was the card always, off is off.
        assert_eq!(Mode::of(Some("1"), false), Mode::Always);
        assert_eq!(Mode::of(Some("0"), false), Mode::Off);
    }

    #[test]
    fn the_mode_says_whether_the_panel_must_show() {
        assert!(Mode::Panel.shows(true));
        assert!(!Mode::Panel.shows(false), "no card with F9 off");
        assert!(Mode::Always.shows(false) && Mode::Always.shows(true));
        assert!(!Mode::Off.shows(true) && !Mode::Off.shows(false));
    }

    #[test]
    fn a_card_resumed_tells_at_once_what_holds() {
        larp_core::i18n::set_language(Some("en"));
        let reasons = |f: &Facts| super::super::board::reasons(f);
        let mut building = facts();
        building.queued = 40_000;
        // Looked at afresh, work in hand waits out the delay...
        let mut card = Card::default();
        assert_eq!(step(&mut card, 100.0, &building), None);
        // ...but the panel opened again tells it at once.
        let mut card = Card::default();
        let v = card.resume(100.0, &reasons(&building), &building).expect("a card at once");
        assert!(v.text.contains("40,000"), "{}", v.text);
        // Nothing wrong, nothing resumed.
        let mut card = Card::default();
        assert_eq!(card.resume(100.0, &reasons(&facts()), &facts()), None);
        // What came before is forgotten: a dismissal does not hold across.
        let mut card = Card::default();
        card.resume(0.0, &reasons(&building), &building);
        card.dismiss();
        assert_eq!(step(&mut card, 0.5, &building), None, "dismissed");
        assert!(card.resume(50.0, &reasons(&building), &building).is_some());
    }
}
