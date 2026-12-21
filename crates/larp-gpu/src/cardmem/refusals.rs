//! What the place gate (`super::may_place`, `LARP_PLACE_GATE`) kept off the card, and how much
//! less margin and reserve would have let it in: a count for choosing that margin, in every
//! build, with the card memory lines every 5 s (`crate::vramcut::line`). It decides nothing.
//! (`LARP_SLOWDOWN_WATCH` counts the gate's answers too: by the minute, and what the target gate
//! would have said.)
//!
//! A copy of title memory refused here is made in the PC's memory, and the card reads it over the
//! bus for as long as it lives. The gate's bound is the budget less a margin and a reserve, so a
//! refused copy would have fitted with the two at most the budget less the use with it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The least size of a title buffer's copy that is for the card (`crate::shadow` `CARD_LEAST`):
/// under it are windows alone.
const BIG: u64 = 1 << 20;

/// Copies, and their bytes.
type Sum = [u64; 2];

fn add(sum: &mut Sum, bytes: u64) {
    sum[0] += 1;
    sum[1] += bytes;
}

/// The refusals since the last line, and since the start.
struct Refusals {
    /// When the last line was written.
    from: Option<Instant>,
    /// Of copies under [`BIG`], and of the others.
    window: [Sum; 2],
    /// The second running, and the busiest by bytes since the last line.
    second: (Option<Instant>, Sum),
    busiest: Sum,
    total: Sum,
    /// The most margin and reserve in bytes with which every copy since the last line would have
    /// been let in: each as if the others were still refused; and with all those refused since
    /// the start on the card as well, none of them let go. Under 0: the budget itself is full.
    each: Option<i64>,
    all: Option<i64>,
}

impl Refusals {
    const fn new() -> Self {
        Self {
            from: None,
            window: [[0; 2]; 2],
            second: (None, [0; 2]),
            busiest: [0; 2],
            total: [0; 2],
            each: None,
            all: None,
        }
    }

    /// A copy of `bytes` was refused at `now`; with it the card would have had `left` bytes of
    /// its budget free.
    fn note(&mut self, bytes: u64, left: i64, now: Instant) {
        let least = |at: Option<i64>, left: i64| Some(at.map_or(left, |at| at.min(left)));
        self.each = least(self.each, left);
        self.all = least(self.all, left - self.total[1] as i64);
        add(&mut self.window[usize::from(bytes >= BIG)], bytes);
        add(&mut self.total, bytes);
        if self.second.0.is_none_or(|from| now.duration_since(from) >= Duration::from_secs(1)) {
            self.second = (Some(now), [0; 2]);
        }
        add(&mut self.second.1, bytes);
        if self.second.1[1] > self.busiest[1] {
            self.busiest = self.second.1;
        }
    }

    /// The line's part, `held` being the margin and the reserve now; what is counted by the line
    /// starts again.
    fn text(&mut self, held: Option<u64>, now: Instant) -> String {
        let mb = |b: u64| format!("{:.1} MB", b as f64 / f64::from(1u32 << 20));
        let seconds = self.from.map_or(0.0, |from| now.duration_since(from).as_secs_f64());
        let held = held.map_or_else(|| "not known".to_owned(), mb);
        let total = format!("since the start {} of {}", self.total[0], mb(self.total[1]));
        let [small, big] = self.window;
        let s = match (self.each, self.all) {
            (Some(each), Some(all)) => {
                let rate = |n: u64| if seconds > 0.0 { n as f64 / seconds } else { 0.0 };
                let room = |left: i64| u64::try_from(left).map_or_else(|_| "none (over the budget itself)".to_owned(), |b| format!("at most {}", mb(b)));
                format!(
                    "the place gate kept off the card {} copies of 1 MB or more ({}) and {} smaller windows ({}), {:.1} and {} a second, \
                     the busiest second {} of {}, {total}; margin and reserve now {held}, each would have fitted with {}, with all \
                     refused since the start on the card too {}",
                    big[0],
                    mb(big[1]),
                    small[0],
                    mb(small[1]),
                    rate(big[0] + small[0]),
                    mb(rate(big[1] + small[1]) as u64),
                    self.busiest[0],
                    mb(self.busiest[1]),
                    room(each),
                    room(all)
                )
            }
            _ => format!("the place gate kept no copy off the card ({total}; margin and reserve now {held})"),
        };
        let (total, second) = (self.total, self.second);
        *self = Self { from: Some(now), total, second, ..Self::new() };
        s
    }
}

static REFUSALS: Mutex<Refusals> = Mutex::new(Refusals::new());

/// `super::may_place` refused a copy of `bytes`, with which `would` of `budget` bytes would be in
/// use.
pub(super) fn note(bytes: u64, would: u64, budget: u64) {
    REFUSALS.lock().unwrap_or_else(|e| e.into_inner()).note(bytes, budget as i64 - would as i64, Instant::now());
}

/// For the card memory lines: the refusals since the last call.
pub(crate) fn text() -> String {
    // (The last look's figures: a line asks the system for none.)
    let held = super::last_figures().map(|f| f.budget.saturating_sub(super::place_bound(&f, super::gate())));
    REFUSALS.lock().unwrap_or_else(|e| e.into_inner()).text(held, Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn place_gate_refusals_say_the_margin_that_would_have_let_them_in() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut r = Refusals::new();
        let quiet = r.text(Some(1838 * MB), at(0));
        assert!(quiet.contains("kept no copy off the card (since the start 0 of 0.0 MB; margin and reserve now 1838.0 MB)"), "{quiet}");
        // 1500 MB free with the first, 1400 with the second, a window between.
        r.note(8 * MB, 1500 * MB as i64, at(100));
        r.note(MB / 2, 1450 * MB as i64, at(200));
        r.note(16 * MB, 1400 * MB as i64, at(1200));
        let text = r.text(Some(1838 * MB), at(5000));
        assert!(text.contains("2 copies of 1 MB or more (24.0 MB) and 1 smaller windows (0.5 MB), 0.6 and 4.9 MB a second"), "{text}");
        assert!(text.contains("the busiest second 1 of 16.0 MB, since the start 3 of 24.5 MB"), "{text}");
        assert!(text.contains("each would have fitted with at most 1400.0 MB"), "{text}");
        // The last one with the 8.5 MB before it on the card as well.
        assert!(text.contains("on the card too at most 1391.5 MB"), "{text}");
        // The next line starts again but for the total, which the later copies come on top of.
        r.note(MB, 1400 * MB as i64, at(6000));
        let text = r.text(None, at(10_000));
        assert!(text.contains("1 copies of 1 MB or more (1.0 MB) and 0 smaller"), "{text}");
        assert!(text.contains("since the start 4 of 25.5 MB") && text.contains("on the card too at most 1375.5 MB"), "{text}");
        assert!(text.contains("margin and reserve now not known"), "{text}");
    }

    #[test]
    fn place_gate_refusals_past_the_budget_fit_with_no_margin() {
        let start = Instant::now();
        let mut r = Refusals::new();
        r.note(64 * MB, 10 * MB as i64, start);
        r.note(64 * MB, 10 * MB as i64, start);
        let text = r.text(Some(0), start);
        assert!(text.contains("each would have fitted with at most 10.0 MB"), "{text}");
        assert!(text.contains("on the card too none (over the budget itself)"), "{text}");
    }
}
