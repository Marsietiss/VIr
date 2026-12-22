//! `LARP_VRAM_OVER=1` (off): while the card is past its budget, the title's far streamed textures are
//! thinned. The second means behind `crate::pager::fit`, which lowers the title's stream budget while it does
//! not fit the card: for a card the title does not shed enough on, or whose budget's floor is too much.
//!
//! Past the budget Windows moves what does not fit to the PC's memory and the card reads it from there.
//! The streamed textures and geometry are the
//! title's own demand, by budgets that are constants for a console; the place gate, the kept mips and
//! `LARP_VRAM_GOV` give back what the layer holds beside them, which is less than what is over. (A 12 GB
//! card at 2560x1440 with Ray Reconstruction and frame generation, release 0.6.0: 11.2 to 11.9 GB in use
//! of a budget of 10.6 to 10.9 GB for as long as the world was shown, 0.6 to 0.95 GB of the card's in the
//! PC's memory, 1.3 to 2.2 GB of streamed textures and 1.3 to 1.7 GB of geometry.)
//!
//! So the far bands' streamed textures are asked for one mip coarser ([`crate::cardmem::adaptive_drop`]
//! level 1), and if the card is still past its budget [`SETTLE`] frames later the middle band's too
//! (level 2). The nearest band stays as the title chose it: much of the use is no streamed texture's. The
//! title lets the levels go by its own jobs, and no load is refused for it.
//!
//! A card that is not past its budget for [`OVER`] frames in a row never sees any of it: natively at
//! 3440x1440 a 16 GB card rests at 85 to 91 % of its budget. The detail comes back a level at a time once
//! the use was under the line where the layer's own caches come back (the target less the reserve) for
//! [`CALM`] frames, twice as long after each return that led past the budget again soon.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::cardmem::{Figures, Gate, place_bound};

const NAME: &str = "LARP_VRAM_OVER";

/// `LARP_VRAM_OVER`, read once.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on(NAME))
}

/// Frames in a row past the budget before the first level.
const OVER: u32 = 30;
/// Frames in a row past it before the next: the title lets go of levels over seconds.
const SETTLE: u32 = 300;
/// Frames in a row under the line before a level less.
const CALM: u32 = 900;
/// A return that is undone within this many frames makes the next one wait twice as long...
const SOON: u32 = 1_800;
/// ... at most this many times.
const DOUBLINGS: u32 = 3;
/// The far and the middle bands; the nearest is never thinned for the card.
const MOST: u32 = 2;

/// The level by the frames so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Thin {
    level: u32,
    over: u32,
    calm: u32,
    doublings: u32,
    /// Frames since the last level given back.
    back: u32,
}

impl Thin {
    const NEW: Thin = Thin { level: 0, over: 0, calm: 0, doublings: 0, back: u32::MAX };

    /// One frame with `used` of `budget`, `line` the use under which the detail may come back; the new
    /// level if it changed.
    fn step(&mut self, used: u64, budget: u64, line: u64) -> Option<u32> {
        self.back = self.back.saturating_add(1);
        if used > budget {
            self.calm = 0;
            self.over = self.over.saturating_add(1);
            if self.level == MOST || self.over < if self.level == 0 { OVER } else { SETTLE } {
                return None;
            }
            if self.back <= SOON {
                self.doublings = (self.doublings + 1).min(DOUBLINGS);
            }
            (self.level, self.over) = (self.level + 1, 0);
            return Some(self.level);
        }
        self.over = 0;
        if self.level == 0 || used > line {
            self.calm = 0;
            return None;
        }
        self.calm += 1;
        if self.calm < CALM << self.doublings {
            return None;
        }
        (self.level, self.calm, self.back) = (self.level - 1, 0, 0);
        Some(self.level)
    }
}

/// The level in force, read at every band the title chooses.
static LEVEL: AtomicU32 = AtomicU32::new(0);

/// The streaming pressure's level for the card past its budget ([`crate::cardmem::band_drop`]).
pub(crate) fn level() -> u32 {
    LEVEL.load(Relaxed)
}

struct State {
    thin: Thin,
    /// The last frame's time, and the seconds past the budget and thinned since the start.
    last: Option<Instant>,
    over_s: f64,
    thinned_s: f64,
    /// The most past the budget since the last line and since the start, in bytes.
    most: [u64; 2],
    /// The streamed textures' and the geometry's bytes as the first level began.
    began: [u64; 2],
}

static STATE: Mutex<State> =
    Mutex::new(State { thin: Thin::NEW, last: None, over_s: 0.0, thinned_s: 0.0, most: [0; 2], began: [0; 2] });

/// The streamed textures' and the geometry's bytes on the card.
fn streamed() -> [u64; 2] {
    use crate::hostmem::{Place, Pool};
    let all = crate::hostmem::now();
    [Pool::Streamed, Pool::Geometry].map(|pool| all.pools[pool as usize][Place::Card as usize])
}

fn text(f: &Figures, now: [u64; 2]) -> String {
    format!(
        "use {} of budget {} MB (detail comes back under {}); streamed textures {}, geometry {} MB",
        f.used >> 20,
        f.budget >> 20,
        place_bound(f, Gate::Target) >> 20,
        now[0] >> 20,
        now[1] >> 20,
    )
}

/// Once a title frame (`crate::frame`).
pub(crate) fn tick() {
    if !on() {
        return;
    }
    // (Before the lock: the look has one of its own and asks the system.)
    let Some(f) = crate::cardmem::figures() else { return };
    let Ok(mut s) = STATE.try_lock() else { return };
    let now = Instant::now();
    // (A load is no frame's time.)
    let secs = s.last.replace(now).map_or(0.0, |at| now.saturating_duration_since(at).as_secs_f64().min(1.0));
    let past = f.used.saturating_sub(f.budget);
    if past != 0 {
        s.over_s += secs;
        s.most = s.most.map(|m| m.max(past));
    }
    if s.thin.level != 0 {
        s.thinned_s += secs;
    }
    let was = s.thin.level;
    let Some(level) = s.thin.step(f.used, f.budget, place_bound(&f, Gate::Target)) else { return };
    LEVEL.store(level, Relaxed);
    let held = streamed();
    if was == 0 {
        s.began = held;
    }
    drop(s);
    tracing::info!(
        "card past its budget ({NAME}): far streamed textures thinned to level {level} of {MOST}, was {was} (0: as the title \
         chooses; 1: far bands one mip coarser, 2: the middle band too, the nearest never); {}",
        text(&f, held)
    );
}

/// With the card memory lines, every 5 s ([`super::line`]); nothing for a card that never was past its budget.
pub(super) fn report() {
    let Some(f) = crate::cardmem::last_figures() else { return };
    let (level, over_s, thinned_s, most, began) = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        (s.thin.level, s.over_s, s.thinned_s, [std::mem::take(&mut s.most[0]), s.most[1]], s.began)
    };
    if most[1] == 0 {
        return;
    }
    tracing::info!(
        "  card past its budget ({NAME}): level {level}; {}; as the first level began {}, {}; past the budget by at most {} MB since \
         the last line, {} since the start, for {over_s:.0} s in all; thinned for {thinned_s:.0} s",
        text(&f, streamed()),
        began[0] >> 20,
        began[1] >> 20,
        most[0] >> 20,
        most[1] >> 20,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 12 GB card's figures, in MB: its budget, and the line (the target less the reserve).
    const BUDGET: u64 = 10_888;
    const LINE: u64 = 9_527;

    fn run(t: &mut Thin, used: u64, frames: u32) -> Vec<u32> {
        (0..frames).filter_map(|_| t.step(used, BUDGET, LINE)).collect()
    }

    /// Must fail: a level for a card near its budget, or for a short peak past it.
    #[test]
    fn a_card_under_its_budget_is_never_thinned() {
        let mut t = Thin::NEW;
        assert!(run(&mut t, BUDGET, 100_000).is_empty());
        for _ in 0..1_000 {
            assert!(run(&mut t, BUDGET + 500, OVER - 1).is_empty());
            assert!(run(&mut t, BUDGET, 1).is_empty());
        }
        assert_eq!(t.level, 0);
    }

    #[test]
    fn past_the_budget_the_far_bands_go_first_then_the_middle_and_the_nearest_never() {
        let mut t = Thin::NEW;
        assert_eq!(run(&mut t, BUDGET + 1, OVER), [1]);
        // The title is given time to let go before more is asked.
        assert!(run(&mut t, BUDGET + 1, SETTLE - 1).is_empty());
        assert_eq!(run(&mut t, BUDGET + 1, 1), [2]);
        assert!(run(&mut t, BUDGET + 1, 100_000).is_empty());
        assert_eq!((0..=3).map(|band| crate::cardmem::adaptive_drop(MOST, band)).collect::<Vec<_>>(), [1, 1, 1, 0]);
    }

    /// Between the line and the budget the level holds, so what was given back does not come and go.
    #[test]
    fn the_detail_comes_back_slowly_and_waits_longer_when_that_was_too_soon() {
        let mut t = Thin::NEW;
        run(&mut t, BUDGET + 1, OVER);
        assert!(run(&mut t, LINE + 1, 100_000).is_empty());
        assert!(run(&mut t, LINE, CALM - 1).is_empty());
        assert_eq!(run(&mut t, LINE, 1), [0]);
        // Past the budget again at once: the next return waits twice as long, and at most eight times.
        for doublings in [1, 2, 3, 3] {
            assert_eq!(run(&mut t, BUDGET + 1, OVER), [1]);
            assert_eq!(t.doublings, doublings);
            assert!(run(&mut t, LINE, (CALM << doublings) - 1).is_empty());
            assert_eq!(run(&mut t, LINE, 1), [0]);
        }
    }
}
