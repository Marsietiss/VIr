//! `LARP_STREAM_FIT` (on; `0` turns it off): the title's stream budget fitted to the card while its own
//! does not fit there, on a card of any size.
//!
//! [`super::lower_budget`] lowers the budget as the title starts, for a card under 10 GiB alone. A larger
//! one was given nothing, so the elastic budget had no base there and nothing moved. (An RTX 4070 SUPER of
//! 12 GB at 2560x1440 with Ray Reconstruction and frame generation, release 0.6.0: 11.2 to 11.9 GB in use of
//! a budget of 10.6 to 10.9 GB for as long as the world was shown.) Which cards need it cannot be told by
//! their size: it is the title's targets, the output size and the ray tracing that take the rest. So it is
//! told by the use, as the game runs:
//!
//! - The use past the layer's target ([`crate::cardmem::Figures::target`]) for [`OVER`] frames sets a
//!   base. What fits is the pool's use, less what the card is past its target or more what it has under it,
//!   the free space of the texture heaps counted as room ([`fits`]). It does not move as the title sheds or
//!   loads, since pool and card move together, so it is a place to stop at and not a chase.
//! - The budget goes down to it by [`super::ELASTIC_STEP`], never under [`super::AUTO_FLOOR`] (under that
//!   the title cannot fit what it must show, retries without end and stops: comment of
//!   [`super::auto_stream_budget`]). A step waits until the title has followed the one before it, or for
//!   [`FOLLOW`] frames.
//! - It goes back up by steps once there was room for [`BACK`] frames, and at the title's own budget all
//!   is as the title set it. While the title is refused for the budget and there is that room it goes up a
//!   step a frame, as the elastic budget does: a new scene asks at once, and retries until it is given.
//!
//! What sheds are the ten category budgets, scaled with it: the title's own fit then lowers the levels of
//! the least important owners. The pool's budget itself refuses and does not shed, so it stands
//! [`LEAD`] above, and never under the use ([`super::Locked::settle`], which also keeps it at the lowered
//! one and lends in the title's streaming pause, as on a small card). It is written under the title's lock.
//!
//! Nothing is read of the title's budgets or written while the use is under the target. Not used where the
//! launch asked for a budget or a small card's was lowered.

use super::*;

const NAME: &str = "LARP_STREAM_FIT";
/// Frames in a row past the target before a base is set.
const OVER: u32 = 30;
/// The least frames between two steps down, and the most a step waits for the title to follow.
const DOWN: u32 = 8;
const FOLLOW: u32 = 120;
/// Frames in a row with room before the first step up, and between two.
const BACK: u32 = 300;
const UP: u32 = 30;
/// The room a step up needs past the budget: no step down follows it at once.
const ROOM: u64 = 4 * ELASTIC_STEP;
/// The pool's budget above what the categories are scaled to: loads go on while the title sheds.
const LEAD: u64 = 4 * ELASTIC_STEP;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on_unless_off(NAME))
}

/// One frame's figures, in bytes.
#[derive(Clone, Copy, Debug)]
struct Sample {
    /// The title's own budget and the pool's use.
    own: u64,
    used: u64,
    /// The card's use and the layer's target.
    card: u64,
    target: u64,
    /// Of the card's use, the free space the pool's next textures are placed in.
    room: u64,
    /// Hand-outs were refused for the budget since the last frame.
    refused: bool,
}

/// The pool's use with which the card would stand at its target.
fn fits(s: &Sample) -> u64 {
    (s.used + s.target).saturating_sub(s.card.saturating_sub(s.room))
}

/// The fitted budget by the frames so far.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    /// The budget the categories are scaled to; 0: the title's own stands.
    budget: u64,
    /// Frames in a row past the target (with none set) or with room (with one set).
    run: u32,
    /// Frames since the last step.
    since: u32,
}

impl Fit {
    const NEW: Fit = Fit { budget: 0, run: 0, since: 0 };

    /// One frame; the budget it was if it moved.
    fn step(&mut self, s: &Sample) -> Option<u64> {
        let was = self.budget;
        if was == 0 {
            let press = s.card > s.target && s.own > AUTO_FLOOR + ELASTIC_STEP;
            self.run = if press { self.run + 1 } else { 0 };
            if self.run < OVER {
                return None;
            }
            // From where the title is: what of its own budget it does not use sheds nothing.
            let from = s.own.min(s.used.next_multiple_of(ELASTIC_STEP));
            *self = Fit { budget: from.saturating_sub(ELASTIC_STEP).max(AUTO_FLOOR), run: 0, since: 0 };
            return Some(s.own);
        }
        self.since += 1;
        let goal = fits(s).clamp(AUTO_FLOOR, s.own);
        if s.card > s.target && goal + ELASTIC_STEP <= was {
            self.run = 0;
            let followed = s.used <= was + LEAD;
            if self.since < if followed { DOWN } else { FOLLOW } {
                return None;
            }
            self.budget = was - ELASTIC_STEP;
        } else if goal >= (was + ROOM).min(s.own) {
            self.run += 1;
            if !s.refused && (self.run < BACK || self.since < UP) {
                return None;
            }
            self.budget = was + ELASTIC_STEP;
            if self.budget >= s.own {
                (self.budget, self.run) = (0, 0);
            }
        } else {
            self.run = 0;
            return None;
        }
        self.since = 0;
        Some(was)
    }
}

struct State {
    fit: Fit,
    /// The title's own budgets as the base was set: the pool's and the categories'.
    own: u64,
    categories: [u64; CATEGORIES],
    steps: u64,
    /// The least it was.
    least: u64,
    /// Hand-outs refused for the budget at the last look.
    refused: u64,
}

static STATE: Mutex<State> =
    Mutex::new(State { fit: Fit::NEW, own: 0, categories: [0; CATEGORIES], steps: 0, least: u64::MAX, refused: 0 });

fn categories(t: &Title) -> [u64; CATEGORIES] {
    // SAFETY: the title's ten budgets, eight aligned bytes each, in its mapped image.
    std::array::from_fn(|i| unsafe { ((t.categories + i * 8) as *const u64).read_volatile() })
}

/// The title's budgets for `s`: its own where none is set.
fn write(s: &State) {
    let l = Locked::take();
    let to = s.fit.budget;
    for (i, own) in s.categories.iter().enumerate() {
        let scaled = if to == 0 { *own } else { ((u128::from(*own) * u128::from(to) / u128::from(s.own)) as u64) & !0xFFFF };
        // SAFETY: as in `categories`; the title's fit reads each whole, before or after.
        unsafe { ((l.0.categories + i * 8) as *mut u64).write_volatile(scaled) };
    }
    if to == 0 {
        LOWERED.store(0, Relaxed);
        OWN.store(0, Relaxed);
        BUDGET_FROM.store(BUDGET_TITLES, Relaxed);
        l.set_budget(s.own);
    } else {
        let pool = (to + LEAD).min(s.own);
        OWN.store(s.own, Relaxed);
        LOWERED.store(pool, Relaxed);
        BUDGET_FROM.store(BUDGET_FITTED, Relaxed);
        // (Down to the use at once, or up; then by every hand-out and release.)
        l.set_budget(pool.max(l.used().saturating_add(0xFFFF) & !0xFFFF).min(l.budget().max(pool)));
    }
}

/// Whether the title's budget is this module's to move: neither asked for nor lowered at the start.
fn ours(asked: u64, lowered: u64, fitted: bool) -> bool {
    asked == 0 && (fitted || lowered == 0)
}

/// Once a title frame (`crate::frame`).
pub(crate) fn tick() {
    if !on() || ARENA[1].load(Relaxed) == 0 {
        return;
    }
    // (Before the lock: the look has one of its own and asks the system.)
    let Some(f) = crate::cardmem::figures() else { return };
    let Ok(mut s) = STATE.try_lock() else { return };
    let fitted = s.fit.budget != 0;
    if !ours(ASKED.load(Relaxed), LOWERED.load(Relaxed), fitted) || (!fitted && f.used <= f.target()) {
        s.fit.run = 0;
        return;
    }
    let (used, budget) = title_use();
    // The title waits for its streaming and is lent for: no moment to take from it.
    let t = title();
    // SAFETY: the title's pause reasons, a byte in its image (`Locked::streaming_pause`).
    if t.pause != 0 && unsafe { (t.pause as *const u8).read_volatile() } & STREAMING_PAUSE != 0 {
        return;
    }
    let refused = REFUSED_FOR_BUDGET.load(Relaxed);
    let sample = Sample {
        own: if fitted { s.own } else { budget },
        used,
        card: f.used,
        target: f.target(),
        room: crate::cardmem::texture_heap_room(),
        refused: refused > s.refused,
    };
    s.refused = refused;
    let Some(was) = s.fit.step(&sample) else { return };
    if !fitted {
        s.own = budget;
        s.categories = categories(t);
    }
    s.steps += 1;
    let now = s.fit.budget;
    if now != 0 {
        s.least = s.least.min(now);
    }
    write(&s);
    let (own, steps) = (s.own, s.steps);
    drop(s);
    let mb = |b: u64| b >> 20;
    let card = format!("the card at {} of {} MB (target {}), {} MB of the pool in use, what fits {}", mb(f.used), mb(f.budget), mb(f.target()), mb(used), mb(fits(&sample)));
    if !fitted {
        tracing::info!("stream budget fitted to the card ({NAME}): the title's own {} MB does not fit, a base is set at {} MB (floor {}); {card}", mb(own), mb(now), mb(AUTO_FLOOR));
    } else if now == 0 {
        tracing::info!("stream budget fitted to the card ({NAME}): {} -> {} MB, the title's own again after {steps} steps; {card}", mb(was), mb(own));
    } else {
        tracing::info!("stream budget fitted to the card ({NAME}): {} -> {} MB, step {steps}; {card}", mb(was), mb(now));
    }
}

/// With the card memory lines, every 5 s (`crate::vramcut::line`); nothing while none was ever set.
pub(crate) fn report() {
    let (now, own, steps, least) = {
        let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        (s.fit.budget, s.own, s.steps, s.least)
    };
    if steps == 0 {
        return;
    }
    let (used, budget) = title_use();
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "  stream budget fitted to the card ({NAME}): now {} of the title's own {} MB (the least {}), {steps} steps; the pool's \
         budget {} MB, {} MB of it in use; hand-outs refused for the budget since the start {}",
        mb(if now == 0 { own } else { now }),
        mb(own),
        mb(least),
        mb(budget),
        mb(used),
        REFUSED_FOR_BUDGET.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;
    /// The title's own budget on a console, and a card's memory besides the pool.
    const OWN_MB: u64 = 3977;

    /// A card of `budget` MB on which `rest` MB is no streaming's, with the title wanting `wants` MB of
    /// pool and shedding or loading `rate` MB a frame towards what its budget allows, for `frames`; the
    /// budgets it had, and the card's use at the end.
    struct Run {
        fit: Fit,
        used: u64,
        moves: Vec<u64>,
    }

    impl Run {
        fn new(used: u64) -> Run {
            Run { fit: Fit::NEW, used, moves: Vec::new() }
        }

        fn go(&mut self, budget: u64, rest: u64, wants: u64, frames: u32) -> u64 {
            let target = budget - budget / 16;
            for _ in 0..frames {
                let allowed = if self.fit.budget == 0 { OWN_MB } else { self.fit.budget / MB };
                let to = wants.min(allowed);
                self.used = if self.used > to { self.used - 2.min(self.used - to) } else { self.used + 2.min(to - self.used) };
                let s = Sample { own: OWN_MB * MB, used: self.used * MB, card: (rest + self.used) * MB, target: target * MB, room: 0, refused: false };
                if self.fit.step(&s).is_some() {
                    self.moves.push(self.fit.budget / MB);
                }
            }
            rest + self.used
        }
    }

    /// The tester's card: 10,888 MB of budget, 7,900 MB besides the streaming, 3,600 MB of it. Must fail:
    /// a budget that never moves (the card stays past its budget), one that goes under the floor, or one
    /// that comes and goes at the target.
    #[test]
    fn a_12_gb_card_past_its_budget_comes_under_it_and_stays() {
        let mut r = Run::new(3600);
        assert_eq!(r.go(10_888, 7_900, 3_600, OVER - 1), 11_500);
        assert!(r.moves.is_empty());
        let card = r.go(10_888, 7_900, 3_600, 3_000);
        assert!(card <= 10_888 && card > 10_100, "{card}");
        assert!(r.moves.windows(2).all(|m| m[0] - m[1] == ELASTIC_STEP / MB), "{:?}", r.moves);
        assert!(r.moves.iter().all(|&m| m >= AUTO_FLOOR / MB));
        let settled = r.moves.len();
        r.go(10_888, 7_900, 3_600, 50_000);
        assert_eq!(r.moves.len(), settled, "it moved on at rest: {:?}", &r.moves[settled..]);
        // The rest of the card is given back (the upscaler off): the title's own budget again, slowly.
        r.go(10_888, 5_000, 3_600, BACK - 1);
        assert_eq!(r.moves.len(), settled);
        r.go(10_888, 5_000, 3_600, 3_000);
        assert_eq!((r.fit.budget, r.used), (0, 3_600));
    }

    /// However far past, the floor holds.
    #[test]
    fn the_floor_holds_on_a_card_nothing_fits_on() {
        let mut r = Run::new(3900);
        r.go(8_000, 8_000, 3_900, 50_000);
        assert_eq!(r.fit.budget, AUTO_FLOOR);
        assert_eq!(r.moves.iter().min(), Some(&(AUTO_FLOOR / MB)));
    }

    /// 16 GB natively: 14,656 MB of budget, 12.5 GB in use, 13.1 GB with Ray Reconstruction: nothing. A
    /// peak past the target is met by a few steps, and they are given back.
    #[test]
    fn a_16_gb_card_with_room_is_left_alone_and_a_peak_is_given_back() {
        for rest in [9_000, 9_600] {
            let mut r = Run::new(3500);
            r.go(14_656, rest, 3_500, 100_000);
            assert!(r.moves.is_empty() && r.used == 3_500);
        }
        let mut r = Run::new(3500);
        let card = r.go(14_656, 10_600, 3_500, 2_000);
        assert!(!r.moves.is_empty() && card <= 14_656, "{card}");
        assert!(r.moves.iter().all(|&m| m > 3_000), "{:?}", r.moves);
        r.go(14_656, 9_600, 3_500, 10_000);
        assert_eq!((r.fit.budget, r.used), (0, 3_500));
    }

    /// An 8 GB card's budget is the third set at the start, as before, and so is one the launch asked for.
    #[test]
    fn a_small_cards_and_an_asked_budget_are_not_touched() {
        let third = auto_stream_budget(0, 7 << 30, 8 << 30, AUTO_FLOOR);
        assert_eq!(third, AUTO_FLOOR);
        assert!(!ours(0, third, false));
        assert!(!ours(2_500 * MB, 0, false) && !ours(2_500 * MB, 2_500 * MB, false));
        // 12 and 16 GB: nothing is set at the start, so it is this one's; its own lowering stays its own.
        for card in [12 << 30, 16 << 30] {
            assert_eq!(auto_stream_budget(0, card, card, AUTO_FLOOR), 0);
        }
        assert!(ours(0, 0, false) && ours(0, 2_600 * MB, true));
    }

    /// A title that does not shed is not run ahead of: a step a [`FOLLOW`].
    #[test]
    fn a_step_waits_for_the_title_to_follow() {
        let s = Sample { own: OWN_MB * MB, used: 3_600 * MB, card: 11_500 * MB, target: 10_200 * MB, room: 0, refused: false };
        let mut f = Fit::NEW;
        let frames = |f: &mut Fit, n: u32| (0..n).filter(|_| f.step(&s).is_some()).count() as u32;
        assert_eq!(frames(&mut f, OVER), 1);
        // The first ones are within the lead...
        while s.used <= f.budget + LEAD {
            assert_eq!(frames(&mut f, DOWN), 1);
        }
        // ...then the title is waited for.
        assert_eq!(frames(&mut f, FOLLOW * 3), 3);
        // The free space of the texture heaps is room: what fits is more by it.
        assert_eq!(fits(&Sample { room: 100 * MB, ..s }), fits(&s) + 100 * MB);
    }

    /// A new scene refused with room on the card is given a step a frame, up to the room kept; without
    /// room, and without a refusal, nothing goes up at once.
    #[test]
    fn a_refusal_with_room_on_the_card_is_answered_at_once() {
        let s = Sample { own: OWN_MB * MB, used: 2_600 * MB, card: 9_800 * MB, target: 10_200 * MB, room: 0, refused: true };
        let set = Fit { budget: 2_592 * MB, run: 0, since: 0 };
        let after = |s: Sample| {
            let mut f = set;
            for _ in 0..50 {
                f.step(&s);
            }
            f.budget
        };
        // What fits is 3,000 MB; a step up is made while it and the room are under that.
        let up = after(s);
        assert!(up > 3_000 * MB - ROOM && up <= 3_000 * MB - ROOM + ELASTIC_STEP, "{}", up / MB);
        assert_eq!(after(Sample { refused: false, ..s }), set.budget);
        assert_eq!(after(Sample { card: s.target, ..s }), set.budget);
    }

    /// The title's own memory: scaled categories, the pool's budget a lead above and never under the use,
    /// and every budget as it was at the end.
    #[test]
    fn the_titles_budgets_are_scaled_and_come_back_as_they_were() {
        let _serial = super::super::tests::title_of_statics(3_600 * MB, OWN_MB * MB);
        let t = title();
        let was = categories(t);
        let own: [u64; CATEGORIES] = std::array::from_fn(|i| (i as u64 * 100 + 1) * MB);
        let put = |to: [u64; CATEGORIES]| {
            for (i, v) in to.into_iter().enumerate() {
                // SAFETY: the test title's ten budgets.
                unsafe { ((t.categories + i * 8) as *mut u64).write_volatile(v) };
            }
        };
        put(own);
        let mut s = State { fit: Fit { budget: 3_200 * MB, ..Fit::NEW }, own: OWN_MB * MB, categories: own, steps: 1, least: 0, refused: 0 };
        write(&s);
        assert!(categories(t).iter().zip(own).all(|(now, own)| *now < own && *now % 0x1_0000 == 0 && *now > own * 3 / 4 - 0x1_0000));
        assert_eq!(LOWERED.load(Relaxed), 3_200 * MB + LEAD);
        assert_eq!(title_use().1, 3_600 * MB, "never under the use");
        s.fit.budget = 0;
        write(&s);
        assert_eq!((categories(t), title_use().1), (own, OWN_MB * MB));
        assert_eq!((LOWERED.load(Relaxed), OWN.load(Relaxed), BUDGET_FROM.load(Relaxed)), (0, 0, BUDGET_TITLES));
        put(was);
    }
}
