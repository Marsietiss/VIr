//! `LARP_EMPTY_FLIGHT_SKIP` (off): the index of what flights in the air may write ([`Line`]'s
//! `written` and `by_copy`, and their published copy [`IN_AIR`]) is left as it is when a flight
//! that writes nothing is pushed or landed. A run sends about 57 flights a frame and lands about
//! 35 times, and each of those sorts and joins both lists again and publishes them under the
//! lock every constant view asks.
//!
//! Exact. The index is a function of the set of non-empty ranges of the flights pushed and not
//! landed: [`join_ranges`] and [`join_copy_ranges`] drop ranges of no bytes and return the one
//! sorted list of joined pieces that set has, whatever the order and the grouping it was given
//! in. A flight with no range of at least one byte leaves the set, so the index, unchanged. The
//! flight itself is pushed and landed all the same, and the count of host lists in the air is
//! not part of this. (A flight pushed past the index, `Host::track_graphics`, has no range. The
//! relay is the one thread that lands.) The switch may change at any time, so `alt` is exact too.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::{Closed, Declared, closed_in_line, join_copy_ranges, join_ranges};
use crate::barriers::Port;

pub(super) const NAME: &str = "LARP_EMPTY_FLIGHT_SKIP";

type Written = Vec<(usize, usize)>;
type ByCopy = Vec<(usize, usize, usize)>;

/// Whether empty flights skip the rebuild now; `None` with the switch off: nothing is skipped,
/// timed or counted. `alt`: off and on in turn, counted in both.
pub(super) fn skip() -> Option<bool> {
    static ON: OnceLock<Port> = OnceLock::new();
    let on = crate::barriers::port_switch(NAME, &ON);
    (on || ON.get() == Some(&Port::Alt)).then_some(on)
}

/// What a flight may write of title memory: (owner, address, end), the owner a `Shadow`'s
/// pointer, `0` for texture read-backs.
pub(super) fn ranges_of<'a>(
    back: &'a [Declared],
    backs: &'a [(usize, usize)],
    closed: &'a [Closed],
) -> impl Iterator<Item = (usize, usize, usize)> + Clone + 'a {
    back.iter()
        .flat_map(|(shadow, ranges)| {
            let owner = std::sync::Arc::as_ptr(shadow) as usize;
            ranges.iter().map(move |&(a, b)| (owner, a, b))
        })
        .chain(backs.iter().map(|&(a, b)| (0, a, b)))
        .chain(closed_in_line(closed))
}

/// Whether any of `ranges` has a byte.
pub(super) fn writes(mut ranges: impl Iterator<Item = (usize, usize, usize)>) -> bool {
    ranges.any(|(_, a, b)| a < b)
}

/// The index with a pushed flight's `ranges`, published.
pub(super) fn pushed(
    skip: Option<bool>,
    written: &mut Written,
    by_copy: &mut ByCopy,
    ranges: impl Iterator<Item = (usize, usize, usize)> + Clone,
    publish: impl FnOnce(&[(usize, usize)], &[(usize, usize, usize)]),
) {
    let rebuild = |written: &mut Written, by_copy: &mut ByCopy| {
        join_ranges(written, ranges.clone().map(|(_, a, b)| (a, b)));
        join_copy_ranges(by_copy, ranges.clone());
        publish(written, by_copy);
    };
    let Some(skipping) = skip else { return rebuild(written, by_copy) };
    let empty = !writes(ranges.clone());
    PUSH.one(1, u64::from(empty), skipping && empty, empty, || rebuild(written, by_copy));
}

/// The index of the flights still in the air, whose ranges are `left`, published, after a landing
/// of `flights` flights, `empty` of them with no range.
pub(super) fn landed(
    skip: Option<bool>,
    (flights, empty): (u64, u64),
    written: &mut Written,
    by_copy: &mut ByCopy,
    left: impl Iterator<Item = (usize, usize, usize)> + Clone,
    publish: impl FnOnce(&[(usize, usize)], &[(usize, usize, usize)]),
) {
    let rebuild = || {
        written.clear();
        by_copy.clear();
        join_ranges(written, left.clone().map(|(_, a, b)| (a, b)));
        join_copy_ranges(by_copy, left.clone());
        publish(written, by_copy);
    };
    let Some(skipping) = skip else { return rebuild() };
    let nothing = flights == empty;
    LAND.one(flights, empty, skipping && nothing, nothing, rebuild);
}

/// Counts of one side since the last line.
struct Side {
    flights: AtomicU64,
    empty: AtomicU64,
    rebuilt: AtomicU64,
    skipped: AtomicU64,
    /// The rebuilds' time, and the part of it that changed nothing.
    ns: AtomicU64,
    idle_ns: AtomicU64,
}

static PUSH: Side = Side::new();
static LAND: Side = Side::new();

impl Side {
    const fn new() -> Self {
        Self {
            flights: AtomicU64::new(0),
            empty: AtomicU64::new(0),
            rebuilt: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            idle_ns: AtomicU64::new(0),
        }
    }

    fn one(&self, flights: u64, empty: u64, skip: bool, idle: bool, rebuild: impl FnOnce()) {
        self.flights.fetch_add(flights, Relaxed);
        self.empty.fetch_add(empty, Relaxed);
        if skip {
            self.skipped.fetch_add(1, Relaxed);
            return;
        }
        let began = Instant::now();
        rebuild();
        let ns = began.elapsed().as_nanos() as u64;
        self.rebuilt.fetch_add(1, Relaxed);
        self.ns.fetch_add(ns, Relaxed);
        if idle {
            self.idle_ns.fetch_add(ns, Relaxed);
        }
    }

    fn take(&self) -> [u64; 6] {
        [&self.flights, &self.empty, &self.rebuilt, &self.skipped, &self.ns, &self.idle_ns].map(|c| c.swap(0, Relaxed))
    }
}

/// Once a second, with the switch on or `alt`: what the last `seconds` pushed, landed, rebuilt
/// and skipped, per second.
pub(super) fn line(seconds: f64) {
    let Some(on) = skip() else { return };
    if seconds <= 0.0 {
        return;
    }
    let side = |s: &Side| {
        let [flights, empty, rebuilt, skipped, ns, idle] = s.take().map(|v| v as f64 / seconds);
        format!(
            "{flights:.0} flights, {empty:.0} with nothing to write; index rebuilds {rebuilt:.0} in {:.3} ms ({:.3} ms of it \
             changed nothing), {skipped:.0} skipped",
            ns / 1e6,
            idle / 1e6
        )
    };
    tracing::info!(
        "empty flights ({NAME}, now {}), a second: pushed {}; landed {}",
        if on { "on" } else { "off" },
        side(&PUSH),
        side(&LAND)
    );
}

#[cfg(test)]
mod tests {
    use super::super::{touches, touches_other};
    use super::*;

    type Flight = Vec<(usize, usize, usize)>;

    /// The line's index and its published copy, kept one way.
    #[derive(Default, PartialEq, Debug)]
    struct Index {
        written: Written,
        by_copy: ByCopy,
        air: (Written, ByCopy),
    }

    impl Index {
        fn push(&mut self, skip: Option<bool>, flight: &Flight) {
            let air = &mut self.air;
            pushed(skip, &mut self.written, &mut self.by_copy, flight.iter().copied(), |w, c| *air = (w.to_vec(), c.to_vec()));
        }

        fn land(&mut self, skip: Option<bool>, gone: &[Flight], left: &[Flight]) {
            let empty = gone.iter().filter(|f| !writes(f.iter().copied())).count() as u64;
            let left = left.iter().flat_map(|f| f.iter().copied());
            let air = &mut self.air;
            landed(skip, (gone.len() as u64, empty), &mut self.written, &mut self.by_copy, left, |w, c| {
                *air = (w.to_vec(), c.to_vec());
            });
        }
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as usize % n
        }

        /// Half the flights have no range or only ranges of no bytes (an end at or before the start).
        fn flight(&mut self) -> Flight {
            let real = self.below(2) == 0;
            (0..self.below(5))
                .map(|_| {
                    let (owner, a) = (self.below(4), 20 + self.below(60));
                    let b = if real && self.below(4) > 0 { a + 1 + self.below(12) } else { a - self.below(3) };
                    (owner, a, b)
                })
                .collect()
        }
    }

    /// Every question the readers of the index ask, off against on against the flights themselves.
    fn check(off: &Index, on: &Index, flying: &[Flight], at: &str) {
        assert_eq!(off, on, "{at}");
        assert_eq!((&on.written, &on.by_copy), (&on.air.0, &on.air.1), "{at}: published");
        let all: Vec<_> = flying.iter().flatten().copied().filter(|&(_, a, b)| a < b).collect();
        for from in (14..96).step_by(3) {
            for to in [from, from + 1, from + 2, from + 9, from + 40] {
                let hit = |&&(_, a, b): &&(usize, usize, usize)| from < to && a < to && from < b;
                let any = all.iter().any(|r| hit(&r));
                for i in [off, on] {
                    assert_eq!(touches(&i.air.0, from, to), any, "{at}: {from}..{to}");
                    for copy in 0..4 {
                        let other = all.iter().filter(hit).any(|r| r.0 != copy);
                        assert_eq!(touches_other(&i.written, &i.by_copy, copy, from, to), other, "{at}: {copy} {from}..{to}");
                        // `flights_write_only`'s question.
                        let only = i.air.1.iter().filter(|&&(_, a, b)| a < to && from < b).all(|r| r.0 == copy);
                        if from < to {
                            assert_eq!(only, !other, "{at}: only {copy} {from}..{to}");
                        }
                    }
                }
            }
        }
    }

    /// The off path is today's: the joins of every push, and of what is left at every landing.
    #[test]
    fn empty_flight_skip_gives_the_same_index_and_answers() {
        let (mut skippable, mut kept) = (0, 0);
        for seed in 1..=60u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            // Off, on, measured off (`alt`'s off phase) and `alt` changing at any step.
            let (mut off, mut on, mut timed, mut alt) = (Index::default(), Index::default(), Index::default(), Index::default());
            let mut flying: Vec<Flight> = Vec::new();
            for step in 0..80 {
                let phase = Some(rng.below(2) == 0);
                if flying.is_empty() || rng.below(5) < 3 {
                    let flight = rng.flight();
                    if writes(flight.iter().copied()) { kept += 1 } else { skippable += 1 }
                    off.push(None, &flight);
                    on.push(Some(true), &flight);
                    timed.push(Some(false), &flight);
                    alt.push(phase, &flight);
                    flying.push(flight);
                } else {
                    let n = 1 + rng.below(flying.len().min(4));
                    let gone: Vec<Flight> = flying.drain(..n).collect();
                    off.land(None, &gone, &flying);
                    on.land(Some(true), &gone, &flying);
                    timed.land(Some(false), &gone, &flying);
                    alt.land(phase, &gone, &flying);
                }
                let at = format!("seed {seed} step {step}");
                check(&off, &on, &flying, &at);
                assert_eq!(off, timed, "{at}: measured off");
                assert_eq!(off, alt, "{at}: alt");
            }
        }
        assert!(skippable > 500 && kept > 500, "{skippable} {kept}");
    }

    /// Must fail with a skip that asks too little: it publishes for a flight that writes one byte,
    /// and for a landing one of whose flights wrote; it does not for those that wrote nothing.
    #[test]
    fn empty_flight_skip_publishes_only_when_the_index_can_change() {
        let published = |skip, flight: &[(usize, usize, usize)]| {
            let mut n = 0;
            pushed(skip, &mut Vec::new(), &mut Vec::new(), flight.iter().copied(), |_, _| n += 1);
            n
        };
        for (skip, empty) in [(None, 1), (Some(false), 1), (Some(true), 0)] {
            assert_eq!(published(skip, &[]), empty);
            assert_eq!(published(skip, &[(1, 8, 8), (0, 9, 4)]), empty);
            assert_eq!(published(skip, &[(1, 8, 8), (0, 8, 9)]), 1);
            for (counts, expect) in [((2, 2), empty), ((2, 1), 1), ((0, 0), empty)] {
                let mut n = 0;
                landed(skip, counts, &mut Vec::new(), &mut Vec::new(), std::iter::empty(), |_, _| n += 1);
                assert_eq!(n, expect, "{skip:?} {counts:?}");
            }
        }
    }
}
