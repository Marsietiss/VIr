//! OWN-LEADS-1 (A): `LARP_PIPELINE_PACE`, the pipeline queue's cutoff for frame pacing
//! (launch, read once).
//!
//! Why: [`super::Queue::pop`] takes the asked-for pipelines first, then compute, the first set,
//! later compute, graphics. When the required ones (those a gate waits for: the menu hold and
//! the render phases with `LARP_WARM_FIRST` acting, the first set; in play, those a draw or
//! dispatch asks for) run out of the queue while the last of them are still being made, the
//! free workers fill with speculative work (pipelines nothing waits for yet). By the time the
//! hold flips, or a draw asks for a new one, those compiles are inside the driver beside the
//! title and on its CPU.
//!
//! What it does with a cap (`1`, `on` or a number):
//! - **cutoff**: no speculative pipeline starts while a required one is being made by a
//!   worker (the last required ones finish with nothing speculative beside them);
//! - **limited rate**: then at most `N` speculative pipelines are made at once (`1`/`on`: 2);
//! - **memory**: while the PC's memory is under the memory class's low mark
//!   (`crate::cpuhelp::ram_low`, the mark `LARP_STREAM_MEM` paging relief holds too) no
//!   speculative one starts; required ones always do;
//! - optional `LARP_PIPELINE_PACE_RESERVE=1`: in play, worker 0 takes only asked-for ones.
//!
//! Required work is never held: an asked-for pipeline is taken first by any worker (as
//! before), and one no worker took is still made on the asking thread (`wait_for` -> `claim`
//! -> `make_here`, unchanged). Never skips a draw or a dispatch: only the order and the number
//! of compiles at once change, never what is made (every queued pipeline is still made, later).
//!
//! The limit, labelled: a free worker cannot take over or stop a compile already inside the
//! driver. `ID3D12Device::CreateGraphicsPipelineState` / `CreatePipelineState` compile on the
//! calling thread and take no cancel argument (the D3D12 API has none; `worker_count`'s note:
//! the driver's compiler runs on the worker's thread). **I_Lim** (the API and driver we use; a
//! compile in a process of ours we could kill, or a driver-side cancel, could), not H_Lim. That
//! is why the cutoff acts before a speculative compile starts, not after; a request for a
//! pipeline a worker is already making waits for that compile (counted: `asked while making`).
//!
//! Values: unset, empty, `0`, `off`: off (the old order; only the counters below). `count`: the
//! same as off (kept for the A arm's launch line). `1`, `on`: N = 2. A number `n`: N = n (1..32).
//!
//! Log line (always on, every 5 s when anything was asked or refused), target
//! `larp_gpu::pipeline_pace`: `pipeline pace (LARP_PIPELINE_PACE=..): requested started ...`.
//! Read `wait to start` (asked -> a worker took it) and `wait to made` (asked -> made), compared
//! between a run with the switch off and one with it on at the same spot.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// What `LARP_PIPELINE_PACE` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Count,
    Cap(usize),
}

/// Speculative pipelines made at once with `1` / `on`.
pub(super) const DEFAULT_CAP: usize = 2;

pub(super) fn parse(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "no" | "false") => Mode::Off,
        Some("count") => Mode::Count,
        Some("1" | "on" | "yes" | "true") => Mode::Cap(DEFAULT_CAP),
        Some(n) => match n.parse::<usize>() {
            Ok(n) => Mode::Cap(n.clamp(1, 32)),
            Err(_) => {
                tracing::warn!(value = n, "LARP_PIPELINE_PACE: not a value it knows (count, 1, on or a number); off");
                Mode::Off
            }
        },
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse(std::env::var("LARP_PIPELINE_PACE").ok().as_deref());
        if let Mode::Cap(n) = m {
            tracing::info!(
                target: "larp_gpu::pipeline_pace",
                cap = n,
                reserve_worker0 = reserve(),
                "pipeline pace (LARP_PIPELINE_PACE): on: no speculative pipeline starts while a required one is made, \
                 then at most {n} at once, none under the memory low mark"
            );
        }
        m
    })
}

/// `LARP_PIPELINE_PACE_RESERVE=1` (only with a cap): in play worker 0 takes asked-for ones only.
pub(super) fn reserve() -> bool {
    static R: OnceLock<bool> = OnceLock::new();
    *R.get_or_init(|| {
        matches!(
            std::env::var("LARP_PIPELINE_PACE_RESERVE").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "on" | "yes" | "true")
        )
    })
}

/// Whether the queue order changes (a cap): off and `count` keep [`super::Queue::pop_old`].
#[inline]
pub(super) fn capping() -> bool {
    matches!(mode(), Mode::Cap(_))
}

/// The queue's lanes, in [`super::Queue::pop_old`]'s order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Requested,
    Compute,
    First,
    LaterCompute,
    Graphics,
}

/// What a worker makes now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    None,
    Required,
    Speculative,
}

/// What the queue sees when a worker pops: pure data, so the rule is tested without workers.
#[derive(Clone, Copy, Debug)]
pub(super) struct View {
    pub mode: Mode,
    /// A gate waits on the queue: the title's render phases are not built yet (boot, the
    /// menu hold, the phases' build).
    pub gate: bool,
    pub holding: bool,
    /// `LARP_WARM_FIRST` acts: the gate waits for the first set only (its lanes).
    pub first_set: bool,
    /// In play: past the hold, the render phases built.
    pub in_play: bool,
    pub ram_low: bool,
    pub reserve: bool,
}

impl View {
    pub(super) fn now(first_set: bool) -> View {
        let gate = !super::PHASES_DONE.load(Relaxed);
        let holding = super::holding_input();
        View {
            holding,
            mode: mode(),
            gate,
            first_set,
            in_play: !gate && !holding,
            ram_low: crate::cpuhelp::ram_low(),
            reserve: reserve(),
        }
    }

    /// Whether a pipeline of `lane` is speculative now: nothing waits for it. Asked-for ones
    /// never; under a gate, those it does not wait for (with the first set acting, the lanes
    /// after the first set; else none, the gate waits for all); past the gates, all not asked.
    pub(super) fn speculative(&self, lane: Lane) -> bool {
        match lane {
            Lane::Requested => false,
            _ if !self.gate => true,
            Lane::LaterCompute | Lane::Graphics => self.first_set,
            Lane::Compute | Lane::First => false,
        }
    }
}

/// Why a worker took no speculative pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refuse {
    /// A required pipeline is being made (the cutoff).
    Cutoff = 0,
    /// `N` or more speculative in flight.
    Cap = 1,
    /// The PC's memory is under the low mark.
    Memory = 2,
    /// Worker 0, kept for requests in play (`LARP_PIPELINE_PACE_RESERVE`).
    Reserved = 3,
}

/// Whether worker `worker` may start a speculative pipeline.
pub(super) fn admit(v: View, worker: usize, required_in_flight: usize, speculative_in_flight: usize) -> Result<(), Refuse> {
    let Mode::Cap(cap) = v.mode else {
        return Ok(());
    };
    if v.reserve && v.in_play && worker == 0 {
        return Err(Refuse::Reserved);
    }
    // Keep the three-second empty-queue interval clear through input release.
    if v.holding || required_in_flight > 0 {
        return Err(Refuse::Cutoff);
    }
    if v.ram_low {
        return Err(Refuse::Memory);
    }
    if speculative_in_flight >= cap {
        return Err(Refuse::Cap);
    }
    Ok(())
}

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

/// Nanoseconds since the first look (never 0: 0 marks "not asked").
pub(super) fn now_ns() -> u64 {
    u64::try_from(epoch().elapsed().as_nanos()).unwrap_or(u64::MAX).max(1)
}

// Counters (since the last line), always on.
static REQ_STARTED: AtomicU64 = AtomicU64::new(0);
static REQ_START_NS: AtomicU64 = AtomicU64::new(0);
static REQ_START_MAX_NS: AtomicU64 = AtomicU64::new(0);
static REQ_MADE: AtomicU64 = AtomicU64::new(0);
static REQ_MADE_NS: AtomicU64 = AtomicU64::new(0);
static REQ_MADE_MAX_NS: AtomicU64 = AtomicU64::new(0);
static ASKED_WHILE_MAKING: AtomicU64 = AtomicU64::new(0);
static SPEC_STARTED: AtomicU64 = AtomicU64::new(0);
static REFUSED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SPEC_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static LAST_LINE_NS: AtomicU64 = AtomicU64::new(0);

/// A request for a pipeline a worker is making already (it waits for that compile).
pub(super) fn asked_while_making() {
    ASKED_WHILE_MAKING.fetch_add(1, Relaxed);
}

/// A worker took a pipeline asked for at `asked_ns`.
pub(super) fn requested_started(asked_ns: u64) {
    if asked_ns == 0 {
        return;
    }
    let w = now_ns().saturating_sub(asked_ns);
    REQ_STARTED.fetch_add(1, Relaxed);
    REQ_START_NS.fetch_add(w, Relaxed);
    REQ_START_MAX_NS.fetch_max(w, Relaxed);
}

/// A pipeline asked for at `asked_ns` is made.
pub(super) fn requested_made(asked_ns: u64) {
    if asked_ns == 0 {
        return;
    }
    let w = now_ns().saturating_sub(asked_ns);
    REQ_MADE.fetch_add(1, Relaxed);
    REQ_MADE_NS.fetch_add(w, Relaxed);
    REQ_MADE_MAX_NS.fetch_max(w, Relaxed);
}

/// A speculative pipeline was started (`in_flight` now such).
pub(super) fn speculative_started(in_flight: usize) {
    SPEC_IN_FLIGHT.store(in_flight as u64, Relaxed);
    SPEC_STARTED.fetch_add(1, Relaxed);
}

pub(super) fn speculative_done(in_flight: usize) {
    SPEC_IN_FLIGHT.store(in_flight as u64, Relaxed);
}

pub(super) fn refused(why: Refuse) {
    REFUSED[why as usize].fetch_add(1, Relaxed);
}

/// The line, at most every 5 s, when there is something to say.
pub(super) fn report_maybe() {
    let now = now_ns();
    let last = LAST_LINE_NS.load(Relaxed);
    if now.saturating_sub(last) < 5_000_000_000 || LAST_LINE_NS.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let (rs, rs_ns, rs_max) = (take(&REQ_STARTED), take(&REQ_START_NS), take(&REQ_START_MAX_NS));
    let (rm, rm_ns, rm_max) = (take(&REQ_MADE), take(&REQ_MADE_NS), take(&REQ_MADE_MAX_NS));
    let awm = take(&ASKED_WHILE_MAKING);
    let spec = take(&SPEC_STARTED);
    let refused = [take(&REFUSED[0]), take(&REFUSED[1]), take(&REFUSED[2]), take(&REFUSED[3])];
    if rs + rm + awm + refused.iter().sum::<u64>() == 0 {
        return;
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let mean = |ns: u64, n: u64| if n == 0 { 0.0 } else { ms(ns) / n as f64 };
    let v = View::now(false);
    tracing::info!(
        target: "larp_gpu::pipeline_pace",
        "pipeline pace (LARP_PIPELINE_PACE={:?}, in play {}): requested started {rs} (wait to start mean {:.1} ms, max {:.1}), \
         made {rm} (wait to made mean {:.1} ms, max {:.1}), asked while making {awm}; speculative started {spec}, \
         refused cutoff {} cap {} memory {} reserved {}, speculative in flight {}",
        v.mode,
        v.in_play,
        mean(rs_ns, rs),
        ms(rs_max),
        mean(rm_ns, rm),
        ms(rm_max),
        refused[0],
        refused[1],
        refused[2],
        refused[3],
        SPEC_IN_FLIGHT.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(mode: Mode, gate: bool, first_set: bool) -> View {
        View { mode, gate, holding: false, first_set, in_play: !gate, ram_low: false, reserve: false }
    }

    #[test]
    fn values() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("off")), Mode::Off);
        assert_eq!(parse(Some("count")), Mode::Count);
        assert_eq!(parse(Some("1")), Mode::Cap(DEFAULT_CAP));
        assert_eq!(parse(Some(" on ")), Mode::Cap(DEFAULT_CAP));
        assert_eq!(parse(Some("4")), Mode::Cap(4));
        assert_eq!(parse(Some("99")), Mode::Cap(32));
        assert_eq!(parse(Some("x")), Mode::Off);
    }

    #[test]
    fn what_is_speculative() {
        // a gate waiting for every pipeline: nothing is speculative
        let all = view(Mode::Cap(2), true, false);
        for l in [Lane::Requested, Lane::Compute, Lane::First, Lane::LaterCompute, Lane::Graphics] {
            assert!(!all.speculative(l));
        }
        // the first set acting: the lanes after it are
        let first = view(Mode::Cap(2), true, true);
        assert!(!first.speculative(Lane::Compute) && !first.speculative(Lane::First));
        assert!(first.speculative(Lane::LaterCompute) && first.speculative(Lane::Graphics));
        // in play: all but the asked-for
        let play = view(Mode::Cap(2), false, true);
        assert!(!play.speculative(Lane::Requested));
        assert!(play.speculative(Lane::Compute) && play.speculative(Lane::First));
    }

    #[test]
    fn admit_cutoff_cap_memory_reserve() {
        let cap = view(Mode::Cap(2), false, true);
        // off and count: always (the old order)
        for m in [Mode::Off, Mode::Count] {
            assert_eq!(admit(View { ram_low: true, reserve: true, ..view(m, false, true) }, 0, 9, 99), Ok(()));
        }
        assert_eq!(admit(View { holding: true, ..view(Mode::Cap(2), true, true) }, 1, 0, 0), Err(Refuse::Cutoff));
        assert_eq!(admit(cap, 1, 1, 0), Err(Refuse::Cutoff));
        assert_eq!(admit(cap, 1, 0, 0), Ok(()));
        assert_eq!(admit(cap, 1, 0, 1), Ok(()));
        assert_eq!(admit(cap, 1, 0, 2), Err(Refuse::Cap));
        assert_eq!(admit(View { ram_low: true, ..cap }, 1, 0, 0), Err(Refuse::Memory));
        // the reserved worker only with its sub-switch, only in play
        assert_eq!(admit(cap, 0, 0, 0), Ok(()));
        assert_eq!(admit(View { reserve: true, ..cap }, 0, 0, 0), Err(Refuse::Reserved));
        assert_eq!(admit(View { reserve: true, ..view(Mode::Cap(2), true, true) }, 0, 0, 0), Ok(()));
    }
}
