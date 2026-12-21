//! Loom's rules (LOOM-PORT-1). Each test names the ordering it protects and
//! fails if the rule that keeps it were wrong (a planted wrong rule makes the
//! assertion flip). The core ([`ListState`]) runs with a recorder that keeps
//! what would have gone to the host list.

use super::super::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT, LAYOUT_COPY_DEST, LAYOUT_RENDER_TARGET,
    SYNC_EXECUTE_INDIRECT, WHOLE,
};
use super::*;

const PIXEL: u32 = 0x10;
const ACCESS_RENDER_TARGET: u32 = 0x8;

fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], resource: usize) -> Texture {
    Texture { sync, access, layout, resource: resource as *mut _, sub: WHOLE, flags: 0 }
}

fn g(sync: [u32; 2], access: [u32; 2]) -> Global {
    Global { sync, access }
}

fn buf(sync: [u32; 2], access: [u32; 2], resource: usize) -> Buffer {
    Buffer { sync, access, resource: resource as *mut _, offset: 0, size: 64 }
}

/// What a sequence recorded: each host `Barrier` call's globals, buffer syncs and texture syncs.
#[derive(Default, Debug)]
struct Log {
    calls: Vec<(Vec<Global>, Vec<[u32; 2]>, Vec<[u32; 2]>)>,
}

impl Log {
    fn rec(&mut self) -> impl FnMut(&[Global], &[Buffer], &[Texture]) + '_ {
        move |gl, b, t| self.calls.push((gl.to_vec(), b.iter().map(|b| b.sync).collect(), t.iter().map(|t| t.sync).collect()))
    }
}

const CHAIN: Switches = Switches { chain: true, chain_tex: false, coalesce: false, sync_after: false };
const CHAIN_TEX: Switches = Switches { chain: false, chain_tex: true, coalesce: false, sync_after: false };
const AFTER: Switches = Switches { chain: false, chain_tex: false, coalesce: false, sync_after: true };
const COALESCE: Switches = Switches { chain: false, chain_tex: false, coalesce: true, sync_after: false };

/// A title call through the core, recorded at once when Loom does not buffer it.
fn call(s: &ListState, sw: Switches, kept: &mut [Global], textures: &mut [Texture], log: &mut Log) -> bool {
    let buffered = s.title(sw, kept, &mut [], textures, false, &mut log.rec());
    if !buffered {
        log.rec()(&*kept, &[], &*textures);
    }
    buffered
}

/// The all-work start of a chain: ALL > ALL, any access.
fn start() -> Global {
    g([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON])
}

/// The three switches on by default since 2026-12-13 (user decision).
const DEFAULT_ON: [&str; 3] = ["LARP_COMPUTE_CHAIN", "LARP_COMPUTE_CHAIN_TEX", "LARP_SYNC_AFTER_COMPUTE"];

/// Sets this thread's value of each of [`DEFAULT_ON`] and of `LARP_BARRIER_COALESCE`.
fn set_all(value: Option<&str>, coalesce: Option<&str>) {
    for name in DEFAULT_ON {
        larp_core::switch::set_override(name, value);
    }
    larp_core::switch::set_override("LARP_BARRIER_COALESCE", coalesce);
}

/// Off (every switch `0`, the default before 2026-12-13): nothing is
/// narrowed or buffered, the caller records the call as before. Fails if
/// Loom acted with every switch off.
#[test]
fn off_changes_nothing() {
    set_all(Some("0"), None);
    assert!(!on(), "every LOOM switch at 0: Loom must be off");
    assert_eq!(switches(), Switches::default(), "0 reads as the old default");
    set_all(None, None);
    let s = ListState::default();
    let mut log = Log::default();
    let mut k = [start()];
    assert!(!call(&s, Switches::default(), &mut k, &mut [], &mut log));
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    assert!(!call(&s, Switches::default(), &mut k, &mut [], &mut log));
    assert_eq!(k[0].sync, [SYNC_ALL_SHADING, SYNC_ALL_SHADING]);
    assert_eq!(log.calls.len(), 2);
}

/// Inside a chain only compute ran since the start: a later broad SyncBefore
/// is narrowed to compute.
#[test]
fn a_chain_narrows_the_next_call() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN, &mut [start()], &mut [], &mut log);
    s.dispatch(CHAIN, false, &mut log.rec());
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync, [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]);
}

/// A draw between the chain's start and the call: the draw's pixel work is
/// not compute, so the call's SyncBefore must keep its graphics stages.
/// Fails if `work` did not end the chain.
#[test]
fn a_draw_between_start_and_call_keeps_the_call_whole() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN, &mut [start()], &mut [], &mut log);
    s.work(&mut log.rec()); // the draw
    let mut k = [g([SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_ALL_SHADING, "the draw's pixel writes must still be waited for");
}

/// A copy between (a title copy, or a wait of the layer's own around one:
/// both go through `work`): the copy's writes are not compute.
#[test]
fn a_copy_between_start_and_call_keeps_the_call_whole() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN, &mut [start()], &mut [], &mut log);
    s.dispatch(CHAIN, false, &mut log.rec());
    s.work(&mut log.rec()); // the copy (or `barriers::wait`)
    s.dispatch(CHAIN, false, &mut log.rec());
    let mut k = [g([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_ALL, "the copy's writes must still be waited for");
}

/// A texture in a render-target layout: its writes are not compute's; the
/// entry is not narrowed, and the chain ends (a later call keeps its stages).
/// Fails if a target layout counted as a compute layout.
#[test]
fn a_render_target_texture_is_not_narrowed_and_ends_the_chain() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN_TEX, &mut [start()], &mut [], &mut log);
    let mut t = [tex(
        [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
        [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
        [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
        0x100,
    )];
    call(&s, CHAIN_TEX, &mut [], &mut t, &mut log);
    assert_eq!(t[0].sync[0], SYNC_ALL_SHADING);
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN_TEX, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_ALL_SHADING, "the chain must have ended at the target texture");
}

/// A texture in a compute layout keeps the chain and is narrowed (with
/// `LARP_COMPUTE_CHAIN_TEX`); without it the chain ends at any texture.
#[test]
fn compute_layout_textures_narrow_only_with_the_tex_switch() {
    for (sw, narrowed) in [(CHAIN_TEX, true), (CHAIN, false)] {
        let s = ListState::default();
        let mut log = Log::default();
        call(&s, sw, &mut [start()], &mut [], &mut log);
        let mut t = [tex(
            [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0x100,
        )];
        call(&s, sw, &mut [], &mut t, &mut log);
        assert_eq!(t[0].sync[0] == SYNC_COMPUTE_SHADING, narrowed, "{sw:?}");
    }
}

/// Our stricter rule 1: the chain's start made visible only the accesses it
/// named. A later entry whose AccessBefore is COMMON (a copy's or a target's
/// write too) is not narrowed on a chain started by an UNORDERED_ACCESS
/// entry; on one started by COMMON it is. Fails without `covers_access`.
#[test]
fn an_entry_is_narrowed_only_for_accesses_the_start_made_visible() {
    for (start_access, narrowed) in [(ACCESS_UNORDERED_ACCESS, false), (ACCESS_COMMON, true)] {
        let s = ListState::default();
        let mut log = Log::default();
        let start_access_after = if start_access == ACCESS_COMMON { ACCESS_COMMON } else { ACCESS_UNORDERED_ACCESS };
        call(&s, CHAIN, &mut [g([SYNC_ALL, SYNC_ALL], [start_access, start_access_after])], &mut [], &mut log);
        let mut k = [g([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON])];
        call(&s, CHAIN, &mut k, &mut [], &mut log);
        assert_eq!(k[0].sync[0] == SYNC_COMPUTE_SHADING, narrowed, "start access {start_access:#x}");
    }
}

/// Their unit rules, kept: a level-1 chain covers shading only (not
/// execute-indirect after, nor SyncBefore ALL), a copy access before is never
/// narrowed, nor a SyncBefore that is compute already.
#[test]
fn narrow_to_compute_keeps_what_the_chain_does_not_cover() {
    let any = Chain { level: 1, access: 0, any: true };
    let mut k = [g([SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON])];
    assert_eq!(narrow_to_compute(&mut k, any), 1);
    assert_eq!(k[0].sync, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);
    let mut k = [g([SYNC_ALL, SYNC_ALL_SHADING], [ACCESS_COMMON, ACCESS_COMMON])];
    assert_eq!(narrow_to_compute(&mut k, any), 0);
    assert_eq!(narrow_to_compute(&mut k, Chain { level: 2, ..any }), 1);
    let mut k = [g([SYNC_ALL, SYNC_ALL], [ACCESS_COPY_DEST, ACCESS_COMMON]), g([SYNC_COMPUTE_SHADING, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON])];
    assert_eq!(narrow_to_compute(&mut k, Chain { level: 2, ..any }), 0);
    let mut k = [g([SYNC_ALL_SHADING, SYNC_EXECUTE_INDIRECT], [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT])];
    assert_eq!(narrow_to_compute(&mut k, any), 0);
}

#[test]
fn a_chain_starts_only_at_an_entry_broad_on_both_sides() {
    assert_eq!(entry_level([SYNC_ALL, SYNC_ALL]), 2);
    assert_eq!(entry_level([SYNC_ALL_SHADING, SYNC_ALL]), 1);
    assert_eq!(entry_level([SYNC_ALL, SYNC_COMPUTE_SHADING]), 0);
    assert_eq!(entry_level([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]), 0);
}

/// `LARP_SCHED_NARROW`'s buffer barriers are narrowed as the global entries are.
#[test]
fn sched_narrow_buffers_narrow_like_globals() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN, &mut [start()], &mut [], &mut log);
    let mut b = [buf([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], 0x10)];
    assert!(!s.title(CHAIN, &mut [], &mut b, &mut [], false, &mut log.rec()));
    assert_eq!(b[0].sync[0], SYNC_COMPUTE_SHADING);
}

/// The owed graphics wait (our stricter rule 2): a barrier before a dispatch
/// has its shading SyncAfter narrowed to compute; before the next draw a wait
/// is recorded that names the barrier's own SyncBefore (pixel) and compute,
/// to all shading. Fails if no wait is owed, or if it names compute alone.
#[test]
fn the_owed_graphics_wait_comes_before_the_next_draw_and_names_the_original_stages() {
    let s = ListState::default();
    let mut log = Log::default();
    let mut k = [g([PIXEL, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    assert!(call(&s, AFTER, &mut k, &mut [], &mut log), "buffered until the next command");
    assert!(log.calls.is_empty());
    s.dispatch(AFTER, false, &mut log.rec());
    assert_eq!(log.calls.len(), 1);
    assert_eq!(log.calls[0].0[0].sync, [PIXEL, SYNC_COMPUTE_SHADING]);
    s.dispatch(AFTER, false, &mut log.rec()); // a second dispatch: nothing new
    assert_eq!(log.calls.len(), 1);
    s.work(&mut log.rec()); // the draw
    assert_eq!(log.calls.len(), 2, "the graphics-side wait must be recorded before the draw");
    let wait = log.calls[1].0[0];
    assert_eq!(wait.sync[0], PIXEL | SYNC_COMPUTE_SHADING);
    assert_eq!(wait.sync[1], SYNC_ALL_SHADING);
    assert_eq!(wait.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    s.work(&mut log.rec());
    assert_eq!(log.calls.len(), 2, "owed once");
}

/// A compute list has no graphics stages: no wait is owed or recorded there.
/// Fails if the compute list's narrowing owed a graphics wait.
#[test]
fn a_compute_list_owes_no_graphics_wait() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, AFTER, &mut [g([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])], &mut [], &mut log);
    s.dispatch(AFTER, true, &mut log.rec());
    assert_eq!(log.calls[0].0[0].sync[1], SYNC_COMPUTE_SHADING);
    s.work(&mut log.rec());
    assert_eq!(log.calls.len(), 1);
}

/// SyncAfter ALL, execute-indirect and a target texture are not narrowed
/// before a dispatch; an entry naming any access owes a wait on any access.
#[test]
fn sync_after_narrows_shading_and_skips_indirect_and_all() {
    let mut k = [
        g([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]),
        g([SYNC_COMPUTE_SHADING, SYNC_ALL], [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]),
        g([SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT], [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT]),
    ];
    let mut tx = [
        tex([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], 0),
        tex([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_RENDER_TARGET], [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET], 0),
    ];
    let (n, owed) = narrow_sync_after_for_dispatch(&mut k, &mut [], &mut tx, false, 0);
    assert_eq!(n, 2);
    assert_eq!(k[0].sync[1], SYNC_COMPUTE_SHADING);
    assert_eq!(tx[0].sync[1], SYNC_COMPUTE_SHADING);
    assert_eq!(tx[1].sync[1], SYNC_ALL_SHADING);
    assert_eq!(k[1].sync[1], SYNC_ALL);
    assert_eq!(k[2].sync[1], SYNC_EXECUTE_INDIRECT);
    assert!(!owed.any_after);
    let mut any = [g([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_COMMON, ACCESS_COMMON])];
    let (n, owed) = narrow_sync_after_for_dispatch(&mut any, &mut [], &mut [], false, 0);
    assert_eq!(n, 1);
    assert_eq!(owed.global().access, [ACCESS_COMMON, ACCESS_COMMON]);
}

/// Coalescing: back-to-back calls that do not link go as one; a second entry
/// on the same texture (two entries on one subresource in one call are not
/// ordered), or a call whose SyncBefore meets a SyncAfter of the host call
/// before it (BARRIER-ORDER-1: joined, the link is lost), is the next host
/// call. Fails if either split were left out, or if unlinked calls no longer
/// joined.
#[test]
fn coalesce_joins_unlinked_calls_and_splits_on_the_same_texture_or_a_link() {
    T.with_borrow_mut(|t| *t = [0; N]);
    let s = ListState::default();
    let mut log = Log::default();
    // (compute writes, pixel reads: SyncAfter pixel never meets SyncBefore compute)
    let gl = g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    let t = |r| tex([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], r);
    assert!(call(&s, COALESCE, &mut [gl], &mut [t(0x100)], &mut log));
    assert!(call(&s, COALESCE, &mut [gl], &mut [t(0x200)], &mut log));
    assert!(call(&s, COALESCE, &mut [], &mut [t(0x100)], &mut log)); // the same texture again
    // (pixel read before: meets the pixel SyncAfter of the call before)
    let linked = g([PIXEL, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE]);
    assert!(call(&s, COALESCE, &mut [linked], &mut [], &mut log));
    assert!(log.calls.is_empty(), "buffered until the next command");
    s.work(&mut log.rec());
    assert_eq!(log.calls.len(), 3);
    assert_eq!((log.calls[0].0.len(), log.calls[0].2.len()), (1, 2), "the first two as one, identical globals once");
    assert_eq!((log.calls[1].0.len(), log.calls[1].2.len()), (0, 1), "the same texture: a call of its own");
    assert_eq!(log.calls[2].0, [linked], "the linked call: a call of its own");
    let c = T.with_borrow(|t| *t);
    assert_eq!([c[C_COALESCED], c[C_APART], c[C_SPLIT_LINK]], [1, 2, 1]);
}

/// `LARP_SYNC_AFTER_COMPUTE` alone (the default since 2026-12-13, coalesce
/// off): it buffers each title call until the next command but joins none,
/// even calls that do not link (what `LARP_BARRIER_COALESCE=0` says). Fails
/// with the join of before BARRIER-ORDER-1 (planted).
#[test]
fn sync_after_alone_keeps_each_title_call_a_host_call() {
    let run = |plant_join: bool| {
        PLANT.set(if plant_join { PLANT_JOIN } else { 0 });
        let s = ListState::default();
        let mut log = Log::default();
        let gl = g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
        assert!(call(&s, AFTER, &mut [gl], &mut [], &mut log));
        assert!(call(&s, AFTER, &mut [g([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])], &mut [], &mut log));
        s.work(&mut log.rec());
        PLANT.set(0);
        log.calls.len()
    };
    assert_eq!(run(false), 2, "one host call per title call");
    assert_eq!(run(true), 1, "control: the old join made one");
}

/// Depth twins are copied around the call: it is recorded now (not
/// buffered), after what was buffered, and the chain ends.
#[test]
fn twins_flush_and_end_the_chain() {
    let all = Switches { chain: true, chain_tex: true, coalesce: true, sync_after: true };
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, all, &mut [start()], &mut [], &mut log);
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    assert!(!s.title(all, &mut k, &mut [], &mut [], true, &mut log.rec()));
    assert_eq!(log.calls.len(), 1, "the buffered start went out first");
    assert_eq!(k[0].sync[0], SYNC_ALL_SHADING);
    assert_eq!(s.chain().level, 0);
}

/// The list's open forgets what was chained, buffered and owed.
#[test]
fn open_forgets_everything() {
    let all = Switches { chain: true, chain_tex: true, coalesce: true, sync_after: true };
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, all, &mut [start()], &mut [], &mut log);
    s.opened();
    s.work(&mut log.rec());
    assert!(log.calls.is_empty());
    assert_eq!(s.chain().level, 0);
}

/// The admission breakdown: every title call is counted in exactly one class
/// (`unaccounted` 0), over a sequence that visits each class.
#[test]
fn every_title_call_is_in_one_class() {
    T.with_borrow_mut(|t| *t = [0; N]);
    let s = ListState::default();
    let mut log = Log::default();
    let rt = || tex([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 1);
    let narrowable = || g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    call(&s, CHAIN, &mut [narrowable()], &mut [], &mut log); // no chain (all shading on both sides: starts one, UAV)
    call(&s, CHAIN, &mut [start()], &mut [], &mut log); // nothing narrowable (COMMON before is not covered; starts all work)
    call(&s, CHAIN, &mut [narrowable()], &mut [], &mut log); // narrowed
    call(&s, CHAIN, &mut [g([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS; 2])], &mut [], &mut log); // nothing narrowable
    call(&s, CHAIN, &mut [], &mut [rt()], &mut log); // ended by a texture
    s.title(CHAIN, &mut [narrowable()], &mut [], &mut [], true, &mut log.rec()); // twins
    let t = T.with_borrow(|t| *t);
    assert_eq!(t[C_TITLE_CALLS], 6);
    assert_eq!([t[C_NO_CHAIN], t[C_CHAIN_NARROWED], t[C_CHAIN_NOTHING], t[C_CHAIN_ENDED], t[C_TWINS]], [1, 1, 2, 1, 1]);
    let parts = t[C_TWINS] + t[C_NO_CHAIN] + t[C_CHAIN_ENDED] + t[C_CHAIN_NOTHING] + t[C_CHAIN_NARROWED];
    assert_eq!(parts, t[C_TITLE_CALLS], "unaccounted must be 0");
}

/// A call whose broad entry was narrowed waits for compute only: it is no new
/// chain start, so the chain keeps its start's accesses and a third call is
/// narrowed as well. Fails if a narrowed call restarted the chain (the start
/// computed before the narrowing, its accesses after: an empty chain).
#[test]
fn a_narrowed_call_keeps_the_chain_and_its_accesses() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN, &mut [g([SYNC_ALL, SYNC_ALL], [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS])], &mut [], &mut log);
    s.dispatch(CHAIN, false, &mut log.rec());
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_COMPUTE_SHADING);
    s.dispatch(CHAIN, false, &mut log.rec());
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_COMPUTE_SHADING, "the chain from the first call must still cover UAV writes");
    assert_eq!(s.chain().level, 2);
}

/// A weaker start (all shading) inside an all-work chain leaves the chain at
/// all work: only compute ran since the all-work start, so an entry whose
/// SyncBefore names non-shading stages is still narrowed. Fails if the weaker
/// start replaced the chain (level 1 covers shading stages only).
#[test]
fn a_weaker_start_does_not_replace_a_stronger_chain() {
    let s = ListState::default();
    let mut log = Log::default();
    call(&s, CHAIN, &mut [g([SYNC_ALL, SYNC_ALL], [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS])], &mut [], &mut log);
    s.dispatch(CHAIN, false, &mut log.rec());
    // (SRV before: not one the chain made visible, so it stays broad)
    let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_ALL_SHADING);
    assert_eq!(s.chain().level, 2);
    s.dispatch(CHAIN, false, &mut log.rec());
    let mut k = [g([SYNC_ALL, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
    call(&s, CHAIN, &mut k, &mut [], &mut log);
    assert_eq!(k[0].sync[0], SYNC_COMPUTE_SHADING);
}

#[test]
fn owed_wait_never_joins_no_access_with_other_bits() {
    // run play-one2dbg 12-12 04:42: an entry with AccessBefore NO_ACCESS next to
    // a UAV one made the owed wait UNORDERED_ACCESS | NO_ACCESS: the list did not close.
    let mut o = Owed::default();
    o.add(SYNC_COMPUTE_SHADING, [NO_ACCESS, ACCESS_SHADER_RESOURCE]);
    o.add(SYNC_COMPUTE_SHADING, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    let g = o.global();
    assert_eq!(g.access[0] & NO_ACCESS, 0, "{:#x}", g.access[0]);
    assert_eq!(g.access[1] & NO_ACCESS, 0, "{:#x}", g.access[1]);
    let mut o = Owed::default();
    o.add(SYNC_COMPUTE_SHADING, [NO_ACCESS, ACCESS_SHADER_RESOURCE]);
    assert_eq!(o.global().access[0], ACCESS_UNORDERED_ACCESS);
}

/// `LARP_DEEP_BARRIERS` (dilih 1.4.1): a buffered global another buffered one
/// covers is left out. Off (unset or 0) every entry not identical is
/// recorded in the title's order, as before the port: fails if the switch
/// acted when off, or did nothing when on.
#[test]
fn deep_barriers_leave_out_a_buffered_global_another_covers_and_off_keeps_both() {
    // (SyncBefore compute: no link from the narrow one's pixel SyncAfter, so coalesce joins them)
    let wide = g([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_COMMON, ACCESS_COMMON]);
    let narrow = g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    let run = |deep: Option<&str>| {
        larp_core::switch::set_override("LARP_DEEP_BARRIERS", deep);
        let s = ListState::default();
        let mut log = Log::default();
        assert!(call(&s, COALESCE, &mut [narrow], &mut [], &mut log));
        assert!(call(&s, COALESCE, &mut [wide], &mut [], &mut log));
        s.work(&mut log.rec());
        larp_core::switch::set_override("LARP_DEEP_BARRIERS", Some("0"));
        log.calls
    };
    for off in [Some("0"), Some("off")] {
        let calls = run(off);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, [narrow, wide], "off ({off:?}): both recorded, in order");
    }
    for on in [None, Some("1")] {
        let calls = run(on);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, [wide], "on ({on:?}, unset the default): the wide entry stands for the narrow one");
    }
}

/// `LARP_DEEP_BARRIERS` with `LARP_SYNC_AFTER_COMPUTE`: a texture entry into
/// GENERIC_READ carries the copy stage the host adds, which Loom's own rule
/// refuses; deep narrows its SyncAfter to compute with the copy stage kept
/// and owes the graphics side its shader read before the next work that is
/// not a dispatch. Off: recorded as stated and nothing owed. Fails if the
/// wait were not owed (graphics would read the texture unordered).
#[test]
fn deep_barriers_narrow_a_generic_read_texture_before_a_dispatch_and_owe_the_graphics_read() {
    let stated = [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY];
    let run = |deep: Option<&str>| {
        larp_core::switch::set_override("LARP_DEEP_BARRIERS", deep);
        let s = ListState::default();
        let mut log = Log::default();
        let entry = tex(
            stated,
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
            0x100,
        );
        assert!(call(&s, AFTER, &mut [], &mut [entry], &mut log));
        s.dispatch(AFTER, false, &mut log.rec());
        s.work(&mut log.rec()); // the next draw
        larp_core::switch::set_override("LARP_DEEP_BARRIERS", Some("0"));
        log.calls
    };
    let off = run(Some("0"));
    assert_eq!(off.len(), 1, "off: nothing owed");
    assert_eq!(off[0].2, [stated]);
    // Unset is on, the default since 21 Dec.
    assert_eq!(run(None).len(), 2, "unset: on");
    let on = run(Some("1"));
    assert_eq!(on.len(), 2, "on: the graphics read is owed before the draw");
    assert_eq!(on[0].2, [[SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_COPY]]);
    let wait = on[1].0[0];
    assert_eq!(wait.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]);
    assert_eq!(wait.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
}

/// The default since 2026-12-13 (user decision, after build int3): each of
/// `LARP_COMPUTE_CHAIN`, `LARP_COMPUTE_CHAIN_TEX` and `LARP_SYNC_AFTER_COMPUTE`
/// unset is on, `1` (the user's launcher) and the other on words are on as
/// before, `0` is off, the old default, and every other value means what it
/// meant (off). `LARP_BARRIER_COALESCE` stays off unless `1`. Must fail with
/// the old default (unset off), with `0` read as on, or with coalesce on by
/// default.
#[test]
fn chain_chain_tex_and_sync_after_are_on_unless_set_to_off() {
    let field = |name: &str, s: Switches| match name {
        "LARP_COMPUTE_CHAIN" => s.chain,
        "LARP_COMPUTE_CHAIN_TEX" => s.chain_tex,
        "LARP_SYNC_AFTER_COMPUTE" => s.sync_after,
        _ => unreachable!(),
    };
    for name in DEFAULT_ON {
        // The others off: each switch alone.
        set_all(Some("0"), None);
        for (value, want) in [
            (None, true),
            (Some("1"), true),
            (Some("on"), true),
            (Some(" yes "), true),
            (Some("0"), false),
            (Some("off"), false),
            (Some(""), false),
            (Some("2"), false),
        ] {
            larp_core::switch::set_override(name, value);
            let s = switches();
            assert_eq!(field(name, s), want, "{name}={value:?}");
            assert_eq!(on(), want, "{name}={value:?} alone");
            for other in DEFAULT_ON.into_iter().filter(|o| *o != name) {
                assert!(!field(other, s), "{name} moved {other}");
            }
            assert!(!s.coalesce);
        }
    }
    // Unset (no launcher): the three on, coalesce off; the same as a launcher
    // that sets each of the three to 1 (int3's settings).
    set_all(None, None);
    let unset = switches();
    assert_eq!(unset, Switches { chain: true, chain_tex: true, coalesce: false, sync_after: true });
    set_all(Some("1"), None);
    assert_eq!(switches(), unset, "an explicit 1 gives what unset gives");
    set_all(Some("1"), Some("1"));
    assert!(switches().coalesce, "coalesce still turns on with 1");
    // All at 0: Loom off, every hook returns at its first line (as before).
    set_all(Some("0"), Some("0"));
    assert_eq!(switches(), Switches::default());
    assert!(!on());
    set_all(None, None);
}

/// One graphics or compute list through every hook, for
/// [`every_combination_of_the_six_defaults_is_handled`]: what was recorded,
/// with `D` (a draw or copy) and `X` (a dispatch) markers between, and the
/// texture entries given before each marker.
#[derive(Debug, PartialEq)]
enum Step {
    Barrier(Vec<Global>, Vec<[u32; 2]>, Vec<[u32; 2]>),
    Draw { textures_given: usize },
    Dispatch { textures_given: usize },
}

fn run_list(s: &ListState, sw: Switches, compute_list: bool, close: bool) -> (Vec<Step>, usize) {
    let mut steps: Vec<Step> = Vec::new();
    let mut given = 0usize;
    // A title call: its global entries pass `LARP_NARROW_BARRIERS=groups` as
    // `super::super::read` passes them, then Loom (or the old path).
    let title = |steps: &mut Vec<Step>, given: &mut usize, globals: Vec<Global>, mut textures: Vec<Texture>| {
        let mut kept: Vec<Global> =
            globals.into_iter().filter(|g| !crate::narrow::skip_buffer_entry(g.sync, g.access)).collect();
        *given += textures.len();
        let mut rec = |gl: &[Global], b: &[Buffer], t: &[Texture]| {
            steps.push(Step::Barrier(gl.to_vec(), b.iter().map(|b| b.sync).collect(), t.iter().map(|t| t.sync).collect()))
        };
        let buffered = if on() { s.title(sw, &mut kept, &mut [], &mut textures, false, &mut rec) } else { false };
        if !buffered && !(kept.is_empty() && textures.is_empty()) {
            rec(&kept[..], &[], &textures[..]);
        }
    };
    let dispatch = |steps: &mut Vec<Step>, given: usize| {
        if on() {
            s.dispatch(sw, compute_list, &mut |gl: &[Global], b: &[Buffer], t: &[Texture]| {
                steps.push(Step::Barrier(gl.to_vec(), b.iter().map(|b| b.sync).collect(), t.iter().map(|t| t.sync).collect()))
            });
        }
        steps.push(Step::Dispatch { textures_given: given });
    };
    let work = |steps: &mut Vec<Step>, given: usize| {
        if on() {
            s.work(&mut |gl: &[Global], b: &[Buffer], t: &[Texture]| {
                steps.push(Step::Barrier(gl.to_vec(), b.iter().map(|b| b.sync).collect(), t.iter().map(|t| t.sync).collect()))
            });
        }
        steps.push(Step::Draw { textures_given: given });
    };
    let read_read = g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE]);
    let narrowable = g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    let compute_tex = |r| {
        tex([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], r)
    };
    let rt = tex([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 3);
    if on() {
        s.opened();
    }
    title(&mut steps, &mut given, vec![start(), read_read], vec![]);
    dispatch(&mut steps, given);
    title(&mut steps, &mut given, vec![narrowable, g([PIXEL, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])], vec![compute_tex(1)]);
    dispatch(&mut steps, given);
    title(&mut steps, &mut given, vec![g([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER])], vec![compute_tex(2)]);
    dispatch(&mut steps, given);
    title(&mut steps, &mut given, vec![], vec![rt]);
    work(&mut steps, given);
    title(&mut steps, &mut given, vec![g([PIXEL, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER])], vec![]);
    dispatch(&mut steps, given);
    if close {
        work(&mut steps, given); // the list's close
    }
    (steps, given)
}

/// Every combination of the six switches whose default became on on
/// 2026-12-13 (`LARP_NARROW_BARRIERS`, `LARP_COMPUTE_CHAIN`,
/// `LARP_COMPUTE_CHAIN_TEX`, `LARP_SYNC_AFTER_COMPUTE`,
/// `LARP_VARIANT_NO_WAIT`, `LARP_NATIVE_AHEAD`), each off (`0`) or on (unset
/// or `1`, both forms visited), read through their own readers, on a graphics
/// and a compute list through every hook. In each: every texture entry given
/// before a draw or dispatch is recorded before it, nothing stays buffered or
/// owed at the close, no recorded global is one D3D12 refuses, no wait is
/// owed on a compute list, every title call is in one class, and with the
/// three Loom switches off every call is recorded as given (the old path).
/// Must fail if a combination left a barrier buffered past a draw (planted:
/// skip the close's `work`), or read a switch at another value.
#[test]
fn every_combination_of_the_six_defaults_is_handled() {
    for combo in 0u32..64 {
        let bit = |i: u32| combo & (1 << i) != 0;
        // On as unset in half the combinations, as `1` in the other half.
        let on_word = if combo.count_ones() % 2 == 0 { None } else { Some("1") };
        let value = |i: u32| if bit(i) { on_word } else { Some("0") };
        let narrow = crate::narrow::parse(value(0));
        crate::narrow::TEST_MASK.set(Some(narrow));
        larp_core::switch::set_override("LARP_COMPUTE_CHAIN", value(1));
        larp_core::switch::set_override("LARP_COMPUTE_CHAIN_TEX", value(2));
        larp_core::switch::set_override("LARP_SYNC_AFTER_COMPUTE", value(3));
        larp_core::switch::set_override("LARP_BARRIER_COALESCE", None);
        larp_core::switch::set_override("LARP_DEEP_BARRIERS", Some("0"));
        larp_core::switch::set_override("LARP_VARIANT_NO_WAIT", value(4));
        // Each reader gives the combination.
        assert_eq!(narrow, if bit(0) { crate::narrow::ALL } else { 0 }, "{combo:06b}");
        let sw = switches();
        assert_eq!(sw, Switches { chain: bit(1), chain_tex: bit(2), coalesce: false, sync_after: bit(3) }, "{combo:06b}");
        assert_eq!(on(), bit(1) || bit(2) || bit(3), "{combo:06b}");
        assert_eq!(crate::pipeline::make::variant_no_wait(), bit(4), "{combo:06b}");
        assert_eq!(crate::native::ahead_of(value(5)), bit(5), "{combo:06b}");
        for compute_list in [false, true] {
            T.with_borrow_mut(|t| *t = [0; N]);
            let s = ListState::default();
            let (steps, given) = run_list(&s, sw, compute_list, true);
            let what = format!("{combo:06b} compute list {compute_list}");
            // Nothing left buffered or owed at the close.
            assert!(!s.has_pending.load(Relaxed) && !s.has_deferred_gfx.load(Relaxed), "{what}");
            {
                let p = s.pending.lock().unwrap();
                assert!(p.is_empty() && p.owed.is_none(), "{what}");
            }
            // Every texture entry given before a draw or dispatch is recorded before it.
            let mut recorded = 0;
            for step in &steps {
                match step {
                    Step::Barrier(gl, b, t) => {
                        assert!(!(gl.is_empty() && b.is_empty() && t.is_empty()), "{what}: an empty Barrier call");
                        assert!(gl.iter().all(Global::global_takes), "{what}: a global D3D12 refuses: {gl:?}");
                        recorded += t.len();
                    }
                    Step::Draw { textures_given } | Step::Dispatch { textures_given } => {
                        assert_eq!(recorded, *textures_given, "{what}: a texture entry not recorded before the work after it")
                    }
                }
            }
            assert_eq!(recorded, given, "{what}");
            // Every title call in one class.
            let t = T.with_borrow(|t| *t);
            let parts = t[C_TWINS] + t[C_NO_CHAIN] + t[C_CHAIN_ENDED] + t[C_CHAIN_NOTHING] + t[C_CHAIN_NARROWED];
            assert_eq!(parts, t[C_TITLE_CALLS], "{what}: unaccounted");
            if compute_list {
                assert_eq!(t[C_DEFERRED] + t[C_DEFERRED_COVERED], 0, "{what}: a wait owed on a compute list");
            }
            // The Loom switches off: every call recorded as given (the old path).
            if !on() {
                let barriers: Vec<_> = steps.iter().filter(|s| matches!(s, Step::Barrier(..))).collect();
                assert_eq!(barriers.len(), 5, "{what}: one Barrier call per title call");
                let first = &barriers[0];
                let want = if bit(0) { vec![start()] } else { vec![start(), g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_SHADER_RESOURCE; 2])] };
                assert!(matches!(first, Step::Barrier(gl, _, _) if *gl == want), "{what}: {first:?}");
            }
            // Without a chain switch no SyncBefore is narrowed; with sync after off no SyncAfter.
            if !sw.sync_after {
                assert_eq!(t[C_SYNC_AFTER], 0, "{what}");
            }
            if !(sw.chain || sw.chain_tex) {
                assert_eq!(t[C_CHAIN_NARROWED], 0, "{what}");
            }
            // Negative control: without the close, sync after on a graphics list leaves the
            // last dispatch's graphics wait owed, which the check above catches.
            if sw.sync_after {
                let s = ListState::default();
                run_list(&s, sw, compute_list, false);
                assert_eq!(s.has_deferred_gfx.load(Relaxed), !compute_list, "{what}: the last dispatch owes the draw's wait");
            }
        }
    }
    crate::narrow::TEST_MASK.set(None);
    set_all(None, None);
    larp_core::switch::set_override("LARP_VARIANT_NO_WAIT", None);
}

/// `LARP_COMPUTE_CHAIN=0` with `LARP_COMPUTE_CHAIN_TEX` at its default (on):
/// the chain still runs (the tex switch brings it), the same as both on. The
/// chain is off only with both at `0`. Fails if `chain_tex` alone did not
/// chain.
#[test]
fn chain_off_with_chain_tex_on_still_chains() {
    let both = Switches { chain: true, chain_tex: true, coalesce: false, sync_after: false };
    let tex_only = Switches { chain: false, ..both };
    let run = |sw: Switches| {
        let s = ListState::default();
        let mut log = Log::default();
        call(&s, sw, &mut [start()], &mut [], &mut log);
        let mut k = [g([SYNC_ALL_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
        call(&s, sw, &mut k, &mut [], &mut log);
        k[0].sync
    };
    assert_eq!(run(both), [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]);
    assert_eq!(run(tex_only), run(both), "LARP_COMPUTE_CHAIN=0 alone changes nothing while the tex switch is on");
    assert_eq!(run(Switches::default()), [SYNC_ALL_SHADING, SYNC_ALL_SHADING], "both 0: no chain");
}

// BARRIER-ORDER-1: what must finish before what may start.
//
// A model of the host's ordering under the strict reading `loom` takes ("Links between calls"),
// written apart from Loom's own helpers (its stage table is its own, from the specification's
// "Aggregate Synchronization Scopes"), so that a mistake in [`stages`] shows up as a difference
// instead of being shared. Sequences of title calls, dispatches and other work run once as the
// title gave them (every title call its own host call, nothing narrowed: Loom off) and once
// through Loom; Loom's must order at least what the title's did. The randomized idea follows
// vfrcp's test of their own join (a joined row must order everything the separate calls did);
// the model here also covers work between calls and the visibility of writes.

const VERTEX: u32 = 0x8;
const RENDER_TARGET: u32 = 0x40;

/// The stages a sync names in the model: one bit per stage, aggregates as
/// the specification lists them (ALL every stage), NONE none.
fn scope(sync: u32) -> u32 {
    const DRAW: u32 = 0x2;
    const DEPTH: u32 = 0x20;
    const BASE: u32 = 0x4 | VERTEX | PIXEL | DEPTH | RENDER_TARGET | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY | 0x400 | 0x800;
    if sync & SYNC_ALL != 0 {
        return BASE;
    }
    let mut s = sync & BASE;
    if sync & DRAW != 0 {
        s |= 0x4 | VERTEX | PIXEL | DEPTH | RENDER_TARGET;
    }
    if sync & SYNC_ALL_SHADING != 0 {
        s |= VERTEX | PIXEL | SYNC_COMPUTE_SHADING;
    }
    if sync & SYNC_NON_PIXEL_SHADING != 0 {
        s |= VERTEX | SYNC_COMPUTE_SHADING;
    }
    s
}

/// A barrier entry as the model sees it: its memory is `None` for a global
/// entry (all memory), else its resource.
#[derive(Clone, Copy, Debug)]
struct Ent {
    sync: [u32; 2],
    access: [u32; 2],
    mem: Option<usize>,
}

/// Work of one stage, writing and reading one resource with one access each (or not).
#[derive(Clone, Copy, Debug)]
struct Work {
    stage: u32,
    write: Option<(usize, u32)>,
    read: Option<(usize, u32)>,
}

/// A stream on a host list: work, or one host `Barrier` call.
#[derive(Clone, Debug)]
enum Item {
    Work(Work),
    Call(Vec<Ent>),
}

fn ents(gl: &[Global], b: &[Buffer], t: &[Texture]) -> Vec<Ent> {
    gl.iter()
        .map(|g| Ent { sync: g.sync, access: g.access, mem: None })
        .chain(b.iter().map(|b| Ent { sync: b.sync, access: b.access, mem: Some(b.resource as usize) }))
        .chain(t.iter().map(|t| Ent { sync: t.sync, access: t.access, mem: Some(t.resource as usize) }))
        .collect()
}

/// Whether an entry's access side `side` names access `a`: COMMON any, NO_ACCESS none.
fn names(side: u32, a: u32) -> bool {
    side == ACCESS_COMMON || (side & NO_ACCESS == 0 && side & a == a)
}

/// What a stream orders, between its work items `i < j` (in stream order):
/// whether `i` finishes before `j` starts, and whether a write of `i` is made
/// visible to a read of `j` of the same resource. The edges:
/// - work to an entry of a later call: its stage is in the entry's SyncBefore;
/// - an entry to later work: the work's stage is in its SyncAfter;
/// - an entry to an entry of a later call: the first's SyncAfter meets the second's SyncBefore;
/// - nothing else: work is not ordered by its place alone, nor are the
///   entries of one call among themselves.
///
/// A write is visible to a read when an entry on the write's resource (or a
/// global one) whose AccessBefore names the write and AccessAfter the read is
/// reached from the write and reaches the read.
struct Orders {
    works: Vec<Work>,
    ordered: Vec<Vec<bool>>,
    visible: Vec<Vec<bool>>,
}

fn orders(stream: &[Item]) -> Orders {
    enum Node {
        W(usize),
        E(Ent),
    }
    let (mut nodes, mut at, mut works) = (Vec::new(), Vec::new(), Vec::new());
    for (p, item) in stream.iter().enumerate() {
        match item {
            Item::Work(w) => {
                nodes.push(Node::W(works.len()));
                at.push(p);
                works.push(*w);
            }
            Item::Call(es) => {
                for e in es {
                    nodes.push(Node::E(*e));
                    at.push(p);
                }
            }
        }
    }
    let n = nodes.len();
    assert!(n <= 128, "the model holds 128 nodes");
    // Edges go to a later place only, and nodes are in place order: reach from the back.
    let mut reach = vec![0u128; n];
    for a in (0..n).rev() {
        for b in a + 1..n {
            if at[b] == at[a] {
                continue;
            }
            let edge = match (&nodes[a], &nodes[b]) {
                (Node::W(i), Node::E(e)) => works[*i].stage & scope(e.sync[0]) != 0,
                (Node::E(e), Node::W(j)) => works[*j].stage & scope(e.sync[1]) != 0,
                (Node::E(e), Node::E(f)) => scope(e.sync[1]) & scope(f.sync[0]) != 0,
                (Node::W(_), Node::W(_)) => false,
            };
            if edge {
                reach[a] |= 1u128 << b | reach[b];
            }
        }
    }
    let node_of: Vec<usize> = (0..n).filter(|&k| matches!(nodes[k], Node::W(_))).collect();
    let m = works.len();
    let (mut ordered, mut visible) = (vec![vec![false; m]; m], vec![vec![false; m]; m]);
    for i in 0..m {
        for j in i + 1..m {
            let (wi, wj) = (node_of[i], node_of[j]);
            ordered[i][j] = reach[wi] & 1u128 << wj != 0;
            if let (Some((r, a)), Some((r2, b))) = (works[i].write, works[j].read)
                && r == r2
            {
                visible[i][j] = (0..n).any(|k| match &nodes[k] {
                    Node::E(e) => {
                        reach[wi] & 1u128 << k != 0
                            && reach[k] & 1u128 << wj != 0
                            && e.mem.is_none_or(|mem| mem == r)
                            && names(e.access[0], a)
                            && names(e.access[1], b)
                    }
                    Node::W(_) => false,
                });
            }
        }
    }
    Orders { works, ordered, visible }
}

/// The first order `given` makes that `made` does not (the same work in the
/// same order in both), or None.
fn lost(given: &[Item], made: &[Item]) -> Option<String> {
    let (a, b) = (orders(given), orders(made));
    assert_eq!(a.works.len(), b.works.len(), "the same work in both streams");
    for i in 0..a.works.len() {
        for j in i + 1..a.works.len() {
            if a.ordered[i][j] && !b.ordered[i][j] {
                return Some(format!("work {i} ({:#x}) no longer finishes before work {j} ({:#x})", a.works[i].stage, a.works[j].stage));
            }
            if a.visible[i][j] && !b.visible[i][j] {
                return Some(format!("the write of work {i} is no longer visible to work {j}"));
            }
        }
    }
    None
}

/// What happens on a list: a title call, a dispatch, other work (a draw, copy, clear).
#[derive(Clone)]
enum Op {
    Title(Vec<Global>, Vec<Buffer>, Vec<Texture>),
    Dispatch(Work),
    Other(Work),
}

impl std::fmt::Debug for Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Op::Title(g, b, t) => write!(f, "Title {:x?}", ents(g, b, t)),
            Op::Dispatch(w) => write!(f, "Dispatch {w:x?}"),
            Op::Other(w) => write!(f, "Other {w:x?}"),
        }
    }
}

/// The ops as the title gave them: each title call its own host call, as stated (Loom off).
fn given(ops: &[Op]) -> Vec<Item> {
    ops.iter()
        .map(|op| match op {
            Op::Title(g, b, t) => Item::Call(ents(g, b, t)),
            Op::Dispatch(w) | Op::Other(w) => Item::Work(*w),
        })
        .collect()
}

/// The ops through Loom's core on a graphics list, with the list's close at the end.
fn through_loom(ops: &[Op], sw: Switches) -> Vec<Item> {
    let s = ListState::default();
    let mut out = Vec::new();
    for op in ops {
        match op {
            Op::Title(g, b, t) => {
                let (mut g, mut b, mut t) = (g.clone(), b.clone(), t.clone());
                let buffered = s.title(sw, &mut g, &mut b, &mut t, false, &mut |gl: &[Global], bb: &[Buffer], tt: &[Texture]| out.push(Item::Call(ents(gl, bb, tt))));
                if !buffered {
                    out.push(Item::Call(ents(&g, &b, &t)));
                }
            }
            Op::Dispatch(w) => {
                s.dispatch(sw, false, &mut |gl: &[Global], bb: &[Buffer], tt: &[Texture]| out.push(Item::Call(ents(gl, bb, tt))));
                out.push(Item::Work(*w));
            }
            Op::Other(w) => {
                s.work(&mut |gl: &[Global], bb: &[Buffer], tt: &[Texture]| out.push(Item::Call(ents(gl, bb, tt))));
                out.push(Item::Work(*w));
            }
        }
    }
    s.work(&mut |gl: &[Global], bb: &[Buffer], tt: &[Texture]| out.push(Item::Call(ents(gl, bb, tt))));
    out
}

/// A small generator of our own (SplitMix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

const BUFFERS: [usize; 2] = [0x10, 0x20];
const TEXTURES: [usize; 2] = [0x110, 0x120];

fn work(rng: &mut Rng, stage: u32) -> Work {
    let resources = [BUFFERS[0], BUFFERS[1], TEXTURES[0], TEXTURES[1]];
    let write = (rng.below(2) == 0).then(|| (rng.pick(&resources), rng.pick(&[ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST, ACCESS_RENDER_TARGET])));
    let read = (rng.below(2) == 0)
        .then(|| (rng.pick(&resources), rng.pick(&[ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER])));
    Work { stage, write, read }
}

/// A random list: title calls of one to three entries (global, buffer or
/// texture, no resource twice in a call), dispatches and other work.
fn ops(rng: &mut Rng) -> Vec<Op> {
    const SYNCS: [u32; 11] = [
        VERTEX,
        PIXEL,
        SYNC_COMPUTE_SHADING,
        SYNC_COPY,
        RENDER_TARGET,
        SYNC_ALL_SHADING,
        SYNC_NON_PIXEL_SHADING,
        SYNC_ALL,
        PIXEL | SYNC_COMPUTE_SHADING,
        VERTEX | PIXEL,
        SYNC_COMPUTE_SHADING | SYNC_COPY,
    ];
    const ACCESSES: [u32; 8] = [
        ACCESS_UNORDERED_ACCESS,
        ACCESS_SHADER_RESOURCE,
        ACCESS_COPY_DEST,
        ACCESS_COPY_SOURCE,
        ACCESS_COMMON,
        ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        ACCESS_CONSTANT_BUFFER,
        ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE,
    ];
    const LAYOUTS: [[u32; 2]; 5] = [
        [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
        [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
        [LAYOUT_COMMON, LAYOUT_COMMON],
        [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
        [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ],
    ];
    let mut out = Vec::new();
    for _ in 0..3 + rng.below(7) {
        match rng.below(10) {
            0..5 => {
                let (mut gl, mut b, mut t) = (Vec::new(), Vec::new(), Vec::new());
                for _ in 0..1 + rng.below(3) {
                    let sync = [rng.pick(&SYNCS), rng.pick(&SYNCS)];
                    let access = [rng.pick(&ACCESSES), rng.pick(&ACCESSES)];
                    match rng.below(4) {
                        0 => {
                            let r = rng.pick(&BUFFERS);
                            if !b.iter().any(|x: &Buffer| x.resource as usize == r) {
                                b.push(buf(sync, access, r));
                            }
                        }
                        1 => {
                            let r = rng.pick(&TEXTURES);
                            if !t.iter().any(|x: &Texture| x.resource as usize == r) {
                                t.push(tex(sync, access, rng.pick(&LAYOUTS), r));
                            }
                        }
                        _ => gl.push(g(sync, access)),
                    }
                }
                out.push(Op::Title(gl, b, t));
            }
            5..8 => out.push(Op::Dispatch(work(rng, SYNC_COMPUTE_SHADING))),
            _ => {
                let stage = rng.pick(&[VERTEX, PIXEL, RENDER_TARGET, SYNC_COPY]);
                out.push(Op::Other(work(rng, stage)))
            }
        }
    }
    out
}

/// `rounds` random lists through Loom with `sw`: the first that orders less
/// than the title's calls did (with its ops), or None.
fn sweep(sw: Switches, seed: u64, rounds: usize) -> Option<String> {
    let mut rng = Rng(seed);
    for round in 0..rounds {
        let ops = ops(&mut rng);
        let made = through_loom(&ops, sw);
        if let Some(why) = lost(&given(&ops), &made) {
            return Some(format!("round {round}: {why}\nops {ops:#x?}\nmade {made:#x?}"));
        }
    }
    None
}

const COALESCE_AFTER: Switches = Switches { chain: false, chain_tex: false, coalesce: true, sync_after: true };

/// Random lists through Loom's buffering (sync after alone, the default;
/// coalesce alone; both) order at least what the title's own calls did, by
/// the model. Coalesce still joins calls (the fix splits only linked ones).
/// Must-fail controls: each planted join that drops a link (the join before
/// BARRIER-ORDER-1, the owed wait joined or left owed, a SyncAfter narrowed
/// that a later call links to) is caught by the same sweep.
#[test]
fn random_lists_order_at_least_what_the_title_calls_did() {
    larp_core::switch::set_override("LARP_DEEP_BARRIERS", Some("0"));
    PLANT.set(0);
    for (what, sw) in [("sync after", AFTER), ("coalesce", COALESCE), ("both", COALESCE_AFTER)] {
        T.with_borrow_mut(|t| *t = [0; N]);
        if let Some(why) = sweep(sw, 0x0BAD_5EED_0001, 20_000) {
            panic!("{what}: {why}");
        }
        let c = T.with_borrow(|t| *t);
        if sw.coalesce {
            assert!(c[C_COALESCED] > 1_000, "{what}: unlinked calls still join ({} joined)", c[C_COALESCED]);
        } else {
            assert_eq!(c[C_COALESCED], 0, "{what}: nothing joined with coalesce off");
        }
        if sw.sync_after {
            assert!(c[C_SYNC_AFTER] > 1_000 && c[C_DEFERRED] > 100, "{what}: the narrowing ran ({c:?})");
        }
    }
    for (what, plant, sw) in [
        ("the old join", PLANT_JOIN, AFTER),
        ("the owed wait joined or left owed", PLANT_OWED, AFTER),
        ("a linked SyncAfter narrowed", PLANT_NARROW, AFTER),
    ] {
        PLANT.set(plant);
        let found = sweep(sw, 0x0BAD_5EED_0002, 50_000);
        PLANT.set(0);
        assert!(found.is_some(), "control ({what}): the model must catch it");
    }
}

/// The model itself: a link through a stage orders work across two calls, the
/// same two entries in one call do not, and a write is visible only through
/// an entry that names it. Fails if the model ordered entries of one call
/// (it would then pass every join).
#[test]
fn the_model_orders_through_links_between_calls_only() {
    let copy_writes = Work { stage: SYNC_COPY, write: Some((0x10, ACCESS_COPY_DEST)), read: None };
    let pixel_reads = Work { stage: PIXEL, write: None, read: Some((0x10, ACCESS_SHADER_RESOURCE)) };
    let first = Ent { sync: [SYNC_COPY, SYNC_COMPUTE_SHADING], access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], mem: None };
    let second = Ent { sync: [SYNC_COMPUTE_SHADING, PIXEL], access: [ACCESS_SHADER_RESOURCE; 2], mem: None };
    let apart = [Item::Work(copy_writes), Item::Call(vec![first]), Item::Call(vec![second]), Item::Work(pixel_reads)];
    let joined = [Item::Work(copy_writes), Item::Call(vec![first, second]), Item::Work(pixel_reads)];
    let o = orders(&apart);
    assert!(o.ordered[0][1] && o.visible[0][1], "apart: through the compute stage");
    let o = orders(&joined);
    assert!(!o.ordered[0][1] && !o.visible[0][1], "joined: no link inside one call");
    assert!(lost(&apart, &joined).is_some());
    // An entry that does not name the write: ordered, not visible.
    let blind = Ent { access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], ..first };
    let o = orders(&[Item::Work(copy_writes), Item::Call(vec![blind]), Item::Call(vec![second]), Item::Work(pixel_reads)]);
    assert!(o.ordered[0][1] && !o.visible[0][1]);
}

/// BARRIER-ORDER-1 case 1 and 2: a copy writes X, call 1 "copy to compute"
/// and call 2 "compute to pixel, a read to a read" (its only use is the
/// link): later pixel work waits for the copy through the compute stage.
/// Buffered by sync after (the default) the two stay two host calls and the
/// order holds; with the old join (planted) they were one and it is lost.
#[test]
fn a_read_to_read_call_that_is_the_only_link_stays_its_own_host_call() {
    let ops = vec![
        Op::Other(Work { stage: SYNC_COPY, write: Some((0x10, ACCESS_COPY_DEST)), read: None }),
        Op::Title(vec![g([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])], vec![], vec![]),
        Op::Title(vec![g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_SHADER_RESOURCE; 2])], vec![], vec![]),
        Op::Other(Work { stage: PIXEL, write: None, read: Some((0x10, ACCESS_SHADER_RESOURCE)) }),
    ];
    for sw in [AFTER, COALESCE, COALESCE_AFTER] {
        let made = through_loom(&ops, sw);
        assert_eq!(made.iter().filter(|i| matches!(i, Item::Call(_))).count(), 2, "{sw:?}");
        assert_eq!(lost(&given(&ops), &made), None, "{sw:?}");
    }
    PLANT.set(PLANT_JOIN);
    let made = through_loom(&ops, AFTER);
    PLANT.set(0);
    assert_eq!(made.iter().filter(|i| matches!(i, Item::Call(_))).count(), 1);
    assert!(lost(&given(&ops), &made).is_some(), "control: joined, the pixel read no longer waits for the copy");
}

/// `LARP_NARROW_BARRIERS=groups` leaves out a buffer entry between two reads
/// (`crate::narrow::buffer_needs_host`). Under the strict reading such an
/// entry can be the only link between a write and a later stage: the model
/// shows the order lost when it is left out, with or without Loom. This is
/// a property of the narrowing (not of joining) that this test records; it
/// holds only where the earlier call's SyncAfter leaves out a stage that
/// later reads (on the console every call holds back all later work, so the
/// title needs no such link there).
#[test]
fn a_read_to_read_entry_left_out_can_cut_a_link() {
    let read_read = g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_SHADER_RESOURCE; 2]);
    assert!(!crate::narrow::buffer_needs_host(read_read.sync, read_read.access), "groups leaves it out");
    let mut ops = vec![
        Op::Other(Work { stage: SYNC_COPY, write: Some((0x10, ACCESS_COPY_DEST)), read: None }),
        Op::Title(vec![g([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])], vec![], vec![]),
        Op::Title(vec![read_read], vec![], vec![]),
        Op::Other(Work { stage: PIXEL, write: None, read: Some((0x10, ACCESS_SHADER_RESOURCE)) }),
    ];
    let with = given(&ops);
    ops.remove(2);
    assert!(lost(&with, &given(&ops)).is_some());
}

/// Case 3: two calls on the same texture are two host calls with coalesce
/// (one call would leave the two entries unordered) and with sync after.
#[test]
fn two_calls_on_one_texture_stay_two_host_calls() {
    let ops = vec![
        Op::Other(Work { stage: SYNC_COPY, write: Some((0x110, ACCESS_COPY_DEST)), read: None }),
        Op::Title(vec![], vec![], vec![tex([SYNC_COPY, PIXEL], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE], 0x110)]),
        Op::Title(vec![], vec![], vec![tex([PIXEL, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS], 0x110)]),
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: Some((0x110, ACCESS_UNORDERED_ACCESS)), read: None }),
    ];
    for sw in [AFTER, COALESCE, COALESCE_AFTER] {
        let made = through_loom(&ops, sw);
        assert_eq!(made.iter().filter(|i| matches!(i, Item::Call(_))).count(), 2, "{sw:?}");
        assert_eq!(lost(&given(&ops), &made), None, "{sw:?}");
    }
}

/// Case 4 and 5: calls on different resources (a texture, then a buffer of
/// `LARP_SCHED_NARROW`'s) where the second's SyncBefore meets the first's
/// SyncAfter stay two host calls with coalesce, and the order the link made
/// holds; joined anyway (planted) it is lost. Calls that do not link still
/// join.
#[test]
fn calls_on_different_resources_join_only_without_a_link() {
    let linked = vec![
        Op::Other(Work { stage: SYNC_COPY, write: Some((0x110, ACCESS_COPY_DEST)), read: None }),
        Op::Title(vec![], vec![], vec![tex([SYNC_COPY, PIXEL], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE], 0x110)]),
        Op::Title(vec![], vec![buf([PIXEL, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], 0x10)], vec![]),
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: None, read: Some((0x110, ACCESS_SHADER_RESOURCE)) }),
    ];
    let made = through_loom(&linked, COALESCE);
    assert_eq!(made.iter().filter(|i| matches!(i, Item::Call(_))).count(), 2);
    assert_eq!(lost(&given(&linked), &made), None);
    PLANT.set(PLANT_JOIN);
    let made = through_loom(&linked, COALESCE);
    PLANT.set(0);
    assert_eq!(made.iter().filter(|i| matches!(i, Item::Call(_))).count(), 1);
    assert!(lost(&given(&linked), &made).is_some(), "control: joined, the dispatch no longer waits for the copy");
    // No link (pixel after, copy before): one host call, nothing lost.
    let unlinked = vec![
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: Some((0x110, ACCESS_UNORDERED_ACCESS)), read: None }),
        Op::Title(vec![], vec![], vec![tex([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], 0x110)]),
        Op::Title(vec![g([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])], vec![], vec![]),
        Op::Other(Work { stage: PIXEL, write: None, read: Some((0x110, ACCESS_SHADER_RESOURCE)) }),
    ];
    let made = through_loom(&unlinked, COALESCE);
    assert_eq!(made.iter().filter(|i| matches!(i, Item::Call(_))).count(), 1);
    assert_eq!(lost(&given(&unlinked), &made), None);
}

/// The ops of the owed-wait cases: a copy writes, a call "copy to pixel and
/// compute" (narrowed before the dispatch, its pixel side owed), a dispatch,
/// a texture call "pixel to render target" (SyncBefore without compute: it
/// links to the narrowed pixel stage only), maybe a second dispatch, then
/// render-target work. Apart, the target work waits for the copy through
/// the pixel stage.
fn owed_ops(second_dispatch: bool) -> Vec<Op> {
    let mut ops = vec![
        Op::Other(Work { stage: SYNC_COPY, write: Some((0x10, ACCESS_COPY_DEST)), read: None }),
        Op::Title(vec![g([SYNC_COPY, PIXEL | SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])], vec![], vec![]),
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: None, read: Some((0x10, ACCESS_SHADER_RESOURCE)) }),
        Op::Title(vec![], vec![], vec![tex([PIXEL, RENDER_TARGET], [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET], [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET], 0x110)]),
    ];
    if second_dispatch {
        ops.push(Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: None, read: None }));
    }
    ops.push(Op::Other(Work { stage: RENDER_TARGET, write: Some((0x110, ACCESS_RENDER_TARGET)), read: None }));
    ops
}

/// Case 6 (the owed wait): it stands for the pixel stage narrowed away, so
/// it goes as a call of its own ahead of the texture call that links to that
/// stage, at the draw and at a dispatch between. Joined with that call or
/// left owed (planted), the target work no longer waits for the copy.
#[test]
fn the_owed_wait_goes_ahead_of_a_call_that_links_to_it() {
    for second_dispatch in [false, true] {
        let ops = owed_ops(second_dispatch);
        T.with_borrow_mut(|t| *t = [0; N]);
        let made = through_loom(&ops, AFTER);
        assert_eq!(lost(&given(&ops), &made), None, "dispatch between {second_dispatch}");
        assert_eq!(T.with_borrow(|t| t[C_OWED_APART]), 1, "dispatch between {second_dispatch}");
        PLANT.set(PLANT_OWED);
        let made = through_loom(&ops, AFTER);
        PLANT.set(0);
        assert!(lost(&given(&ops), &made).is_some(), "control, dispatch between {second_dispatch}");
    }
    // A call whose SyncBefore names compute links to the narrowed SyncAfter itself: the
    // wait joins it as before.
    let mut ops = owed_ops(false);
    ops[3] = Op::Title(vec![g([SYNC_ALL_SHADING, RENDER_TARGET], [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET])], vec![], vec![]);
    T.with_borrow_mut(|t| *t = [0; N]);
    let made = through_loom(&ops, AFTER);
    assert_eq!(lost(&given(&ops), &made), None);
    assert_eq!(T.with_borrow(|t| (t[C_OWED_APART], t[C_DEFERRED])), (0, 1));
}

/// Case 7: two buffered calls before a dispatch, the second's SyncBefore
/// (pixel, no compute) linking to the first's SyncAfter: the first is not
/// narrowed (narrowed to compute it would no longer link). Narrowed anyway
/// (planted), the target work no longer waits for the copy.
#[test]
fn a_sync_after_a_later_buffered_call_links_to_is_not_narrowed() {
    let ops = vec![
        Op::Other(Work { stage: SYNC_COPY, write: Some((0x10, ACCESS_COPY_DEST)), read: None }),
        Op::Title(vec![g([SYNC_COPY, PIXEL | SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])], vec![], vec![]),
        Op::Title(vec![], vec![], vec![tex([PIXEL, RENDER_TARGET], [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET], [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET], 0x110)]),
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: None, read: Some((0x10, ACCESS_SHADER_RESOURCE)) }),
        Op::Other(Work { stage: RENDER_TARGET, write: Some((0x110, ACCESS_RENDER_TARGET)), read: None }),
    ];
    T.with_borrow_mut(|t| *t = [0; N]);
    let made = through_loom(&ops, AFTER);
    assert_eq!(lost(&given(&ops), &made), None);
    assert_eq!(T.with_borrow(|t| (t[C_KEPT_FOR_LINK], t[C_SYNC_AFTER])), (1, 0));
    PLANT.set(PLANT_NARROW);
    let made = through_loom(&ops, AFTER);
    PLANT.set(0);
    assert!(lost(&given(&ops), &made).is_some(), "control: narrowed, the link is gone");
}

/// A record, not a fix (BARRIER-ORDER-1 left this to a decision): under the
/// same strict reading `LARP_COMPUTE_CHAIN`'s narrowing of a SyncBefore to
/// compute can cut a link too. In a chain, call p "compute wrote X, pixel
/// reads" (COMPUTE > PIXEL, UAV > SRV) and call c "pixel and compute to
/// compute" (SRV > UAV): c's SyncBefore met p's pixel SyncAfter, so a later
/// dispatch reading X waited for p's flush through c; c narrowed to compute
/// no longer links to p, and nothing else makes the write visible to the
/// dispatch. (The title's own p names no compute after: on the console every
/// call holds back all later work, so it needs no link there; on the host it
/// is ordered, Loom off, only through c.) Flip the assertion when the chain
/// keeps such links.
#[test]
fn compute_chain_narrowing_can_cut_a_link_in_the_model() {
    let ops = vec![
        Op::Title(vec![start()], vec![], vec![]),
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: Some((0x10, ACCESS_UNORDERED_ACCESS)), read: None }),
        Op::Title(vec![g([SYNC_COMPUTE_SHADING, PIXEL], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])], vec![], vec![]),
        Op::Title(vec![g([PIXEL | SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS])], vec![], vec![]),
        Op::Dispatch(Work { stage: SYNC_COMPUTE_SHADING, write: None, read: Some((0x10, ACCESS_SHADER_RESOURCE)) }),
    ];
    let made = through_loom(&ops, CHAIN);
    assert!(matches!(&made[3], Item::Call(es) if es[0].sync == [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]), "c narrowed: {made:x?}");
    assert!(lost(&given(&ops), &made).is_some(), "the model finds the cut link");
    assert_eq!(lost(&given(&ops), &through_loom(&ops, Switches::default())), None, "Loom off: nothing lost");
}
