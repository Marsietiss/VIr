use super::super::super::{TexUse, Touch};
use super::*;

const READ: bool = false;
const WRITE: bool = true;

/// A list of `frame` on the graphics queue of 1 ms; `textures` as (key, written).
fn list(number: u64, frame: u64, textures: &[(usize, bool)]) -> Kept {
    let mut touch = Touch::default();
    for &(key, write) in textures {
        touch.textures.insert(key, TexUse { write, bracket: false });
    }
    Kept {
        number,
        touch: Box::new(touch),
        frame,
        queue: crate::queues::GRAPHICS,
        picks: 0,
        views: 0,
        first: textures.iter().map(|t| (t.0, First::Other)).collect(),
        bytes: textures.iter().map(|t| (t.0, 4 << 20)).collect(),
        ran: Ran::Ms { ms: 1.0, draws: false, upscaler: false },
    }
}

fn draws(mut l: Kept) -> Kept {
    l.ran = Ran::Ms { ms: 1.0, draws: true, upscaler: false };
    l
}

fn whole(mut l: Kept, key: usize) -> Kept {
    l.first.insert(key, First::Whole);
    l
}

const DEPTH: usize = 1;
const LIGHT: usize = 2;
const CULLED: usize = 3;
const SCENE: usize = 4;

/// Three frames (the window opens in the first): each culls, draws its depth, lights from it in
/// `block` and draws on. `change` gets every list of the second and third.
fn window(change: impl Fn(u64, &str, Kept) -> Kept) -> Vec<Kept> {
    let mut lists = vec![list(0, 0, &[])];
    for frame in 1..=3 {
        for (name, textures) in [
            ("cull", &[(CULLED, WRITE)][..]),
            ("depth", &[(DEPTH, WRITE)]),
            ("light", &[(DEPTH, READ), (LIGHT, WRITE)]),
            ("shade", &[(LIGHT, READ), (SCENE, WRITE)]),
            ("draw", &[(SCENE, WRITE)]),
            ("post", &[(SCENE, READ)]),
        ] {
            let l = list(lists.len() as u64, frame, textures);
            let l = if matches!(name, "depth" | "draw") { draws(l) } else { l };
            lists.push(change(frame, name, l));
        }
    }
    lists
}

/// The depth is cleared whole before it is drawn.
fn cleared(_: u64, name: &str, l: Kept) -> Kept {
    if name == "depth" { whole(l, DEPTH) } else { l }
}

/// The block's lists by the step that frees them, then those none does.
fn parts(f: &Forward) -> [usize; 6] {
    let [a, b, c, d, e] = f.free.map(|p| p.lists);
    [a, b, c, d, e, f.no.lists]
}

fn passes(f: &Forward) -> [usize; 5] {
    f.pass.map(|p| p.lists)
}

/// The planted positive pair: `light` reads the depth the next head draws anew (a second copy parts
/// them), `shade` shares nothing with the head.
#[test]
fn the_block_is_met_against_the_next_head() {
    let f = forward(&window(cleared)).expect("a whole frame and the next head");
    assert_eq!((f.frame, f.ends, f.block), (1, [3, 4], Part { lists: 2, ms: 2.0 }));
    assert_eq!(f.head, Part { lists: 2, ms: 2.0 }, "cull and depth, up to the next block");
    assert_eq!(parts(&f), [1, 1, 0, 0, 0, 0], "{f}");
    assert_eq!(f.set, [(DEPTH, 4 << 20)]);
    assert_eq!(passes(&f), [1, 2, 2, 2, 2], "as it is the head stops at the depth: {f}");
    assert_eq!(f.stopped, [Some((8, TR)), None, None, None, None]);
    let said = f.to_string();
    for part in [
        "Of the block free: as it is 1.00 ms in 1 lists, with second copies 2.00 ms in 2 lists, and",
        "never 0.00 ms in 0 lists; second copies of 1 textures of 4.0 MB; in the way [Tr 1.00 ms]",
        "as it is 1.00 ms in 1 lists (then n=8 by Tr), with second copies 2.00 ms in 2 lists (all of it)",
    ] {
        assert!(said.contains(part), "no '{part}' in: {said}");
    }
    assert!(f.lines[0].contains("n=3 frame=1") && f.lines[0].contains("free=with second copies") && f.lines[0].contains("[8Tr]"), "{:?}", f.lines);
    assert!(f.lines[1].contains("free=as it is") && f.lines[1].contains("meets 0"), "{:?}", f.lines);
}

/// Must fail: a depth drawn on without a whole clear carries over, and no second copy parts it.
#[test]
fn a_texture_kept_over_the_frame_is_no_rename() {
    let f = forward(&window(|_, _, l| l)).unwrap();
    assert_eq!(parts(&f), [1, 0, 0, 0, 0, 1], "{f}");
    assert_eq!((f.set.len(), passes(&f)), (0, [1; 5]));
    // Nor one that is read before its clear, by any list of the next frame.
    let f = forward(&window(|frame, name, mut l| {
        if frame == 2 && name == "cull" {
            l.touch.textures.insert(DEPTH, TexUse { write: false, bracket: false });
            l.first.insert(DEPTH, First::Other);
        }
        cleared(frame, name, l)
    }))
    .unwrap();
    assert_eq!(parts(&f), [1, 0, 0, 0, 0, 1], "{f}");
}

/// The window with `change` made to its lists: [`parts`], what was in the way, and [`passes`].
fn with(change: fn(&str, &mut Kept)) -> ([usize; 6], String, [usize; 5]) {
    let f = forward(&window(|frame, name, l| {
        let mut l = cleared(frame, name, l);
        change(name, &mut l);
        l
    }))
    .unwrap();
    let causes: Vec<&str> = f.causes.iter().zip(NAMES).filter(|c| c.0.lists > 0).map(|c| c.1.1).collect();
    (parts(&f), causes.join(" "), passes(&f))
}

/// Must fail: a list that picks from the heap passes nothing that writes there, textures as well as
/// buffers, until its kind of pick is named; then it does, and no other kind is freed with it.
#[test]
fn a_pick_is_the_whole_heap_until_it_is_named() {
    // (`light` and `shade` write textures, no buffer: the old rule let these by)
    assert_eq!(with(|name, l| l.views = if name == "cull" { DRAW_PICKS } else { 0 }), ([0, 0, 2, 0, 0, 0], "Tr Pd".into(), [0, 0, 2, 2, 2]));
    assert_eq!(with(|name, l| l.views = if name == "depth" { LANE_PICKS } else { 0 }), ([0, 0, 0, 2, 0, 0], "Tr Pl".into(), [1, 1, 1, 2, 2]));
    const BOTH: u8 = DRAW_PICKS | LANE_PICKS;
    assert_eq!(with(|name, l| l.views = if name == "cull" { BOTH } else { 0 }).0, [0, 0, 0, 2, 0, 0]);
    // The other way round: the block picks and the head writes what it may have picked (`cull`'s
    // target; the depth has a second copy).
    assert_eq!(with(|name, l| l.views = if name == "shade" { DRAW_PICKS } else { 0 }), ([0, 1, 0, 0, 1, 0], "Tr Q".into(), [0, 0, 0, 0, 2]));
    // Nothing written but what has a second copy: the picks meet nothing.
    let alone: fn(&str, &mut Kept) = |name, l| {
        l.views = if name == "depth" { LANE_PICKS } else { 0 };
        if name != "depth" {
            l.touch.textures.values_mut().for_each(|u| u.write = false);
        }
    };
    assert_eq!(with(alone).0, [1, 1, 0, 0, 0, 0]);
}

/// Must fail: each of the other reasons keeps a list where it is at every step, under its own name.
#[test]
fn every_refusal_is_told_apart() {
    // Memory by address: no matter while nobody stores,
    assert_eq!(with(|name, l| l.picks |= if name == "cull" { MEMORY } else { 0 }).0, [1, 1, 0, 0, 0, 0]);
    // refused where the other does, by a store or by a range it is known to write, either way round.
    let store: fn(&str, &mut Kept) = |name, l| match name {
        "cull" => l.picks |= MEMORY,
        "shade" => l.picks |= STORES,
        _ => {}
    };
    let written: fn(&str, &mut Kept) = |name, l| match name {
        "cull" => l.picks |= MEMORY,
        "shade" => drop(l.touch.writes.insert(70, vec![(0, 64)])),
        _ => {}
    };
    let turned: fn(&str, &mut Kept) = |name, l| match name {
        "cull" => l.picks |= STORES,
        "shade" => l.picks |= MEMORY,
        _ => {}
    };
    for change in [store, written, turned] {
        assert_eq!(with(change), ([0, 1, 0, 0, 0, 1], "Tr M".into(), [0; 5]));
    }
    // A range the block reads and the head writes; and a copy both name that the head may store to.
    let range: fn(&str, &mut Kept) = |name, l| match name {
        "cull" => drop(l.touch.writes.insert(70, vec![(0, 64)])),
        "shade" => drop(l.touch.reads.insert(70, vec![(32, 48)])),
        _ => {}
    };
    assert_eq!(with(range), ([0, 1, 0, 0, 0, 1], "Tr R".into(), [0; 5]));
    let held: fn(&str, &mut Kept) = |name, l| match name {
        "cull" => {
            l.picks |= STORES;
            l.touch.held.insert(90);
        }
        "shade" => drop(l.touch.held.insert(90)),
        _ => {}
    };
    assert_eq!(with(held), ([0, 1, 0, 0, 0, 1], "Tr H".into(), [0; 5]));
    let rays: fn(&str, &mut Kept) = |name, l| match name {
        "cull" => l.touch.rt_write = true,
        "shade" => l.touch.rt_read = true,
        _ => {}
    };
    assert_eq!(with(rays), ([0, 1, 0, 0, 0, 1], "Tr O".into(), [0; 5]));
}

/// The file of a census of the programs, by the first 16 digits of their names; what is no line of
/// it says nothing of a program.
#[test]
fn the_picks_file_is_read() {
    use super::super::{classes, key_of};
    let read = classes("00167d58cc5a78d7 draw\r\nabcdef0123456789 lane\n0000000000000001 none\n\n# note\n0000000000000002 maybe\nshort lane");
    let of = |hash: &str| key_of(hash).and_then(|k| read.get(&k).copied());
    assert_eq!((read.len(), of("00167d58cc5a78d7-ms64"), of("abcdef0123456789")), (3, Some(DRAW_PICKS), Some(LANE_PICKS)));
    assert_eq!((of("0000000000000001"), of("0000000000000002"), of("short")), (Some(0), None, None));
}

/// What the next head reads by name of what was written from the block on is listed, once, with who
/// wrote it last and who reads it first; what has a second copy is none.
#[test]
fn what_is_carried_over_is_named() {
    let of = |change: fn(&str, &mut Kept)| {
        let f = forward(&window(|frame, name, l| {
            let mut l = cleared(frame, name, l);
            change(name, &mut l);
            l
        }))
        .unwrap();
        f.lines.into_iter().filter(|l| l.contains("carries")).collect::<Vec<_>>()
    };
    assert!(of(|_, _| {}).is_empty(), "the depth is drawn anew");
    // Lights written in the block and again behind it, read by both lists of the next head.
    let lights = of(|name, l| match name {
        "light" | "post" => drop(l.touch.writes.insert(70, vec![(0x1000, 0x2800)])),
        "cull" | "depth" => drop(l.touch.reads.insert(70, vec![(0x1800, 0x3000)])),
        _ => {}
    });
    assert_eq!(lights, ["frame=1 carries 4096 bytes at 0x1800: written by n=6, read by n=7 of the next head"]);
    // A texture: the last frame's picture, read by the next head.
    let scene = of(|name, l| {
        if name == "cull" {
            l.touch.textures.insert(SCENE, TexUse { write: false, bracket: false });
        }
    });
    assert_eq!(scene, ["frame=1 carries a texture of 4.0 MB (0x4): written by n=5, read by n=7 of the next head"]);
    // Must fail: memory beside it, and what only the head writes, is no carry.
    let none = of(|name, l| match name {
        "light" => drop(l.touch.writes.insert(70, vec![(0x1000, 0x1800)])),
        "cull" => {
            l.touch.reads.insert(70, vec![(0x1800, 0x3000)]);
            l.touch.writes.insert(70, vec![(0x1000, 0x1800)]);
        }
        _ => {}
    });
    assert!(none.is_empty(), "{none:?}");
}

/// What is sent after the block counts for how far the head may pass.
#[test]
fn the_head_passes_the_rest_of_the_frame_too() {
    let f = forward(&window(|frame, name, l| {
        let mut l = cleared(frame, name, l);
        if name == "post" {
            l.touch.textures.insert(CULLED, TexUse { write: false, bracket: false });
        }
        l
    }))
    .unwrap();
    assert_eq!(parts(&f), [1, 1, 0, 0, 0, 0], "the block itself is as free as before");
    assert_eq!((passes(&f), f.stopped.map(|s| s.unwrap().0)), ([0; 5], [7; 5]), "{f}");
}

/// The upscaler's list, longer than the lighting, is no part of a block; nor is what comes before
/// the first draws or behind the last.
#[test]
fn the_block_is_the_lighting() {
    let f = forward(&window(|frame, name, l| {
        let mut l = cleared(frame, name, l);
        match name {
            "shade" => l.ran = Ran::Ms { ms: 6.0, draws: false, upscaler: true },
            "cull" | "post" => l.ran = Ran::Ms { ms: 9.0, draws: false, upscaler: false },
            _ => {}
        }
        l
    }))
    .unwrap();
    assert_eq!((f.ends, f.block.lists), ([3, 3], 1), "{f}");
}

/// Must fail: without the next frame's head, or without a block, there is nothing to say.
#[test]
fn a_window_without_both_frames_says_nothing() {
    let cut = |frames: u64| window(cleared).into_iter().filter(|l| l.frame < frames).collect::<Vec<_>>();
    assert!(forward(&[]).is_none() && forward(&cut(1)).is_none() && forward(&cut(2)).is_none());
    assert!(forward(&cut(3)).is_some());
    assert!(forward(&window(|_, _, l| draws(l))).is_none());
}

#[test]
fn a_clear_or_barrier_is_whole_only_over_all_of_the_texture() {
    use super::super::all_of;
    const ALL: u32 = u32::MAX;
    for (sub, shape, all) in [
        ([ALL, 0, 0, 0, 0, 0], [4, 6, 2], true),
        ([0, 0, 0, 0, 0, 0], [1, 1, 1], true),
        ([0, 0, 0, 0, 0, 0], [4, 1, 1], false),
        ([0, 4, 0, 6, 0, 2], [4, 6, 2], true),
        ([0, 4, 0, 6, 0, 1], [4, 6, 2], false),
        ([1, 3, 0, 6, 0, 2], [4, 6, 2], false),
    ] {
        assert_eq!(all_of(sub, shape), all, "{sub:?} of {shape:?}");
    }
}

/// The marks as `crate::cardzones::span_of` writes them.
#[test]
fn a_list_is_known_by_its_marks() {
    use super::super::ran;
    let of = |marks| match ran(2_000_000, 1_000_000_000, marks) {
        Ran::Ms { ms, draws, upscaler } if ms == 2.0 => (draws, upscaler),
        other => panic!("{other:?}"),
    };
    assert_eq!(of("c.2dc364df*3:100,l.copies*1:4"), (false, false));
    assert_eq!(of("c.2dc364df*3:100,d*7:100"), (true, false));
    assert_eq!(of("o.draws_3440x1440__3_targets_a*7:100"), (true, false));
    assert_eq!(of("c.2dc364df*3:100,l.DLSS_upscaling*1:100"), (false, true));
    // (the marks' own words)
    assert_eq!(crate::dlss::CARD_UPSCALING, "layer: DLSS upscaling");
}
