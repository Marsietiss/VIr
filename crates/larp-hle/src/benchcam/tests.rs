use super::fly::{ConsistentMode, Pose};
use super::*;

const FLIGHT: Pose = Pose { x: -2560.0, y: -6000.0, z: 20.0, yaw: 1.2, pitch: 0.2 };
const TITLES: Pose = Pose { x: -2590.0, y: -6056.0, z: 8.0, yaw: 0.3, pitch: -0.1 };

/// The camera as the title makes it: 0xB0 bytes, the rest of them 0xAB.
fn camera(pose: Pose, fov: f32) -> Box<[u8; 0xb0]> {
    let mut b = Box::new([0xabu8; 0xb0]);
    b[..0x40].copy_from_slice(&fly::frame_bytes(pose, false).expect("a pose"));
    b[fly::FOV_AT..fly::FOV_AT + 4].copy_from_slice(&fov.to_le_bytes());
    b
}

fn hand(hook: unsafe extern "C" fn(*mut Regs), frame: &mut [u8; 0xb0]) {
    // SAFETY: registers are plain numbers.
    let mut regs: Regs = unsafe { std::mem::zeroed() };
    regs.rdx = frame.as_mut_ptr() as u64;
    // SAFETY: rdx is a camera of 0xB0 bytes, as at the title's call.
    unsafe { hook(&mut regs) };
}

/// What the hook does to a camera and to the title's copy, in each mode, flying and not.
fn check_hook(hook: unsafe extern "C" fn(*mut Regs)) -> Result<(), String> {
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    let ours = fly::frame_bytes(FLIGHT, false).expect("a pose");
    let run = |mode, flying: bool| {
        let (mut frame, mut global) = (camera(TITLES, 30.0), camera(TITLES, 30.0));
        fly::install_consistent(mode, global.as_mut_ptr() as usize);
        fly::set_flying(false);
        // The title's field of view before the flight is the one held.
        let mut before = camera(TITLES, 39.0);
        hand(hook, &mut before);
        assert_eq!(*before, *camera(TITLES, 39.0), "no flight: the camera goes through as it is");
        if flying {
            fly::begin(FLIGHT, None, false);
        }
        let was = (frame.clone(), global.clone());
        hand(hook, &mut frame);
        let rendered = fly::rendered();
        fly::set_flying(false);
        fly::install_consistent(ConsistentMode::Off, 0);
        (frame, global, was, rendered)
    };
    let (frame, global, was, _) = run(ConsistentMode::Off, true);
    if frame[..0x40] != ours || frame[0x40..] != was.0[0x40..] {
        return Err("off, flying: not exactly the rows and the place are ours".into());
    }
    if global != was.1 {
        return Err("off, flying: the title's copy was touched".into());
    }
    let (frame, global, was, rendered) = run(ConsistentMode::On, false);
    if (frame, global) != was {
        return Err("on, no flight: something was written".into());
    }
    if rendered.is_none_or(|r| (r.0.x - TITLES.x).abs() > 0.01 || r.1 != 30.0) {
        return Err("what the viewport was given was not noted".into());
    }
    let (frame, global, was, rendered) = run(ConsistentMode::On, true);
    if frame[..0x40] != ours || global[..0x40] != ours {
        return Err("on, flying: the camera or its copy is not ours".into());
    }
    let fov = fly::FOV_AT..fly::FOV_AT + 4;
    if global[fov.clone()] != 39f32.to_le_bytes() || frame[fov.clone()] != global[fov.clone()] {
        return Err("on, flying: the field of view is not held".into());
    }
    if global[0x40..0x50] != was.1[0x40..0x50] || global[0x54..] != was.1[0x54..] || frame[0x54..] != was.0[0x54..] {
        return Err("on, flying: more than rows, place and field of view changed".into());
    }
    if rendered.is_none_or(|r| (r.0.x - FLIGHT.x).abs() > 0.01 || r.1 != 39.0) {
        return Err("on, flying: the camera noted is not ours".into());
    }
    Ok(())
}

#[test]
fn the_hook_replaces_the_camera_in_flight_and_only_then() {
    check_hook(on_camera).expect("the hook");
}

/// Must fail: a hook that writes the title's copy in any mode, and one that never does.
#[test]
fn the_hooks_check_catches_wrong_hooks() {
    unsafe extern "C" fn any_mode(regs: *mut Regs) {
        // SAFETY: the test's camera.
        let frame = unsafe { &mut *((*regs).rdx as *mut [u8; fly::WIDE]) };
        consistent(frame);
        fly::note_rendered(frame);
    }
    unsafe extern "C" fn no_copy(regs: *mut Regs) {
        // SAFETY: the test's camera.
        let frame = unsafe { &mut *((*regs).rdx as *mut [u8; fly::WIDE]) };
        fly::on_frame((&mut frame[..0x40]).try_into().unwrap());
        fly::note_rendered(frame);
    }
    assert!(check_hook(any_mode).is_err());
    assert!(check_hook(no_copy).is_err());
}

/// The instructions compared reach the addresses used.
#[test]
fn the_sites_reach_the_addresses() {
    let reach = |at: usize, b: &[u8]| {
        let far = i32::from_le_bytes(b[b.len() - 4..].try_into().unwrap());
        (at as i64 + b.len() as i64 + i64::from(far)) as usize
    };
    assert!(callhook::is_call_to(&CALL_BYTES[CALL_BEFORE..], CALL, TARGET));
    assert!(!callhook::is_call_to(&CALL_BYTES[CALL_BEFORE..], CALL + 1, TARGET), "the control");
    assert_eq!(reach(GLOBAL_LEA, &GLOBAL_LEA_BYTES), fly::GLOBAL_RVA);
    assert_eq!(reach(SCALE_READ, &SCALE_READ_BYTES), SCALE);
}

/// Off, and an image that is not as expected: nothing is placed and everything is refused.
#[test]
fn without_the_switch_or_the_build_nothing_is_placed() {
    assert!(!asked(), "the tests run without LARP_BENCH_CAM");
    let image = vec![0u8; 4096];
    // SAFETY: only the size is looked at.
    unsafe {
        install(BUILD_1_0_2_1, image.as_ptr() as usize, image.len());
        assert!(place(image.as_ptr() as usize, image.len()).is_err());
    }
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    assert!(!on() && player_read().is_none());
    assert!(begin(Wanted::default(), true).unwrap_err().contains("LARP_BENCH_CAM=1"));
    assert!(hold_angles(None, None).unwrap_err().contains("LARP_BENCH_CAM=1"));
    assert!(set_time_scale(1.0).unwrap_err().contains("LARP_BENCH_CAM=1"));
}

/// What is not given comes from the camera there is; with none seen all of it is wanted.
#[test]
fn a_place_is_filled_from_the_camera_there_is() {
    let w = Wanted { z: Some(900.0), pitch: Some(-1.0), ..Wanted::default() };
    assert_eq!(w.pose(Some(TITLES)), Ok(Pose { z: 900.0, pitch: -1.0, ..TITLES }));
    assert!(w.pose(None).unwrap_err().contains("not seen yet"));
    let all = Wanted { x: Some(1.0), y: Some(2.0), z: Some(3.0), yaw: Some(0.0), pitch: Some(0.0), fov: None };
    assert!(all.pose(None).is_ok());
    assert!(Wanted { x: Some(f64::NAN), ..all }.pose(None).is_err());
    assert!(Wanted { x: Some(1.0e9), ..all }.pose(Some(TITLES)).is_err(), "farther than the title's cells reach");
}

/// The flight's keys are the title's unless keys fly and the menu is closed; what is left stays.
#[test]
fn the_flights_keys_are_taken_only_while_keys_fly() {
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    let all = [b'W', b'E', 0xa0, 0x20, b'F'];
    let left = |blocked: bool| {
        let mut keys = all.to_vec();
        take_keys(&mut keys, |&vk| vk, blocked);
        (keys, KEYS.load(Relaxed))
    };
    fly::set_flying(false);
    assert_eq!(left(false), (all.to_vec(), 0), "no flight");
    fly::begin(FLIGHT, None, false);
    assert_eq!(left(false), (all.to_vec(), 0), "a held camera: the keys move the player");
    assert!(!takes_look(1.0, 0.0), "and the mouse the title's camera");
    fly::begin(FLIGHT, None, true);
    assert_eq!(left(false), (vec![b'E', b'F'], 1 | 64 | 16));
    assert_eq!(left(true), (all.to_vec(), 0), "the menu has the input");
    assert!(takes_look(0.1, 0.0));
    fly_tick(0, 0.0);
    assert!((fly::pose().unwrap().yaw - 1.3).abs() < 1e-5, "the mouse turned the flight");
    fly::set_flying(false);
}

#[test]
fn the_keys_move_along_the_view() {
    let i = fly_input(1 | 8 | 32 | 64);
    assert_eq!((i.forward, i.strafe, i.up, i.fast), (1.0, -1.0, -1.0, true));
    assert_eq!(fly_input(1 | 2), fly::Input::default(), "both ways: neither");
}

/// A held camera does not move, whatever the keys and the mouse do; a flown one does (the control).
#[test]
fn a_held_camera_stays_exactly_where_it_was_put() {
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    for (by_keys, moves) in [(false, false), (true, true)] {
        fly::begin(FLIGHT, None, by_keys);
        for _ in 0..50 {
            takes_look(0.01, 0.0);
            fly_tick(1, 0.008);
        }
        assert_eq!(fly::pose() != Some(FLIGHT), moves);
        assert_eq!(fly::observed_fly().1 > 0, moves);
    }
    fly::set_flying(false);
}

/// The scale is written once, at the next camera, and only over a scale.
#[test]
fn a_time_scale_is_written_once_over_a_scale() {
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    let there = Box::leak(Box::new(1.0f32)) as *mut f32;
    assert!(time_scale().is_none(), "its place is not known");
    SCALE_AT.store(there as usize, Relaxed);
    SCALE_ASKED.store(0.5f32.to_bits(), Relaxed);
    write_scale();
    assert_eq!((time_scale(), SCALE_ASKED.load(Relaxed)), (Some(0.5), 0));
    // SAFETY: ours.
    unsafe { there.write_volatile(1.0e9) };
    SCALE_ASKED.store(0.5f32.to_bits(), Relaxed);
    write_scale();
    // SAFETY: ours.
    assert_eq!((time_scale(), unsafe { there.read_volatile() }), (None, 1.0e9), "no scale there: left alone");
    SCALE_AT.store(0, Relaxed);
}
