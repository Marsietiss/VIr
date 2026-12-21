use super::*;

fn switch(name: &str, value: Option<&str>, choices: &[&str]) -> LiveSwitch {
    LiveSwitch {
        name: name.into(),
        value: value.map(str::to_owned),
        choices: choices.iter().map(|c| (*c).to_owned()).collect(),
        about: "what it does".into(),
    }
}

/// A world in which every row has something to ask for.
fn world() -> Seen {
    Seen {
        mode: "off",
        follow: follow::Mode::Off,
        consistent: fly::ConsistentMode::On,
        nocine: true,
        port: true,
        clock: Some((7, 5, false)),
        weather: Some(("3 CLOUDS".into(), false)),
        weathers: 12,
        scale: Some(1.0),
        player: Some([10.0, 20.0, 30.0, 90.0]),
        camera: Some([100.0, 200.0, 300.0]),
        switches: vec![switch("fog", Some("title"), &["default", "low", "high"]), switch("card_times", None, &["on", "off"])],
    }
}

/// A menu and its clock; each poll looks at [`world`].
struct Bench {
    menu: Menu,
    now: Instant,
    settings: bool,
    held_back: bool,
}

impl Bench {
    fn new() -> Bench {
        Bench { menu: Menu::new(), now: Instant::now(), settings: false, held_back: false }
    }

    fn poll(&mut self, fly_key: bool, menu_key: bool, held: u32) -> (Step, Screen) {
        self.now += Duration::from_millis(4);
        let keys: &[u8] = if held == 0 { &[] } else { &[0x0d] };
        let (settings, held_back, now) = (self.settings, self.held_back, self.now);
        let polled = Polled { fly_key, menu_key, held, buttons: 0, keys, settings, held_back, now };
        let step = self.menu.step(&polled, |_| world());
        (step, self.menu.draw(now))
    }

    /// Opened, with nothing held any more.
    fn open() -> Bench {
        let mut b = Bench::new();
        assert!(matches!(b.poll(false, true, 0), (Step { ours: true, .. }, Screen::Show(_))), "F2 shows it");
        b.poll(false, false, 0);
        b
    }

    /// A press and its release: what it asks for.
    fn press(&mut self, action: u32) -> Option<Do> {
        let asked = self.poll(false, false, action).0.todo;
        self.poll(false, false, 0);
        asked
    }
}

fn line(act: &Option<Do>) -> &str {
    match act {
        Some(Do::Port(_, line)) => line,
        other => panic!("no line: {other:?}"),
    }
}

/// With the switch off no key is taken or looked at and nothing is drawn. Must fail with it on (the
/// control): there F2 and F3 are taken, the menu shows and the camera flies.
#[test]
fn the_keys_are_read_only_with_the_bench_camera_on() {
    let _settings = crate::settings::test_globals();
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    crate::settings::set_menu_open_for_test(false);
    let typed = [FLY_KEY, b'W', MENU_KEY];
    fly::set_hooked(false);
    fly::set_flying(false);
    *menu() = Menu::new();
    for _ in 0..3 {
        let mut keys = typed.to_vec();
        assert!(!poll(&mut keys, |k| *k, |_| panic!("the input is not looked at")));
        assert_eq!(keys, typed);
    }
    {
        let m = menu();
        assert!(!m.open && !m.was_fly && !m.was_menu && m.shown.is_none() && m.notice.is_none() && !is_open());
    }
    assert!(!fly::flying());

    let mut frame = [0u8; fly::WIDE];
    let at = fly::Pose { x: 5.0, y: 6.0, z: 7.0, yaw: 0.5, pitch: 0.0 };
    frame[..0x40].copy_from_slice(&fly::frame_bytes(at, false).expect("a pose"));
    frame[fly::FOV_AT..fly::FOV_AT + 4].copy_from_slice(&50f32.to_le_bytes());
    fly::on_frame_consistent(&mut frame, None);
    fly::set_hooked(true);
    let on = |typed: &[u8]| {
        let mut keys = typed.to_vec();
        let ours = poll(&mut keys, |k| *k, |keys| (0, 0, keys.to_vec()));
        (ours, keys)
    };
    assert_eq!(on(&[FLY_KEY, b'W']), (false, vec![b'W']), "the key is ours, the title has the rest");
    assert!(fly::by_keys() && fly::pose().is_some_and(|p| (p.x - 5.0).abs() < 0.1), "it flies from the title's camera");
    assert!(menu().shown.is_some(), "and says so");
    on(&[FLY_KEY]);
    assert!(fly::by_keys(), "a key held is one press");
    on(&[]);
    on(&[FLY_KEY]);
    assert!(!fly::flying(), "the second press ends it");
    assert_eq!(on(&[MENU_KEY, b'W']), (true, vec![b'W']));
    assert!(is_open() && menu().open);
    // The settings menu comes first.
    crate::settings::set_menu_open_for_test(true);
    on(&[FLY_KEY]);
    assert!(!is_open() && !fly::flying());
    crate::settings::set_menu_open_for_test(false);
    on(&[]);
    on(&[MENU_KEY]);
    on(&[]);
    on(&[MENU_KEY]);
    on(&[]);
    assert!(!is_open() && menu().shown.is_none());
    fly::set_hooked(false);
    *menu() = Menu::new();
}

#[test]
fn the_menu_opens_steps_and_closes() {
    let mut b = Bench::open();
    assert_eq!(line(&b.press(RIGHT)), r#"{"cmd":"camhold","on":true}"#, "off, camhold, freecam");
    assert_eq!(line(&b.press(LEFT)), r#"{"cmd":"freecam","on":true}"#);
    assert_eq!(b.press(DOWN), None, "the cursor asks for nothing");
    assert_eq!(line(&b.press(CONFIRM)), r#"{"cmd":"follow","mode":"behind"}"#);
    b.press(UP);
    b.press(UP);
    assert_eq!(b.menu.at[CAMERA], b.menu.lines().len() - 1, "round the end");
    b.press(NEXT_PAGE);
    assert_eq!(b.menu.page, TELEPORT);
    b.press(PREV_PAGE);
    b.press(PREV_PAGE);
    assert_eq!(b.menu.page, 2);
    assert_eq!(line(&b.press(RIGHT)), r#"{"cmd":"set_switch","name":"fog","value":"low"}"#, "`title` is the default");
    // Esc: the title gets nothing until the key is up.
    let (step, screen) = b.poll(false, false, BACK);
    assert!(step.ours && !b.menu.open && screen == Screen::Hide);
    assert!(b.poll(false, false, BACK).0.ours, "still held");
    assert!(!b.poll(false, false, 0).0.ours);
    let (step, screen) = b.poll(false, false, CONFIRM);
    assert!(!step.ours && step.todo.is_none() && screen == Screen::Keep, "closed: Enter is the title's");
    b.poll(false, true, 0);
    b.poll(false, false, 0);
    assert!(b.menu.open);
    b.poll(false, true, 0);
    assert!(!b.menu.open, "F2 closes it too");
}

/// The settings menu draws at the same place: its panel must not be taken away. The pipelines' screen
/// does not (the control): there ours is hidden.
#[test]
fn what_the_settings_menu_drew_stays() {
    for (settings, then) in [(true, Screen::Keep), (false, Screen::Hide)] {
        let mut b = Bench::open();
        (b.settings, b.held_back) = (settings, !settings);
        let (step, screen) = b.poll(true, false, CONFIRM);
        assert!(!b.menu.open && !step.fly && step.todo.is_none(), "the keys are not ours meanwhile");
        assert_eq!(screen, then);
        (b.settings, b.held_back) = (false, false);
        assert!(!b.poll(true, false, 0).0.fly, "a key held over it is no press");
    }
}

#[test]
fn a_direction_repeats_and_enter_does_not() {
    let mut b = Bench::open();
    let mut count = |action: u32| {
        let asked = (0..200).filter(|_| b.poll(false, false, action).0.todo.is_some()).count();
        b.poll(false, false, 0);
        asked
    };
    assert_eq!(count(CONFIRM), 1);
    // 800 ms: at once, after 350 ms, then every 90 ms.
    assert!((5..=7).contains(&count(RIGHT)), "held right");
}

#[test]
fn a_notice_goes_by_itself() {
    let mut b = Bench::new();
    let (step, screen) = b.poll(true, false, 0);
    assert!(step.fly && !step.ours && screen == Screen::Keep);
    b.menu.say("free camera off".into(), b.now);
    assert!(matches!(b.poll(true, false, 0).1, Screen::Show(_)));
    assert_eq!(b.poll(false, false, 0).1, Screen::Keep);
    b.now += NOTICE;
    assert_eq!(b.poll(false, false, 0).1, Screen::Hide);
    // With the menu open it is the menu's note, and the panel stays.
    let mut b = Bench::open();
    b.menu.say("free camera off".into(), b.now);
    b.now += NOTICE;
    b.poll(false, false, 0);
    assert!(b.menu.open && b.menu.shown.is_some() && b.menu.note == "free camera off");
}

#[test]
fn the_time_is_set_to_whole_steps() {
    let at = |h, m, frozen| {
        let lines = camera_lines(&Seen { clock: Some((h, m, frozen)), ..world() });
        let of = |label: &str| lines.iter().find(|l| l.label == label).cloned().unwrap_or_else(|| panic!("{label}"));
        let times = |l: &Line| [&l.left, &l.right].map(|a| line(a).to_owned());
        (times(&of("Set the time by an hour")), times(&of("Set the time by ten minutes")), of("Clock"))
    };
    let want = |t: &str, frozen: bool| format!(r#"{{"cmd":"clock","time":"{t}","freeze":{frozen}}}"#);
    let (hours, tens, clock) = at(7, 5, false);
    assert_eq!(hours, [want("07:00", false), want("08:00", false)]);
    assert_eq!(tens, [want("07:00", false), want("07:10", false)]);
    assert_eq!((clock.value.as_str(), line(&clock.enter)), ("runs, 07:05", r#"{"cmd":"clock","freeze":true}"#));
    let (hours, tens, clock) = at(0, 0, true);
    assert_eq!(hours, [want("23:00", true), want("01:00", true)], "a frozen clock stays so");
    assert_eq!(tens, [want("23:50", true), want("00:10", true)]);
    assert_eq!((clock.value.as_str(), line(&clock.enter)), ("frozen at 00:00", r#"{"cmd":"clock","freeze":false}"#));
    assert_eq!(at(23, 55, false).1[1], want("00:00", false));
    assert_eq!(time_of("2026-12-20 07:05:33"), Some((7, 5)));
    assert_eq!(time_of("no clock"), None);
    let unknown = camera_lines(&Seen { clock: None, ..world() });
    assert!(unknown.iter().any(|l| l.value == "-" && l.enter.is_none()), "no clock: nothing to ask");
}

#[test]
fn the_weather_steps_from_the_one_forced() {
    let asked = |weather: &str, forced: bool| {
        let lines = camera_lines(&Seen { weather: Some((weather.into(), forced)), ..world() });
        let l = lines.into_iter().find(|l| l.label == "Weather").expect("a row");
        [&l.left, &l.right].map(|a| line(a).to_owned())
    };
    let w = |v: &str| format!(r#"{{"cmd":"clock","weather":"{v}"}}"#);
    assert_eq!(asked("3 CLOUDS", false), [w("11"), w("0")], "the title's own stands before the first");
    assert_eq!(asked("3 CLOUDS", true), [w("2"), w("4")]);
    assert_eq!(asked("3 CLOUDS > 7 RAIN 40%", true), [w("6"), w("8")]);
    assert_eq!(asked("11 #0123abcd", true), [w("10"), w("off")]);
}

/// Every row's line is one the port carries out: it does, or says that the part is not placed here.
/// Must fail for a line the port cannot read (the control).
#[test]
fn the_port_takes_every_line() {
    // Two states, so that every ring is stepped onto each of its values.
    let worlds = [
        world(),
        Seen {
            mode: "freecam",
            follow: follow::Mode::Behind,
            consistent: fly::ConsistentMode::Off,
            nocine: false,
            clock: Some((23, 55, true)),
            weather: Some(("0 EXTRASUNNY".into(), true)),
            scale: Some(0.25),
            ..world()
        },
    ];
    let mut lines: Vec<String> = Vec::new();
    for l in worlds.iter().flat_map(camera_lines).chain(teleport_lines(&world(), Some([1.0, 2.0, 3.0, 4.0]))) {
        for act in [l.left, l.right, l.enter].into_iter().flatten() {
            if let Do::Port(_, line) = act
                && !lines.contains(&line)
            {
                lines.push(line);
            }
        }
    }
    for part in [
        r#""camhold","on":true"#, r#""freecam","on":true"#, r#""freecam","on":false"#, r#""mode":"behind""#,
        r#""mode":"ground""#, r#""mode":"near""#, r#""nocine","on":true"#, r#""nocine","on":false"#, r#""freeze":true"#,
        r#""freeze":false"#, r#""weather":"off""#, r#""scale":0.1"#, r#""teleport""#,
    ] {
        assert!(lines.iter().any(|l| l.contains(part)), "no row asks for {part}");
    }
    let _one = fly::GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    let (was, frames) = (nocine::snapshot().0.on, fly::consistent_mode());
    let mut frame = [0u8; fly::WIDE];
    let at = fly::Pose { x: 5.0, y: 6.0, z: 7.0, yaw: 0.5, pitch: 0.0 };
    frame[..0x40].copy_from_slice(&fly::frame_bytes(at, false).expect("a pose"));
    fly::set_flying(false);
    fly::on_frame_consistent(&mut frame, None);
    fly::set_hooked(true);
    let taken = |line: &str| match crate::control::from_menu(line) {
        Ok(_) => true,
        Err(why) => {
            ["LARP_TELEPORT", "LARP_BENCH_CLOCK", "no time scale", "cannot be moved"].iter().any(|part| why.contains(part))
        }
    };
    for line in &lines {
        assert!(taken(line), "{line}");
    }
    for bad in [r#"{"cmd":"freecam","on":"yes"}"#, r#"{"cmd":"clock","time":"25:00"}"#, r#"{"cmd":"fly"}"#, "{"] {
        assert!(!taken(bad), "{bad}");
    }
    super::super::end();
    fly::set_consistent_mode(frames).expect("the hook is on");
    nocine::set(|c| c.on = was);
    fly::set_hooked(false);
}

#[test]
fn a_later_press_takes_the_place_of_one_that_waits() {
    let mut waiting = Vec::new();
    let time = |t: &str| Do::Port("time", t.into());
    queue(&mut waiting, time("08:00"));
    queue(&mut waiting, Do::Port("", "a".into()));
    queue(&mut waiting, time("09:00"));
    queue(&mut waiting, Do::Port("", "a".into()));
    assert_eq!(waiting, [time("09:00"), Do::Port("", "a".into()), Do::Port("", "a".into())]);
    for _ in 0..2 * MOST {
        queue(&mut waiting, Do::Nudge([0.0, 50.0, 0.0]));
    }
    assert_eq!(waiting.len(), MOST);
}

#[test]
fn a_nudge_goes_from_where_the_player_stands_then() {
    let nudge = Do::Nudge([0.0, 50.0, 0.0]);
    assert!(carry_out(&nudge, || None).unwrap_err().contains("no player"));
    let why = carry_out(&nudge, || Some([1.5, 2.0, 3.0, 90.0])).unwrap_err();
    assert!(why.contains("LARP_TELEPORT"), "asked, and not placed here: {why}");
    assert_eq!(go_line([1.5, 52.0], Some(3.0), 90.0), r#"{"cmd":"teleport","x":1.5,"y":52,"z":3,"heading":90}"#);
    assert_eq!(go_line([1.5, 52.0], None, 0.0), r#"{"cmd":"teleport","x":1.5,"y":52,"heading":0}"#);
}

#[test]
fn a_place_is_remembered() {
    let mut b = Bench::open();
    b.press(NEXT_PAGE);
    b.press(DOWN);
    assert_eq!(b.press(CONFIRM), None, "none yet");
    b.press(UP);
    assert_eq!(b.press(CONFIRM), None, "nothing is asked of the title");
    b.press(DOWN);
    assert_eq!(line(&b.press(CONFIRM)), r#"{"cmd":"teleport","x":10,"y":20,"z":30,"heading":90}"#);
}

#[test]
fn coordinates_are_read_from_text() {
    assert_eq!(place_in(" (-115.5, 3460, 4.2) \n"), Ok(([-115.5, 3460.0], Some(4.2))));
    assert_eq!(place_in("1 2"), Ok(([1.0, 2.0], None)));
    for bad in ["", "1", "1,2,3,4", "a, b", "NaN, 1", "1e9, 0", "1, 2, 20000"] {
        assert!(place_in(bad).is_err(), "{bad}");
    }
}

/// A switch that does not say what it is shows what this menu gave it.
#[test]
fn a_switch_steps_from_what_it_was_given() {
    let s = world();
    let of = |set: &[(String, String)]| switch_lines(&s, set).pop().expect("a row");
    let first = of(&[]);
    assert_eq!((first.value.as_str(), line(&first.right)), ("as launched", r#"{"cmd":"set_switch","name":"card_times","value":"on"}"#));
    let given = switch_of(line(&first.right)).expect("a switch's line");
    assert_eq!(given, ("card_times".to_owned(), "on".to_owned()));
    let then = of(&[given]);
    assert_eq!((then.value.as_str(), line(&then.right)), ("on", r#"{"cmd":"set_switch","name":"card_times","value":"off"}"#));
    assert_eq!(switch_of(r#"{"cmd":"clock","freeze":true}"#), None);
}

/// Nothing stands past the edge or over the next column, and the panel keeps its height.
#[test]
fn the_panel_keeps_its_shape() {
    let mut heights = Vec::new();
    for page in 0..PAGES.len() {
        let mut m = Menu::new();
        (m.open, m.page, m.seen) = (true, page, world());
        m.note = "a long word of what was done and what was not ".repeat(8);
        m.seen.weather = Some(("12 A VERY LONG NAME OF A WEATHER > 13 ANOTHER ONE 40%".into(), true));
        for at in 0..m.lines().len() {
            m.at[page] = at;
            let p = m.panel();
            assert_eq!(p.rows.iter().filter(|r| r.band == Band::Selected).count(), 1, "row {at} is in sight");
            for s in p.rows.iter().flat_map(|r| &r.spans) {
                assert!(usize::from(s.column) + s.text.chars().count() <= usize::from(p.columns), "{s:?}");
            }
            for r in &p.rows {
                for pair in r.spans.windows(2) {
                    let end = usize::from(pair[0].column) + pair[0].text.chars().count();
                    assert!(end < usize::from(pair[1].column), "{pair:?}");
                }
            }
            heights.push(p.rows.len());
        }
        for l in m.lines() {
            assert!(l.label.len() < usize::from(VALUE_AT - LABEL_AT), "cut: {}", l.label);
            assert!(wrap(&l.about, usize::from(COLUMNS) - 2).len() <= ABOUT_ROWS, "cut: {}", l.about);
        }
    }
    heights.dedup();
    assert_eq!(heights.len(), 1);
}
