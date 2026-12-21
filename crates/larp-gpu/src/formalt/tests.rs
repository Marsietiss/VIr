//! [`super`]'s tests: no card, no game. Those that set the process's state run in one of their own.

use super::*;
use crate::pipeline::isolated_pipeline_test;
use crate::shader_cache::page_boundary::{Operation, boundary_shader};

/// The card's facts a test process goes by: told, so nothing makes a device.
fn facts() -> Facts {
    Facts { view_limit: 999_999, title_limit: 990_000, wave32: true, nvidia: true, fp16: true, native16: 2, driver: 61074, blackwell: true }
}
fn become_told() {
    assert_eq!(*TOLD.get_or_init(facts), facts());
    facts().tell();
    crate::shader_replace::open("").unwrap();
}

/// Not a test of its own: the child [`command`] starts.
#[test]
fn the_child_itself() {
    let Some(dir) = std::env::var_os("TEST_FORM_ALT_CHILD") else { return };
    crate::shader_replace::open("").unwrap();
    println!("{}", child(Path::new(&dir), 2).unwrap());
}

/// (`stages`: a bit each, as [`STAGES`])
fn named(list: &[&str], stages: u8) -> Programs {
    Programs { list: list.iter().map(|p| (*p).to_owned()).collect(), stages }
}
fn set(name: &str, change: &[(&str, &str)], list: &[&str], stages: u8) -> Set {
    Set {
        name: name.to_owned(),
        change: change.iter().map(|(n, v)| ((*n).to_owned(), (*v).to_owned())).collect(),
        programs: named(list, stages),
    }
}

#[test]
fn a_plan_is_its_sets_and_a_bad_line_costs_no_other() {
    let text = "
        # programs
        @hot = FD08D25A+adc5c689, 89a62261aabbccdd
        @more= @hot+25ebc920+fd08d25a   # (once)
        flat | LARP_WATERFALL_FLAT=1 | @hot
        two  | LARP_REMAT=1 LARP_CUT_SMEM= | @more Pixel+compute
        flat | LARP_REMAT=1 | @hot
        own  | LARP_REMAT=1 | @hot
        Cap  | LARP_REMAT=1 | @hot
        none | LARP_REMAT=1 | @nolist
        short| LARP_REMAT=1 | fd08d25
        empty| | @hot
        word | REMAT | @hot
        loop | LARP_MESH_LOOP=1 | @hot
        reads| LARP_MESH_LOOP_READS=0 | mesh
        nothing
        ir   | LARP_NATIVE_IR=1 | fd08d25a";
    let (sets, bad) = parse_plan(text);
    assert_eq!(sets, [
        set("flat", &[("LARP_WATERFALL_FLAT", "1")], &["fd08d25a", "adc5c689", "89a62261aabbccdd"], 0),
        set("two", &[("LARP_REMAT", "1"), ("LARP_CUT_SMEM", "")], &["fd08d25a", "adc5c689", "89a62261aabbccdd", "25ebc920"], 0b0110),
        set("reads", &[("LARP_MESH_LOOP_READS", "0")], &[], 0b1000),
        set("ir", &[("LARP_NATIVE_IR", "1")], &["fd08d25a"], 0),
    ]);
    let lines: Vec<&str> = bad.iter().map(|b| b.split(':').next().unwrap()).collect();
    assert_eq!(lines, ["line 7", "line 8", "line 9", "line 10", "line 11", "line 12", "line 13", "line 14", "line 16"], "{bad:#?}");
    // A program's place: in the list, then those of a named stage.
    assert_eq!(["89a62261aabbccdd", "89a6226100000000", "25ebc92000000000"].map(|h| sets[0].programs.place(h, "mesh")), [Some(2), None, None]);
    let of = |hash, stage| sets[1].programs.place(hash, stage);
    assert_eq!([of("25ebc92000000000", "vertex"), of("0000000000000000", "pixel"), of("0000000000000000", "mesh"), of("0000000000000000", "quad")], [Some(3), Some(4), None, None]);
    assert_eq!(parse_plan(""), (Vec::new(), Vec::new()));
}

#[test]
fn a_switch_the_binding_side_reads_is_in_no_set() {
    for no in [
        "LARP_ROOT_VIEWS", "LARP_ROOT_VIEWS_FOR", "LARP_DIRECT_CBV", "LARP_MESH_REPACK", "LARP_MESH_REPACK_ONLY", "LARP_MESH_LOOP", "LARP_EXPORT_HALF",
        "LARP_NATIVE_87DF9971", "LARP_SPEC", "LARP_FORM_ALT", "LARP_REFLECTION_QUALITY", "PATH", "VIR_REMAT", "LARP_", "larp_remat",
    ] {
        assert!(refused_switch(no).is_some(), "{no}");
    }
    for yes in ["LARP_WATERFALL_FLAT", "LARP_HALF_LEAN", "LARP_NATIVE_IR", "LARP_MESH_LOOP_READS", "LARP_MESH_LOOP_SKIP", "LARP_MESH_ONCE", "LARP_NVIDIA_SHADOW_REPLACE", crate::shader_replace::REWRITE_SWITCH] {
        assert_eq!(refused_switch(yes), None, "{yes}");
    }
}

/// NATIVE-PROGRAMS: a set may name the rewrites' folder (`LARP_REWRITE_DIR`). A child with it gives
/// the folder's code for the program that has a file there, as a replacement, and this process's
/// own code for a program that has none or whose file is refused; without it, this process's own
/// for all. The rewrite stands in the program's place as a second form.
#[test]
fn a_child_with_the_rewrites_folder_gives_a_program_s_rewrite_and_the_others_their_own() {
    let name = "formalt::tests::a_child_with_the_rewrites_folder_gives_a_program_s_rewrite_and_the_others_their_own";
    assert!(std::thread::current().name().is_none_or(|n| n == name));
    // (the replacements' folder of this test: one that holds nothing, made before the processes start)
    let nothing = std::env::temp_dir().join("vir-form-alt-rewrite-test-nothing");
    std::fs::create_dir_all(&nothing).unwrap();
    isolated_pipeline_test(&[(SWITCH, "0"), ("LARP_SHADER_REPLACE", nothing.to_str().unwrap()), (crate::shader_replace::REWRITE_SWITCH, "")], || {
        become_told();
        let asks: Vec<Ask> = [Operation::GlobalLoad, Operation::ScalarLoad]
            .map(|op| Ask { stage: "compute", rounding: (0, 0), lists: false, container: boundary_shader(op, 4, true) })
            .into_iter()
            .collect();
        let dir = Folder(std::env::temp_dir().join(format!("vir-form-alt-rewrite-test-{}", std::process::id())));
        let own = translate_all(&asks, 2);
        assert!(own.iter().all(|m| m.as_ref().is_ok_and(|m| !m.replaced)), "this process has no replacement");
        // The "rewrite" of the first program: other code for it that binds the same (its translation
        // with the switch at its other value). Of the second: a planted file that is no container.
        let other = translated_by_a_child(&dir.0.join("other"), &facts(), &asks, &[(SWITCH.to_owned(), String::new())]).unwrap();
        let code = crate::shader_cache::from_bytes(&other[0].as_ref().unwrap().plain).unwrap().dxil;
        let had = crate::shader_cache::from_bytes(&own[0].as_ref().unwrap().plain).unwrap().dxil;
        assert_ne!(code, had);
        let shaders: Vec<_> = asks.iter().map(|a| pipeline::shader("compute", &a.container)).collect();
        let rewrites = dir.0.join("rewrites");
        std::fs::create_dir_all(&rewrites).unwrap();
        std::fs::write(rewrites.join(format!("{}.compute.dxil", shaders[0].hash)), &code).unwrap();
        std::fs::write(rewrites.join(format!("{}.compute.dxil", shaders[1].hash)), b"DXBC planted: no container").unwrap();

        // Off: a child without the switch gives this process's own code.
        assert_eq!(translated_by_a_child(&dir.0.join("control"), &facts(), &asks, &[]).unwrap(), own);
        // On.
        let change = [(crate::shader_replace::REWRITE_SWITCH.to_owned(), rewrites.to_str().unwrap().to_owned())];
        let with = translated_by_a_child(&dir.0.join("with"), &facts(), &asks, &change).unwrap();
        let made = with[0].as_ref().unwrap();
        assert!(made.replaced, "the file's code, as a replacement");
        assert_eq!(crate::shader_cache::from_bytes(&made.plain).unwrap().dxil, code);
        assert_eq!(with[1], own[1], "a refused file leaves the translation");

        let (second, _) = second_of(&shaders[0], own[0].as_ref().unwrap(), with[0].clone()).unwrap().unwrap();
        assert!(second.translated().unwrap().replaced && !shaders[0].translated().unwrap().replaced);
        assert_eq!(second.translated().unwrap().dxil().to_vec(), code);
        assert!(second_of(&shaders[1], own[1].as_ref().unwrap(), with[1].clone()).unwrap().is_none(), "no second form of the refused one");
    });
    let _ = std::fs::remove_dir(&nothing);
}

#[test]
fn what_goes_to_a_child_and_back_reads_as_written_or_not_at_all() {
    let asks = [
        Ask { stage: "mesh", rounding: (0, 0), lists: true, container: vec![1, 2, 3] },
        Ask { stage: "pixel", rounding: (5, 1), lists: false, container: Vec::new() },
    ];
    let made = [
        Ok(Made { replaced: true, heap: false, plain: vec![7; 9], lists: None }),
        Err("it does not translate".to_owned()),
        Ok(Made { replaced: false, heap: true, plain: Vec::new(), lists: Some(vec![1]) }),
    ];
    let (ask, answer) = (write_ask(&facts(), &asks), write_answer(&made));
    assert_eq!(read_ask(&ask), Some((facts(), asks.to_vec())));
    assert_eq!(read_answer(&answer), Some(made.to_vec()));
    assert_eq!((read_ask(&answer), read_answer(&ask)), (None, None), "one is not the other");
    for cut in [0, 1, 31, 32, ask.len() / 2, ask.len() - 1] {
        assert_eq!(read_ask(&ask[..cut]), None, "{cut}");
    }
    for at in 0..answer.len() {
        let mut bent = answer.clone();
        bent[at] ^= 1;
        assert_eq!(read_answer(&bent), None, "byte {at}");
    }
}

/// The switch of the two tests below: no clean-up passes, which changes any program.
const SWITCH: &str = "LARP_SHADER_OPT";

/// A child with nothing changed gives this process's own code back, whatever switch this process
/// runs with; one with the switch changed gives the code of the other value.
#[test]
fn a_child_gives_back_this_process_s_code_and_the_other_value_s() {
    let name = "formalt::tests::a_child_gives_back_this_process_s_code_and_the_other_value_s";
    assert!(std::thread::current().name().is_none_or(|n| n == name));
    isolated_pipeline_test(&[(SWITCH, "0"), ("LARP_SHADER_REPLACE", "0")], || {
        become_told();
        let asks: Vec<Ask> = [Operation::GlobalLoad, Operation::ScalarLoad]
            .map(|op| Ask { stage: "compute", rounding: (0, 0), lists: false, container: boundary_shader(op, 4, true) })
            .into_iter()
            .chain([Ask { stage: "compute", rounding: (0, 0), lists: false, container: b"no container".to_vec() }])
            .collect();
        let dir = Folder(std::env::temp_dir().join(format!("vir-form-alt-test-{}", std::process::id())));
        let own = translate_all(&asks, 2);
        assert!(own[0].is_ok() && own[1].is_ok() && own[2].is_err(), "{:?}", own.iter().map(|m| m.as_ref().err()).collect::<Vec<_>>());
        let same = translated_by_a_child(&dir.0.join("control"), &facts(), &asks, &[]).unwrap();
        assert_eq!(same, own);
        // Set to nothing: as unset, which is not this process's value.
        let change = [(SWITCH.to_owned(), String::new())];
        let other = translated_by_a_child(&dir.0.join("other"), &facts(), &asks, &change).unwrap();
        assert!(other[0] != own[0] && other[1] != own[1] && other[2].is_err());

        // And as a shader that stands in the program's place.
        let base = pipeline::shader("compute", &asks[0].container);
        let had = own[0].as_ref().unwrap();
        assert!(second_of(&base, had, own[0].clone()).unwrap().is_none(), "the same code is no second form");
        let (second, code) = second_of(&base, had, other[0].clone()).unwrap().unwrap();
        let (was, is) = (base.translated().unwrap(), second.translated().unwrap());
        assert_eq!((second.stage, second.hash.as_str(), is.threads, is.stores), (base.stage, base.hash.as_str(), was.threads, was.stores));
        assert_eq!(code, [was.dxil().len() as u64, is.dxil().len() as u64]);
        assert_eq!(&forms(&second, false), &other[0]);
        let heap = Made { heap: true, ..other[0].clone().unwrap() };
        assert!(second_of(&base, had, Ok(heap)).is_err(), "another way to its structures");

        // The folder goes with its handle; a child that cannot read its list says so.
        std::fs::write(dir.0.join("control").join("ask"), b"cut").unwrap();
        assert!(child(&dir.0.join("control"), 1).unwrap_err().contains("cut short"));
        let at = dir.0.clone();
        drop(dir);
        assert!(!at.exists());
    });
}

/// With the switch set and unset the keys of the kept translations are the same, and unset nothing
/// is asked of a bind.
#[test]
fn unset_nothing_is_picked_and_set_no_key_changes() {
    const SAID: &str = "TEST_FORM_ALT_IDENTITY";
    let of = |key: &str| std::env::var(key).unwrap_or_default();
    if of(SAID).is_empty() {
        let plan = std::env::temp_dir().join(format!("vir-form-alt-plan-{}.txt", std::process::id()));
        std::fs::write(&plan, "flat | LARP_WATERFALL_FLAT=1 | fd08d25a").unwrap();
        let identity = crate::shader_cache::key_identity();
        isolated_pipeline_test(&[(SAID, &identity), ("LARP_FORM_ALT", "")], || unreachable!());
        isolated_pipeline_test(&[(SAID, &identity), ("LARP_FORM_ALT", plan.to_str().unwrap())], || unreachable!());
        let _ = std::fs::remove_file(plan);
        return;
    }
    assert_eq!(crate::shader_cache::key_identity(), of(SAID));
    let p = HostPipeline::fake("p");
    assert!(of_is_none(&p));
    if of("LARP_FORM_ALT").is_empty() {
        assert!(plan().is_none());
        assert!(set_live("own").unwrap_err().contains("LARP_FORM_ALT"));
    } else {
        // A plan alone makes nothing: a pick is refused until it is prepared.
        assert_eq!(plan().map(|p| p.len()), Some(1));
        for value in ["own", "flat"] {
            assert!(set_live(value).unwrap_err().contains("not ready"), "{value}");
        }
        assert!(set_live("round").unwrap_err().contains("no set"));
        assert!(set_live("spec").unwrap_err().contains("LARP_SPEC"));
        assert_eq!(set_live("state").unwrap(), ("off".to_owned(), "off".to_owned(), "not prepared".to_owned()));
        assert_eq!(set_live("off").unwrap().1, "off");
    }
    assert!(of_is_none(&p));
}
fn of_is_none(p: &HostPipeline) -> bool {
    of(0, p, p).is_none() && MODE.load(Ordering::Relaxed) == OFF
}

fn leaked(name: &str) -> &'static HostPipeline {
    Box::leak(Box::new(HostPipeline::fake(name)))
}

/// Each pick binds its sets' second forms and nothing else, and every bind is in one count.
#[test]
fn a_pick_binds_its_sets_second_forms_and_counts_the_rest() {
    let plan = std::env::temp_dir().join("vir-form-alt-picks.txt");
    std::fs::write(&plan, "a | LARP_REMAT=1 | fd08d25a\nb | LARP_REMAT=2 | mesh").unwrap();
    isolated_pipeline_test(&[("LARP_FORM_ALT", plan.to_str().unwrap())], || {
        let [both, only_a, neither, unseen, quad] = ["both", "only a", "neither", "unseen", "quad"].map(leaked);
        let [both_a, both_b, only_a_a] = ["both, a", "both, b", "only a, a"].map(leaked);
        let key = |p: &HostPipeline| std::ptr::from_ref(p) as usize;
        let a: Table = [(key(both), Form::Second(both_a, 0)), (key(only_a), Form::Second(only_a_a, 0))].into_iter().collect();
        let b: Table = [(key(both), Form::Second(both_b, 1)), (key(only_a), Form::Lost)].into_iter().collect();
        *stand() = Stand::Ready(Forms { said: "here".to_owned(), seen: [both, only_a, neither].map(key).to_vec(), sets: vec![a, b], picks: BTreeMap::new() });
        let bound = |p: &HostPipeline| of(0, p, p).map(|v| v.name.as_str());
        let all = || [both, only_a, neither, unseen].map(bound);

        assert_eq!(all(), [None; 4], "until a pick");
        for (value, is) in [
            ("own", [None, None, None, None]),
            ("a", [Some("both, a"), Some("only a, a"), None, None]),
            ("b", [Some("both, b"), None, None, None]),
            ("a+b", [Some("both, a"), Some("only a, a"), None, None]),
            ("b+a", [Some("both, b"), None, None, None]),
            ("off", [None; 4]),
            ("A", [Some("both, a"), Some("only a, a"), None, None]),
        ] {
            set_live(value).unwrap();
            assert_eq!(all(), is, "{value}");
        }
        // A draw with a quad mask keeps the mask's variant.
        assert!(of(0, both, quad).is_none());
        assert_eq!(set_live("state").unwrap(), ("a".to_owned(), "a".to_owned(), "ready: here".to_owned()));
        assert!(set_live("prepare").is_err());

        // Every bind is counted under its own pick (a thread's go to it at the next pick's first bind).
        set_live("own").unwrap();
        bound(both);
        let at = stand();
        let Stand::Ready(forms) = &*at else { panic!() };
        let counts = |pick: &str| forms.picks[pick].counts.each_ref().map(|c| c.load(Ordering::Relaxed));
        let expected = |of: &[(usize, u64)]| {
            let mut all = [0; KINDS];
            of.iter().for_each(|&(kind, n)| all[kind] = n);
            all
        };
        assert_eq!(counts("a"), expected(&[(OWN, 4), (QUAD, 1), (SETS, 4)]));
        assert_eq!(counts("b"), expected(&[(OWN, 2), (LOST, 1), (SETS + 1, 1)]));
        assert_eq!(counts("own"), expected(&[(OWN, 4)]));
    });
    let _ = std::fs::remove_file(plan);
}

#[test]
fn a_pipeline_not_seen_is_late_where_the_pick_lists_its_program() {
    let pick = |list: &[&str], stages| Pick {
        name: String::new(),
        at: Table::default(),
        listed: named(list, stages),
        spec: false,
        counts: [const { AtomicU64::new(0) }; KINDS],
    };
    let kind = |p: Pick| p.look(1, [("fd08d25aaabbccdd", "mesh"), ("adc5c689aabbccdd", "pixel")].into_iter()).0;
    assert_eq!([kind(pick(&[], 0)), kind(pick(&["adc5c689"], 0)), kind(pick(&["00000000"], 0b0101)), kind(pick(&[], 0b0010))], [OWN, LATE, OWN, LATE]);
}

#[test]
fn the_cap_is_shared_by_the_sets_in_turn_and_the_same_code_costs_once() {
    let order: [&[usize]; 3] = [&[0, 1, 2, 3], &[5], &[0, 6]];
    let key = |set: usize, k: usize| if k == 0 { "0".to_owned() } else { format!("{set} {k}") };
    let (chosen, left) = share(&order, 3, key);
    let mut of: Vec<_> = chosen.into_keys().collect();
    of.sort_unstable();
    // First turn: 0 and 5, and 0 again for nothing; second: the first set's 1, then the cap.
    assert_eq!((of, left), (vec![(0, 0), (0, 1), (1, 5), (2, 0)], vec![2, 0, 1]));
    assert_eq!(share(&order, 0, key), (HashMap::new(), vec![4, 1, 2]));
    assert_eq!(share(&[], 5, key), (HashMap::new(), vec![]));
}

/// What the bench's driver reads: `builds\bench2\forms.py` has the same words.
#[test]
fn the_line_says_the_second_forms_a_frame_and_the_pipelines_made() {
    let mut n = [0; KINDS];
    (n[OWN], n[QUAD], n[LATE], n[LOST], n[PREPASS], n[SETS + 1]) = (5000, 10, 20, 30, 40, 1250);
    assert_eq!(
        pick_line("b", &["a", "b"], &n, 100, 7),
        "form alt [b]: second forms bound a frame: b 12.5; own form 50.0; kept their own for the quad mask 0.1, not seen by prepare 0.2, not made 0.3, \
         drawn by the mesh prepass 0.4; pipelines made since the pick: 7"
    );
    assert!(pick_line("own", &["a", "b"], &[0; KINDS], 100, 0).contains("a frame: none; own"));
}

/// A second form's pipeline has a key of its own, its shaders in the program's places, and stands
/// as asked for: it is kept once made and no list of drawn pipelines takes it.
#[test]
fn a_second_form_is_a_pipeline_of_its_own() {
    let translated = || pipeline::Translated {
        host: larp_shader::emit::host::stub_ps(),
        used: Vec::new(),
        stores: true,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        replaced_by: None,
        code: None,
    };
    let [vs, ps] = [("vertex", "1111111111111111"), ("pixel", "2222222222222222")].map(|(s, h)| Shader::for_test(s, h, translated(), None));
    let base: &'static Arc<Pending> = Box::leak(Box::new(Arc::new(Pending::new(vec![vs.clone(), ps.clone()], None))));
    let mut host = larp_shader::emit::host::stub_ps();
    host.dxil.push(0);
    let second = pipeline::form_shader(&ps, host, None, false).unwrap();
    assert!(second.translated().unwrap().stores && second.lists_translated().is_none());
    let pipe = Pipe { base, p: leaked("p"), binds: 1, programs: vec![0, 1] };
    let of = |second: &[(usize, &Arc<Shader>)]| form_key(&pipe, &second.iter().map(|(n, s)| (*n, (*s).clone())).collect());
    let (none, one, again) = (of(&[]), of(&[(1, &second)]), of(&[(1, &second), (7, &vs)]));
    assert!(none != one && one == again && one.as_str() != base.key());
    let form = Pending::form_of(base, one.clone(), |s| (s.hash == second.hash).then(|| second.clone()));
    assert_eq!(form.key(), one);
    assert!(Arc::ptr_eq(&form.shaders()[0], &vs) && Arc::ptr_eq(&form.shaders()[1], &second));
    assert!(form.stands_as_asked() && !base.stands_as_asked() && !form.has_answer());
}

/// The real programs, offline: `TEST_FORM_ALT_BOOK=<folder of created-shaders.bin>` and
/// `TEST_FORM_ALT_PLAN=<plan file>`, the environment the arm's. Prints what each set changes and the
/// code's size; nothing of a card or a game.
#[test]
#[ignore = "reads a title's pipeline book"]
fn a_plan_against_a_book() {
    let of = |key: &str| PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} is not set")));
    let (book, text) = (of("TEST_FORM_ALT_BOOK"), std::fs::read_to_string(of("TEST_FORM_ALT_PLAN")).unwrap());
    become_told();
    let (sets, bad) = parse_plan(&text);
    assert!(bad.is_empty(), "{bad:#?}");
    let (shaders, _) = pipeline::listed_shaders(&book).unwrap();
    // (a stage named whole is here its programs that another line lists: which the scene binds is not known)
    let listed = |s: &&Arc<Shader>| STAGES.contains(&s.stage) && text.split(|c: char| !c.is_ascii_hexdigit()).any(|w| (8..=16).contains(&w.len()) && s.hash.starts_with(w));
    let mut shaders: Vec<&Arc<Shader>> = shaders.iter().filter(listed).collect();
    shaders.sort_by_key(|s| (s.hash.clone(), s.rounding.cut, s.rounding.half));
    let ask = |s: &Arc<Shader>| Ask { stage: s.stage, rounding: (s.rounding.cut, s.rounding.half), lists: s.through_lists(), container: s.container.get().to_vec() };
    let dir = Folder(std::env::temp_dir().join(format!("vir-form-alt-book-{}", std::process::id())));
    let own = translate_all(&shaders.iter().map(|s| ask(s)).collect::<Vec<_>>(), 8);
    let back = translated_by_a_child(&dir.0.join("control"), &facts(), &shaders.iter().map(|s| ask(s)).collect::<Vec<_>>(), &[]).unwrap();
    println!("{} forms of listed programs; the control gave {} back", shaders.len(), own.iter().zip(&back).filter(|(a, b)| a == b).count());
    assert_eq!(own, back);
    for set in &sets {
        let of: Vec<usize> = (0..shaders.len()).filter(|&i| set.programs.place(&shaders[i].hash, shaders[i].stage).is_some()).collect();
        let asks: Vec<Ask> = of.iter().map(|&i| ask(shaders[i])).collect();
        let began = Instant::now();
        let made = translated_by_a_child(&dir.0.join(&set.name), &facts(), &asks, &set.change);
        let made = made.unwrap_or_else(|why| of.iter().map(|_| Err(why.clone())).collect());
        let (mut code, mut changed, mut refused) = ([0, 0], std::collections::BTreeSet::new(), Vec::new());
        for (&i, made) in of.iter().zip(made) {
            let Ok(had) = &own[i] else { continue };
            match second_of(shaders[i], had, made) {
                Ok(None) => {}
                Ok(Some((_, size))) => {
                    code = [code[0] + size[0], code[1] + size[1]];
                    changed.insert(&shaders[i].hash[..8]);
                }
                Err(why) => refused.push(format!("{}: {why}", shaders[i].hash)),
            }
        }
        println!(
            "{:<12} {:<44} {} forms, {} programs changed, {} -> {} kB, {:.1} s: {:?} refused {refused:?}",
            set.name, set.said(), of.len(), changed.len(), code[0] / 1024, code[1] / 1024, began.elapsed().as_secs_f64(), changed
        );
    }
}
