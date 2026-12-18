//! M2: random legal rollouts never break a rule (checked by the independent
//! audit), undo restores the state exactly, and schedules round-trip.

use std::path::PathBuf;

use lattice_core::audit::{audit, audit_file};
use lattice_core::diagram::Diagram;
use lattice_core::env::{Action, Env, FixHandling, Leg, Refusal, Settings, KINDS};
use lattice_core::generate::{column_layout, random_board, Factory};
use lattice_core::rng::Rng;
use lattice_core::rollout::{default_max_steps, random_rollout, Weights};
use lattice_core::schedule::Schedule;

fn fixtures() -> Vec<(String, String)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/diagrams");
    let mut v: Vec<(String, String)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            (
                p.file_stem().unwrap().to_string_lossy().into_owned(),
                std::fs::read_to_string(&p).unwrap(),
            )
        })
        .collect();
    v.sort();
    v
}

fn small_fixtures() -> Vec<(String, String)> {
    fixtures()
        .into_iter()
        .filter(|(n, _)| !n.starts_with("bench"))
        .collect()
}

fn run_and_audit(text: &str, board_seed: u64, fix: FixHandling) -> (bool, u64) {
    let d = Diagram::from_json(text).unwrap();
    let mut rng = Rng::new(board_seed);
    let board = random_board(&mut rng, d.inputs.len(), d.outputs.len());
    let mut env = Env::new(board, d, Settings::with_fix(fix)).unwrap();
    let max = default_max_steps(&env.diagram);
    let out = random_rollout(&mut env, &mut rng, &Weights::default(), max);
    assert!(
        out.illegal.is_empty(),
        "seed {board_seed}: offered actions refused: {:?}",
        out.illegal
    );
    let s = Schedule::from_env(&env, text).unwrap();
    let findings = audit(&env.board, &env.diagram, &s);
    assert!(
        findings.is_empty(),
        "seed {board_seed} ({:?}): {:#?}",
        env.board.name,
        findings
    );
    (out.done, out.actions)
}

#[test]
fn random_rollouts_pass_the_audit() {
    let mut done = 0;
    let mut total = 0;
    for (i, (_, text)) in small_fixtures().iter().enumerate() {
        for k in 0..12 {
            let fix = if k % 4 == 3 {
                FixHandling::External
            } else {
                FixHandling::Reserved
            };
            let (ok, _) = run_and_audit(text, 1000 * i as u64 + k, fix);
            done += ok as u32;
            total += 1;
        }
    }
    eprintln!("{done}/{total} rollouts finished");
    assert!(done * 2 > total, "only {done}/{total} rollouts finished");
}

#[test]
fn rollouts_finish_on_a_roomy_board() {
    for (name, text) in small_fixtures() {
        let d = Diagram::from_json(&text).unwrap();
        let q = d.inputs.len();
        let board = column_layout(roomy(&d), q, q, Factory::FREE_MAGIC).unwrap();
        let mut env = Env::new(board, d, Settings::default()).unwrap();
        let mut rng = Rng::new(7);
        let out = random_rollout(&mut env, &mut rng, &Weights::default(), 2000);
        assert!(out.illegal.is_empty(), "{name}: {:?}", out.illegal);
        let s = Schedule::from_env(&env, &text).unwrap();
        assert!(audit(&env.board, &env.diagram, &s).is_empty(), "{name}");
        assert!(out.done, "{name}: stuck after {} steps", out.steps);
    }
}

#[test]
fn undo_restores_every_state() {
    for (i, (_, text)) in small_fixtures().iter().enumerate().step_by(3) {
        let d = Diagram::from_json(text).unwrap();
        let mut rng = Rng::new(i as u64);
        let board = random_board(&mut rng, d.inputs.len(), d.outputs.len());
        let mut env = Env::new(board, d, Settings::default()).unwrap();
        let mut prints = vec![env.fingerprint()];
        for _ in 0..400 {
            if env.is_done() {
                break;
            }
            let legal = env.all_legal();
            let a = legal[rng.range(0, legal.len() - 1)].clone();
            let before = env.fingerprint();
            match env.apply(&a) {
                Ok(()) => prints.push(env.fingerprint()),
                Err(_) => assert_eq!(
                    env.fingerprint(),
                    before,
                    "a refused action changed the state"
                ),
            }
        }
        while prints.len() > 1 {
            assert!(env.undo());
            prints.pop();
            assert_eq!(env.fingerprint(), *prints.last().unwrap());
        }
        assert!(!env.undo());
    }
}

#[test]
fn schedules_round_trip_and_audit_from_the_file() {
    let (_, text) = &small_fixtures()[4];
    let d = Diagram::from_json(text).unwrap();
    let q = d.inputs.len();
    let board = column_layout(roomy(&d), q, q, Factory::FREE_MAGIC).unwrap();
    let mut env = Env::new(board, d, Settings::default()).unwrap();
    let out = random_rollout(&mut env, &mut Rng::new(3), &Weights::default(), 2000);
    assert!(out.done);
    let s = Schedule::from_env(&env, text).unwrap();
    let json = s.to_json();
    let back = Schedule::from_json(&json).unwrap();
    assert_eq!(back.to_json(), json);
    assert!(back.complete);
    assert_eq!(
        back.volume,
        (env.board.width * env.board.height) as u64 * back.steps as u64
    );
    assert!(audit_file(&back).unwrap().is_empty());
}

#[test]
fn the_audit_catches_tampering() {
    let (_, text) = &small_fixtures()[7];
    let d = Diagram::from_json(text).unwrap();
    let q = d.inputs.len();
    let board = column_layout(roomy(&d), q, q, Factory::FREE_MAGIC).unwrap();
    let mut env = Env::new(board, d, Settings::default()).unwrap();
    assert!(random_rollout(&mut env, &mut Rng::new(5), &Weights::default(), 2000).done);
    let good = Schedule::from_env(&env, text).unwrap();
    let check = |s: &Schedule, rule: &str| {
        let f = audit_file(s).unwrap();
        assert!(
            f.iter().any(|x| x.rule == rule),
            "expected {rule}, got {f:#?}"
        );
    };
    // Two merges share a lane tile in one step (R2).
    let mut s = good.clone();
    let i = (1..s.merges.len())
        .find(|&i| s.merges[i].step == s.merges[i - 1].step)
        .expect("a step with two merges");
    let t = s.merges[i - 1].region[0];
    s.merges[i].region.push(t);
    check(&s, "R2");
    // A holder opened twice.
    let mut s = good.clone();
    s.opens.push(s.opens[0].clone());
    check(&s, "Format");
    // The schedule claims fewer steps than its merges use.
    let mut s = good.clone();
    s.steps = s.merges.last().unwrap().step - 1;
    s.volume = (env.board.width * env.board.height) as u64 * s.steps as u64;
    check(&s, "Format");
    // Closing order reversed (R13) or a closure removed.
    let mut s = good.clone();
    s.closes.pop();
    check(&s, "Format");
    // R10: a T piece before a spider whose correction reaches it closed.
    let mut s = good.clone();
    let d2 = Diagram::from_json(text).unwrap();
    if let Some(m) = s
        .merges
        .iter()
        .find(|m| m.t_port.is_some() && !d2.r10_preds[m.owner as usize].is_empty())
    {
        let (step, pred) = (m.step, d2.r10_preds[m.owner as usize][0]);
        s.closes.iter_mut().find(|c| c.spider == pred).unwrap().step = step;
        check(&s, "R10");
    }
    // R13: a spider closes in the same step as one whose correction reaches it.
    let mut s = good.clone();
    let v = (0..d2.n())
        .find(|&v| !d2.is_output[v] && !d2.r13_preds[v].is_empty())
        .unwrap();
    let vstep = s.closes.iter().find(|c| c.spider == v as u32).unwrap().step;
    s.closes
        .iter_mut()
        .find(|c| c.spider == d2.r13_preds[v][0])
        .unwrap()
        .step = vstep;
    check(&s, "R13");
    // A wire realised twice.
    let mut s = good.clone();
    let m = s
        .merges
        .iter_mut()
        .find(|m| !m.realises.is_empty())
        .unwrap();
    let r = m.realises[0];
    m.realises.push(r);
    check(&s, "R7");
}

/// Hand-built checks of individual refusals.
#[test]
fn refusals() {
    // A two-qubit circuit with T gates.
    let (_, text) = small_fixtures()
        .into_iter()
        .find(|(n, _)| n == "fusion-q2-s0")
        .unwrap();
    let d = Diagram::from_json(&text).unwrap();
    let board = column_layout(8, 2, 2, Factory::FREE_MAGIC).unwrap();
    let mut env = Env::new(board, d, Settings::default()).unwrap();
    // A piece with nothing in it.
    let r = env.apply(&Action::Piece {
        t: 0,
        legs: vec![],
        t_state: false,
        s_state: false,
    });
    assert!(matches!(r, Err(Refusal::Illegal(_))));
    // Close without legs realised.
    env.apply(&Action::Open { s: 0, slot: None }).unwrap();
    assert!(matches!(
        env.apply(&Action::Close { s: 0 }),
        Err(Refusal::Illegal(_))
    ));
    // Open twice.
    assert!(matches!(
        env.apply(&Action::Open { s: 0, slot: None }),
        Err(Refusal::Illegal(_))
    ));
    // Consuming another spider's input.
    let other_q = (0..2)
        .find(|&q| env.diagram.inputs[q].0 != 0)
        .map(|q| q as u32);
    if let Some(q) = other_q {
        let r = env.apply(&Action::Piece {
            t: 0,
            legs: vec![Leg::Input(q)],
            t_state: false,
            s_state: false,
        });
        assert!(matches!(r, Err(Refusal::Illegal(_))));
    }
    // The holder can be used once per step (R5).
    let legs = env.available_legs(0);
    if !legs.is_empty() {
        env.apply(&Action::Piece {
            t: 0,
            legs: vec![legs[0]],
            t_state: false,
            s_state: false,
        })
        .unwrap();
        for k in KINDS {
            for a in env.legal(k) {
                if let Action::Piece { t: 0, .. } | Action::Split { s: 0, .. } = a {
                    panic!("holder offered twice in a step: {a:?}");
                }
            }
        }
    }
}

/// Columns for a column layout with a slot for every spider and more.
fn roomy(d: &Diagram) -> usize {
    d.n() + 8
}
