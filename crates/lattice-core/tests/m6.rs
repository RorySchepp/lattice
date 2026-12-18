//! M6: the baseline heuristic and the board search.
//!
//! * On every board it runs on, the heuristic finishes, passes the audit,
//!   never has a legal action refused as illegal, and never takes more steps
//!   than the fallback on the same board.
//! * The heuristic is deterministic.
//! * The board search returns a checked, complete schedule on the smallest
//!   volume board among the candidates it compiled, deterministically.
//! * The quick search screens fewer boards than the full search, returns a
//!   checked schedule no smaller than the full search's, deterministically;
//!   an abandoned heuristic run is one that would have passed its limit.

use std::path::PathBuf;

use lattice_core::audit::audit;
use lattice_core::diagram::Diagram;
use lattice_core::env::{Action, Env, FixHandling, Settings};
use lattice_core::generate::{column_layout, random_board, Factory};
use lattice_core::heuristic;
use lattice_core::rng::Rng;
use lattice_core::safety;
use lattice_core::schedule::Schedule;
use lattice_core::search::{self, SearchOptions};

fn fixtures() -> Vec<(String, String)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/diagrams");
    let mut v: Vec<(String, String)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .map(|p| {
            (
                p.file_stem().unwrap().to_string_lossy().into_owned(),
                std::fs::read_to_string(&p).unwrap(),
            )
        })
        .filter(|(n, _)| !n.starts_with("bench"))
        .collect();
    v.sort();
    v
}

fn schedule_text(env: &Env, text: &str) -> String {
    Schedule::from_env(env, text).unwrap().to_json()
}

#[test]
fn heuristic_never_longer_than_fallback() {
    let mut runs = 0;
    let (mut h_total, mut f_total, mut replaced) = (0u64, 0u64, 0u64);
    for (name, text) in fixtures() {
        let d = Diagram::from_json(&text).unwrap();
        let (i, o) = (d.inputs.len(), d.outputs.len());
        let mut boards = vec![
            column_layout(d.n() + 8, i, o, Factory::FREE_MAGIC).unwrap(),
            column_layout(d.n() / 2 + 2, i, o, Factory::FREE_MAGIC).unwrap(),
        ];
        for seed in 0..6 {
            boards.push(random_board(&mut Rng::new(seed), i, o));
        }
        for (bi, b) in boards.into_iter().enumerate() {
            for fix in [FixHandling::Reserved, FixHandling::External] {
                let what = format!("{name} board {bi} {fix:?}");
                let settings = Settings::with_fix(fix);
                let mut fb = Env::new(b.clone(), d.clone(), settings).unwrap();
                if !fb.fits() {
                    continue;
                }
                let bound = safety::predict(&fb).unwrap();
                safety::fallback_finish(&mut fb, 4 * bound + 10).unwrap();
                assert_eq!(fb.steps_done(), bound, "{what}: fallback");

                let mut env = Env::new(b.clone(), d.clone(), settings).unwrap();
                let out = heuristic::run(&mut env).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(env.is_done(), "{what}");
                assert!(out.illegal.is_empty(), "{what}: {:?}", out.illegal);
                assert_eq!(out.bound, bound, "{what}");
                assert!(
                    env.steps_done() <= fb.steps_done(),
                    "{what}: heuristic {} > fallback {}",
                    env.steps_done(),
                    fb.steps_done()
                );
                let s = Schedule::from_env(&env, &text).unwrap();
                let f = audit(&env.board, &env.diagram, &s);
                assert!(f.is_empty(), "{what}: {f:#?}");
                runs += 1;
                h_total += env.steps_done() as u64;
                f_total += fb.steps_done() as u64;
                replaced += out.fallback_steps as u64;
            }
        }
    }
    eprintln!(
        "{runs} runs: heuristic {h_total} steps, fallback {f_total} ({:.2}x); {replaced} greedy steps replaced",
        f_total as f64 / h_total as f64
    );
    assert!(runs > 200, "only {runs} runs fit");
    // It should be clearly better, not just no worse.
    assert!(
        h_total * 10 < f_total * 8,
        "heuristic {h_total} vs fallback {f_total}"
    );
}

/// The guard alone keeps any step function within the fallback's length:
/// a step that does nothing, and random steps, on every fixture.
#[test]
fn guard_bounds_any_policy() {
    let mut replaced = 0;
    for (name, text) in fixtures() {
        let d = Diagram::from_json(&text).unwrap();
        let b = random_board(&mut Rng::new(2), d.inputs.len(), d.outputs.len());
        let mut probe = Env::new(b.clone(), d.clone(), Settings::default()).unwrap();
        if !probe.fits() {
            continue;
        }
        let bound = safety::predict(&probe).unwrap();
        safety::fallback_finish(&mut probe, 4 * bound + 10).unwrap();

        // Idle: the fallback does the work. An idle step is kept only when it
        // costs nothing (waiting for a factory, a fix step), so the length is
        // exactly the fallback's.
        let mut env = Env::new(b.clone(), d.clone(), Settings::default()).unwrap();
        let out = heuristic::run_guarded(&mut env, |env, _| {
            let ok = env.apply(&Action::EndStep).is_ok();
            (u32::from(ok), ok)
        })
        .unwrap();
        assert_eq!(env.steps_done(), bound, "{name}: idle");
        assert!(out.fallback_steps > 0, "{name}: idle");
        let s = Schedule::from_env(&env, &text).unwrap();
        assert!(
            audit(&env.board, &env.diagram, &s).is_empty(),
            "{name}: idle"
        );

        // Random steps.
        for seed in 0..3 {
            let mut env = Env::new(b.clone(), d.clone(), Settings::default()).unwrap();
            let mut rng = Rng::new(seed);
            let out = heuristic::run_guarded(&mut env, |env, _| random_step(env, &mut rng))
                .unwrap_or_else(|e| panic!("{name} seed {seed}: {e}"));
            assert!(env.steps_done() <= bound, "{name} seed {seed}");
            let s = Schedule::from_env(&env, &text).unwrap();
            let f = audit(&env.board, &env.diagram, &s);
            assert!(f.is_empty(), "{name} seed {seed}: {f:#?}");
            replaced += out.fallback_steps;
        }
    }
    assert!(replaced > 0, "random steps never needed the guard");
}

/// Random legal actions until End step is drawn (one in four), then close
/// what can close and end the step.
fn random_step(env: &mut Env, rng: &mut Rng) -> (u32, bool) {
    let mut applied = 0;
    loop {
        let all = env.all_legal();
        let a = &all[rng.range(0, all.len() - 1)];
        if *a == Action::EndStep || rng.unit() < 0.25 {
            break;
        }
        if env.apply(a).is_ok() {
            applied += 1;
        }
    }
    let closable: Vec<u32> = (0..env.diagram.n() as u32)
        .filter(|&v| env.can_close(v))
        .collect();
    for s in closable {
        if env.apply(&Action::Close { s }).is_ok() {
            applied += 1;
        }
    }
    match env.apply(&Action::EndStep) {
        Ok(()) => (applied + 1, true),
        Err(_) => (applied, false),
    }
}

#[test]
fn heuristic_is_deterministic() {
    for (name, text) in fixtures().into_iter().step_by(5) {
        let d = Diagram::from_json(&text).unwrap();
        let b = random_board(&mut Rng::new(4), d.inputs.len(), d.outputs.len());
        let mut a = Env::new(b.clone(), d.clone(), Settings::default()).unwrap();
        if !a.fits() {
            continue;
        }
        let mut c = Env::new(b, d, Settings::default()).unwrap();
        heuristic::run(&mut a).unwrap();
        heuristic::run(&mut c).unwrap();
        assert_eq!(schedule_text(&a, &text), schedule_text(&c, &text), "{name}");
    }
}

#[test]
fn search_returns_smallest_checked_board() {
    for name in ["clifford-q3-s1", "fusion-q4-s1", "fusion-q5-s2"] {
        let text = fixtures().into_iter().find(|(n, _)| n == name).unwrap().1;
        let d = Diagram::from_json(&text).unwrap();
        let opts = SearchOptions::default();
        let r = search::search(&text, &opts).unwrap();
        assert!(!r.candidates.is_empty(), "{name}");
        let best = &r.candidates[r.best];
        let finals: Vec<_> = r.candidates.iter().filter(|c| c.finalist).collect();
        assert!(
            !finals.is_empty() && finals.len() <= opts.finalists,
            "{name}"
        );
        // The chosen schedule is on the smallest volume among the finalists
        // and no screened candidate beat it by its heuristic volume either.
        let min_final = finals.iter().map(|c| c.volume).min().unwrap();
        assert_eq!(best.volume, min_final, "{name}");
        let min_screen = r
            .candidates
            .iter()
            .map(|c| c.heuristic_volume)
            .min()
            .unwrap();
        assert!(best.volume <= min_screen, "{name}");
        // Every finalist's heuristic is no longer than its fallback.
        for c in &finals {
            assert!(c.heuristic_steps <= c.fallback_steps.unwrap(), "{name}");
        }
        // The schedule is complete and audits clean on its board.
        let s = &r.schedule;
        assert!(s.complete, "{name}");
        let env_board = &r.candidates[r.best].board;
        assert_eq!(s.volume, best.volume, "{name}");
        assert!(audit(env_board, &d, s).is_empty(), "{name}");
        // Deterministic.
        let again = search::search(&text, &opts).unwrap();
        assert_eq!(again.schedule.to_json(), s.to_json(), "{name}");
        eprintln!(
            "{name}: {} candidates, best {}x{} V={} ({} steps by {})",
            r.candidates.len(),
            best.board.width,
            best.board.height,
            best.volume,
            best.steps,
            best.policy
        );
    }
}

#[test]
fn quick_search_is_checked_and_no_better_than_full() {
    for name in ["clifford-q5-s1", "fusion-q5-s1", "fusion-q6-s0"] {
        let text = fixtures().into_iter().find(|(n, _)| n == name).unwrap().1;
        let d = Diagram::from_json(&text).unwrap();
        let full = search::search(
            &text,
            &SearchOptions {
                full: true,
                ..SearchOptions::default()
            },
        )
        .unwrap();
        let opts = SearchOptions {
            quick_all: 0,
            ..SearchOptions::default()
        };
        let q = search::search(&text, &opts).unwrap();
        assert!(q.candidates.len() < full.candidates.len(), "{name}");
        let s = &q.schedule;
        assert!(s.complete, "{name}");
        assert!(
            audit(&q.candidates[q.best].board, &d, s).is_empty(),
            "{name}"
        );
        assert!(s.volume >= full.schedule.volume, "{name}");
        let again = search::search(&text, &opts).unwrap();
        assert_eq!(again.schedule.to_json(), s.to_json(), "{name}");
        eprintln!(
            "{name}: quick V={} from {} boards, full V={} from {}",
            s.volume,
            q.candidates.len(),
            full.schedule.volume,
            full.candidates.len()
        );
    }
}

#[test]
fn limited_heuristic_matches_unlimited() {
    for (name, text) in fixtures().into_iter().take(12) {
        let d = Diagram::from_json(&text).unwrap();
        let b = column_layout(
            d.n() + 8,
            d.inputs.len(),
            d.outputs.len(),
            Factory::FREE_MAGIC,
        )
        .unwrap();
        let mut env = Env::new(b.clone(), d.clone(), Settings::default()).unwrap();
        let steps = heuristic::run(&mut env).unwrap().steps;
        let mut at = Env::new(b.clone(), d.clone(), Settings::default()).unwrap();
        let got = heuristic::run_limited(&mut at, steps).unwrap();
        assert_eq!(got.map(|o| o.steps), Some(steps), "{name}");
        let mut below = Env::new(b, d, Settings::default()).unwrap();
        assert!(
            heuristic::run_limited(&mut below, steps - 1)
                .unwrap()
                .is_none(),
            "{name}"
        );
    }
}
