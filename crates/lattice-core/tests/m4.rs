//! M4: the fallback and the feasibility check (R12).
//!
//! * From the start state the fallback takes exactly the step count of the
//!   spec's formula, and the replay predicts the same count.
//! * Random rollouts handed over to the fallback always finish, and the
//!   replay predicts the hand-over's length.
//! * Whenever the quick test passes, so does the exact test.
//! * The check is fast.

use std::path::PathBuf;

use lattice_core::audit::audit;
use lattice_core::diagram::Diagram;
use lattice_core::env::{Env, FixHandling, MergeKind, Settings};
use lattice_core::generate::{column_layout, random_board, Factory};
use lattice_core::rng::Rng;
use lattice_core::rollout::{random_rollout, rollout_then_fallback, Weights};
use lattice_core::safety::{self, Abs};
use lattice_core::schedule::Schedule;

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

fn fix_of(k: u64) -> FixHandling {
    if k % 3 == 2 {
        FixHandling::External
    } else {
        FixHandling::Reserved
    }
}

fn check_audit(env: &Env, text: &str, what: &str) {
    let s = Schedule::from_env(env, text).unwrap();
    let f = audit(&env.board, &env.diagram, &s);
    assert!(f.is_empty(), "{what}: {f:#?}");
}

/// The spec's step count, with split_w and n_wait read off the run.
fn formula(env: &Env) -> u32 {
    let d = &env.diagram;
    let n = d.n() as u32;
    let splits = env
        .merges
        .iter()
        .filter(|m| m.kind == MergeKind::Split)
        .count() as u32;
    let n_s = (0..n).filter(|&v| d.needs_s(v)).count() as u32;
    let n_t = (0..n).filter(|&v| d.needs_t(v)).count() as u32;
    let per_t = match env.settings.fix {
        FixHandling::Reserved => 2,
        FixHandling::External => 1,
    };
    let steps = env.steps_done();
    let busy: std::collections::HashSet<u32> = env.merges.iter().map(|m| m.step).collect();
    let n_wait = (1..=steps).filter(|s| !busy.contains(s)).count() as u32;
    d.wires.len() as u32
        + splits
        + (d.inputs.len() + d.outputs.len()) as u32
        + n_s
        + per_t * n_t
        + n_wait
}

/// Run the fallback alone from the start; check the count and the prediction.
fn fallback_from_start(
    name: &str,
    text: &str,
    board: lattice_core::board::Board,
    fix: FixHandling,
) -> bool {
    let d = Diagram::from_json(text).unwrap();
    let mut env = Env::new(board, d, Settings::with_fix(fix)).unwrap();
    let predicted = safety::predict(&env);
    assert_eq!(predicted.is_some(), env.fits(), "{name}");
    let Some(predicted) = predicted else {
        return false;
    };
    let bound = safety::fallback_bound(&env.diagram, &env.board);
    let n = safety::fallback_finish(&mut env, bound).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(env.is_done());
    assert_eq!(
        n, predicted,
        "{name}: replay predicted {predicted}, fallback took {n}"
    );
    assert_eq!(env.steps_done(), formula(&env), "{name}: formula");
    // At most one merge per step besides fixes.
    let mut seen = std::collections::HashSet::new();
    for m in env.merges.iter().filter(|m| m.kind != MergeKind::Fix) {
        assert!(seen.insert(m.step), "{name}: two merges in step {}", m.step);
    }
    assert_eq!(env.safety_stats.refused, 0);
    check_audit(&env, text, name);
    true
}

#[test]
fn fallback_from_start_matches_formula_and_prediction() {
    let mut fit = 0;
    let mut total = 0;
    for (i, (name, text)) in fixtures().iter().enumerate() {
        let d = Diagram::from_json(text).unwrap();
        let q = d.inputs.len().max(d.outputs.len());
        for fix in [FixHandling::Reserved, FixHandling::External] {
            // A roomy column layout always fits.
            let board = column_layout(d.n() + 8, q, q, Factory::FREE_MAGIC).unwrap();
            assert!(
                fallback_from_start(name, text, board, fix),
                "{name}: roomy board"
            );
            // Slow factories make the fallback wait.
            let slow = Factory {
                rate: 3,
                storage: 1,
                initial_stock: 0,
            };
            let board = column_layout(d.n() + 8, q, q, slow).unwrap();
            assert!(
                fallback_from_start(name, text, board, fix),
                "{name}: slow factory"
            );
            // Random boards, some too small.
            for k in 0..6u64 {
                let mut rng = Rng::new(1000 * i as u64 + k);
                let board = random_board(&mut rng, d.inputs.len(), d.outputs.len());
                total += 1;
                fit += fallback_from_start(name, text, board, fix) as u32;
            }
        }
    }
    eprintln!("random boards that fit: {fit}/{total}");
    assert!(fit > 0);
}

#[test]
fn random_rollouts_always_finish_with_the_fallback() {
    let mut handed = 0;
    let mut runs = 0;
    for (i, (name, text)) in fixtures().iter().enumerate() {
        let d = Diagram::from_json(text).unwrap();
        for k in 0..15u64 {
            let mut rng = Rng::new(7000 + 100 * i as u64 + k);
            let board = random_board(&mut rng, d.inputs.len(), d.outputs.len());
            let mut env = Env::new(board, d.clone(), Settings::with_fix(fix_of(k))).unwrap();
            if !env.fits() {
                continue;
            }
            runs += 1;
            let random_steps = rng.range(0, 3 * d.n()) as u32;
            let h = rollout_then_fallback(&mut env, &mut rng, &Weights::default(), random_steps);
            let what = format!("{name} seed {k}");
            assert!(
                h.random.illegal.is_empty(),
                "{what}: {:?}",
                h.random.illegal
            );
            assert!(h.error.is_none(), "{what}: {:?}", h.error);
            assert!(env.is_done(), "{what}: not done");
            if h.fallback_steps > 0 {
                handed += 1;
                assert_eq!(h.predicted, Some(h.fallback_steps), "{what}: prediction");
            }
            check_audit(&env, text, &what);
        }
    }
    eprintln!("runs {runs}, handed over {handed}");
    assert!(handed > runs / 2);
}

#[test]
fn quick_test_implies_exact_test() {
    let mut quick = 0;
    let mut states = 0;
    for (i, (_, text)) in fixtures().iter().enumerate() {
        let d = Diagram::from_json(text).unwrap();
        for k in 0..10u64 {
            let mut rng = Rng::new(9100 + 50 * i as u64 + k);
            let board = random_board(&mut rng, d.inputs.len(), d.outputs.len());
            let mut env = Env::new(board, d.clone(), Settings::with_fix(fix_of(k))).unwrap();
            if !env.fits() {
                continue;
            }
            // Walk a random run step by step, testing every boundary.
            for _ in 0..4 * d.n() {
                if env.is_done() {
                    break;
                }
                let s = env.steps_done() + 1;
                random_rollout(&mut env, &mut rng, &Weights::default(), s);
                assert!(env.is_done() || env.steps_done() == s, "stopped mid-step");
                let a = Abs::now(&env);
                states += 1;
                let exact = a.clone().replay().is_some();
                if !exact {
                    safety::TRACE.store(true, std::sync::atomic::Ordering::Relaxed);
                    let _ = a.clone().replay();
                    let mut b = a.clone();
                    for _ in 0..200 {
                        if b.done() {
                            break;
                        }
                        let p = b.plan();
                        eprintln!(
                            "step {} used {}/{} quick {} {:?}",
                            b.step,
                            b.used,
                            b.cap,
                            b.quick_ok(),
                            p
                        );
                        if !b.apply(&p) {
                            break;
                        }
                    }
                    panic!("a reachable state failed the exact test");
                }
                if a.quick_ok() {
                    quick += 1;
                }
            }
        }
    }
    eprintln!("states {states}, passed quick {quick}");
    assert!(quick > 0 && quick < states);
}

#[test]
fn not_fitting_is_reported() {
    // Many spiders and the smallest column layout.
    let (name, text) = fixtures()
        .into_iter()
        .max_by_key(|(_, t)| Diagram::from_json(t).unwrap().n())
        .unwrap();
    let d = Diagram::from_json(&text).unwrap();
    let q = d.inputs.len().max(d.outputs.len());
    // The narrowest valid layout does not fit; a wide one does.
    let narrowest = (2..64)
        .find_map(|c| column_layout(c, q, q, Factory::FREE_MAGIC).ok())
        .unwrap();
    let env = Env::new(narrowest, d.clone(), Settings::default()).unwrap();
    assert!(!env.fits(), "{name} should not fit the narrowest layout");
    assert_eq!(safety::predict(&env), None);
    let wide = column_layout(d.n() + 8, q, q, Factory::FREE_MAGIC).unwrap();
    assert!(Env::new(wide, d, Settings::default()).unwrap().fits());
}

#[test]
fn check_is_fast() {
    let mut checks = 0;
    let mut nanos = 0;
    for (i, (_, text)) in fixtures().iter().enumerate() {
        let d = Diagram::from_json(text).unwrap();
        for k in 0..4u64 {
            let mut rng = Rng::new(500 + 10 * i as u64 + k);
            let board = random_board(&mut rng, d.inputs.len(), d.outputs.len());
            let mut env = Env::new(board, d.clone(), Settings::with_fix(fix_of(k))).unwrap();
            if !env.fits() {
                continue;
            }
            rollout_then_fallback(&mut env, &mut rng, &Weights::default(), 2 * d.n() as u32);
            checks += env.safety_stats.checks;
            nanos += env.safety_stats.nanos;
        }
    }
    let avg = nanos as f64 / checks.max(1) as f64;
    eprintln!("R12 checks {checks}, average {avg:.0} ns");
    if !cfg!(debug_assertions) {
        assert!(avg < 5000.0, "average check {avg:.0} ns");
    }
}

// ---- Frame tracking ----

use lattice_core::env::{Effect, PatchKind};
use lattice_core::frame::{t_rule, track, Frame, Measured};

/// A fallback run from the start on a roomy board.
fn fallback_schedule(text: &str, fix: FixHandling) -> (Diagram, Schedule) {
    let d = Diagram::from_json(text).unwrap();
    let q = d.inputs.len().max(d.outputs.len());
    let board = column_layout(d.n() + 8, q, q, Factory::FREE_MAGIC).unwrap();
    let mut env = Env::new(board, d.clone(), Settings::with_fix(fix)).unwrap();
    safety::fallback_finish(&mut env, 10_000).unwrap();
    (d, Schedule::from_env(&env, text).unwrap())
}

/// A pseudo-random outcome for each measurement, from a seed.
fn outcomes(seed: u64) -> impl FnMut(Measured) -> bool {
    move |m| {
        let (tag, i) = match m {
            Measured::Merge(i) => (1u64, i as u64),
            Measured::Patch(p) => (2, p as u64),
            Measured::Holder(v) => (3, v as u64),
            Measured::ExternalFix(v) => (4, v as u64),
        };
        let mut h = seed ^ (tag << 56) ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 31;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 29;
        h & 1 == 1
    }
}

fn xor(a: &Frame, b: &Frame) -> (Vec<bool>, Vec<bool>, Vec<(bool, bool)>) {
    (
        a.x.iter().zip(&b.x).map(|(p, q)| p ^ q).collect(),
        a.z.iter().zip(&b.z).map(|(p, q)| p ^ q).collect(),
        a.outputs
            .iter()
            .zip(&b.outputs)
            .map(|(p, q)| (p.x ^ q.x, p.z ^ q.z))
            .collect(),
    )
}

#[test]
fn frame_counts_every_measurement_and_every_t_piece() {
    for (name, text) in fixtures() {
        for fix in [FixHandling::Reserved, FixHandling::External] {
            let (d, s) = fallback_schedule(&text, fix);
            for seed in 0..4 {
                let f = track(&d, &s, &mut outcomes(seed)).unwrap();
                let n_t = (0..d.n() as u32).filter(|&v| d.needs_t(v)).count();
                assert_eq!(f.fixes.len(), n_t, "{name}");
                for fd in &f.fixes {
                    assert_eq!(fd.applied, fd.r == 2 || fd.r == 6);
                }
                let applied = f.fixes.iter().filter(|x| x.applied).count();
                let fix_merges = s.merges.iter().filter(|m| m.kind == MergeKind::Fix).count();
                let consumed: std::collections::HashSet<u32> = s
                    .merges
                    .iter()
                    .flat_map(|m| m.contacts.iter())
                    .filter(|c| c.effect == Effect::Consume)
                    .map(|c| c.patch)
                    .collect();
                let holders = s
                    .closes
                    .iter()
                    .filter(|c| c.patch.is_some_and(|p| !consumed.contains(&p)))
                    .count();
                let expected = match fix {
                    // Unapplied fix merges are not measured.
                    FixHandling::Reserved => s.merges.len() - (fix_merges - applied),
                    FixHandling::External => s.merges.len() + applied,
                } + consumed.len()
                    + holders;
                assert_eq!(f.measured as usize, expected, "{name}");
                let outs = s
                    .patches
                    .iter()
                    .filter(|p| p.kind == PatchKind::Output)
                    .count();
                assert_eq!(f.outputs.len(), outs);
                assert_eq!(outs, d.outputs.len());
                // The file round trip gives the same frame.
                let back = Schedule::from_json(&s.to_json()).unwrap();
                assert_eq!(track(&d, &back, &mut outcomes(seed)).unwrap(), f);
            }
        }
    }
}

#[test]
fn frame_is_affine_in_the_outcomes_without_t() {
    // Make every spider Clifford (odd k -> k + 1): then the frame is an
    // affine function of the outcome bits.
    let mut total_seen = 0;
    for (name, text) in fixtures().into_iter().step_by(3) {
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for sp in v["spiders"].as_array_mut().unwrap() {
            let k = sp["k"].as_u64().unwrap();
            if k % 2 == 1 {
                sp["k"] = ((k + 1) % 8).into();
            }
        }
        let text = v.to_string();
        let (d, s) = fallback_schedule(&text, FixHandling::Reserved);
        let zero = track(&d, &s, &mut |_| false).unwrap();
        for seed in 0..6u64 {
            let fa = track(&d, &s, &mut outcomes(seed)).unwrap();
            let fb = track(&d, &s, &mut outcomes(seed + 100)).unwrap();
            let (mut a, mut b) = (outcomes(seed), outcomes(seed + 100));
            let fab = track(&d, &s, &mut |m| a(m) ^ b(m)).unwrap();
            let lhs = xor(&fab, &zero);
            let ra = xor(&fa, &zero);
            let rb = xor(&fb, &zero);
            let rhs = (
                ra.0.iter()
                    .zip(&rb.0)
                    .map(|(p, q)| p ^ q)
                    .collect::<Vec<_>>(),
                ra.1.iter()
                    .zip(&rb.1)
                    .map(|(p, q)| p ^ q)
                    .collect::<Vec<_>>(),
                ra.2.iter()
                    .zip(&rb.2)
                    .map(|(p, q)| (p.0 ^ q.0, p.1 ^ q.1))
                    .collect::<Vec<_>>(),
            );
            assert_eq!(lhs, rhs, "{name} seed {seed}");
        }
        // A -1 outcome of a holder measured out by Close stays on its spider
        // (R13: nothing closing later corrects it). The fallback gives most
        // holders on their last use, so use a random run handed over to it.
        let mut env = {
            let q = d.inputs.len().max(d.outputs.len());
            let board = column_layout(d.n() + 8, q, q, Factory::FREE_MAGIC).unwrap();
            Env::new(board, d.clone(), Settings::default()).unwrap()
        };
        let mut rng = Rng::new(42);
        rollout_then_fallback(&mut env, &mut rng, &Weights::default(), 4 * d.n() as u32);
        let s = Schedule::from_env(&env, &text).unwrap();
        let zero = track(&d, &s, &mut |_| false).unwrap();
        let consumed: std::collections::HashSet<u32> = s
            .merges
            .iter()
            .flat_map(|m| m.contacts.iter())
            .filter(|c| c.effect == Effect::Consume)
            .map(|c| c.patch)
            .collect();
        let mut seen = 0;
        for c in &s.closes {
            let v = c.spider;
            if d.is_output[v as usize] || c.patch.is_none_or(|p| consumed.contains(&p)) {
                continue;
            }
            seen += 1;
            let f = track(&d, &s, &mut |m| m == Measured::Holder(v)).unwrap();
            let diff = xor(&f, &zero);
            assert!(diff.1[v as usize], "{name}: z of {v}");
        }
        total_seen += seen;
    }
    assert!(total_seen > 0, "no holder measured by Close");
}

#[test]
fn t_rule_needs_even_phase() {
    for k in [1u8, 3, 5, 7] {
        for x in [false, true] {
            for m in [false, true] {
                assert_eq!(t_rule(k, x, m).0 % 2, 0);
            }
        }
    }
}
