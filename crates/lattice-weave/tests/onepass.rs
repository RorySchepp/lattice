//! The one-pass packer finishes every pack: every fixture, its greedy order
//! and random ones, on boards with exactly the slots the order needs (its
//! width plus one where no spider can start on a lane) and larger ones, routes searched and routes taken from the proof only.
//! (That the volumes are right is the checker's to say:
//! `python/tests/test_onepass.py`.)

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

use lattice_weave::diagram::Diagram;
use lattice_weave::fresh::lane_spots;
use lattice_weave::generate::{family, FamilySpec, Pattern, PATTERNS};
use lattice_weave::guarantee::{greedy_order, slots, width};
use lattice_weave::onepass::pack;
use lattice_weave::rng::Rng;
use lattice_weave::volume::PackOptions;
use lattice_weave::{Board, Tile};

/// A near-square family board with at least `slots` slots, and exactly that
/// many where a pattern allows it (`exact`: one slot row if need be).
fn board(
    d: &Diagram,
    cols: Pattern,
    rows: Pattern,
    slots: usize,
    exact: bool,
    t_ports: bool,
) -> Board {
    let step = |p| if matches!(p, Pattern::Paired) { 2 } else { 1 };
    let mut best: Option<(usize, usize, Board)> = None;
    for r in (step(rows)..=slots.max(2)).step_by(step(rows)) {
        let c = slots.div_ceil(r).div_ceil(step(cols)) * step(cols);
        let spec = FamilySpec {
            cols,
            rows,
            c,
            r,
            n_in: d.inputs.len(),
            t_ports,
        };
        let Ok(b) = family(&spec) else { continue };
        let n = b.tiles.iter().filter(|&&t| t == Tile::Slot).count();
        if n < slots || !b.is_valid() {
            continue;
        }
        let key = (if exact { n } else { 0 }, b.width.abs_diff(b.height));
        if best.as_ref().is_none_or(|x| key < (x.0, x.1)) {
            best = Some((key.0, key.1, b));
        }
    }
    match best {
        Some(b) => b.2,
        // No such board: the next size up.
        None => board(d, cols, rows, slots + 1, exact, t_ports),
    }
}

fn check(prefix: &str, random: usize) {
    let mut sets: Vec<_> = fs::read_dir("tests/fixtures/diagrams")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let bench = p
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("bench");
            bench == (prefix == "bench")
        })
        .collect();
    sets.sort();
    let (next, packs) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let bad = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            sc.spawn(|| {
                while let Some(p) = sets.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let d = Diagram::from_json(&fs::read_to_string(p).unwrap()).unwrap();
                    let needs_t = (0..d.n() as u32).any(|v| d.needs_t(v));
                    let mut rng = Rng::new(11);
                    let mut orders = vec![greedy_order(&d, None)];
                    for _ in 0..random {
                        let mut o: Vec<u32> = (0..d.n() as u32).collect();
                        rng.shuffle(&mut o);
                        orders.push(o);
                    }
                    for order in orders {
                        let need = slots(&d, &order);
                        for (i, cols) in PATTERNS.into_iter().enumerate() {
                            for (j, rows) in PATTERNS.into_iter().enumerate() {
                                for (slots, exact) in [(need, true), (2 * need, false)] {
                                    let mut b = board(&d, cols, rows, slots, exact, needs_t);
                                    // The fewest slots need a lane spot.
                                    if lane_spots(&b, 1).is_empty() {
                                        let more = slots.max(width(&d, &order) + 1);
                                        b = board(&d, cols, rows, more, exact, needs_t);
                                    }
                                    // The proof's routes on some of them.
                                    let proof = (i + j) % 2 == usize::from(exact);
                                    let o = PackOptions {
                                        proof_only: proof,
                                        ..PackOptions::default()
                                    };
                                    packs.fetch_add(1, Ordering::Relaxed);
                                    if let Err(e) = pack(&d, &b, &order, &o) {
                                        bad.lock().unwrap().push(format!(
                                            "{} {} ({slots} slots, proof {proof}): {e}",
                                            p.display(),
                                            b.name.clone().unwrap_or_default()
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    let bad = bad.into_inner().unwrap();
    eprintln!("{} packs, {} failed", packs.into_inner(), bad.len());
    assert!(bad.is_empty(), "{:#?}", &bad[..bad.len().min(10)]);
}

#[test]
fn one_pass_always_finishes() {
    check("", 12);
}

/// A spider with two inputs or two outputs is refused, not packed wrongly.
#[test]
fn two_boundaries_of_a_kind_are_refused() {
    let text = fs::read_to_string("tests/fixtures/diagrams/clifford-q2-s0.json").unwrap();
    for side in ["inputs", "outputs"] {
        let mut f: serde_json::Value = serde_json::from_str(&text).unwrap();
        f[side][1]["spider"] = f[side][0]["spider"].clone();
        let d = Diagram::from_json(&f.to_string()).unwrap();
        let b = board(&d, Pattern::Single, Pattern::Single, 16, false, true);
        let e = pack(&d, &b, &greedy_order(&d, None), &PackOptions::default()).unwrap_err();
        assert!(e.contains(&format!("two {side}")), "{e}");
    }
}

/// The long version (`cargo test --release -- --ignored`).
#[test]
#[ignore]
fn one_pass_always_finishes_stress() {
    check("", 120);
    check("bench", 6);
}
