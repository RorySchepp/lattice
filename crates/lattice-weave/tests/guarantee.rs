//! The pass that always finishes: every fixture, in its fixed greedy order
//! and in random orders, on the smallest family board of each slot pattern
//! with enough slots for the order's width, taking T and S states last,
//! with 1 to 8 T factories. Every case must pack on at least one of the
//! boards the safe pass tries (`PlaceOptions::safe`).
//!
//! Taking T early (`t_last: false`) is not covered: in a random order an
//! output spider placed before its neighbours can then fail to reach its
//! output tile with the right patch frame (fusion-q4-s1).

use std::fs;

use lattice_weave::diagram::Diagram;
use lattice_weave::generate::{family, FamilySpec, PATTERNS};
use lattice_weave::guarantee::{greedy_order, width};
use lattice_weave::place::{self, Order, PlaceOptions};
use lattice_weave::rng::Rng;
use lattice_weave::{Board, Tile};

fn fixtures(bench: bool) -> Vec<(String, String)> {
    let mut v: Vec<_> = fs::read_dir("tests/fixtures/diagrams")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("bench")
                == bench
        })
        .map(|p| {
            (
                p.file_stem().unwrap().to_string_lossy().into_owned(),
                fs::read_to_string(&p).unwrap(),
            )
        })
        .collect();
    v.sort();
    v
}

/// The smallest near-square family board of a pattern pair with at least
/// `slots` slots.
fn board_for(
    d: &Diagram,
    cols: lattice_weave::generate::Pattern,
    rows: lattice_weave::generate::Pattern,
    slots: usize,
    n_t: usize,
) -> Board {
    let step = |p| if format!("{p}") == "paired" { 2 } else { 1 };
    let (sc, sr) = (step(cols), step(rows));
    let fixed: Vec<bool> = d
        .inputs
        .iter()
        .zip(&d.outputs)
        .map(|(i, o)| i.0 == o.0)
        .collect();
    for m in slots.max(1).. {
        let c = (((m as f64).sqrt().ceil() as usize).div_ceil(sc) * sc).max(sc);
        let r = (m.div_ceil(c).div_ceil(sr) * sr).max(sr);
        let spec = FamilySpec {
            cols,
            rows,
            c,
            r,
            n_in: d.inputs.len(),
            n_out: d.outputs.len(),
            fixed: fixed.clone(),
            n_t,
            period: 10,
        };
        if let Ok(b) = family(&spec) {
            let n = b.tiles.iter().filter(|&&t| t == Tile::Slot).count();
            if n >= slots && b.validate().is_empty() {
                return b;
            }
        }
    }
    unreachable!()
}

fn orders(d: &Diagram, random: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut out = vec![greedy_order(d)];
    let mut rng = Rng::new(seed);
    for _ in 0..random {
        let mut o: Vec<u32> = (0..d.n() as u32).collect();
        rng.shuffle(&mut o);
        out.push(o);
    }
    out
}

/// Every (diagram, order, T count, t_last) must pack on at least one of
/// the boards the safe pass tries: each slot pattern pair at each of
/// `sizes` times the slots the order needs (the pass itself uses 1, 1.5, 2
/// and 3). Returns (cases, single packs that
/// failed, packs).
fn check(
    sets: &[(String, String)],
    random: usize,
    factories: &[usize],
    t_lasts: &[bool],
    sizes: &[f64],
) -> (usize, usize, usize) {
    let (mut cases, mut failed, mut packs) = (0, 0, 0);
    for (name, text) in sets {
        if std::env::var("LW_ONLY").is_ok_and(|o| &o != name) {
            continue;
        }
        let d = Diagram::from_json(text).unwrap();
        let needs_t = (0..d.n() as u32).any(|v| d.needs_t(v));
        let outs: std::collections::HashSet<u32> = d.outputs.iter().map(|o| o.0).collect();
        for (k, order) in orders(&d, random, 7).into_iter().enumerate() {
            let w = width(&d, &order);
            let need = w.slots + outs.len() + 1;
            for &n_t in factories {
                let n_t = if needs_t { n_t } else { 0 };
                for &t_last in t_lasts {
                    let mut ok = false;
                    let mut errs = Vec::new();
                    for &f in sizes {
                        let slots = ((need as f64) * f).ceil() as usize;
                        for &cols in &PATTERNS {
                            for &rows in &PATTERNS {
                                let b = board_for(&d, cols, rows, slots, n_t);
                                let o = PlaceOptions {
                                    order: Order::Given(order.clone().into()),
                                    safe: true,
                                    t_last,
                                    ..PlaceOptions::default()
                                };
                                packs += 1;
                                match place::place(&d, &b, &o) {
                                    Ok(_) => ok = true,
                                    Err(e) => {
                                        failed += 1;
                                        errs.push(format!("{f}x {cols}/{rows}: {e}"));
                                    }
                                }
                            }
                        }
                    }
                    cases += 1;
                    if std::env::var_os("LW_PROGRESS").is_some() {
                        eprintln!(
                            "{name} order {k} {n_t} T t_last {t_last}: ok {ok}, {} boards failed",
                            errs.len()
                        );
                    }
                    assert!(ok, "{name} order {k} (width {w:?}), {n_t} T, t_last {t_last}: every board failed: {errs:?}");
                }
            }
        }
    }
    eprintln!("{cases} cases, {failed} of {packs} single packs failed");
    (cases, failed, packs)
}

#[test]
fn safe_pass_always_finishes() {
    let (cases, _, _) = check(&fixtures(false), 1, &[4], &[true], &[1.0, 2.0]);
    assert!(cases > 0);
}

/// The long version: more random orders and factory counts, and the
/// 20-qubit bench pair (`cargo test --release -- --ignored`).
#[test]
#[ignore]
fn safe_pass_always_finishes_stress() {
    let all = [1.0, 1.5, 2.0, 3.0];
    check(&fixtures(false), 20, &[1, 2, 4, 8], &[true], &all);
    check(&fixtures(true), 4, &[2, 8], &[true], &all);
}
