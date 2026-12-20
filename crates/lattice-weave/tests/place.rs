//! Spider placement: every fixture places on the board the
//! search picks, and on random boards (dead tiles, few or no free slots),
//! deterministically, with one pipe per wire, every cell owned once and
//! given a block type. (The full checker is the Python one:
//! python/tests/test_volume_check.py.)

use std::collections::HashSet;
use std::fs;

use lattice_weave::diagram::Diagram;
use lattice_weave::generate::{family, FamilySpec, PATTERNS};
use lattice_weave::place::{self, Order, PlaceOptions};
use lattice_weave::rng::Rng;
use lattice_weave::search::{self, SearchOptions};
use lattice_weave::{Board, Pos, Tile};

fn fixtures() -> Vec<(String, String)> {
    let mut v: Vec<_> = fs::read_dir("tests/fixtures/diagrams")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            !p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("bench")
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

#[test]
fn every_fixture_places_and_is_sound() {
    for (name, text) in fixtures() {
        let d = Diagram::from_json(&text).unwrap();
        let r =
            search::search(&d, &SearchOptions::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (b, p) = (r.board().clone(), r.placed.clone());
        assert_eq!(
            p.volume,
            ((b.width * b.height + 15 * b.t_ports.len()) as u64) * p.steps as u64
        );
        let f = p.to_json(&b.to_json(), &text).unwrap();
        // One Hadamard pipe per wire.
        let mut wires: Vec<u64> = f["wires"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["wire"].as_u64().unwrap())
            .collect();
        wires.sort_unstable();
        assert_eq!(
            wires,
            (0..d.wires.len() as u64).collect::<Vec<_>>(),
            "{name}"
        );
        // Every cell owned once, with a valid block type.
        let mut seen = HashSet::new();
        for s in f["spiders"].as_array().unwrap() {
            let kinds = s["kinds"].as_array().unwrap();
            assert_eq!(kinds.len(), s["cells"].as_array().unwrap().len(), "{name}");
            for k in kinds {
                let k = k.as_str().unwrap();
                assert!(
                    k.len() == 3 && k.contains('X') && k.contains('Z'),
                    "{name}: {k}"
                );
            }
            for c in s["cells"].as_array().unwrap() {
                assert!(seen.insert(c.to_string()), "{name}: cell {c} owned twice");
            }
        }
        assert_eq!(seen.len(), p.cells_used, "{name}");
    }
}

/// Is `p` beside an input or output tile? Those lanes stay: an output's
/// frame can allow its column to branch along one axis only, so a dead
/// lane there can leave its T or fix out of reach.
fn beside_io(b: &Board, p: Pos) -> bool {
    b.inputs
        .iter()
        .chain(&b.outputs)
        .any(|q| q.0.abs_diff(p.0) + q.1.abs_diff(p.1) == 1)
}

/// A random family board with random sizes and T factories, and
/// with probability one half some lane tiles turned dead or into slots
/// where the board stays valid (sometimes no free slot is left).
fn random_board(rng: &mut Rng, n_in: usize, n_out: usize) -> Board {
    loop {
        let cols = PATTERNS[rng.range(0, 1)];
        let rows = PATTERNS[rng.range(0, 1)];
        let r = rng.range(2, 8) / 2 * 2;
        // At least one slot column beside the input and output columns.
        let c = (n_in.div_ceil(r) + n_out.div_ceil(r) + rng.range(2, 6)).max(2) / 2 * 2;
        let spec = FamilySpec {
            cols,
            rows,
            c,
            r,
            n_in,
            n_out,
            fixed: vec![],
            n_t: rng.range(1, 4),
            period: rng.range(1, 10) as u32,
        };
        let Ok(mut b) = family(&spec) else { continue };
        if !b.is_valid() {
            continue;
        }
        if rng.range(0, 1) == 0 {
            let ports: HashSet<Pos> = b.t_ports.iter().map(|t| t.pos).collect();
            let mut lanes: Vec<Pos> = (0..b.height)
                .flat_map(|y| (0..b.width).map(move |x| Pos(x as u32, y as u32)))
                .filter(|p| b.tile(*p) == Tile::Lane && !ports.contains(p) && !beside_io(&b, *p))
                .collect();
            rng.shuffle(&mut lanes);
            let k = (0.15 * rng.unit() * lanes.len() as f64) as usize;
            for (i, p) in lanes.into_iter().take(2 * k).enumerate() {
                b.set(p, if i < k { Tile::Dead } else { Tile::Slot });
                if !b.is_valid() {
                    b.set(p, Tile::Lane);
                }
            }
        }
        return b;
    }
}

/// The cases that used to corner the packer: random boards, some with no
/// free slot at all (every slot an input or output tile), where waiting
/// spiders must sit on lane tiles that keep the lanes connected.
#[test]
fn random_boards_place() {
    for (name, text) in fixtures() {
        let d = Diagram::from_json(&text).unwrap();
        for seed in 0..8 {
            let b = random_board(&mut Rng::new(seed), d.inputs.len(), d.outputs.len());
            let (p, log) = place::place_best(&d, &b, &PlaceOptions::default());
            let p =
                p.unwrap_or_else(|| panic!("{name}, board seed {seed}: {log:?}\n{}", b.render()));
            p.to_json(&b.to_json(), &text).unwrap();
        }
    }
}

#[test]
fn placement_is_deterministic() {
    for name in ["clifford-q5-s1", "fusion-q5-s2"] {
        let text = fs::read_to_string(format!("tests/fixtures/diagrams/{name}.json")).unwrap();
        let d = Diagram::from_json(&text).unwrap();
        let r = search::search(&d, &SearchOptions::default()).unwrap();
        let b = r.board().clone();
        for order in place::portfolio() {
            let o = PlaceOptions {
                order: order.clone(),
                ..PlaceOptions::default()
            };
            let (a, c) = (place::place(&d, &b, &o), place::place(&d, &b, &o));
            match (a, c) {
                (Ok(a), Ok(c)) => {
                    assert_eq!(
                        (a.steps, a.cells_used),
                        (c.steps, c.cells_used),
                        "{name} {}",
                        order.label()
                    );
                    let ja = a.to_json(&b.to_json(), &text).unwrap();
                    let jc = c.to_json(&b.to_json(), &text).unwrap();
                    assert_eq!(ja, jc);
                }
                (Err(a), Err(c)) => assert_eq!(a, c),
                _ => panic!("{name} {}: runs differ", order.label()),
            }
        }
        // A given order listing every spider by index is the index order.
        let given = Order::Given((0..d.n() as u32).collect());
        let at = |order| {
            let o = PlaceOptions {
                order,
                ..PlaceOptions::default()
            };
            place::place(&d, &b, &o).map(|p| (p.steps, p.cells_used))
        };
        assert_eq!(at(given), at(Order::Index), "{name}");
    }
}

#[test]
fn search_starts_from_given_seeds() {
    use lattice_weave::generate::Pattern;
    use lattice_weave::search::Key;
    let text = fs::read_to_string("tests/fixtures/diagrams/clifford-q4-s1.json").unwrap();
    let d = Diagram::from_json(&text).unwrap();
    let seed = Key {
        cols: Pattern::Paired,
        rows: Pattern::Single,
        c: 6,
        r: 4,
        n_t: 99,
        fixed: false,
    };
    let o = SearchOptions {
        seeds: vec![seed],
        ..SearchOptions::default()
    };
    let r = search::search(&d, &o).unwrap();
    // The walk starts at the seed (its n_t set by the search) and only
    // moves to neighbours, so every board keeps the seed's patterns.
    let first = r.candidates[0].key;
    assert_eq!(
        (first.cols, first.rows, first.c, first.r),
        (seed.cols, seed.rows, 6, 4)
    );
    assert_eq!(first.n_t, 2);
    assert!(r
        .candidates
        .iter()
        .all(|c| (c.key.cols, c.key.rows) == (seed.cols, seed.rows)));
    // A seed that makes no board falls back to the built-in seeds.
    let o = SearchOptions {
        seeds: vec![Key { c: 0, ..seed }],
        ..SearchOptions::default()
    };
    let dflt = search::search(&d, &SearchOptions::default()).unwrap();
    let fell = search::search(&d, &o).unwrap();
    assert_eq!(fell.placed.volume, dflt.placed.volume);
}

#[test]
fn weighted_routing_places_soundly_and_deterministically() {
    for name in ["clifford-q4-s2", "fusion-q4-s1", "fusion-q6-s1"] {
        let text = fs::read_to_string(format!("tests/fixtures/diagrams/{name}.json")).unwrap();
        let d = Diagram::from_json(&text).unwrap();
        let b = search::search(&d, &SearchOptions::default())
            .unwrap()
            .board()
            .clone();
        for w in [0.0, 0.5, 2.0] {
            let mut th = vec![0.0; place::ROUTE_FEATURES.len()];
            th[0] = w;
            let o = PlaceOptions {
                route_costs: Some(th),
                ..PlaceOptions::default()
            };
            let (a, c) = (place::place(&d, &b, &o), place::place(&d, &b, &o));
            let (Ok(a), Ok(c)) = (a, c) else {
                continue; // this order does not fit: the portfolio covers it
            };
            assert_eq!(
                (a.steps, a.cells_used),
                (c.steps, c.cells_used),
                "{name} {w}"
            );
            let f = a.to_json(&b.to_json(), &text).unwrap();
            let mut wires: Vec<u64> = f["wires"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w["wire"].as_u64().unwrap())
                .collect();
            wires.sort_unstable();
            assert_eq!(
                wires,
                (0..d.wires.len() as u64).collect::<Vec<_>>(),
                "{name} {w}"
            );
        }
    }
}

#[test]
fn learned_route_costs_give_whole_layouts() {
    for name in ["clifford-q4-s2", "fusion-q4-s1", "fusion-q6-s1"] {
        let text = fs::read_to_string(format!("tests/fixtures/diagrams/{name}.json")).unwrap();
        let d = Diagram::from_json(&text).unwrap();
        let b = search::search(&d, &SearchOptions::default())
            .unwrap()
            .board()
            .clone();
        // Any weights, negative ones included, give a whole layout.
        let tuned = PlaceOptions {
            route_costs: Some(vec![1.0, -0.5, 0.5, -2.0, 0.3, 0.8, -0.4]),
            ..PlaceOptions::default()
        };
        if let Ok(p) = place::place(&d, &b, &tuned) {
            let f = p.to_json(&b.to_json(), &text).unwrap();
            assert_eq!(
                f["wires"].as_array().unwrap().len(),
                d.wires.len(),
                "{name}"
            );
        }
    }
}

#[test]
fn learned_step_orders_give_whole_layouts_deterministically() {
    for name in ["clifford-q4-s2", "fusion-q4-s1", "fusion-q6-s1"] {
        let text = fs::read_to_string(format!("tests/fixtures/diagrams/{name}.json")).unwrap();
        let d = Diagram::from_json(&text).unwrap();
        let b = search::search(&d, &SearchOptions::default())
            .unwrap()
            .board()
            .clone();
        let n = place::STEP_FEATURES.len();
        let mut greedy = vec![0.0; n];
        greedy[0] = 1.0;
        greedy[1] = -0.2;
        let odd: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
        for w in [greedy, odd, vec![0.0; n]] {
            let o = PlaceOptions {
                order: Order::Learned(w.clone().into()),
                ..PlaceOptions::default()
            };
            let (Ok(a), Ok(c)) = (place::place(&d, &b, &o), place::place(&d, &b, &o)) else {
                continue; // this order does not fit: the portfolio covers it
            };
            assert_eq!((a.steps, a.cells_used), (c.steps, c.cells_used), "{name}");
            let f = a.to_json(&b.to_json(), &text).unwrap();
            assert_eq!(
                f["wires"].as_array().unwrap().len(),
                d.wires.len(),
                "{name} {w:?}"
            );
        }
    }
}

#[test]
fn net_orders_match_learned_and_traces_record_the_choices() {
    for name in ["clifford-q4-s2", "fusion-q4-s1", "fusion-q6-s1"] {
        let text = fs::read_to_string(format!("tests/fixtures/diagrams/{name}.json")).unwrap();
        let d = Diagram::from_json(&text).unwrap();
        let b = search::search(&d, &SearchOptions::default())
            .unwrap()
            .board()
            .clone();
        let n = place::STEP_FEATURES.len();
        let w: Vec<f64> = (0..n).map(|i| ((i * 3) % 4) as f64 - 1.5).collect();
        // The same weights for every spider, no bias: the linear order.
        let per: Vec<f64> = (0..d.k.len())
            .flat_map(|_| w.iter().copied().chain([0.0]))
            .collect();
        assert_eq!(per.len(), d.k.len() * place::NET_STRIDE);
        let lin = PlaceOptions {
            order: Order::Learned(w.clone().into()),
            ..PlaceOptions::default()
        };
        let net = |temp: f64, seed: u64, trace: bool| PlaceOptions {
            order: Order::Net(std::sync::Arc::new(place::NetOrder {
                weights: per.clone(),
                temp,
                seed,
            })),
            trace,
            ..PlaceOptions::default()
        };
        let (Ok(a), Ok(c)) = (
            place::place(&d, &b, &lin),
            place::place(&d, &b, &net(0.0, 0, true)),
        ) else {
            continue;
        };
        assert_eq!((a.steps, a.volume), (c.steps, c.volume), "{name}");
        assert!(a.trace.is_empty());
        assert!(!c.trace.is_empty(), "{name}");
        for t in &c.trace {
            assert_eq!(t.cands.len(), t.feats.len());
            assert!(!t.cands.is_empty() && t.cands.len() <= place::TRACE_CANDIDATES);
        }
        // Drawn orders: the same seed gives the same pack, and any draw
        // gives a whole layout.
        for seed in 1..4 {
            if let (Ok(x), Ok(y)) = (
                place::place(&d, &b, &net(1.0, seed, false)),
                place::place(&d, &b, &net(1.0, seed, false)),
            ) {
                assert_eq!((x.steps, x.cells_used), (y.steps, y.cells_used), "{name}");
                let f = x.to_json(&b.to_json(), &text).unwrap();
                assert_eq!(
                    f["wires"].as_array().unwrap().len(),
                    d.wires.len(),
                    "{name}"
                );
            }
        }
    }
}
