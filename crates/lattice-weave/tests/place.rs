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
        assert_eq!(p.volume, (b.width * b.height) as u64 * p.steps as u64);
        let f = p.to_json(&b.to_json(), &text, false).unwrap();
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
            p.to_json(&b.to_json(), &text, false).unwrap();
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
                    let ja = a.to_json(&b.to_json(), &text, false).unwrap();
                    let jc = c.to_json(&b.to_json(), &text, false).unwrap();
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
