//! Spider placement (first version): every fixture places on the board the
//! search picks, and on random boards (dead tiles, few or no free slots),
//! deterministically, with one pipe per wire, every cell owned once and
//! given a block type. (The full checker is the Python one:
//! python/tests/test_volume_check.py.)

use std::collections::HashSet;
use std::fs;

use lattice_core::diagram::Diagram;
use lattice_core::place::{self, Order, PlaceOptions};
use lattice_core::search::{self, SearchOptions};
use lattice_core::Board;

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
        let r = search::search(&text, &SearchOptions::default()).unwrap();
        // The search's own choice, not a fallback finalist.
        let (b, _, _) = place::search_boards(&r).unwrap().remove(0);
        let p = place::place_best(&d, &b, &PlaceOptions::default())
            .0
            .unwrap_or_else(|| panic!("{name}: the search's board did not finish"));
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

/// The cases that used to corner the packer: random boards, some with no
/// free slot at all (every slot an input or output tile), where waiting
/// spiders must sit on lane tiles that keep the lanes connected.
#[test]
fn random_boards_place() {
    use lattice_core::generate::random_board;
    use lattice_core::rng::Rng;
    for (name, text) in fixtures() {
        let d = Diagram::from_json(&text).unwrap();
        for seed in 0..8 {
            let b = random_board(&mut Rng::new(seed), d.inputs.len(), d.outputs.len());
            let (p, log) = place::place_best(&d, &b, &PlaceOptions::default());
            let p = p.unwrap_or_else(|| panic!("{name}, board seed {seed}: {log:?}"));
            p.to_json(&b.to_json(), &text, false).unwrap();
        }
    }
}

#[test]
fn placement_is_deterministic() {
    for name in ["clifford-q5-s1", "fusion-q5-s2"] {
        let text = fs::read_to_string(format!("tests/fixtures/diagrams/{name}.json")).unwrap();
        let d = Diagram::from_json(&text).unwrap();
        let r = search::search(&text, &SearchOptions::default()).unwrap();
        let b = Board::from_json(&serde_json::to_string(&r.schedule.board).unwrap()).unwrap();
        for order in place::portfolio() {
            let o = PlaceOptions {
                order,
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
        let _ = Order::Greedy;
    }
}
