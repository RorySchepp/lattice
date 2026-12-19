//! Spider placement (first version): every fixture places on a board the
//! search picks (its choice or, failing that, another finalist),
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
        let mut found = None;
        for (b, _, _) in place::search_boards(&r).unwrap() {
            if let (Some(p), _) = place::place_best(&d, &b, &PlaceOptions::default()) {
                found = Some((p, b));
                break;
            }
        }
        let (p, b) = found.unwrap_or_else(|| panic!("{name}: no board finished"));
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
