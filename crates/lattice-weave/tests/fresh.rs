//! The route proof: in empty layers above a board with a column on every
//! slot, every connection has a route (`fresh::needs`).

use lattice_weave::fresh::{needs, Needs};
use lattice_weave::generate::{family, FamilySpec, PATTERNS};
use lattice_weave::{Board, Tile};

fn boards(side: usize, factories: &[usize]) -> Vec<Board> {
    let mut out = Vec::new();
    for cols in PATTERNS {
        for rows in PATTERNS {
            for c in 1..=side {
                for r in 1..=side {
                    for &n_t in factories {
                        let spec = FamilySpec {
                            cols,
                            rows,
                            c,
                            r,
                            n_in: 1,
                            n_out: 0,
                            fixed: vec![],
                            n_t,
                            period: 10,
                        };
                        out.extend(family(&spec).ok().filter(Board::is_valid));
                    }
                }
            }
        }
    }
    out
}

#[test]
fn every_family_board_routes_every_connection() {
    let mut all = Needs::default();
    let (mut n, mut bad) = (0, Vec::new());
    for b in boards(7, &[0, 1, 2, 4, 8, 16]) {
        // One slot alone, or lanes on one axis only, is no board to pack on.
        if b.tiles.iter().filter(|&&t| t == Tile::Slot).count() < 2 {
            continue;
        }
        n += 1;
        match needs(&b, 6) {
            Ok(x) => all = all.join(x),
            Err(e) => bad.push(format!("{}: {e}\n{}", b.name.clone().unwrap(), b.render())),
        }
    }
    eprintln!("{n} boards, {} without a route; {all:?}", bad.len());
    for b in bad.iter().take(12) {
        eprintln!("{b}");
    }
    assert!(bad.is_empty());
    // Flat walks for plain wires and states, one step between layers for a
    // Hadamard wire or a turn, and room to come back down.
    let want = Needs {
        plain: 1,
        hadamard: 3,
        t: 1,
        s: 1,
        turn: 3,
    };
    assert_eq!(all, want);
}
