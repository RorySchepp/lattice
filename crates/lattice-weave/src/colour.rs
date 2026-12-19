//! Spider colours: each spider of a (graph-like) diagram drawn as a Z or an
//! X spider. An X spider is a Z spider with a Hadamard on every leg, so a
//! wire's Hadamard flag toggles when its two spiders differ in colour. Most
//! Hadamard wires of a graph-like diagram become plain this way; the ones
//! left need a Hadamard pipe (and, along x or y, a box: see `place`).

use crate::diagram::Diagram;
use crate::rng::Rng;

/// Hadamard wires left with colours `x` (`true`: X spider).
pub fn hadamards(d: &Diagram, x: &[bool]) -> usize {
    d.wires
        .iter()
        .filter(|&&(a, b, h)| h ^ x[a as usize] ^ x[b as usize])
        .count()
}

/// Colours with few Hadamard wires left: local search (flip a spider while
/// that removes Hadamard wires) from a breadth-first two-colouring and a few
/// random starts. Deterministic.
pub fn choose(d: &Diagram) -> Vec<bool> {
    let n = d.n();
    // Gain of flipping v: Hadamard wires at v that turn plain, minus plain
    // ones that turn Hadamard.
    let gain = |x: &[bool], v: usize| -> i64 {
        d.spider_wires[v]
            .iter()
            .map(|&wi| {
                let (a, b, h) = d.wires[wi as usize];
                if h ^ x[a as usize] ^ x[b as usize] {
                    1
                } else {
                    -1
                }
            })
            .sum()
    };
    let descend = |x: &mut Vec<bool>| loop {
        let mut moved = false;
        for v in 0..n {
            if gain(x, v) > 0 {
                x[v] = !x[v];
                moved = true;
            }
        }
        if !moved {
            break;
        }
    };
    // Breadth-first start: alternate colours across Hadamard wires.
    let mut bfs = vec![false; n];
    let mut seen = vec![false; n];
    for s in 0..n {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut q = std::collections::VecDeque::from([s]);
        while let Some(v) = q.pop_front() {
            for &wi in &d.spider_wires[v] {
                let u = d.other(wi, v as u32) as usize;
                if !seen[u] {
                    seen[u] = true;
                    bfs[u] = bfs[v] ^ d.wires[wi as usize].2;
                    q.push_back(u);
                }
            }
        }
    }
    let mut best = vec![false; n];
    let mut best_h = hadamards(d, &best);
    let mut rng = Rng::new(0x5eed_c010);
    for start in 0..8 {
        let mut x = match start {
            0 => bfs.clone(),
            1 => vec![false; n],
            _ => (0..n).map(|_| rng.next_u64() & 1 == 1).collect(),
        };
        descend(&mut x);
        let h = hadamards(d, &x);
        if h < best_h {
            best_h = h;
            best = x;
        }
    }
    best
}
