//! The pass that always finishes: a spider order fixed before packing, its
//! width (the most spiders the order holds open at once) and the slots a
//! board needs for it.
//!
//! A spider is open from its placement until it can close: every
//! neighbour placed, every R13 predecessor closed and, for a T spider,
//! every R10 predecessor closed (its T comes after those end). Open spiders
//! each need a column tile. Outputs keep their own (reserved) tiles; every
//! other open spider needs a slot, input tiles being slots after step 1. With one slot more than the
//! most of those at any placement, the next spider always finds a free
//! column tile once the open spiders that wait only on time (a T factory
//! refilling, an S fix in a later step) have closed; see
//! [`crate::place::PlaceOptions::safe`].

use crate::diagram::Diagram;

/// A spider order fixed before packing: the input spiders first (they
/// start as columns), then again and again the unplaced spider that adds
/// the fewest open spiders (its own, if it will wait on unplaced
/// neighbours, minus the neighbours whose last unplaced neighbour it is);
/// ties go to the one with the most placed neighbours, then the lowest id.
pub fn greedy_order(d: &Diagram) -> Vec<u32> {
    let n = d.n();
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    // Unplaced neighbours per spider (a wire counted once per end).
    let mut left: Vec<usize> = (0..n).map(|v| d.spider_wires[v].len()).collect();
    let place = |v: usize, placed: &mut Vec<bool>, left: &mut Vec<usize>, order: &mut Vec<u32>| {
        placed[v] = true;
        order.push(v as u32);
        for &wi in &d.spider_wires[v] {
            let u = d.other(wi, v as u32) as usize;
            left[u] -= 1;
        }
    };
    let mut inputs: Vec<usize> = d.inputs.iter().map(|&(s, _)| s as usize).collect();
    inputs.sort_unstable();
    inputs.dedup();
    for v in inputs {
        if !placed[v] {
            place(v, &mut placed, &mut left, &mut order);
        }
    }
    while order.len() < n {
        let mut best: Option<(i64, i64, usize)> = None;
        for v in 0..n {
            if placed[v] {
                continue;
            }
            let mut np = 0i64;
            let mut closes = 0i64;
            for &wi in &d.spider_wires[v] {
                let u = d.other(wi, v as u32) as usize;
                if placed[u] {
                    np += 1;
                    if left[u] == 1 && !d.is_output[u] {
                        closes += 1;
                    }
                }
            }
            let stays = (np as usize) < d.spider_wires[v].len() || d.is_output[v];
            let key = (i64::from(stays) - closes, -np, v);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        let (_, _, v) = best.expect("an unplaced spider");
        place(v, &mut placed, &mut left, &mut order);
    }
    order
}

/// How much an order holds open, counted over its placements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Width {
    /// The most spiders open at one placement (inputs and outputs
    /// included).
    pub open: usize,
    /// The most open spiders at one placement that are not outputs (each
    /// needs a slot; input tiles are slots), the placed one included. A
    /// board needs this many slots beyond its output tiles.
    pub slots: usize,
}

/// The width of `order` (every spider once; spiders it leaves out come
/// after it, by id). Input spiders count as placed first.
pub fn width(d: &Diagram, order: &[u32]) -> Width {
    let n = d.n();
    let is_input: Vec<bool> = {
        let mut x = vec![false; n];
        for &(s, _) in &d.inputs {
            x[s as usize] = true;
        }
        x
    };
    let mut seq: Vec<u32> = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for v in (0..n as u32)
        .filter(|&v| is_input[v as usize])
        .chain(order.iter().copied())
    {
        if (v as usize) < n && !seen[v as usize] {
            seen[v as usize] = true;
            seq.push(v);
        }
    }
    seq.extend((0..n as u32).filter(|&v| !seen[v as usize]));
    let mut pos = vec![0usize; n];
    for (i, &v) in seq.iter().enumerate() {
        pos[v as usize] = i;
    }
    // The placement after which each spider can close (n: never, outputs).
    let mut end: Vec<usize> = (0..n)
        .map(|v| {
            if d.is_output[v] {
                return n;
            }
            d.spider_wires[v]
                .iter()
                .map(|&wi| pos[d.other(wi, v as u32) as usize])
                .chain(std::iter::once(pos[v]))
                .max()
                .unwrap()
        })
        .collect();
    // Closing order (R13) and T after its R10 predecessors: both point
    // from earlier spiders in the flow, so a few passes settle them.
    loop {
        let mut changed = false;
        for v in 0..n {
            if d.is_output[v] {
                continue;
            }
            let mut e = end[v];
            for &s in &d.r13_preds[v] {
                e = e.max(end[s as usize]);
            }
            if d.needs_t(v as u32) {
                for &s in &d.r10_preds[v] {
                    e = e.max(end[s as usize]);
                }
            }
            if e != end[v] {
                end[v] = e.min(n);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Input tiles are slots too (free after the first step), so only
    // outputs, on their output tiles, need no slot of their own here.
    let own_tile = |v: usize| d.is_output[v];
    let (mut open, mut slots) = (0, 0);
    // At placement i: placed spiders still open after it, and the placed one.
    let mut start = vec![0i64; n + 2];
    let mut start_s = vec![0i64; n + 2];
    for v in 0..n {
        // Open over placements pos[v] ..= end[v] - 1 (and at pos[v] itself
        // while it is being placed).
        let a = pos[v];
        let b = end[v].max(a + 1).min(n);
        start[a] += 1;
        start[b] -= 1;
        if !own_tile(v) {
            start_s[a] += 1;
            start_s[b] -= 1;
        }
    }
    let (mut run, mut run_s) = (0i64, 0i64);
    for i in 0..n {
        run += start[i];
        run_s += start_s[i];
        open = open.max(run as usize);
        slots = slots.max(run_s as usize);
    }
    Width { open, slots }
}
