//! The pass that always finishes: a spider order fixed before packing, its
//! width (the most spiders the order holds open at once) and the slots a
//! board needs for it.
//!
//! A spider is open from its placement until it can close: every
//! neighbour placed, every R13 predecessor closed and, for a T spider,
//! every R10 predecessor closed (its T comes after those end). Open spiders
//! each need a column tile, a slot; input tiles are slots after step 1, and
//! outputs, which stay open to the end, may end on any slot (the board
//! lists no output tiles). With one slot more than the most open spiders
//! at any placement (or none more: see [`slots`]), the next spider always finds a free
//! column tile once the open spiders that wait only on time (a T factory
//! refilling, an S fix in a later step) have closed; see
//! [`crate::onepass`].

use crate::diagram::Diagram;
use crate::rng::Rng;

/// A spider order fixed before packing: the input spiders first (they
/// start as columns), then again and again the unplaced spider that adds
/// the fewest open spiders (its own, if it will wait on unplaced
/// neighbours, minus the neighbours whose last unplaced neighbour it is);
/// ties go to the one with the most placed neighbours, then the lowest id,
/// or with `seed` a random one.
pub fn greedy_order(d: &Diagram, seed: Option<u64>) -> Vec<u32> {
    let mut rng = seed.map(Rng::new);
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
        let mut best: Option<(i64, i64, u64, usize)> = None;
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
            let key = (
                i64::from(stays) - closes,
                -np,
                rng.as_mut().map_or(0, Rng::next_u64),
                v,
            );
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        let (_, _, _, v) = best.expect("an unplaced spider");
        place(v, &mut placed, &mut left, &mut order);
    }
    order
}

/// The slots `order` needs on a board with a lane spot
/// ([`crate::fresh::lane_spots`]). When a spider is placed, those before it
/// that wait for it or a later one each hold a slot; it takes one more unless
/// it can start on a lane: because it can do all it has to at once (all its
/// neighbours are placed, and what it has to end after has ended), or because
/// a neighbour only waits for their wire and then leaves it a slot.
pub fn slots(d: &Diagram, order: &[u32]) -> usize {
    let (pos, end) = open_until(d, order);
    let n = d.n();
    let mut held = vec![0i64; n + 2];
    for v in 0..n {
        // Held at the placements after its own, up to the one it waits for.
        held[pos[v] + 1] += 1;
        held[end[v].max(pos[v]) + 1] -= 1;
        let before = |s: &u32| end[*s as usize] < pos[v];
        let brief = !d.is_output[v]
            && end[v] == pos[v]
            && !d.inputs.iter().any(|&(s, _)| s as usize == v)
            && !d.spider_wires[v].is_empty()
            && d.r13_preds[v].iter().all(before)
            && (!d.needs_t(v as u32) || d.r10_preds[v].iter().all(before));
        let leaves = |u: usize| {
            end[u] == pos[v]
                && pos[u] < pos[v]
                && d.r13_preds[u].iter().all(before)
                && (!d.needs_t(u as u32) || d.r10_preds[u].iter().all(before))
        };
        let input = d.inputs.iter().any(|&(s, _)| s as usize == v);
        let mut wires = d.spider_wires[v].iter();
        let handed = !input && wires.any(|&w| leaves(d.other(w, v as u32) as usize));
        if !brief && !handed {
            held[pos[v]] += 1;
            held[pos[v] + 1] -= 1;
        }
    }
    let mut run = 0i64;
    held[..n]
        .iter()
        .map(|x| {
            run += x;
            run
        })
        .max()
        .unwrap_or(0) as usize
}

/// The width of `order`: the most spiders it holds open at one placement,
/// the placed one, inputs and outputs included. The order holds every
/// spider once (those it leaves out come after it, by id); input spiders
/// count as placed first.
pub fn width(d: &Diagram, order: &[u32]) -> usize {
    let n = d.n();
    let (pos, end) = open_until(d, order);
    // Spider v is open over placements pos[v] ..= end[v] - 1, and at
    // pos[v] itself while it is being placed.
    let mut start = vec![0i64; n + 2];
    for v in 0..n {
        let a = pos[v];
        start[a] += 1;
        start[end[v].max(a + 1).min(n)] -= 1;
    }
    let mut run = 0i64;
    let mut open = 0;
    for x in &start[..n] {
        run += x;
        open = open.max(run);
    }
    open as usize
}

/// Each spider's place in `order`, and the placement after which it can close
/// (n: never, outputs).
fn open_until(d: &Diagram, order: &[u32]) -> (Vec<usize>, Vec<usize>) {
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
    (pos, end)
}
