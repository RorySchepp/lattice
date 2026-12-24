//! Routes through empty layers: the step of the packer that must never
//! fail. Open spiders are columns on slots, running straight up through
//! `layers` empty layers whose lanes are all free. From any column, a path
//! over the lanes makes one connection: a wire to another column, a T or S
//! state, or the column's own turn to the other orientation.
//!
//! A column's orientation is one bit (its frame, see [`crate::volume`]): it
//! fixes the axis its side links leave along, y for 0 and x for 1. A link
//! at a column's side always has frame 0, turns inside a layer keep the
//! frame, and a step between layers flips it exactly when the path arrives
//! along one of x and y and leaves along the other. So a plain wire is a
//! flat walk and a Hadamard wire needs one such step.
//!
//! [`needs`] tries every case on a board with a column on every slot, the
//! most crowded a layer can be: a route found there is free whichever slots
//! are in use. That a route exists for each frame of each
//! end is enough whatever the frames depend on: a column not yet fixed
//! takes either.

use std::collections::VecDeque;

use crate::board::{Board, Tile};
use crate::volume::{enc, tc};

/// What a path from a column has to reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goal {
    /// The column on tile `to` with frame `frame`, by a Hadamard or plain
    /// wire.
    Wire {
        to: usize,
        frame: u8,
        hadamard: bool,
    },
    /// A T port.
    T,
    /// A free lane cell to make an S state in (a T port's tile is one while
    /// it gives nothing).
    S,
    /// A slot without another column (its own included), with this frame.
    Turn { frame: u8 },
}

/// A route: its cells `(tile, layer)` in order, the spider's column aside
/// (for a turn, from the cell above the column's cut end), and the tile its last
/// cell meets the goal at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    pub cells: Vec<(usize, usize)>,
    pub meets: usize,
    /// The layer it meets the goal in.
    pub layer: usize,
}

/// The axis a column of this frame has its side links along.
fn side_axis(frame: u8) -> u8 {
    // A side link along `a` makes the cell a junction whose X boundary is
    // normal to the other in-plane axis.
    if enc(2, 1) == frame {
        0
    } else {
        1
    }
}

/// The neighbour of tile `i` across face `f` (0 +x, 1 -x, 2 +y, 3 -y).
fn beside(b: &Board, i: usize, f: u8) -> Option<usize> {
    let (x, y) = (i % b.width, i / b.width);
    match f {
        0 => (x + 1 < b.width).then(|| i + 1),
        1 => (x > 0).then(|| i - 1),
        2 => (y + 1 < b.height).then(|| i + b.width),
        _ => (y > 0).then(|| i - b.width),
    }
}

struct Node {
    tile: usize,
    layer: usize,
    /// Axis the path came in along, and the frame of that link.
    axis: u8,
    frame: u8,
    from: Option<usize>,
}

fn on_path(nodes: &[Node], mut k: usize, tile: usize, layer: usize) -> bool {
    loop {
        if (nodes[k].tile, nodes[k].layer) == (tile, layer) {
            return true;
        }
        match nodes[k].from {
            Some(p) => k = p,
            None => return false,
        }
    }
}

/// A side link the search can make: from path node `node` (or, `None`, from
/// the column itself) to tile `to` in `layer`, along `axis`, with `frame` on
/// this side of the link.
struct Side {
    node: Option<usize>,
    to: usize,
    layer: usize,
    axis: u8,
    frame: u8,
}

/// Breadth-first search from the column on `from` over the free cells of
/// `layers` empty layers, until `side` accepts a side link or, for a turning
/// column (`turn`), `top` accepts a node. The nodes, and what was accepted.
#[allow(clippy::too_many_arguments)]
fn search(
    b: &Board,
    live: &[bool],
    from: usize,
    frame: u8,
    turn: bool,
    layers: usize,
    mut side: impl FnMut(&Side) -> bool,
    mut top: impl FnMut(&[Node], usize) -> bool,
) -> (Vec<Node>, Option<Side>, Option<usize>) {
    // A turning column ends in layer 0, so its tile is free above that.
    let open = |i: usize| match b.tiles[i] {
        Tile::Lane | Tile::Slot => !live[i] || (turn && i == from),
        Tile::Dead => false,
    };
    let state = |tile: usize, layer: usize, axis: u8, frame: u8| {
        (tile * layers + layer) * 6 + usize::from(axis) * 2 + usize::from(frame)
    };
    let mut seen = vec![false; b.tiles.len() * layers * 6];
    let mut nodes: Vec<Node> = Vec::new();
    let mut queue = VecDeque::new();
    if turn {
        // From the cut end up into layer 0, then any way.
        seen[state(from, 0, 2, frame)] = true;
        nodes.push(Node {
            tile: from,
            layer: 0,
            axis: 2,
            frame,
            from: None,
        });
        queue.push_back(0);
    } else {
        let axis = side_axis(frame);
        for layer in 0..layers {
            for f in [2 * axis, 2 * axis + 1] {
                let Some(t) = beside(b, from, f) else {
                    continue;
                };
                let own = Side {
                    node: None,
                    to: t,
                    layer,
                    axis,
                    frame: 0,
                };
                if side(&own) {
                    return (nodes, Some(own), None);
                }
                if open(t) {
                    seen[state(t, layer, axis, 0)] = true;
                    nodes.push(Node {
                        tile: t,
                        layer,
                        axis,
                        frame: 0,
                        from: None,
                    });
                    queue.push_back(nodes.len() - 1);
                }
            }
        }
    }
    while let Some(k) = queue.pop_front() {
        if turn && top(&nodes, k) {
            return (nodes, None, Some(k));
        }
        let (tile, layer, axis, fr) = {
            let n = &nodes[k];
            (n.tile, n.layer, n.axis, n.frame)
        };
        for f in 0..6u8 {
            let (t, l) = match f {
                4 if layer + 1 < layers => (tile, layer + 1),
                5 if layer > 0 => (tile, layer - 1),
                4 | 5 => continue,
                _ => match beside(b, tile, f) {
                    Some(t) => (t, layer),
                    None => continue,
                },
            };
            if on_path(&nodes, k, t, l) {
                continue;
            }
            let s = fr ^ tc(axis, f / 2);
            if f < 4 && !turn {
                let link = Side {
                    node: Some(k),
                    to: t,
                    layer,
                    axis: f / 2,
                    frame: s,
                };
                if side(&link) {
                    return (nodes, Some(link), None);
                }
            }
            if !open(t) || seen[state(t, l, f / 2, s)] {
                continue;
            }
            seen[state(t, l, f / 2, s)] = true;
            nodes.push(Node {
                tile: t,
                layer: l,
                axis: f / 2,
                frame: s,
                from: Some(k),
            });
            queue.push_back(nodes.len() - 1);
        }
    }
    (nodes, None, None)
}

/// A shortest route for the column on tile `from` (frame `frame`) to `goal`
/// in `layers` empty layers, `live` marking the tiles with columns.
pub fn route(
    b: &Board,
    live: &[bool],
    from: usize,
    frame: u8,
    goal: Goal,
    layers: usize,
) -> Option<Route> {
    let turn = matches!(goal, Goal::Turn { .. });
    let side = |s: &Side| match goal {
        Goal::Wire {
            to,
            frame,
            hadamard,
        } => {
            // The goal column's side links have frame 0 too.
            s.to == to
                && s.to != from
                && s.axis == side_axis(frame)
                && s.frame == u8::from(hadamard)
        }
        Goal::T => !live[s.to] && b.t_ports.iter().any(|p| b.idx(p.pos) == s.to),
        Goal::S => !live[s.to] && b.tiles[s.to] == Tile::Lane,
        Goal::Turn { .. } => false,
    };
    let top = |nodes: &[Node], k: usize| {
        let Goal::Turn { frame } = goal else {
            return false;
        };
        // Up from here, through every layer left.
        let n = &nodes[k];
        b.tiles[n.tile] == Tile::Slot
            && n.frame ^ tc(n.axis, 2) == frame
            && (n.layer + 1..layers).all(|l| !on_path(nodes, k, n.tile, l))
    };
    let (nodes, link, end) = search(b, live, from, frame, turn, layers, side, top);
    let (mut at, meets, layer) = match (link, end) {
        (Some(s), _) => (s.node, s.to, s.layer),
        (None, Some(k)) => (Some(k), nodes[k].tile, nodes[k].layer),
        (None, None) => return None,
    };
    let mut cells = Vec::new();
    while let Some(i) = at {
        cells.push((nodes[i].tile, nodes[i].layer));
        at = nodes[i].from;
    }
    cells.reverse();
    Some(Route {
        cells,
        meets,
        layer,
    })
}

/// The empty layers each kind of connection needs in the worst case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    pub plain: usize,
    pub hadamard: usize,
    pub t: usize,
    pub s: usize,
    pub turn: usize,
}

impl Needs {
    pub fn max(&self) -> usize {
        [self.plain, self.hadamard, self.t, self.s, self.turn]
            .into_iter()
            .max()
            .unwrap()
    }

    /// The larger need of each kind.
    pub fn join(self, o: Needs) -> Needs {
        Needs {
            plain: self.plain.max(o.plain),
            hadamard: self.hadamard.max(o.hadamard),
            t: self.t.max(o.t),
            s: self.s.max(o.s),
            turn: self.turn.max(o.turn),
        }
    }
}

/// The way for a column on `at` to a free slot, in whichever frame is nearer.
pub fn step_off(b: &Board, live: &[bool], at: usize, frame: u8, layers: usize) -> Option<Route> {
    [0, 1]
        .into_iter()
        .filter_map(|f| route(b, live, at, frame, Goal::Turn { frame: f }, layers))
        .min_by_key(|r| (r.layer, r.cells.len()))
}

/// May a spider do all it has to from a column on lane tile `at`, with a
/// column on every slot: is there a route in `most` layers, for either frame,
/// to each slot by each wire type and either frame, to an S state and, if the
/// board has T ports, to one; and can its column move on to any one
/// slot that is free?
///
/// All of it must hold, so what is quick to try or likely to fail goes first:
/// `hard` is the slot the last lane tile could not move to, if any.
fn lane_spot(b: &Board, at: usize, most: usize, hard: &mut Option<usize>) -> bool {
    if b.tiles[at] != Tile::Lane {
        return false;
    }
    let mut live: Vec<bool> = b.tiles.iter().map(|&t| t == Tile::Slot).collect();
    let slots = live.iter().filter(|&&s| s).count();
    live[at] = true;
    let reaches = [0, 1].into_iter().all(|frame| {
        let mut hit = vec![[false; 4]; live.len()];
        let mut left = 4 * slots;
        search(
            b,
            &live,
            at,
            frame,
            false,
            most,
            |s| {
                let i = usize::from(s.axis) * 2 + usize::from(s.frame);
                if live[s.to] && s.to != at && !hit[s.to][i] {
                    hit[s.to][i] = true;
                    left -= 1;
                }
                left == 0
            },
            |_, _| false,
        );
        left == 0
            && route(b, &live, at, frame, Goal::S, most).is_some()
            && (b.t_ports.is_empty() || route(b, &live, at, frame, Goal::T, most).is_some())
    });
    if !reaches {
        return false;
    }
    let mut moves = |to: usize| {
        live[to] = false;
        // Any frame will do there.
        let ok = [0, 1].into_iter().all(|frame| {
            [0, 1]
                .into_iter()
                .any(|f| route(b, &live, at, frame, Goal::Turn { frame: f }, most).is_some())
        });
        live[to] = true;
        ok
    };
    let slots = (0..b.tiles.len()).filter(|&i| b.tiles[i] == Tile::Slot);
    let stuck = hard.iter().copied().chain(slots).find(|&i| !moves(i));
    *hard = stuck.or(*hard);
    stuck.is_none()
}

/// Layers a [`lane_spot`] may use.
const SPOT_LAYERS: usize = 4;

/// The first `count` lane spots, from the middle of the board outwards.
pub fn lane_spots(b: &Board, count: usize) -> Vec<usize> {
    let mut lanes: Vec<usize> = (0..b.tiles.len())
        .filter(|&i| b.tiles[i] == Tile::Lane)
        .collect();
    let off = |i: usize| {
        (2 * (i % b.width) + 1).abs_diff(b.width) + (2 * (i / b.width) + 1).abs_diff(b.height)
    };
    lanes.sort_by_key(|&i| (off(i), i));
    let mut hard = None;
    let spots = lanes
        .into_iter()
        .filter(|&i| lane_spot(b, i, SPOT_LAYERS, &mut hard));
    spots.take(count).collect()
}

/// Every connection on a board with a column on every slot: every ordered
/// pair of slots with each frame at both ends and each wire type, and every
/// slot with each frame to an S state, the other frame and, if the board has
/// T ports, one of them. The layers each kind needs, or a case with no
/// route in `most`.
pub fn needs(b: &Board, most: usize) -> Result<Needs, String> {
    let live: Vec<bool> = b.tiles.iter().map(|&t| t == Tile::Slot).collect();
    let slots: Vec<usize> = (0..live.len()).filter(|&i| live[i]).collect();
    let none = |from: usize, frame: u8, what: &str| {
        let (x, y) = (from % b.width, from / b.width);
        format!("no route in {most} layers from ({x}, {y}) frame {frame} to {what}")
    };
    let mut n = Needs::default();
    for &u in &slots {
        for frame in [0, 1] {
            let least = |g: Goal, what: &str| {
                (1..=most)
                    .find(|&k| route(b, &live, u, frame, g, k).is_some())
                    .ok_or_else(|| none(u, frame, what))
            };
            n.s = n.s.max(least(Goal::S, "an S state")?);
            n.turn = n
                .turn
                .max(least(Goal::Turn { frame: 1 - frame }, "the other frame")?);
            if !b.t_ports.is_empty() {
                n.t = n.t.max(least(Goal::T, "a T port")?);
            }
            // All wires at once: per slot, the axis (the goal's frame) and
            // the frame (the wire's type) of every side link found.
            let mut hit = vec![[false; 4]; b.tiles.len()];
            let mut left = [2 * (slots.len() - 1); 2];
            for k in 1..=most {
                let before = left;
                search(
                    b,
                    &live,
                    u,
                    frame,
                    false,
                    k,
                    |s| {
                        let i = usize::from(s.axis) * 2 + usize::from(s.frame);
                        if live[s.to] && s.to != u && !hit[s.to][i] {
                            hit[s.to][i] = true;
                            left[usize::from(s.frame)] -= 1;
                        }
                        left == [0, 0]
                    },
                    |_, _| false,
                );
                if left[0] < before[0] {
                    n.plain = n.plain.max(k);
                }
                if left[1] < before[1] {
                    n.hadamard = n.hadamard.max(k);
                }
                if left == [0, 0] {
                    break;
                }
            }
            if left != [0, 0] {
                let to = slots
                    .iter()
                    .find(|&&v| v != u && hit[v].contains(&false))
                    .unwrap();
                let (x, y) = (to % b.width, to / b.width);
                return Err(none(u, frame, &format!("({x}, {y})")));
            }
        }
    }
    Ok(n)
}
