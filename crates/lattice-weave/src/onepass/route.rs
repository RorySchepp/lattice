//! A route for a task: searched, or the one the proof gives.

use super::search::{less, Goal, Route};
use super::{Pack, Task, NONE, SPARE, UP};
use crate::board::Tile;
use crate::fresh;

impl Pack<'_> {
    pub(super) fn task_route(&mut self, t: Task, extra: usize) -> Option<Route> {
        match t {
            Task::Wire(w) => {
                // Either end may grow towards the other: the one with more
                // wires to come first, which wins a tie.
                let (a, b, _) = self.d.wires[w as usize];
                let left = |v: u32| self.sp[v as usize].wires.len();
                let ends = if left(b) > left(a) { [b, a] } else { [a, b] };
                let (ra, rb) = (self.flips.find(a).0, self.flips.find(b).0);
                let free = ra == rb && ra != self.flips.fixed;
                let mut best: Option<Route> = None;
                for (v, u) in [(ends[0], ends[1]), (ends[1], ends[0])] {
                    // One free flip for both: a route for either value.
                    for x in 0..if free { 2 } else { 1 } {
                        self.flips.assume = free.then_some((ra, x));
                        let r = self.search(&[(v, None)], Goal::Wire(u, w), 0, extra);
                        if let Some(r) = r {
                            if best.as_ref().is_none_or(|q| less(r.key, q.key)) {
                                best = Some(r);
                            }
                        }
                    }
                }
                self.flips.assume = None;
                best
            }
            Task::T(v) => {
                let after = self.t_from(v)?;
                // The first step a port has a state in.
                let ready = (after..)
                    .find(|&l| (0..self.uses.len() as u32).any(|p| self.port_ok(p, l + 1)))
                    .unwrap();
                let wait = (ready + 1).saturating_sub(self.built);
                let extra = if extra == SPARE { wait + extra } else { extra };
                if extra < wait {
                    return None;
                }
                self.reserve(self.built + extra);
                self.search(&[(v, None)], Goal::T, after, extra)
            }
            Task::S(v) => self.search(&[(v, None)], Goal::S, 0, extra),
            Task::Fix(v) => {
                let after = self.fix_from(v)?;
                self.search(&[(v, None)], Goal::Fix, after, extra)
            }
            Task::Turn(v) | Task::Move(v) => {
                let want = matches!(t, Task::Turn(_)).then(|| self.output_flag(v));
                let (xy, need) = self.column_need(v)?;
                let c = self.cell(xy, need) as usize;
                let frame = self.vol[c].frames >> UP & 1;
                let base = self.sp[v as usize].col.unwrap().1;
                self.cut_column(v, need);
                let r = self.search(&[(v, None)], Goal::Column(want), 0, extra);
                // Only looking: the column stands again.
                self.restore(v, xy, base, need, frame);
                r
            }
        }
    }

    fn on_a_lane(&self, v: u32) -> bool {
        let col = self.sp[v as usize].col;
        col.is_some_and(|(xy, _)| self.b.tiles[xy as usize] == Tile::Lane)
    }

    /// The route the proof gives ([`crate::fresh`]): from the column of the
    /// task's spider, in the empty layers above everything built.
    pub(super) fn proven(&mut self, t: Task) -> Result<Route, String> {
        let (v, mut at) = match t {
            // From a brief spider's lane tile, not to it.
            Task::Wire(w) => {
                let (a, b, _) = self.d.wires[w as usize];
                (if self.on_a_lane(b) { b } else { a }, self.built)
            }
            Task::T(v) => {
                // All factories full, whichever port the route finds.
                let after = self.t_from(v).ok_or("internal: T too early")?;
                let full = (0..self.uses.len())
                    .map(|p| {
                        let period = self.b.t_ports[p].period as usize;
                        self.uses[p].last().map_or(period, |&u| u + period - 1)
                    })
                    .max()
                    .unwrap_or(0);
                (v, after.max(full).max(self.built))
            }
            Task::S(v) | Task::Turn(v) | Task::Move(v) => (v, self.built),
            Task::Fix(v) => (v, self.built.max(self.fix_from(v).unwrap())),
        };
        let (xy, need) = self.column_need(v).ok_or("internal: no column")?;
        let turn = matches!(t, Task::Turn(_) | Task::Move(_));
        if turn {
            at = at.max(need + 1);
        }
        self.reserve(at + SPARE);
        let mut live: Vec<bool> = self.b.tiles.iter().map(|&t| t == Tile::Slot).collect();
        live[xy as usize] = true;
        if matches!(t, Task::Move(_)) {
            live = self.held.iter().map(|&v| v != NONE).collect();
        }
        // Columns with a free flip take either frame: fix them.
        let frame = |s: &mut Self, v: u32| -> Result<u8, String> {
            if s.flips.of(v).is_none() {
                s.flips.pin(v, 0)?;
            }
            let (xy, _) = s.sp[v as usize].col.ok_or("internal: no column")?;
            let c = s.cell(xy, at) as usize;
            Ok(s.vol[c].frames >> UP & 1 ^ s.flips.of(v).unwrap())
        };
        let from = frame(self, v)?;
        let goal = match t {
            Task::Wire(w) => {
                let u = self.d.other(w, v);
                let hadamard = self.d.wires[w as usize].2;
                let f = frame(self, u)?;
                fresh::Goal::Wire {
                    to: self.sp[u as usize].col.unwrap().0 as usize,
                    frame: f,
                    hadamard,
                }
            }
            Task::T(_) => fresh::Goal::T,
            Task::S(_) | Task::Fix(_) => fresh::Goal::S,
            Task::Turn(v) => fresh::Goal::Turn {
                frame: self.output_flag(v),
            },
            Task::Move(_) => fresh::Goal::Turn { frame: 0 },
        };
        let r = if matches!(t, Task::Move(_)) {
            fresh::step_off(self.b, &live, xy as usize, from, SPARE)
        } else {
            fresh::route(self.b, &live, xy as usize, from, goal, SPARE)
        };
        let r = r.ok_or("internal: no route through empty layers")?;
        let mut cells: Vec<u32> = r
            .cells
            .iter()
            .map(|&(i, l)| self.cell(i as u32, at + l))
            .collect();
        let end = self.cell(r.meets as u32, at + r.layer);
        if turn {
            // The column stands up to the route's first cell.
            let mut up: Vec<u32> = (need + 1..at).map(|l| self.cell(xy, l)).collect();
            up.append(&mut cells);
            cells = up;
        }
        let face = |s: &Self, a: u32, b: u32| (0..6u8).find(|&f| s.nb(a, f) == Some(b)).unwrap();
        let start = if turn {
            self.cell(xy, need)
        } else {
            self.cell(xy, at + r.cells.first().map_or(r.layer, |c| c.1))
        };
        let f0 = face(self, start, *cells.first().unwrap_or(&end));
        let last = *cells.last().unwrap_or(&start);
        Ok(Route {
            key: (0, 0.0),
            start: (start, f0),
            // A column's side links have frame 0; a turn goes straight up.
            first: if turn { from } else { 0 },
            end: (!turn).then(|| (face(self, last, end), end)),
            cells,
            assume: None,
        })
    }
}
