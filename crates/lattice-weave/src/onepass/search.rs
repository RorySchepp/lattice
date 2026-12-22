//! The route search: Dijkstra over (cell, axis it came in along, frame of
//! that link), layers above the built volume ranked before any other cost.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::frames::Leg;
use super::{Pack, NONE};
use crate::board::Tile;
use crate::volume::{tc, ROUTE_COSTS};

/// `parent` of a search state that starts at source `x - SRC`.
const SRC: u32 = 1 << 31;

/// What a route has to reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Goal {
    /// Meet spider `.0` by wire `.1`.
    Wire(u32, u32),
    T,
    S,
    Fix,
    /// A slot to stand a column on, turned to this frame (`None`: any).
    Column(Option<u8>),
}

/// A way from an owned cell to a goal.
#[derive(Clone, Debug)]
pub(super) struct Route {
    /// Layers above the built volume, then the cells' cost.
    pub(super) key: (u32, f64),
    /// The owned cell it leaves, and by which face.
    pub(super) start: (u32, u8),
    /// The frame of that first link, seen from the first new cell.
    pub(super) first: u8,
    pub(super) cells: Vec<u32>,
    /// The last link: its face, and the cell it meets (not for a column).
    pub(super) end: Option<(u8, u32)>,
    /// For spiders sharing one free flip: the flip this route assumes.
    pub(super) assume: Option<(u32, u8)>,
}

#[derive(PartialEq)]
struct Item((u32, f64), u32, u32);
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        (self.0 .0.cmp(&o.0 .0))
            .then(self.0 .1.total_cmp(&o.0 .1))
            .then(self.1.cmp(&o.1))
            .then(self.2.cmp(&o.2))
    }
}

/// Is key `a` smaller: fewer new layers, then less cost?
pub(super) fn less(a: (u32, f64), b: (u32, f64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// The best way found to a search state (`cell * 6 + axis * 2 + frame`).
#[derive(Clone, Copy, Default)]
struct Seen {
    gen: u32,
    parent: u32,
    dist: (u32, f64),
}

/// What a search writes down, kept between searches: an entry counts only
/// if it bears this search's number `gen`.
#[derive(Default)]
pub(super) struct Scratch {
    gen: u32,
    seen: Vec<Seen>,
    /// Cell costs.
    price: Vec<(u32, (u32, f64))>,
    /// Cells the goal can be reached from, frames aside.
    flood: Vec<u32>,
    heap: BinaryHeap<Reverse<Item>>,
}

impl Scratch {
    /// Room for `cells` cells.
    pub(super) fn reserve(&mut self, cells: usize) {
        self.seen.resize(6 * cells, Seen::default());
        self.price.resize(cells, (0, (0, 0.0)));
        self.flood.resize(cells, 0);
    }

    fn start(&mut self) -> u32 {
        self.heap.clear();
        self.gen += 1;
        self.gen
    }

    /// Offer a way into cell `c` through its face from `par`, moving along `f`.
    fn relax(&mut self, c: u32, f: u8, frame: u8, key: (u32, f64), par: u32) {
        let st = c * 6 + u32::from(f / 2) * 2 + u32::from(frame);
        let old = &self.seen[st as usize];
        if old.gen == self.gen && !less(key, old.dist) || par < SRC && self.on_path(par, c) {
            return;
        }
        self.seen[st as usize] = Seen {
            gen: self.gen,
            parent: par,
            dist: key,
        };
        self.heap.push(Reverse(Item(key, st, par)));
    }

    /// Is cell `c` on the path that led to state `st`?
    fn on_path(&self, mut st: u32, c: u32) -> bool {
        loop {
            if st / 6 == c {
                return true;
            }
            st = self.seen[st as usize].parent;
            if st >= SRC {
                return false;
            }
        }
    }
}

impl Pack<'_> {
    /// The cheapest route from any cell of `from` to `goal`, using at most
    /// `extra` layers above the built volume; `lead`: the first link is this
    /// wire (the route opens a spider), else a pipe. States of a route are
    /// (cell, axis it came in along, frame of that link).
    pub(super) fn search(
        &mut self,
        from: &[(u32, Option<bool>)],
        goal: Goal,
        after: usize,
        extra: usize,
    ) -> Option<Route> {
        let limit = (self.built + extra).min(self.cap);
        // The router looks this many layers down.
        let tmin = self.built.saturating_sub(self.window());
        let gen = self.scratch.start();
        let mut starts: Vec<(u32, u8)> = Vec::new();
        let target = match goal {
            Goal::Wire(u, w) => {
                let f = self.flips.of(u);
                Some((u, u8::from(self.d.wires[w as usize].2), f))
            }
            _ => None,
        };
        self.flood(goal, after, tmin, limit);
        let built = self.built;
        let over = |l: usize| (l + 1).saturating_sub(built) as u32;
        for &(v, lead) in from {
            let flip = self.flips.of(v);
            let cells: Vec<u32> = self.sp[v as usize]
                .cells
                .range((tmin * self.a) as u32..(limit * self.a) as u32)
                .copied()
                .collect();
            for c in cells {
                for f in 0..if lead.is_some() { 4 } else { 6u8 } {
                    let Some(n) = self.nb(c, f) else { continue };
                    let l = self.layer(n);
                    if l < tmin || l >= limit {
                        continue;
                    }
                    let o = self.vol[n as usize].own;
                    let meets = lead.is_none() && f < 4 && self.meets(goal, n, after);
                    let to_wire = target.is_some_and(|(u, _, _)| o == u) && f < 4;
                    if o != NONE && !to_wire {
                        continue;
                    }
                    let leg = self.leg(c, f, flip);
                    if leg == Leg::No {
                        continue;
                    }
                    let i = SRC + starts.len() as u32;
                    if to_wire {
                        let (_, h, uf) = target.unwrap();
                        let other = self.leg(n, f ^ 1, uf);
                        if (0..2).any(|x| leg.allows(x) && other.allows(x ^ h)) {
                            starts.push((c, f));
                            self.scratch.heap.push(Reverse(Item((over(l), 0.0), i, i)));
                        }
                        continue;
                    }
                    starts.push((c, f));
                    if meets {
                        self.scratch.heap.push(Reverse(Item((over(l), 0.0), i, i)));
                    }
                    if self.scratch.flood[n as usize] != gen {
                        continue;
                    }
                    let key = self.cost(n, tmin);
                    let h = u8::from(lead == Some(true));
                    for x in (0..2).filter(|&x| leg.allows(x)) {
                        self.scratch.relax(n, f, x ^ h, key, i);
                    }
                }
            }
        }
        while let Some(Reverse(Item(key, st, par))) = self.scratch.heap.pop() {
            if st >= SRC {
                let start = starts[(st - SRC) as usize];
                let n = self.nb(start.0, start.1).unwrap();
                return Some(Route {
                    key,
                    start,
                    first: 0,
                    cells: Vec::new(),
                    end: Some((start.1, n)),
                    assume: self.flips.assume,
                });
            }
            let seen = &self.scratch.seen[st as usize];
            if seen.dist != key || seen.parent != par {
                continue;
            }
            let (c, axis, s) = (st / 6, (st % 6 / 2) as u8, (st % 2) as u8);
            let found = match goal {
                Goal::Column(want) => self
                    .column_at(st, c, want.map(|w| w ^ s ^ tc(axis, 2)))
                    .then_some(None),
                _ => (0..4u8).find_map(|f| {
                    let n = self.nb(c, f)?;
                    if let Some((u, h, uf)) = target {
                        let ok = self.vol[n as usize].own == u
                            && self.leg(n, f ^ 1, uf).allows(s ^ tc(axis, f / 2) ^ h);
                        return ok.then_some(Some((f, n)));
                    }
                    (self.vol[n as usize].own == NONE
                        && self.meets(goal, n, after)
                        && !self.scratch.on_path(st, n))
                    .then_some(Some((f, n)))
                }),
            };
            if let Some(end) = found {
                let mut cells = Vec::new();
                let (mut x, mut first) = (st, s);
                while x < SRC {
                    cells.push(x / 6);
                    first = (x % 2) as u8;
                    x = self.scratch.seen[x as usize].parent;
                }
                cells.reverse();
                return Some(Route {
                    key,
                    start: starts[(x - SRC) as usize],
                    first,
                    cells,
                    end,
                    assume: self.flips.assume,
                });
            }
            for f in 0..6u8 {
                let Some(n) = self.nb(c, f) else { continue };
                // Only free cells inside the window are flooded.
                if self.scratch.flood[n as usize] != gen {
                    continue;
                }
                let k = self.cost(n, tmin);
                let key = (key.0.max(k.0), key.1 + k.1);
                let frame = s ^ tc(axis, f / 2);
                self.scratch.relax(n, f, frame, key, st);
            }
        }
        None
    }

    /// Mark the free cells the goal can be reached from (its own aside),
    /// frames ignored: a small flood from the goal that lets a hopeless
    /// search end at once and keeps the others out of dead ends.
    fn flood(&mut self, goal: Goal, after: usize, tmin: usize, limit: usize) {
        let gen = self.scratch.gen;
        let mut todo: Vec<u32> = Vec::new();
        let (lo, hi) = ((tmin * self.a) as u32, (limit * self.a) as u32);
        let add = |s: &mut Self, todo: &mut Vec<u32>, c: u32| {
            if (lo..hi).contains(&c)
                && s.vol[c as usize].own == NONE
                && s.scratch.flood[c as usize] != gen
            {
                s.scratch.flood[c as usize] = gen;
                todo.push(c);
            }
        };
        match goal {
            Goal::Wire(u, _) => {
                let cells: Vec<u32> = self.sp[u as usize].cells.range(lo..hi).copied().collect();
                for c in cells {
                    for f in 0..4 {
                        if let Some(n) = self.nb(c, f) {
                            add(self, &mut todo, n);
                        }
                    }
                }
            }
            Goal::Column(_) => {
                let free: Vec<u32> = (0..self.a as u32)
                    .filter(|&xy| self.free_slot(xy))
                    .collect();
                for xy in free {
                    for l in (tmin..self.cap).rev() {
                        let c = self.cell(xy, l);
                        if self.vol[c as usize].own != NONE {
                            break;
                        }
                        add(self, &mut todo, c);
                    }
                }
            }
            _ => {
                for c in lo..hi {
                    if self.meets(goal, c, after) {
                        for f in 0..4 {
                            if let Some(n) = self.nb(c, f) {
                                add(self, &mut todo, n);
                            }
                        }
                    }
                }
            }
        }
        while let Some(c) = todo.pop() {
            for f in 0..6 {
                if let Some(n) = self.nb(c, f) {
                    add(self, &mut todo, n);
                }
            }
        }
    }

    fn cost(&mut self, c: u32, tmin: usize) -> (u32, f64) {
        let gen = self.scratch.gen;
        let (at, key) = self.scratch.price[c as usize];
        if at == gen {
            return key;
        }
        let key = self.cost_of(c, tmin);
        self.scratch.price[c as usize] = (gen, key);
        key
    }

    fn cost_of(&self, c: u32, tmin: usize) -> (u32, f64) {
        let l = self.layer(c);
        let top = self.built - 1;
        let xy = c as usize % self.a;
        let owned = |f: u8| {
            self.nb(c, f)
                .is_some_and(|n| self.vol[n as usize].own != NONE)
        };
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        let f = [
            l.min(top).saturating_sub(tmin) as f64 / top.saturating_sub(tmin).max(1) as f64,
            b(l == top),
            b(self.b.tiles[xy] == Tile::Slot),
            b(self.port[xy] != NONE),
            b(self.near_port[xy]),
            (0..4).filter(|&f| owned(f)).count() as f64 / 4.0,
            (4..6).filter(|&f| owned(f)).count() as f64 / 2.0,
        ];
        let x: f64 = ROUTE_COSTS.iter().zip(f).map(|(a, b)| a * b).sum();
        (
            (l + 1).saturating_sub(self.built) as u32,
            (1.0 + x).max(0.05),
        )
    }

    fn window(&self) -> usize {
        (3 * (self.b.width + self.b.height)).max(16)
    }

    /// Does free cell `n` give the state `goal` wants?
    fn meets(&self, goal: Goal, n: u32, after: usize) -> bool {
        let (l, xy) = (self.layer(n), n as usize % self.a);
        self.vol[n as usize].own == NONE
            && l >= after
            && match goal {
                Goal::T => self.port[xy] != NONE && self.port_ok(self.port[xy], l + 1),
                Goal::S | Goal::Fix => self.b.tiles[xy] == Tile::Lane,
                _ => false,
            }
    }

    /// May a column start at path cell `c`: a free slot, nothing above, and
    /// the frame it needs (`off`: how far the link up is from it).
    fn column_at(&self, st: u32, c: u32, off: Option<u8>) -> bool {
        let xy = c % self.a as u32;
        off.unwrap_or(0) == 0
            && self.free_slot(xy)
            && (self.layer(c) + 1..self.cap)
                .all(|l| self.vol[self.cell(xy, l) as usize].own == NONE)
            && {
                let mut x = self.scratch.seen[st as usize].parent;
                while x < SRC && (x / 6 % self.a as u32 != xy || x / 6 < c) {
                    x = self.scratch.seen[x as usize].parent;
                }
                x >= SRC
            }
    }
}
