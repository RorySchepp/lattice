//! The operations that change the volume: open a spider, do a task along
//! its route, close a spider.

use std::collections::HashMap;

use super::frames::Leg;
use super::search::{Goal, Route};
use super::{Pack, Task, NONE, SPARE, STATE, UP};
use crate::volume::{tc, InjKind, Injection, Job};

impl Pack<'_> {
    /// Open `v`, from a placed neighbour if it has one.
    pub(super) fn open(&mut self, v: u32) -> Result<(), String> {
        let mut best: Option<(Route, u32)> = None;
        // Neighbours by wire type; parallel wires count once.
        let mut from: Vec<(u32, Option<bool>)> = Vec::new();
        let mut wires: Vec<(u32, bool, u32)> = Vec::new();
        for &w in &self.d.spider_wires[v as usize] {
            let u = self.d.other(w, v);
            if self.sp[u as usize].placed {
                let h = self.d.wires[w as usize].2;
                if !wires.iter().any(|x| (x.0, x.1) == (u, h)) {
                    wires.push((u, h, w));
                    from.push((u, Some(h)));
                }
            }
        }
        self.sp[v as usize].wires = self.d.spider_wires[v as usize].clone();
        if !from.is_empty() && !self.o.proof_only {
            if let Some(r) = self.search(&from, Goal::Column(None), 0, SPARE) {
                let u = self.vol[r.start.0 as usize].own;
                let of_u: Vec<_> = wires.iter().filter(|x| x.0 == u).collect();
                // Two wire types to one neighbour: the frames tell which.
                let flip = self.flips.of(u);
                let leg = self.leg(r.start.0, r.start.1, flip);
                let w = of_u
                    .iter()
                    .find(|x| leg.allows(r.first ^ u8::from(x.1)))
                    .unwrap()
                    .2;
                best = Some((r, w));
            }
        }
        self.sp[v as usize].placed = true;
        if let Some((r, w)) = best {
            self.build(v, &r, Goal::Column(None), Some(w))?;
            self.sp[v as usize].root = *r.cells.last().unwrap();
            self.joined(self.d.other(w, v), r.start.0, v, r.cells[0]);
        } else {
            // On its own: the slot free from the earliest layer on.
            let (l, xy) = (0..self.a as u32)
                .filter(|&xy| self.free_slot(xy))
                .map(|xy| {
                    let used = (0..self.cap)
                        .rev()
                        .find(|&l| self.vol[self.cell(xy, l) as usize].own != NONE);
                    (used.map_or(0, |l| l + 1), xy)
                })
                .min()
                .ok_or("no free slot")?;
            self.stand(v, xy, l, 0);
            self.sp[v as usize].root = self.cell(xy, l);
            self.measure();
        }
        self.log(v, "open");
        Ok(())
    }

    /// A wire joins cell `a` of `u` and `b` of `v`: results on the way to
    /// it in one spider flip the other.
    fn joined(&mut self, u: u32, a: u32, v: u32, b: u32) {
        let (to_v, to_u) = (self.known(u, a), self.known(v, b));
        let s = &mut self.sp[v as usize].known;
        *s = to_v.max(*s);
        let s = &mut self.sp[u as usize].known;
        *s = to_u.max(*s);
    }

    pub(super) fn do_task(&mut self, t: Task, r: &Route) -> Result<(), String> {
        let (v, goal, what) = match t {
            Task::Wire(w) => {
                let v = self.vol[r.start.0 as usize].own;
                (v, Goal::Wire(self.d.other(w, v), w), "wire")
            }
            Task::T(v) => (v, Goal::T, "T"),
            Task::S(v) => (v, Goal::S, "S"),
            Task::Fix(v) => (v, Goal::Fix, "fix"),
            Task::Turn(v) => {
                let (_, need) = self.column_need(v).unwrap();
                self.cut_column(v, need);
                self.sp[v as usize].settled = true;
                (v, Goal::Column(Some(self.output_flag(v))), "turn")
            }
            Task::Move(v) => {
                let (_, need) = self.column_need(v).unwrap();
                self.cut_column(v, need);
                (v, Goal::Column(None), "move")
            }
        };
        self.build(v, r, goal, None)?;
        let last = r.cells.last().copied().unwrap_or(r.start.0);
        match t {
            Task::Wire(w) => self.joined(v, last, self.d.other(w, v), r.end.unwrap().1),
            Task::T(_) => self.sp[v as usize].t_known = self.known(v, last),
            _ => {}
        }
        if let Task::Turn(v) = t {
            // Its flip is what the output needs.
            let (xy, l) = self.sp[v as usize].col.unwrap();
            let up = self.vol[self.cell(xy, l) as usize].frames >> UP & 1;
            self.flips.pin(v, up ^ self.output_flag(v))?;
        }
        self.log(v, what);
        Ok(())
    }

    /// Build `r`, its cells `v`'s; `wire`: the wire it makes, at its first
    /// link if it opens `v`.
    fn build(&mut self, v: u32, r: &Route, goal: Goal, lead: Option<u32>) -> Result<(), String> {
        if let Some((root, x)) = r.assume {
            self.flips.pin(root, x)?;
        }
        let node = self.flips.node();
        let had = |w: u32| u8::from(self.d.wires[w as usize].2);
        let first_h = lead.map_or(0, had);
        // Frames along the route, up to one flip of all (`node`).
        let mut frame = if r.cells.is_empty() {
            // One link between two owned cells, or a cell and a state.
            let (c, f) = r.start;
            let (vf, h) = (self.flips.of(self.vol[c as usize].own), first_h);
            let leg = self.leg(c, f, vf);
            match goal {
                Goal::Wire(u, w) => {
                    let uf = self.flips.of(u);
                    let o = self.leg(r.end.unwrap().1, f ^ 1, uf);
                    (0..2)
                        .find(|&x| leg.allows(x) && o.allows(x ^ had(w)))
                        .ok_or("internal: a wire lost its route")?
                }
                _ => (0..2).find(|&x| leg.allows(x ^ h)).unwrap(),
            }
        } else {
            r.first
        };
        let (c0, f0) = r.start;
        let owner0 = self.vol[c0 as usize].own;
        self.attach(c0, f0, frame ^ first_h, node)?;
        if lead.is_some() {
            self.flips.unite(v, node, 0)?;
        }
        let bit = |f: u8| 1u8 << f;
        if let Some(w) = lead {
            self.vol[c0 as usize].wires |= bit(f0);
            self.hpipe(w, owner0, c0, r.cells[0]);
        } else if !r.cells.is_empty() {
            self.vol[c0 as usize].pipes |= bit(f0);
        }
        let mut f = f0;
        for (i, &c) in r.cells.iter().enumerate() {
            self.vol[c as usize].own = v;
            self.sp[v as usize].cells.insert(c);
            let back = self.flips.stored(v, node, frame);
            self.vol[c as usize].frames = back << (f ^ 1);
            if i == 0 && lead.is_some() {
                self.vol[c as usize].wires |= bit(f ^ 1);
            } else {
                self.vol[c as usize].pipes |= bit(f ^ 1);
            }
            let next = match r.cells.get(i + 1) {
                Some(&n) => (0..6u8).find(|&g| self.nb(c, g) == Some(n)),
                None => r.end.map(|e| e.0),
            };
            let Some(g) = next else { continue };
            frame ^= tc(f / 2, g / 2);
            let out = self.flips.stored(v, node, frame);
            self.vol[c as usize].frames |= out << g;
            if i + 1 < r.cells.len() {
                self.vol[c as usize].pipes |= bit(g);
            }
            f = g;
        }
        let last = r.cells.last().copied().unwrap_or(c0);
        let high = r.cells.iter().copied().max().unwrap_or(c0).max(c0);
        let mut top = self.layer(high);
        match (goal, r.end) {
            (Goal::Wire(u, w), Some((g, n))) => {
                self.attach(n, g ^ 1, frame ^ had(w), node)?;
                self.vol[last as usize].wires |= bit(g);
                self.vol[n as usize].wires |= bit(g ^ 1);
                self.hpipe(w, v, last, n);
                let l = self.layer(n);
                self.sp[u as usize].top = self.sp[u as usize].top.max(l);
            }
            (Goal::Column(_), _) => {
                let xy = last % self.a as u32;
                let up = self.flips.stored(v, node, frame ^ tc(f / 2, 2));
                let l = self.layer(last);
                self.stand(v, xy, l, up);
            }
            (_, Some((g, n))) => {
                self.vol[last as usize].states |= bit(g);
                self.vol[n as usize].own = STATE;
                let l = self.layer(n);
                let (kind, source) = match goal {
                    Goal::T => {
                        let p = self.port[n as usize % self.a];
                        self.uses[p as usize].insert(l + 1);
                        self.sp[v as usize].t_at = Some(l);
                        self.sp[v as usize].fix = self.b.free_t;
                        (InjKind::T, p)
                    }
                    Goal::Fix => {
                        self.sp[v as usize].fix = true;
                        (InjKind::Fix, n)
                    }
                    _ => {
                        self.sp[v as usize].s = true;
                        (InjKind::S, n)
                    }
                };
                self.injections.push(Injection {
                    spider: v,
                    kind,
                    source,
                    cell: last,
                    done: None,
                });
                top = top.max(l);
            }
            _ => unreachable!("a route ends somewhere"),
        }
        self.sp[v as usize].top = self.sp[v as usize].top.max(top);
        let l0 = self.layer(c0);
        let s0 = &mut self.sp[owner0 as usize];
        s0.top = s0.top.max(l0);
        self.measure();
        Ok(())
    }

    /// Record frame `x` (up to `node`'s flip) for a new link of owned cell
    /// `c`, fixing what it fixes.
    fn attach(&mut self, c: u32, f: u8, x: u8, node: u32) -> Result<(), String> {
        let v = self.vol[c as usize].own;
        let flip = self.flips.of(v);
        match self.leg(c, f, flip) {
            Leg::No => return Err("internal: a link does not fit its cell".into()),
            Leg::Fix(y) => {
                self.flips.pin(node, x ^ y)?;
            }
            Leg::Pin { frame, flip } => {
                self.flips.pin(v, flip)?;
                self.flips.pin(node, x ^ frame)?;
            }
            Leg::Rel(r) => self.flips.unite(v, node, r ^ x)?,
        }
        let s = self.flips.stored(v, node, x);
        self.vol[c as usize].frames = self.vol[c as usize].frames & !(1 << f) | s << f;
        Ok(())
    }

    fn hpipe(&mut self, w: u32, v: u32, cv: u32, cu: u32) {
        let (a, _, _) = self.d.wires[w as usize];
        let (x, y) = if a == v { (cv, cu) } else { (cu, cv) };
        self.hpipes.push((w, x, y));
        let u = self.d.other(w, v);
        self.sp[v as usize].wires.retain(|&x| x != w);
        self.sp[u as usize].wires.retain(|&x| x != w);
    }

    /// Cut off everything of `v` that no link needs, keeping one block of Z
    /// type and a cell as late as its R13 predecessors' ends.
    pub(super) fn close(&mut self, v: u32) {
        let floor = self.d.r13_preds[v as usize]
            .iter()
            .map(|&s| self.sp[s as usize].end)
            .max()
            .unwrap_or(0);
        self.reserve(floor + 1);
        let (xy, base) = self.sp[v as usize].col.unwrap();
        self.cut_column(v, self.cap - 1);
        let flip = self.flips.of(v);
        let mut keep: Vec<u32> = Vec::new();
        loop {
            // Leaves without a link of their own go, again and again.
            let cells: Vec<u32> = self.sp[v as usize].cells.iter().copied().collect();
            let mut left: HashMap<u32, u8> = cells
                .iter()
                .map(|&c| (c, self.vol[c as usize].pipes))
                .collect();
            let held =
                |s: &Self, c: u32| s.mask(c) & !s.vol[c as usize].pipes != 0 || keep.contains(&c);
            let mut todo = cells;
            while let Some(c) = todo.pop() {
                let Some(&m) = left.get(&c) else { continue };
                if m.count_ones() > 1 || held(self, c) || left.len() == 1 {
                    continue;
                }
                left.remove(&c);
                if m != 0 {
                    let f = m.trailing_zeros() as u8;
                    let n = self.nb(c, f).unwrap();
                    *left.get_mut(&n).unwrap() &= !(1 << (f ^ 1));
                    todo.push(n);
                }
            }
            let end = left.keys().map(|&c| self.layer(c)).max().unwrap();
            if end < floor {
                keep.push(self.cell(xy, floor.max(base)));
                continue;
            }
            let z = left.iter().any(|(&c, &m)| {
                self.z_type(c, m | self.mask(c) & !self.vol[c as usize].pipes, flip)
            });
            if !z {
                keep.push(self.cell(xy, base + 1));
                continue;
            }
            let gone: Vec<u32> = self.sp[v as usize]
                .cells
                .iter()
                .copied()
                .filter(|c| !left.contains_key(c))
                .collect();
            for c in gone {
                self.drop_cell(c);
            }
            let before = self.d.r13_preds[v as usize].iter();
            let known = before.map(|&s| self.sp[s as usize].known).max();
            let s = &mut self.sp[v as usize];
            s.known = s.known.max(end).max(known.unwrap_or(0));
            s.closed = true;
            s.end = end;
            s.top = end;
            break;
        }
        self.measure();
        self.log(v, "close");
    }

    fn log(&mut self, v: u32, what: &str) {
        self.jobs.push(Job {
            spider: v,
            what: what.into(),
            top: self.built as u32,
            cells: self.sp[v as usize].cells.len(),
        });
    }

    pub(super) fn output_flag(&self, v: u32) -> u8 {
        u8::from(self.d.outputs.iter().find(|o| o.0 == v).unwrap().1)
    }
}
