//! Spider-first placement in 3D spacetime: a first version of the compiler
//! planned in `docs/spider-placement-plan.md`.
//!
//! The volume is a grid of cells `(x, y, t)`, `1 <= t <= top`. Spiders are
//! placed one at a time. Placing (or growing) spider `v` routes a tree of
//! cells owned by `v` that reaches, as far as the volume allows:
//! - one cell next to each placed neighbour `u` (a Hadamard pipe, the wire),
//! - a T port at a time after every R10 predecessor has ended (then an S
//!   source later, the fix), or an S source for an S spider,
//! - and, while `v` still owes anything, a **column**: a cell on a slot tile
//!   at the top layer, which grows by one cell each time the top rises.
//!
//! Spiders may be split: a wire or a phase that cannot be reached in the
//! volume built so far is deferred, and joined later from the spider's
//! column (a *link*). Routing uses the past freely (breadth-first search
//! over free cells, top layer included); the top rises by one layer only
//! when a job cannot finish otherwise, and then the job is routed in the new
//! layer alone, which always works on boards of the search family.
//!
//! Simplifications of this version (see the plan, section 3): the physical
//! block rules (boundary orientations, which turns and junctions are legal)
//! are not enforced; a pipe is any face between two cells. Hadamard pipes
//! are spatial only. Output spiders keep a column on their output tile.

use std::collections::{BTreeMap, VecDeque};

use serde_json::{json, Value};

use crate::board::{Board, Tile};
use crate::diagram::Diagram;
use crate::rng::Rng;

const NONE: u32 = u32::MAX;

/// How the next spider to place is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Fewest live columns after the placement (the spider's own column, if
    /// it needs one, minus the neighbours it lets close), then most placed
    /// neighbours, ties by index.
    Greedy,
    /// Most placed neighbours minus unplaced ones, ties by index.
    Frontier,
    /// Diagram order (the front end's time order).
    Index,
    /// Greedy with random tie-breaks.
    Shuffled(u64),
}

impl Order {
    pub fn label(&self) -> String {
        match self {
            Order::Greedy => "greedy".into(),
            Order::Frontier => "frontier".into(),
            Order::Index => "index".into(),
            Order::Shuffled(s) => format!("shuffled-{s}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlaceOptions {
    pub order: Order,
    /// Search the last `window` layers below the top (0: automatic).
    pub window: u32,
    /// Fixes done off the board (no S contact after a T).
    pub external_fixes: bool,
}

impl Default for PlaceOptions {
    fn default() -> Self {
        PlaceOptions {
            order: Order::Greedy,
            window: 0,
            external_fixes: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Dead,
    Slot,
    Lane,
    Port(u32),
    Source(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjKind {
    T,
    S,
    Fix,
}

#[derive(Clone, Copy, Debug)]
pub struct Injection {
    pub spider: u32,
    pub kind: InjKind,
    /// T port or S source index.
    pub source: u32,
    pub cell: u32,
}

#[derive(Clone, Debug, Default)]
struct Sp {
    placed: bool,
    closed: bool,
    /// Cells owned, and the pipes between them (cell pairs).
    cells: Vec<u32>,
    pipes: Vec<(u32, u32)>,
    /// Column tile (`x + y * W`) at the top, while live.
    col: Option<u32>,
    /// Wires not yet realised.
    pending: Vec<u32>,
    t_done: Option<u32>,
    fix_done: bool,
    s_done: bool,
    end: u32,
    /// Top at which the last ready-mode attempt failed.
    fail_top: u32,
}

/// What a grow job tries to reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Goal {
    Wire(u32),
    T,
    S,
    Fix,
}

/// One logged job.
#[derive(Clone, Debug)]
pub struct Job {
    pub spider: u32,
    pub what: String,
    pub top: u32,
    pub cells: usize,
}

/// A finished placement.
#[derive(Clone, Debug)]
pub struct Placed {
    pub order: String,
    pub width: usize,
    pub height: usize,
    pub steps: u32,
    pub volume: u64,
    pub cells_used: usize,
    pub splits: usize,
    pub jobs: Vec<Job>,
    spiders: Vec<Sp>,
    hpipes: Vec<(u32, u32, u32)>,
    injections: Vec<Injection>,
}

struct Vol<'a> {
    d: &'a Diagram,
    b: &'a Board,
    o: PlaceOptions,
    w: usize,
    a: usize,
    top: u32,
    cls: Vec<Class>,
    /// In/out tiles belong to their spider in every layer.
    res: Vec<u32>,
    out_tile: Vec<Option<u32>>,
    owner: Vec<u32>,
    sp: Vec<Sp>,
    /// `(wire, cell of a, cell of b)`.
    hpipes: Vec<(u32, u32, u32)>,
    injections: Vec<Injection>,
    port_uses: Vec<BTreeMap<u32, u32>>,
    src_uses: Vec<BTreeMap<u32, u32>>,
    jobs: Vec<Job>,
    splits: usize,
    /// Column tiles (slots, input and output tiles).
    slots: usize,
    // BFS scratch.
    dist: Vec<u32>,
    par: Vec<u32>,
    stamp: Vec<u32>,
    gen: u32,
}

/// Undo record for one grow attempt.
struct Mark {
    sp: Sp,
    new_cells: Vec<u32>,
    hp: usize,
    inj: usize,
    ports: Vec<(bool, u32, u32)>,
    /// Wires removed from neighbours' pending lists: `(neighbour, wire)`.
    wires: Vec<(u32, u32)>,
    /// Neighbours closed during the job: their state before, and the cells
    /// their close released.
    closed: Vec<(u32, Sp, Vec<u32>)>,
}

enum Fail {
    /// Needs a column and none is reachable.
    NoColumn,
    /// No column tile is free at the top at all.
    NoRoom,
}

impl<'a> Vol<'a> {
    fn new(d: &'a Diagram, b: &'a Board, o: PlaceOptions) -> Result<Vol<'a>, String> {
        let (w, h) = (b.width, b.height);
        let a = w * h;
        let mut cls: Vec<Class> = b
            .tiles
            .iter()
            .map(|t| match t {
                Tile::Slot => Class::Slot,
                Tile::Lane => Class::Lane,
                Tile::Dead => Class::Dead,
            })
            .collect();
        for (i, p) in b.t_ports.iter().enumerate() {
            cls[b.idx(p.pos)] = Class::Port(i as u32);
        }
        for (i, s) in b.s_sources.iter().enumerate() {
            cls[b.idx(s.pos)] = Class::Source(i as u32);
        }
        let n = d.n();
        if b.inputs.len() < d.inputs.len() || b.outputs.len() < d.outputs.len() {
            return Err("the board has too few input or output tiles".into());
        }
        let mut res = vec![NONE; a];
        let mut out_tile = vec![None; n];
        for (q, &(s, _)) in d.inputs.iter().enumerate() {
            res[b.idx(b.inputs[q])] = s;
        }
        for (q, &(s, _)) in d.outputs.iter().enumerate() {
            let i = b.idx(b.outputs[q]);
            if res[i] != NONE && res[i] != s {
                return Err("an input and an output tile coincide".into());
            }
            res[i] = s;
            if out_tile[s as usize].is_some() {
                return Err(format!("spider {s} has two outputs (not supported)"));
            }
            out_tile[s as usize] = Some(i as u32);
        }
        let window = if o.window == 0 {
            (3 * (w + h)).max(16) as u32
        } else {
            o.window
        };
        let mut v = Vol {
            d,
            b,
            o: PlaceOptions { window, ..o },
            w,
            a,
            top: 0,
            cls,
            res,
            out_tile,
            owner: Vec::new(),
            sp: vec![Sp::default(); n],
            hpipes: Vec::new(),
            injections: Vec::new(),
            port_uses: vec![BTreeMap::new(); b.t_ports.len()],
            src_uses: vec![BTreeMap::new(); b.s_sources.len()],
            jobs: Vec::new(),
            splits: 0,
            slots: 0,
            dist: Vec::new(),
            par: Vec::new(),
            stamp: Vec::new(),
            gen: 0,
        };
        for s in 0..n {
            v.sp[s].pending = d.spider_wires[s].clone();
        }
        v.slots = (0..a).filter(|&i| v.cls[i] == Class::Slot).count();
        v.raise();
        // Inputs exist at t = 1: each input spider starts as a column on its tile.
        for (q, &(s, _)) in d.inputs.iter().enumerate() {
            let sp = &mut v.sp[s as usize];
            if sp.placed {
                return Err(format!("spider {s} has two inputs (not supported)"));
            }
            let xy = b.idx(b.inputs[q]) as u32;
            sp.placed = true;
            sp.cells.push(xy);
            sp.col = Some(xy);
            v.owner[xy as usize] = s;
        }
        // Input tiles matter only at t = 1 (owned above); free them after.
        for q in 0..d.inputs.len() {
            let i = b.idx(b.inputs[q]);
            if !v.out_tile.contains(&Some(i as u32)) {
                v.res[i] = NONE;
            }
        }
        Ok(v)
    }

    fn cell(&self, xy: u32, t: u32) -> u32 {
        (t - 1) * self.a as u32 + xy
    }
    fn t_of(&self, c: u32) -> u32 {
        c / self.a as u32 + 1
    }
    fn xy_of(&self, c: u32) -> u32 {
        c % self.a as u32
    }

    /// Add a layer; every live column grows into it.
    fn raise(&mut self) {
        self.top += 1;
        self.owner.extend(std::iter::repeat_n(NONE, self.a));
        self.dist.extend(std::iter::repeat_n(0, self.a));
        self.par.extend(std::iter::repeat_n(NONE, self.a));
        self.stamp.extend(std::iter::repeat_n(0, self.a));
        if self.top == 1 {
            return;
        }
        for s in 0..self.sp.len() {
            if let Some(xy) = self.sp[s].col {
                let below = self.cell(xy, self.top - 1);
                let c = self.cell(xy, self.top);
                debug_assert_eq!(self.owner[below as usize], s as u32);
                self.owner[c as usize] = s as u32;
                self.sp[s].cells.push(c);
                self.sp[s].pipes.push((below, c));
            }
        }
    }

    fn passable(&self, v: u32, c: u32) -> bool {
        let o = self.owner[c as usize];
        if o == v {
            return true;
        }
        if o != NONE {
            return false;
        }
        let xy = self.xy_of(c) as usize;
        match self.cls[xy] {
            Class::Slot | Class::Lane => self.res[xy] == NONE || self.res[xy] == v,
            _ => false,
        }
    }

    fn column_ok(&self, v: u32, xy: u32) -> bool {
        self.column_ok_in(v, xy, false)
    }

    /// Column tiles: slots (and the spider's own input tile); lanes too
    /// when `lanes`. An output spider's column is its output tile.
    fn column_ok_in(&self, v: u32, xy: u32, lanes: bool) -> bool {
        if let Some(o) = self.out_tile[v as usize] {
            return xy == o;
        }
        let xy = xy as usize;
        (self.res[xy] == NONE
            && (self.cls[xy] == Class::Slot || (lanes && self.cls[xy] == Class::Lane)))
            || self.res[xy] == v
    }

    fn spatial(&self, xy: u32) -> impl Iterator<Item = u32> + '_ {
        let (x, y) = ((xy as usize % self.w) as i64, (xy as usize / self.w) as i64);
        [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)]
            .into_iter()
            .filter_map(move |(dx, dy)| {
                let (nx, ny) = (x + dx, y + dy);
                self.b
                    .in_bounds(nx, ny)
                    .then(|| (ny as usize * self.w + nx as usize) as u32)
            })
    }

    /// Would one more T taken from port `p` at step `t` keep the stock legal?
    fn port_ok(&self, p: u32, t: u32) -> bool {
        let tp = &self.b.t_ports[p as usize];
        let uses = &self.port_uses[p as usize];
        let last = uses.keys().next_back().copied().unwrap_or(0).max(t);
        let (mut stock, mut timer) = (tp.initial_stock, tp.rate);
        for step in 1..=last {
            let k = uses.get(&step).copied().unwrap_or(0) + u32::from(step == t);
            if k > stock {
                return false;
            }
            stock -= k;
            timer = timer.saturating_sub(1);
            if timer == 0 {
                stock = (stock + 1).min(tp.storage);
                timer = tp.rate;
            }
        }
        true
    }

    fn src_ok(&self, s: u32, t: u32) -> bool {
        !self.src_uses[s as usize].contains_key(&t)
    }

    /// Lowest step for `v`'s T: after every R10 predecessor has ended.
    /// `None` while one of them is still open.
    fn t_bound(&self, v: u32) -> Option<u32> {
        let mut lb = 1;
        for &s in &self.d.r10_preds[v as usize] {
            let sp = &self.sp[s as usize];
            if !sp.closed {
                return None;
            }
            lb = lb.max(sp.end + 1);
        }
        Some(lb)
    }

    /// Does cell `c` (passable for `v`) satisfy `g`? Returns the partner:
    /// the neighbour cell for a wire, the source index for a phase.
    fn hits(&self, v: u32, c: u32, g: Goal, lb: u32) -> Option<u32> {
        let t = self.t_of(c);
        let xy = self.xy_of(c);
        match g {
            Goal::Wire(wi) => {
                let u = self.d.other(wi, v);
                self.spatial(xy)
                    .map(|n| self.cell(n, t))
                    .find(|&n| self.owner[n as usize] == u)
            }
            Goal::T => {
                if t < lb {
                    return None;
                }
                self.spatial(xy).find_map(|n| match self.cls[n as usize] {
                    Class::Port(p) if self.port_ok(p, t) => Some(p),
                    _ => None,
                })
            }
            Goal::S | Goal::Fix => {
                if t < lb {
                    return None;
                }
                self.spatial(xy).find_map(|n| match self.cls[n as usize] {
                    Class::Source(s) if self.src_ok(s, t) => Some(s),
                    _ => None,
                })
            }
        }
    }

    /// Multi-source BFS for `v` from `sources` (distance 0) within layers
    /// `tmin..=top`; stops at the first cell `stop` accepts.
    fn bfs(
        &mut self,
        v: u32,
        sources: &[u32],
        tmin: u32,
        mut stop: impl FnMut(&Self, u32) -> bool,
    ) -> Option<u32> {
        self.gen += 1;
        let gen = self.gen;
        let mut q = VecDeque::new();
        for &c in sources {
            if self.t_of(c) >= tmin && self.stamp[c as usize] != gen {
                self.stamp[c as usize] = gen;
                self.dist[c as usize] = 0;
                self.par[c as usize] = NONE;
                q.push_back(c);
            }
        }
        while let Some(c) = q.pop_front() {
            if stop(self, c) {
                return Some(c);
            }
            let t = self.t_of(c);
            let xy = self.xy_of(c);
            let mut next: [u32; 6] = [NONE; 6];
            let mut k = 0;
            for n in self.spatial(xy) {
                next[k] = self.cell(n, t);
                k += 1;
            }
            if t > tmin {
                next[k] = c - self.a as u32;
                k += 1;
            }
            if t < self.top {
                next[k] = c + self.a as u32;
                k += 1;
            }
            for &n in &next[..k] {
                if self.stamp[n as usize] == gen || !self.passable(v, n) {
                    continue;
                }
                self.stamp[n as usize] = gen;
                let own = self.owner[n as usize] == v;
                self.dist[n as usize] = self.dist[c as usize] + u32::from(!own);
                self.par[n as usize] = c;
                if own {
                    q.push_front(n);
                } else {
                    q.push_back(n);
                }
            }
        }
        None
    }

    /// Claim the BFS path ending at `c` for `v`.
    fn claim_path(&mut self, v: u32, mut c: u32, m: &mut Mark) {
        loop {
            if self.owner[c as usize] != v {
                self.owner[c as usize] = v;
                self.sp[v as usize].cells.push(c);
                m.new_cells.push(c);
            }
            let p = self.par[c as usize];
            if p == NONE {
                break;
            }
            let pipe = (p.min(c), p.max(c));
            if !self.sp[v as usize].pipes.contains(&pipe) {
                self.sp[v as usize].pipes.push(pipe);
            }
            c = p;
        }
    }

    fn mark(&self, v: u32) -> Mark {
        Mark {
            sp: self.sp[v as usize].clone(),
            new_cells: Vec::new(),
            hp: self.hpipes.len(),
            inj: self.injections.len(),
            ports: Vec::new(),
            wires: Vec::new(),
            closed: Vec::new(),
        }
    }

    fn undo(&mut self, v: u32, m: Mark) {
        for (u, sp, freed) in m.closed.into_iter().rev() {
            for c in freed {
                self.owner[c as usize] = u;
            }
            self.sp[u as usize] = sp;
        }
        for &c in &m.new_cells {
            self.owner[c as usize] = NONE;
        }
        self.sp[v as usize] = m.sp;
        for &(u, wi) in &m.wires {
            self.sp[u as usize].pending.push(wi);
        }
        self.hpipes.truncate(m.hp);
        self.injections.truncate(m.inj);
        for (port, i, t) in m.ports {
            let map = if port {
                &mut self.port_uses[i as usize]
            } else {
                &mut self.src_uses[i as usize]
            };
            let e = map.get_mut(&t).unwrap();
            *e -= 1;
            if *e == 0 {
                map.remove(&t);
            }
        }
    }

    /// Wires of `v` whose other end is placed (and so live).
    fn ready_wires(&self, v: u32) -> Vec<u32> {
        self.sp[v as usize]
            .pending
            .iter()
            .copied()
            .filter(|&wi| self.sp[self.d.other(wi, v) as usize].placed)
            .collect()
    }

    /// Obligations other than wires (phases, output, R13).
    fn owes_besides_wires(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        (self.d.needs_t(v) && sp.t_done.is_none())
            || (self.d.needs_t(v) && !self.o.external_fixes && !sp.fix_done)
            || (self.d.needs_s(v) && !sp.s_done)
            || self.out_tile[v as usize].is_some()
            || !self.r13_ok(v)
    }

    fn r13_ok(&self, v: u32) -> bool {
        self.d.r13_preds[v as usize]
            .iter()
            .all(|&s| self.sp[s as usize].closed)
    }

    /// Does `v` still owe anything after this job?
    fn owes(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        !sp.pending.is_empty()
            || (self.d.needs_t(v) && sp.t_done.is_none())
            || (self.d.needs_t(v) && !self.o.external_fixes && !sp.fix_done)
            || (self.d.needs_s(v) && !sp.s_done)
            || self.out_tile[v as usize].is_some()
            || !self.r13_ok(v)
            || self.max_t(v) < self.r13_floor(v)
    }

    /// Grow `v` towards everything it can do now, in layers `tmin..=top`.
    /// Unreached goals stay pending (a split). Fails, undoing everything, if
    /// `v` must keep a column and cannot reach one.
    fn grow(&mut self, v: u32, tmin: u32) -> Result<usize, Fail> {
        let mut m = self.mark(v);
        let d = self.d;
        let mut goals: Vec<Goal> = self.ready_wires(v).into_iter().map(Goal::Wire).collect();
        let t_lb = if d.needs_t(v) && self.sp[v as usize].t_done.is_none() {
            self.t_bound(v)
        } else {
            None
        };
        if t_lb.is_some() {
            goals.push(Goal::T);
        }
        if d.needs_s(v) && !self.sp[v as usize].s_done {
            goals.push(Goal::S);
        }
        let mut fix_lb = 0;
        if let Some(tt) = self.sp[v as usize].t_done {
            if !self.o.external_fixes && !self.sp[v as usize].fix_done {
                goals.push(Goal::Fix);
                fix_lb = tt + 1;
            }
        }
        let mut done = 0usize;
        // Seed: with no cells yet, start from every cell that meets one goal.
        if self.sp[v as usize].cells.is_empty() && !goals.is_empty() {
            let need_col = self.owes_besides_wires(v)
                || self.sp[v as usize]
                    .pending
                    .iter()
                    .any(|&wi| !self.sp[self.d.other(wi, v) as usize].placed);
            for g in goals.clone() {
                let lb = match g {
                    Goal::T => t_lb.unwrap(),
                    Goal::Fix => fix_lb,
                    _ => 1,
                };
                let mut seeds = Vec::new();
                for t in tmin..=self.top {
                    for xy in 0..self.a as u32 {
                        let c = self.cell(xy, t);
                        if self.passable(v, c) && self.hits(v, c, g, lb).is_some() {
                            seeds.push(c);
                        }
                    }
                }
                if seeds.is_empty() {
                    continue;
                }
                // Nearest pair: from this goal's cells to any other goal (or a column).
                let others: Vec<Goal> = goals.iter().copied().filter(|&x| x != g).collect();
                let top = self.top;
                let hit = self.bfs(v, &seeds, tmin, |s, c| {
                    others.iter().any(|&o| {
                        let lb = match o {
                            Goal::T => t_lb.unwrap_or(u32::MAX),
                            Goal::Fix => fix_lb,
                            _ => 1,
                        };
                        s.hits(v, c, o, lb).is_some()
                    }) || (need_col && s.t_of(c) == top && s.column_ok(v, s.xy_of(c)))
                });
                let end = hit.unwrap_or(seeds[0]);
                self.claim_path(v, end, &mut m);
                break;
            }
        }
        // Shortest-path heuristic: repeatedly join the nearest unmet goal.
        loop {
            if self.sp[v as usize].cells.is_empty() {
                break;
            }
            // Record goals the tree already meets.
            let mut met = None;
            'scan: for (gi, &g) in goals.iter().enumerate() {
                let lb = match g {
                    Goal::T => t_lb.unwrap(),
                    Goal::Fix => fix_lb,
                    _ => 1,
                };
                for &c in &self.sp[v as usize].cells {
                    if self.t_of(c) >= tmin {
                        if let Some(p) = self.hits(v, c, g, lb) {
                            met = Some((gi, c, p));
                            break 'scan;
                        }
                    }
                }
            }
            if let Some((gi, c, p)) = met {
                let g = goals.remove(gi);
                self.realise(v, g, c, p, &mut m);
                done += 1;
                if g == Goal::T && !self.o.external_fixes {
                    goals.push(Goal::Fix);
                    fix_lb = self.t_of(c) + 1;
                }
                continue;
            }
            if goals.is_empty() {
                break;
            }
            let sources: Vec<u32> = self.sp[v as usize].cells.clone();
            let gs = goals.clone();
            let hit = self.bfs(v, &sources, tmin, |s, c| {
                gs.iter().any(|&o| {
                    let lb = match o {
                        Goal::T => t_lb.unwrap(),
                        Goal::Fix => fix_lb,
                        _ => 1,
                    };
                    s.hits(v, c, o, lb).is_some()
                })
            });
            match hit {
                Some(c) => self.claim_path(v, c, &mut m),
                None => break,
            }
        }
        // Neighbours this job finished close now, so their column tiles
        // are free for v's column.
        for &(u, _) in &m.wires.clone() {
            if self.closable(u) {
                let before = self.sp[u as usize].clone();
                self.close(u);
                let after: std::collections::HashSet<u32> =
                    self.sp[u as usize].cells.iter().copied().collect();
                let freed: Vec<u32> = before
                    .cells
                    .iter()
                    .copied()
                    .filter(|c| !after.contains(c))
                    .collect();
                m.closed.push((u, before, freed));
            }
        }
        // Column.
        let col_before = self.sp[v as usize].col;
        if self.owes(v) {
            let top = self.top;
            let mut col = None;
            for lanes in [false] {
                let own_top =
                    self.sp[v as usize].cells.iter().copied().find(|&c| {
                        self.t_of(c) == top && self.column_ok_in(v, self.xy_of(c), lanes)
                    });
                col = match own_top {
                    Some(c) => Some(c),
                    None => {
                        let mut sources: Vec<u32> = self.sp[v as usize].cells.clone();
                        if sources.is_empty() {
                            // A bare column: any free column tile at the top.
                            sources = (0..self.a as u32)
                                .map(|xy| self.cell(xy, top))
                                .filter(|&c| {
                                    self.passable(v, c)
                                        && self.column_ok_in(v, self.xy_of(c), lanes)
                                })
                                .collect();
                        }
                        let hit = self.bfs(v, &sources, tmin, |s, c| {
                            s.t_of(c) == top && s.column_ok_in(v, s.xy_of(c), lanes)
                        });
                        if let Some(c) = hit {
                            self.claim_path(v, c, &mut m);
                        }
                        hit
                    }
                };
                if col.is_some() {
                    break;
                }
            }
            match col {
                Some(c) => self.sp[v as usize].col = Some(self.xy_of(c)),
                None => {
                    let room = (0..self.a as u32).any(|xy| {
                        let c = self.cell(xy, top);
                        self.column_ok(v, xy) && self.owner[c as usize] == NONE
                    });
                    self.undo(v, m);
                    return Err(if room { Fail::NoColumn } else { Fail::NoRoom });
                }
            }
        } else {
            self.sp[v as usize].col = None;
        }
        if !m.new_cells.is_empty() || done > 0 {
            self.sp[v as usize].placed = true;
        }
        self.prune(v);
        let closed: Vec<u32> = m.closed.iter().map(|x| x.0).collect();
        for u in closed {
            self.log(u, "close");
        }
        let moved = self.sp[v as usize].col.is_some() && self.sp[v as usize].col != col_before;
        Ok(done + usize::from(moved && col_before.is_some()))
    }

    /// Record a met goal: the Hadamard pipe of a wire, or an injection.
    fn realise(&mut self, v: u32, g: Goal, c: u32, p: u32, m: &mut Mark) {
        let t = self.t_of(c);
        match g {
            Goal::Wire(wi) => {
                let (a, _, _) = self.d.wires[wi as usize];
                let (ca, cb) = if a == v { (c, p) } else { (p, c) };
                self.hpipes.push((wi, ca, cb));
                self.sp[v as usize].pending.retain(|&x| x != wi);
                let u = self.d.other(wi, v);
                self.sp[u as usize].pending.retain(|&x| x != wi);
                m.wires.push((u, wi));
            }
            Goal::T => {
                *self.port_uses[p as usize].entry(t).or_insert(0) += 1;
                m.ports.push((true, p, t));
                self.injections.push(Injection {
                    spider: v,
                    kind: InjKind::T,
                    source: p,
                    cell: c,
                });
                self.sp[v as usize].t_done = Some(t);
            }
            Goal::S | Goal::Fix => {
                *self.src_uses[p as usize].entry(t).or_insert(0) += 1;
                m.ports.push((false, p, t));
                self.injections.push(Injection {
                    spider: v,
                    kind: if g == Goal::S {
                        InjKind::S
                    } else {
                        InjKind::Fix
                    },
                    source: p,
                    cell: c,
                });
                if g == Goal::S {
                    self.sp[v as usize].s_done = true;
                } else {
                    self.sp[v as usize].fix_done = true;
                }
            }
        }
    }

    /// Cells that must stay: wire ends, injections, the input cell, the
    /// column top.
    fn pinned(&self, v: u32) -> Vec<u32> {
        let mut pins: Vec<u32> = Vec::new();
        for &(wi, ca, cb) in &self.hpipes {
            let (a, b, _) = self.d.wires[wi as usize];
            if a == v {
                pins.push(ca);
            }
            if b == v {
                pins.push(cb);
            }
        }
        for inj in &self.injections {
            if inj.spider == v {
                pins.push(inj.cell);
            }
        }
        for (q, &(s, _)) in self.d.inputs.iter().enumerate() {
            if s == v {
                pins.push(self.b.idx(self.b.inputs[q]) as u32);
            }
        }
        if let Some(xy) = self.sp[v as usize].col {
            pins.push(self.cell(xy, self.top));
        }
        pins
    }

    /// Remove leaf cells that carry nothing (old column tops, dead ends),
    /// keeping the region at least `floor` high.
    fn prune_to(&mut self, v: u32, floor: u32) {
        use std::collections::{HashMap, HashSet};
        let pins: HashSet<u32> = self.pinned(v).into_iter().collect();
        let a = self.a as u32;
        let sp = &self.sp[v as usize];
        if sp.cells.len() <= 1 {
            return;
        }
        let mut deg: HashMap<u32, Vec<u32>> = sp.cells.iter().map(|&c| (c, Vec::new())).collect();
        for &(p, q) in &sp.pipes {
            deg.get_mut(&p).unwrap().push(q);
            deg.get_mut(&q).unwrap().push(p);
        }
        let mut by_t: BTreeMap<u32, u32> = BTreeMap::new();
        for &c in &sp.cells {
            *by_t.entry(c / a + 1).or_insert(0) += 1;
        }
        let mut work: Vec<u32> = sp
            .cells
            .iter()
            .copied()
            .filter(|c| !pins.contains(c) && deg[c].len() <= 1)
            .collect();
        let mut gone: HashSet<u32> = HashSet::new();
        let mut left = sp.cells.len();
        while let Some(c) = work.pop() {
            if gone.contains(&c) || left <= 1 {
                continue;
            }
            let live: Vec<u32> = deg[&c]
                .iter()
                .copied()
                .filter(|n| !gone.contains(n))
                .collect();
            if live.len() > 1 {
                continue;
            }
            let t = c / a + 1;
            let n_t = by_t[&t];
            let new_max = if n_t > 1 {
                *by_t.keys().next_back().unwrap()
            } else {
                by_t.range(..t)
                    .chain(by_t.range(t + 1..))
                    .map(|(&k, _)| k)
                    .max()
                    .unwrap_or(0)
            };
            if new_max < floor {
                continue;
            }
            gone.insert(c);
            left -= 1;
            if n_t > 1 {
                *by_t.get_mut(&t).unwrap() -= 1;
            } else {
                by_t.remove(&t);
            }
            for n in live {
                if !pins.contains(&n) {
                    work.push(n);
                }
            }
        }
        if gone.is_empty() {
            return;
        }
        for &c in &gone {
            self.owner[c as usize] = NONE;
        }
        let sp = &mut self.sp[v as usize];
        sp.cells.retain(|c| !gone.contains(c));
        sp.pipes
            .retain(|(p, q)| !gone.contains(p) && !gone.contains(q));
    }

    fn prune(&mut self, v: u32) {
        let floor = self.r13_floor(v);
        self.prune_to(v, floor);
    }

    /// The step `v` must reach: its closed R13 predecessors' latest end.
    fn r13_floor(&self, v: u32) -> u32 {
        self.d.r13_preds[v as usize]
            .iter()
            .filter(|&&s| self.sp[s as usize].closed)
            .map(|&s| self.sp[s as usize].end)
            .max()
            .unwrap_or(0)
    }

    fn max_t(&self, v: u32) -> u32 {
        self.sp[v as usize]
            .cells
            .iter()
            .map(|&c| self.t_of(c))
            .max()
            .unwrap_or(0)
    }

    fn closable(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        sp.placed && !sp.closed && !self.owes(v)
    }

    /// Close `v`: drop its column and fix its end (at least its R13
    /// predecessors' ends).
    fn close(&mut self, v: u32) {
        let floor = self.r13_floor(v);
        self.sp[v as usize].col = None;
        self.prune_to(v, floor);
        let sp = &mut self.sp[v as usize];
        sp.closed = true;
        sp.end = sp
            .cells
            .iter()
            .map(|&c| c / self.a as u32 + 1)
            .max()
            .unwrap_or(1);
    }

    fn tmin(&self) -> u32 {
        self.top.saturating_sub(self.o.window).max(1)
    }

    /// Does `v` have work it could try now?
    fn has_ready(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        if !sp.placed || sp.closed {
            return false;
        }
        !self.ready_wires(v).is_empty()
            || (self.d.needs_t(v) && sp.t_done.is_none() && self.t_bound(v).is_some())
            || (sp.t_done.is_some() && !self.o.external_fixes && !sp.fix_done)
            || (self.d.needs_s(v) && !sp.s_done)
            || self.sp[v as usize]
                .col
                .is_some_and(|xy| !self.column_ok(v, xy))
    }

    fn log(&mut self, v: u32, what: &str) {
        let cells = self.sp[v as usize].cells.len();
        self.jobs.push(Job {
            spider: v,
            what: what.into(),
            top: self.top,
            cells,
        });
    }

    /// Ready jobs in the built volume, and closes, until nothing changes.
    fn settle(&mut self) {
        loop {
            let mut changed = false;
            for v in 0..self.sp.len() as u32 {
                if self.has_ready(v) && self.sp[v as usize].fail_top < self.top {
                    match self.grow(v, self.tmin()) {
                        Ok(k) if k > 0 => {
                            changed = true;
                            self.log(v, "link");
                        }
                        _ => self.sp[v as usize].fail_top = self.top,
                    }
                }
                if self.closable(v) {
                    self.close(v);
                    self.log(v, "close");
                    changed = true;
                }
            }
            if !changed {
                return;
            }
        }
    }

    /// Place `v`, or (`force`) grow it until something is done; raise the
    /// top and route in the fresh layer when the built volume is not enough.
    fn place(&mut self, v: u32, force: bool) -> Result<usize, Fail> {
        let first = self.grow(v, self.tmin());
        let mut res = match first {
            Ok(k) if k > 0 || !force => Ok(k),
            Err(Fail::NoRoom) => return Err(Fail::NoRoom),
            _ => Err(Fail::NoColumn),
        };
        let mut tries = 0;
        while res.is_err() && tries < 3 {
            tries += 1;
            self.raise();
            res = match self.grow(v, self.top) {
                Ok(k) if k > 0 || !force => Ok(k),
                Err(Fail::NoRoom) => return Err(Fail::NoRoom),
                _ => Err(Fail::NoColumn),
            };
        }
        let k = res?;
        self.sp[v as usize].placed = true;
        if !self.ready_wires(v).is_empty() {
            self.splits += 1;
        }
        self.log(v, if force { "link" } else { "place" });
        if self.closable(v) {
            self.close(v);
            self.log(v, "close");
        }
        Ok(k)
    }

    fn next_candidates(&self, rng: &mut Option<Rng>) -> Vec<u32> {
        let n = self.sp.len() as u32;
        let mut c: Vec<u32> = (0..n).filter(|&v| !self.sp[v as usize].placed).collect();
        match self.o.order {
            Order::Index => {}
            Order::Frontier => {
                c.sort_by_key(|&v| {
                    let ws = &self.d.spider_wires[v as usize];
                    let placed = ws
                        .iter()
                        .filter(|&&wi| self.sp[self.d.other(wi, v) as usize].placed)
                        .count() as i64;
                    (-(2 * placed - ws.len() as i64), v)
                });
            }
            Order::Greedy | Order::Shuffled(_) => {
                let mut key: Vec<(i64, i64, u64, u32)> = c
                    .iter()
                    .map(|&v| {
                        let placed = self.d.spider_wires[v as usize]
                            .iter()
                            .filter(|&&wi| self.sp[self.d.other(wi, v) as usize].placed)
                            .count() as i64;
                        let tie = rng.as_mut().map_or(0, |r| r.next_u64());
                        (self.col_delta(v), -placed, tie, v)
                    })
                    .collect();
                key.sort();
                c = key.into_iter().map(|k| k.3).collect();
            }
        }
        c
    }

    fn run(&mut self) -> Result<(), String> {
        let mut rng = match self.o.order {
            Order::Shuffled(s) => Some(Rng::new(s)),
            _ => None,
        };
        let mut stuck = 0;
        loop {
            self.settle();
            if (0..self.sp.len()).all(|v| {
                self.sp[v].closed
                    || (self.out_tile[v].is_some() && self.sp[v].placed && !self.has_work(v as u32))
            }) {
                return Ok(());
            }
            // Place the next spider, links first when slots run short.
            let live = self.sp.iter().filter(|s| s.col.is_some()).count();
            let tight = 2 * live >= self.slots;
            let mut progressed = false;
            let cands = self.next_candidates(&mut rng);
            let cheap: Vec<u32> = cands
                .iter()
                .copied()
                .filter(|&v| self.col_delta(v) <= 0)
                .collect();
            for v in cheap {
                if self.place(v, false).is_ok() {
                    progressed = true;
                    break;
                }
            }
            if !progressed && tight {
                progressed = self.force_one();
            }
            if !progressed {
                for v in cands {
                    if self.place(v, false).is_ok() {
                        progressed = true;
                        break;
                    }
                }
            }
            if !progressed && !tight {
                progressed = self.force_one();
            }
            if progressed {
                stuck = 0;
                continue;
            }
            if !progressed {
                stuck += 1;
                if stuck > 4 {
                    let live = self.sp.iter().filter(|s| s.col.is_some()).count();
                    if std::env::var_os("LATTICE_PLACE_DEBUG").is_some() {
                        for v in 0..self.sp.len() as u32 {
                            let sp = &self.sp[v as usize];
                            if sp.placed && !sp.closed {
                                let pend: Vec<(u32, bool)> = sp
                                    .pending
                                    .iter()
                                    .map(|&wi| {
                                        let u = self.d.other(wi, v);
                                        (u, self.sp[u as usize].placed)
                                    })
                                    .collect();
                                eprintln!(
                                    "live {v}: k={} col={:?} pending={pend:?} t={:?} tb={:?} fix={} s={} out={:?} r13={:?} ready={} failtop={}",
                                    self.d.k[v as usize], sp.col, sp.t_done, self.t_bound(v), sp.fix_done, sp.s_done,
                                    self.out_tile[v as usize], self.d.r13_preds[v as usize].iter().filter(|&&s| !self.sp[s as usize].closed).collect::<Vec<_>>(),
                                    self.has_ready(v), sp.fail_top
                                );
                            }
                        }
                        let un: Vec<u32> = (0..self.sp.len() as u32)
                            .filter(|&v| !self.sp[v as usize].placed)
                            .collect();
                        eprintln!("unplaced: {un:?}");
                    }
                    return Err(format!(
                        "stuck at step {} with {live} live columns (board too small for this order)",
                        self.top
                    ));
                }
                self.raise();
            } else {
                stuck = 0;
            }
        }
    }

    /// Force one waiting job (a link, T or fix), in a fresh layer if needed.
    fn force_one(&mut self) -> bool {
        let mut ready: Vec<u32> = (0..self.sp.len() as u32)
            .filter(|&v| self.has_ready(v))
            .collect();
        // Jobs that let a spider close first.
        ready.sort_by_key(|&v| (self.sp[v as usize].pending.len(), v));
        for v in ready {
            if matches!(self.place(v, true), Ok(k) if k > 0) {
                return true;
            }
        }
        false
    }

    /// Live columns added by placing `v` now: its own (if it will need
    /// one) minus the neighbours whose last wire it is.
    fn col_delta(&self, v: u32) -> i64 {
        let mut placed = 0;
        let mut closes = 0i64;
        let ws = &self.d.spider_wires[v as usize];
        for &wi in ws {
            let u = self.d.other(wi, v);
            let su = &self.sp[u as usize];
            if su.placed {
                placed += 1;
                if su.pending.len() == 1 && !self.owes_besides_wires(u) {
                    closes += 1;
                }
            }
        }
        let needs_col = placed < ws.len()
            || self.out_tile[v as usize].is_some()
            || self.d.needs_t(v)
            || !self.r13_ok(v);
        i64::from(needs_col) - closes
    }

    /// Work left on an output spider other than keeping its column.
    fn has_work(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        !sp.pending.is_empty()
            || (self.d.needs_t(v) && sp.t_done.is_none())
            || (self.d.needs_t(v) && !self.o.external_fixes && !sp.fix_done)
            || (self.d.needs_s(v) && !sp.s_done)
            || sp
                .col
                .is_none_or(|xy| Some(xy) != self.out_tile[v as usize])
            || !self.r13_ok(v)
    }

    /// End: drop top layers that hold only output columns.
    fn finish(mut self) -> Placed {
        let a = self.a as u32;
        let busy = |s: &Self, c: u32| s.owner[c as usize] != NONE;
        while self.top > 1 {
            let t = self.top;
            let only_cols = (0..a).all(|xy| {
                let c = (t - 1) * a + xy;
                if !busy(&self, c) {
                    return true;
                }
                let v = self.owner[c as usize];
                self.sp[v as usize].col == Some(xy)
                    && self.owner[(c - a) as usize] == v
                    && !self.pinned_excl_col(v).contains(&c)
            });
            if !only_cols {
                break;
            }
            for xy in 0..a {
                let c = (t - 1) * a + xy;
                let v = self.owner[c as usize];
                if v != NONE {
                    let sp = &mut self.sp[v as usize];
                    sp.cells.retain(|&x| x != c);
                    sp.pipes.retain(|&(p, q)| p != c && q != c);
                }
            }
            self.owner.truncate(((t - 1) * a) as usize);
            self.top -= 1;
        }
        for v in 0..self.sp.len() {
            if !self.sp[v].closed {
                let end = self.top;
                self.sp[v].end = end;
            }
        }
        let used = self.owner.iter().filter(|&&o| o != NONE).count();
        Placed {
            order: self.o.order.label(),
            width: self.b.width,
            height: self.b.height,
            steps: self.top,
            volume: (self.b.width * self.b.height) as u64 * self.top as u64,
            cells_used: used,
            splits: self.splits,
            jobs: self.jobs,
            spiders: self.sp,
            hpipes: self.hpipes,
            injections: self.injections,
        }
    }

    /// Pins other than the column top itself (a column top that is also a
    /// wire end or an injection stays pinned).
    fn pinned_excl_col(&self, v: u32) -> Vec<u32> {
        let mut p = self.pinned(v);
        if let Some(xy) = self.sp[v as usize].col {
            let c = self.cell(xy, self.top);
            if let Some(i) = p.iter().rposition(|&x| x == c) {
                p.remove(i);
            }
        }
        p
    }
}

/// Place `d` on `b` with one order policy.
pub fn place(d: &Diagram, b: &Board, o: &PlaceOptions) -> Result<Placed, String> {
    let mut v = Vol::new(d, b, o.clone())?;
    v.run()?;
    Ok(v.finish())
}

/// Each order policy's outcome: its volume, or why it failed.
pub type OrderLog = Vec<(String, Result<u64, String>)>;

/// The order policies tried by [`place_best`].
pub fn portfolio() -> Vec<Order> {
    vec![
        Order::Greedy,
        Order::Frontier,
        Order::Index,
        Order::Shuffled(1),
        Order::Shuffled(2),
        Order::Shuffled(3),
    ]
}

/// Try every policy of the portfolio; keep the smallest volume (ties: fewer
/// cells). Also returns each policy's outcome.
pub fn place_best(d: &Diagram, b: &Board, base: &PlaceOptions) -> (Option<Placed>, OrderLog) {
    let mut best: Option<Placed> = None;
    let mut log = Vec::new();
    for order in portfolio() {
        let o = PlaceOptions {
            order,
            ..base.clone()
        };
        match place(d, b, &o) {
            Ok(p) => {
                log.push((order.label(), Ok(p.volume)));
                if best
                    .as_ref()
                    .is_none_or(|q| (p.volume, p.cells_used) < (q.volume, q.cells_used))
                {
                    best = Some(p);
                }
            }
            Err(e) => log.push((order.label(), Err(e))),
        }
    }
    (best, log)
}

impl Placed {
    fn xyt(&self, c: u32) -> [u32; 3] {
        let a = (self.width * self.height) as u32;
        let xy = c % a;
        [xy % self.width as u32, xy / self.width as u32, c / a + 1]
    }

    /// The `lattice-volume` file: board, diagram, every spider's cells and
    /// pipes, the Hadamard pipe of each wire, the injections.
    pub fn to_json(
        &self,
        board_json: &str,
        diagram_json: &str,
        fixes_external: bool,
    ) -> Result<Value, String> {
        let board: Value = serde_json::from_str(board_json).map_err(|e| e.to_string())?;
        let diagram: Value = serde_json::from_str(diagram_json).map_err(|e| e.to_string())?;
        let spiders: Vec<Value> = self
            .spiders
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut cells = s.cells.clone();
                cells.sort_unstable();
                json!({
                    "id": i,
                    "cells": cells.iter().map(|&c| self.xyt(c)).collect::<Vec<_>>(),
                    "pipes": s.pipes.iter().map(|&(a, b)| [self.xyt(a), self.xyt(b)]).collect::<Vec<_>>(),
                    "end": s.end,
                })
            })
            .collect();
        let wires: Vec<Value> = self
            .hpipes
            .iter()
            .map(|&(wi, ca, cb)| json!({"wire": wi, "a": self.xyt(ca), "b": self.xyt(cb)}))
            .collect();
        let inj: Vec<Value> = self
            .injections
            .iter()
            .map(|i| {
                json!({
                    "spider": i.spider,
                    "kind": match i.kind { InjKind::T => "T", InjKind::S => "S", InjKind::Fix => "fix" },
                    "source": i.source,
                    "cell": self.xyt(i.cell),
                })
            })
            .collect();
        Ok(json!({
            "format": "lattice-volume",
            "version": 1,
            "fixes": if fixes_external { "external" } else { "reserved" },
            "order": self.order,
            "steps": self.steps,
            "volume": self.volume,
            "cells_used": self.cells_used,
            "splits": self.splits,
            "board": board,
            "diagram": diagram,
            "spiders": spiders,
            "wires": wires,
            "injections": inj,
            "jobs": self.jobs.iter().map(|j| json!({"spider": j.spider, "job": j.what, "top": j.top})).collect::<Vec<_>>(),
        }))
    }
}
