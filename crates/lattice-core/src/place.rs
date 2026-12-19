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
//! Block rules. Every cell becomes a block of lattice-surgery block
//! diagrams: three basis letters (x, y, t boundaries), not all equal, with no
//! link along the odd axis. The router tracks, per link, which of the two
//! axes across it carries the X boundary (its *frame*, one bit; see
//! [`enc`]). A straight cell keeps the frame, a turn changes it by [`tc`], a
//! junction (three or more links, on two axes) pins every link's X boundary
//! to its normal, a Hadamard pipe flips the frame, and inputs and outputs pin
//! it to their Hadamard flag (qubit patches have X boundaries on their x
//! faces). Frames are only constrained along chains of two-link cells, so a
//! new path is routed over states (cell, incoming axis, frame) and accepted
//! only where its two ends agree. [`Placed`] carries each cell's block type.
//!
//! Hadamard pipes are spatial only. Output spiders keep a column on their
//! output tile.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};

use serde_json::{json, Value};

use crate::board::{Board, Tile};
use crate::diagram::Diagram;
use crate::rng::Rng;

const NONE: u32 = u32::MAX;

/// Faces: 0 +x, 1 -x, 2 +y, 3 -y, 4 +t, 5 -t. Axis of a face: `f / 2`.
const UP: u8 = 4;
const DOWN: u8 = 5;
/// A frame bit that is not constrained.
const FREE: u8 = 2;
/// The two axes across a link along each axis.
const PERP: [[u8; 2]; 3] = [[1, 2], [0, 2], [0, 1]];
/// Seeds (paths that start at a goal, not at an owned cell) store
/// `SEED + face` as their source.
const SEED: u32 = u32::MAX - 8;

/// Frame bit of a link along `a` whose X boundary is normal to `chi`.
fn enc(a: u8, chi: u8) -> u8 {
    u8::from(PERP[a as usize][0] != chi)
}

/// Frame change between the two links of a two-link cell.
fn tc(a1: u8, a2: u8) -> u8 {
    // Axis 3: no incoming link (the reachability pre-check, frames free).
    if a1 == a2 || a1 > 2 {
        0
    } else {
        let n = 3 - a1 - a2;
        enc(a1, n) ^ enc(a2, n)
    }
}

fn flip(s: u8, h: u8) -> u8 {
    if s == FREE {
        FREE
    } else {
        s ^ h
    }
}

/// Bit set of the axes a face mask touches.
fn axes(m: u8) -> u8 {
    (0..3).fold(0, |acc, a| acc | (u8::from(m >> (2 * a) & 3 != 0) << a))
}

/// What a chain imposes on a link's frame bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Req {
    Free,
    Pin(u8),
    Bad,
}

impl Req {
    fn x(self, h: u8) -> Req {
        match self {
            Req::Pin(p) => Req::Pin(p ^ h),
            r => r,
        }
    }
}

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
    /// Hadamard flag per wire.
    had: Vec<bool>,

    /// Block type per cell: letters for its x, y and t boundaries.
    kinds: HashMap<u32, [u8; 3]>,
    /// The (x, y) boundary letters of qubit patches at inputs and outputs.
    patches: &'static str,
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
    /// Links per cell, as face masks: plain pipes, wire pipes (and which of
    /// them are Hadamard), injections.
    pm: Vec<u8>,
    wm: Vec<u8>,
    wh: Vec<u8>,
    im: Vec<u8>,
    /// Old masks, for undo: `(cell, pm, wm, wh, im)`.
    journal: Vec<(u32, u8, u8, u8, u8)>,
    /// Input tile's Hadamard flag (`FREE`: not an input tile), per tile.
    in_flag: Vec<u8>,
    /// Output Hadamard flag (`FREE`: not an output), per spider.
    out_flag: Vec<u8>,
    /// Lane tiles a column may take now (set per grow, only when no slot
    /// is free): ones whose loss keeps the lanes connected and touching
    /// every slot, port, source and column.
    lane_ok: Vec<bool>,
    /// 1 if qubit patches at inputs and outputs have Z boundaries on their x
    /// faces (volumes read from a schedule), 0 for X (placements).
    rot: u8,
    /// Chain requirements per link `cell * 6 + face`, valid while stamped
    /// with the current `memo_gen`.
    memo: RefCell<Vec<(u32, Req)>>,
    memo_gen: std::cell::Cell<u32>,
    // Search scratch, per state `cell * 9 + axis * 3 + frame`.
    sstamp: Vec<u32>,
    /// Per cell, for the reachability pre-check.
    cstamp: Vec<u32>,
    spar: Vec<u32>,
    ssrc: Vec<u32>,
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
    /// Journal length at the start.
    jl: usize,
    /// Cells whose links changed, to check the block rules on.
    touched: Vec<u32>,
}

#[derive(Debug)]
enum Fail {
    /// The block rules failed (a cycle the search did not see).
    Blocks,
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
            pm: Vec::new(),
            wm: Vec::new(),
            wh: Vec::new(),
            im: Vec::new(),
            journal: Vec::new(),
            in_flag: vec![FREE; a],
            out_flag: vec![FREE; n],
            rot: 0,
            lane_ok: Vec::new(),
            memo: RefCell::new(Vec::new()),
            memo_gen: std::cell::Cell::new(1),
            sstamp: Vec::new(),
            cstamp: Vec::new(),
            spar: Vec::new(),
            ssrc: Vec::new(),
            gen: 0,
        };
        for (q, &(_, h)) in d.inputs.iter().enumerate() {
            v.in_flag[b.idx(b.inputs[q])] = u8::from(h);
        }
        for &(s, h) in &d.outputs {
            v.out_flag[s as usize] = u8::from(h);
        }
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
    fn xyz(&self, c: u32) -> [u32; 3] {
        let xy = self.xy_of(c);
        [xy % self.w as u32, xy / self.w as u32, self.t_of(c)]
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
        for m in [&mut self.pm, &mut self.wm, &mut self.wh, &mut self.im] {
            m.extend(std::iter::repeat_n(0, self.a));
        }
        self.sstamp.extend(std::iter::repeat_n(0, 9 * self.a));
        self.cstamp.extend(std::iter::repeat_n(0, self.a));
        self.spar.extend(std::iter::repeat_n(NONE, 9 * self.a));
        self.ssrc.extend(std::iter::repeat_n(NONE, 9 * self.a));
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
                self.pm[below as usize] |= 1 << UP;
                self.pm[c as usize] |= 1 << DOWN;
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
            // A T port or S source tile is a lane, except in a layer it
            // gives a state in.
            Class::Port(p) => !self.port_uses[p as usize].contains_key(&self.t_of(c)),
            Class::Source(s) => !self.src_uses[s as usize].contains_key(&self.t_of(c)),
            Class::Dead => false,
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
        let own = self.sp[v as usize].col == Some(xy);
        let xy = xy as usize;
        (self.res[xy] == NONE
            && (self.cls[xy] == Class::Slot
                || (self.cls[xy] == Class::Lane
                    && (lanes || own || self.lane_ok.get(xy).copied().unwrap_or(false)))))
            || self.res[xy] == v
    }

    /// Set [`Self::lane_ok`] for `v`: empty while a slot is free for its
    /// column at the top; else the lane tiles whose loss keeps the lanes
    /// (T ports and S sources count as lanes) connected and touching every
    /// slot, port, source and live column, so a path between any of them
    /// still exists in a fresh layer.
    fn set_lane_ok(&mut self, v: u32) {
        self.lane_ok.clear();
        if self.out_tile[v as usize].is_some() {
            return;
        }
        let top = self.top;
        let slot_free = (0..self.a as u32).any(|xy| {
            self.column_ok(v, xy)
                && matches!(self.owner[self.cell(xy, top) as usize], o if o == NONE || o == v)
        });
        if slot_free {
            return;
        }
        let (w, h) = (self.w, self.b.height);
        let mut col = vec![false; self.a];
        for (u, sp) in self.sp.iter().enumerate() {
            if let Some(xy) = sp.col {
                if u as u32 != v {
                    col[xy as usize] = true;
                }
            }
        }
        let is_lane = |s: &Self, i: usize| {
            matches!(s.cls[i], Class::Lane | Class::Port(_) | Class::Source(_))
        };
        let nbs = |i: usize| {
            let (x, y) = (i % w, i / w);
            let mut out = Vec::with_capacity(4);
            if x > 0 {
                out.push(i - 1);
            }
            if x + 1 < w {
                out.push(i + 1);
            }
            if y > 0 {
                out.push(i - w);
            }
            if y + 1 < h {
                out.push(i + w);
            }
            out
        };
        let mut ok = vec![false; self.a];
        for x in 0..self.a {
            if self.cls[x] != Class::Lane || col[x] || self.res[x] != NONE {
                continue;
            }
            let road = |i: usize| is_lane(self, i) && !col[i] && i != x;
            let Some(start) = (0..self.a).find(|&i| road(i)) else {
                continue;
            };
            let mut seen = vec![false; self.a];
            seen[start] = true;
            let mut stack = vec![start];
            let mut n = 1;
            while let Some(i) = stack.pop() {
                for j in nbs(i) {
                    if !seen[j] && road(j) {
                        seen[j] = true;
                        n += 1;
                        stack.push(j);
                    }
                }
            }
            if n != (0..self.a).filter(|&i| road(i)).count() {
                continue;
            }
            // Everything that must stay reachable touches the road.
            let must = |i: usize| i == x || col[i] || matches!(self.cls[i], Class::Slot);
            ok[x] = (0..self.a)
                .filter(|&i| must(i))
                .all(|i| nbs(i).into_iter().any(|j| seen[j]));
        }
        self.lane_ok = ok;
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

    /// Goal partners of cell `c` (free or `v`'s own): `(face, partner)`,
    /// the partner being the neighbour cell for a wire, the source index for
    /// a phase.
    fn partners(&self, v: u32, c: u32, g: Goal, lb: u32) -> ([(u8, u32); 4], usize) {
        let mut out = [(0u8, 0u32); 4];
        let mut k = 0;
        let t = self.t_of(c);
        if !matches!(g, Goal::Wire(_)) && t < lb {
            return (out, 0);
        }
        for f in 0..4u8 {
            let Some(n) = self.nb(c, f) else { continue };
            let hit = match g {
                Goal::Wire(wi) => (self.owner[n as usize] == self.d.other(wi, v)).then_some(n),
                // The port's tile must be free in that layer.
                Goal::T => match self.cls[self.xy_of(n) as usize] {
                    Class::Port(p) if self.owner[n as usize] == NONE && self.port_ok(p, t) => {
                        Some(p)
                    }
                    _ => None,
                },
                Goal::S | Goal::Fix => match self.cls[self.xy_of(n) as usize] {
                    Class::Source(s) if self.owner[n as usize] == NONE && self.src_ok(s, t) => {
                        Some(s)
                    }
                    _ => None,
                },
            };
            if let Some(p) = hit {
                out[k] = (f, p);
                k += 1;
            }
        }
        (out, k)
    }

    /// The neighbour cell across face `f`, inside the built volume.
    fn nb(&self, c: u32, f: u8) -> Option<u32> {
        let a = self.a as u32;
        let xy = (c % a) as usize;
        let t = c / a + 1;
        let (x, y) = (xy % self.w, xy / self.w);
        match f {
            0 => (x + 1 < self.w).then(|| c + 1),
            1 => (x > 0).then(|| c - 1),
            2 => (y + 1 < self.b.height).then(|| c + self.w as u32),
            3 => (y > 0).then(|| c - self.w as u32),
            4 => (t < self.top).then(|| c + a),
            _ => (t > 1).then(|| c - a),
        }
    }

    /// The face of `c` towards the adjacent cell `n`.
    fn face_to(&self, c: u32, n: u32) -> u8 {
        let a = self.a as u32;
        let (tc_, tn) = (c / a, n / a);
        if tn != tc_ {
            return if tn > tc_ { UP } else { DOWN };
        }
        let (xc, yc) = ((c % a) as usize % self.w, (c % a) as usize / self.w);
        let (xn, yn) = ((n % a) as usize % self.w, (n % a) as usize / self.w);
        if xn != xc {
            u8::from(xn < xc)
        } else {
            2 + u8::from(yn < yc)
        }
    }

    fn save(&mut self, c: u32) {
        let i = c as usize;
        self.journal
            .push((c, self.pm[i], self.wm[i], self.wh[i], self.im[i]));
    }

    fn link_plain(&mut self, p: u32, q: u32) {
        let f = self.face_to(p, q);
        self.save(p);
        self.save(q);
        self.pm[p as usize] |= 1 << f;
        self.pm[q as usize] |= 1 << (f ^ 1);
    }

    /// Drop every plain pipe of `c` (a cell being released).
    fn unlink_cell(&mut self, c: u32) {
        let m = self.pm[c as usize];
        for f in 0..6u8 {
            if m >> f & 1 != 0 {
                if let Some(n) = self.nb(c, f) {
                    self.save(n);
                    self.pm[n as usize] &= !(1 << (f ^ 1));
                }
            }
        }
        self.save(c);
        self.pm[c as usize] = 0;
    }

    /// The +t link of a live column top: `Some(FREE)`, or `Some(flag)` for
    /// an output spider.
    fn virt(&self, c: u32) -> Option<u8> {
        let o = self.owner[c as usize];
        if o == NONE || self.t_of(c) != self.top {
            return None;
        }
        (self.sp[o as usize].col == Some(self.xy_of(c))).then(|| match self.out_flag[o as usize] {
            FREE => FREE,
            f => f ^ self.rot,
        })
    }

    /// The -t link of an input cell: its Hadamard flag.
    fn input_pin(&self, c: u32) -> Option<u8> {
        if self.t_of(c) != 1 || self.owner[c as usize] == NONE {
            return None;
        }
        let f = self.in_flag[self.xy_of(c) as usize];
        (f != FREE).then_some(f ^ self.rot)
    }

    fn legmask(&self, c: u32) -> u8 {
        let i = c as usize;
        let mut m = self.pm[i] | self.wm[i] | self.im[i];
        if self.virt(c).is_some() {
            m |= 1 << UP;
        }
        if self.input_pin(c).is_some() {
            m |= 1 << DOWN;
        }
        m
    }

    /// The frame bit the chain beyond link `f0` of cell `c0` requires.
    fn req(&self, c0: u32, f0: u8) -> Req {
        let gen = self.memo_gen.get();
        let get = |c: u32, f: u8| -> Option<Req> {
            let m = self.memo.borrow();
            match m.get((c * 6 + u32::from(f)) as usize) {
                Some(&(g, r)) if g == gen => Some(r),
                _ => None,
            }
        };
        if let Some(r) = get(c0, f0) {
            return r;
        }
        let mut trail: Vec<(u32, u8, u8)> = Vec::new();
        let (mut c, mut f, mut acc) = (c0, f0, 0u8);
        let limit = self.owner.len() + 2;
        let mut keep = true;
        let res = loop {
            if !trail.is_empty() {
                if let Some(r) = get(c, f) {
                    break r.x(acc);
                }
            }
            trail.push((c, f, acc));
            if trail.len() > limit {
                keep = false;
                break Req::Bad;
            }
            let bit = 1u8 << f;
            let i = c as usize;
            if self.im[i] & bit != 0 {
                break Req::Free;
            }
            if f == DOWN && self.pm[i] & bit == 0 {
                if let Some(h) = self.input_pin(c) {
                    break Req::Pin(h ^ acc);
                }
            }
            if f == UP && self.pm[i] & bit == 0 {
                if let Some(k) = self.virt(c) {
                    break if k == FREE {
                        Req::Free
                    } else {
                        Req::Pin(k ^ acc)
                    };
                }
            }
            let Some(n) = self.nb(c, f) else {
                keep = false;
                break Req::Bad;
            };
            if self.wh[i] & bit != 0 {
                acc ^= 1;
            }
            let fo = f ^ 1;
            let m = self.legmask(n);
            let deg = m.count_ones();
            if deg >= 3 {
                let ax = axes(m);
                if ax == 7 {
                    break Req::Bad;
                }
                let normal = (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap();
                break Req::Pin(enc(f / 2, normal) ^ acc);
            }
            if deg <= 1 {
                break Req::Free;
            }
            let g = (m & !(1 << fo)).trailing_zeros() as u8;
            if n == c0 {
                keep = false;
                break if acc ^ tc(f / 2, g / 2) == 0 {
                    Req::Free
                } else {
                    Req::Bad
                };
            }
            acc ^= tc(f / 2, g / 2);
            c = n;
            f = g;
        };
        if keep {
            let mut memo = self.memo.borrow_mut();
            let need = self.owner.len() * 6;
            if memo.len() < need {
                memo.resize(need, (0, Req::Free));
            }
            for (c, f, a) in trail {
                memo[(c * 6 + u32::from(f)) as usize] = (gen, res.x(a));
            }
        }
        res
    }

    fn fresh(&self) {
        self.memo_gen.set(self.memo_gen.get() + 1);
    }

    /// Adding a link on face `f` of owned cell `x`: the frame bit it must
    /// have (`FREE` if any), or `None` if the block rules forbid it.
    fn add_leg(&self, x: u32, f: u8) -> Option<u8> {
        let m = self.legmask(x);
        if m >> f & 1 != 0 {
            return None;
        }
        let m2 = m | 1 << f;
        let ax = axes(m2);
        if ax == 7 {
            return None;
        }
        match m.count_ones() {
            0 => Some(FREE),
            1 => {
                let e = m.trailing_zeros() as u8;
                match self.req(x, e) {
                    Req::Free => Some(FREE),
                    Req::Pin(p) => Some(p ^ tc(e / 2, f / 2)),
                    Req::Bad => None,
                }
            }
            _ => {
                let normal = (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap();
                for e in 0..6u8 {
                    if m >> e & 1 != 0 {
                        match self.req(x, e) {
                            Req::Free => {}
                            Req::Pin(p) if p == enc(e / 2, normal) => {}
                            _ => return None,
                        }
                    }
                }
                Some(enc(f / 2, normal))
            }
        }
    }

    /// Do the links of owned cell `c` satisfy the block rules?
    fn cell_ok(&self, c: u32) -> bool {
        let m = self.legmask(c);
        let ax = axes(m);
        if ax == 7 {
            return false;
        }
        let faces: Vec<u8> = (0..6u8).filter(|&f| m >> f & 1 != 0).collect();
        let reqs: Vec<Req> = faces.iter().map(|&f| self.req(c, f)).collect();
        if reqs.contains(&Req::Bad) {
            return false;
        }
        if faces.len() >= 3 {
            let normal = (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap();
            return faces.iter().zip(&reqs).all(|(&f, &r)| match r {
                Req::Pin(p) => p == enc(f / 2, normal),
                _ => true,
            });
        }
        if let [f1, f2] = faces[..] {
            if let (Req::Pin(p1), Req::Pin(p2)) = (reqs[0], reqs[1]) {
                return p2 == p1 ^ tc(f1 / 2, f2 / 2);
            }
        }
        true
    }

    /// Can goal `g` be met at owned cell `c` through face `f` (partner `p`)?
    fn meet_own(&self, c: u32, f: u8, g: Goal, p: u32) -> bool {
        let Some(s) = self.add_leg(c, f) else {
            return false;
        };
        match g {
            Goal::Wire(wi) => self.meets(s, wi, f, p),
            _ => true,
        }
    }

    /// Does the wire `wi` link from frame `s` (this side, face `f`) to
    /// partner cell `p` fit the partner?
    fn meets(&self, s: u8, wi: u32, f: u8, p: u32) -> bool {
        let h = u8::from(self.d.wires[wi as usize].2);
        match self.add_leg(p, f ^ 1) {
            None => false,
            Some(r) => r == FREE || s == FREE || r == s ^ h,
        }
    }

    /// Can goal `g` be met at a new path cell entered on face `inf` with
    /// frame `s`, through face `f`?
    fn meet_new(&self, inf: u8, s: u8, f: u8, g: Goal, p: u32) -> bool {
        if f == inf {
            return false;
        }
        match g {
            Goal::Wire(wi) => self.meets(flip(s, tc(inf / 2, f / 2)), wi, f, p),
            _ => true,
        }
    }

    /// May a path leave cell `c` on face `f` (6: any), given its in-plane
    /// links `plane` (a face mask)? On `v`'s own output tile at the top,
    /// which keeps +t for the output, at most one in-plane link: a path may
    /// end there or branch off once, not pass through (that would put links
    /// on three axes, or pin the frame against the output's).
    fn out_top_ok(&self, v: u32, c: u32, plane: u8, f: u8) -> bool {
        if (f >= 4 && f != 6)
            || self.out_tile[v as usize] != Some(self.xy_of(c))
            || self.t_of(c) != self.top
        {
            return true;
        }
        plane == 0 && f != 6
    }

    /// Would a new path cell `c` (entered on `inf`, frame `s`) do as `v`'s
    /// column top?
    fn col_new(&self, v: u32, c: u32, inf: u8, s: u8) -> bool {
        if self.t_of(c) != self.top || !self.column_ok(v, self.xy_of(c)) || inf == UP {
            return false;
        }
        let o = self.out_flag[v as usize];
        let s_up = flip(s, tc(inf / 2, 2));
        o == FREE || s_up == FREE || s_up == o
    }

    /// Would owned cell `c` do as `v`'s column top?
    fn col_own(&self, v: u32, c: u32) -> bool {
        if self.t_of(c) != self.top || !self.column_ok(v, self.xy_of(c)) {
            return false;
        }
        if self.virt(c).is_some() {
            return true;
        }
        let o = self.out_flag[v as usize];
        match self.add_leg(c, UP) {
            None => false,
            Some(s) => o == FREE || s == FREE || s == o,
        }
    }

    /// Breadth-first search for `v` over states (cell, incoming axis,
    /// frame), through free cells of layers `tmin..=top`. Starts: the own
    /// cells of `v` (each link a new path may leave by) or `seeds`
    /// (`(cell, face, frame)`: a path that starts at a goal). Stops at the
    /// first state `stop(cell, incoming face, frame)` accepts.
    fn search(
        &mut self,
        v: u32,
        seeds: &[(u32, u8, u8)],
        tmin: u32,
        mut stop: impl FnMut(&Self, u32, u8, u8) -> bool,
    ) -> Option<u32> {
        self.fresh();
        if !self.reachable(v, seeds, tmin, &mut stop) {
            return None;
        }
        self.gen += 1;
        let gen = self.gen;
        let mut q = VecDeque::new();
        let push = |s: &mut Self, st: u32, par: u32, src: u32, q: &mut VecDeque<u32>| {
            if s.sstamp[st as usize] != gen {
                s.sstamp[st as usize] = gen;
                s.spar[st as usize] = par;
                s.ssrc[st as usize] = src;
                q.push_back(st);
            }
        };
        if seeds.is_empty() {
            let own: Vec<u32> = self.sp[v as usize].cells.clone();
            for c in own {
                if self.t_of(c) < tmin {
                    continue;
                }
                for f in 0..6u8 {
                    if !self.out_top_ok(v, c, self.legmask(c) & 15, f) {
                        continue;
                    }
                    let Some(n) = self.nb(c, f) else { continue };
                    if self.t_of(n) < tmin || !self.free(v, n) {
                        continue;
                    }
                    if let Some(s) = self.add_leg(c, f) {
                        push(
                            self,
                            n * 9 + u32::from(f / 2) * 3 + u32::from(s),
                            NONE,
                            c,
                            &mut q,
                        );
                    }
                }
            }
        } else {
            for &(c, f, s) in seeds {
                push(
                    self,
                    c * 9 + u32::from(f / 2) * 3 + u32::from(s),
                    NONE,
                    SEED + u32::from(f),
                    &mut q,
                );
            }
        }
        while let Some(st) = q.pop_front() {
            let c = st / 9;
            let s = (st % 3) as u8;
            let inf = self.in_face(st);
            if stop(self, c, inf, s) && self.simple(st) {
                return Some(st);
            }
            let a_in = (st / 3 % 3) as u8;
            for f in 0..6u8 {
                if f == inf || (inf < 4 && !self.out_top_ok(v, c, 1 << inf, 6)) {
                    continue;
                }
                let Some(n) = self.nb(c, f) else { continue };
                if self.t_of(n) < tmin || !self.free(v, n) {
                    continue;
                }
                let s2 = flip(s, tc(a_in, f / 2));
                push(
                    self,
                    n * 9 + u32::from(f / 2) * 3 + u32::from(s2),
                    st,
                    NONE,
                    &mut q,
                );
            }
        }
        None
    }

    /// Cheap necessary condition for [`Self::search`]: is a cell that
    /// `stop` could accept (frames ignored) reachable at all?
    fn reachable(
        &mut self,
        v: u32,
        seeds: &[(u32, u8, u8)],
        tmin: u32,
        stop: &mut impl FnMut(&Self, u32, u8, u8) -> bool,
    ) -> bool {
        self.gen += 1;
        let gen = self.gen;
        let mut q = VecDeque::new();
        if seeds.is_empty() {
            for i in 0..self.sp[v as usize].cells.len() {
                let c = self.sp[v as usize].cells[i];
                if self.t_of(c) < tmin {
                    continue;
                }
                for f in 0..6u8 {
                    if let Some(n) = self.nb(c, f) {
                        if self.t_of(n) >= tmin && self.free(v, n) && self.cstamp[n as usize] != gen
                        {
                            self.cstamp[n as usize] = gen;
                            q.push_back(n);
                        }
                    }
                }
            }
        } else {
            for &(c, _, _) in seeds {
                if self.cstamp[c as usize] != gen {
                    self.cstamp[c as usize] = gen;
                    q.push_back(c);
                }
            }
        }
        while let Some(c) = q.pop_front() {
            if stop(self, c, 6, FREE) {
                return true;
            }
            for f in 0..6u8 {
                if let Some(n) = self.nb(c, f) {
                    if self.t_of(n) >= tmin && self.free(v, n) && self.cstamp[n as usize] != gen {
                        self.cstamp[n as usize] = gen;
                        q.push_back(n);
                    }
                }
            }
        }
        false
    }

    /// A free cell `v` may route through.
    fn free(&self, v: u32, c: u32) -> bool {
        self.owner[c as usize] == NONE && self.passable(v, c)
    }

    /// The face a search state was entered on.
    fn in_face(&self, st: u32) -> u8 {
        let c = st / 9;
        let p = self.spar[st as usize];
        if p != NONE {
            return self.face_to(c, p / 9);
        }
        let src = self.ssrc[st as usize];
        if src >= SEED {
            (src - SEED) as u8
        } else {
            self.face_to(c, src)
        }
    }

    /// Does the path to state `st` visit each cell once?
    fn simple(&self, mut st: u32) -> bool {
        let mut seen = Vec::new();
        loop {
            let c = st / 9;
            if seen.contains(&c) {
                return false;
            }
            seen.push(c);
            let p = self.spar[st as usize];
            if p == NONE {
                return true;
            }
            st = p;
        }
    }

    /// Claim the path to search state `st` for `v`.
    fn claim_path(&mut self, v: u32, mut st: u32, m: &mut Mark) {
        let mut prev: Option<u32> = None;
        loop {
            let c = st / 9;
            debug_assert_eq!(self.owner[c as usize], NONE);
            self.owner[c as usize] = v;
            self.sp[v as usize].cells.push(c);
            m.new_cells.push(c);
            m.touched.push(c);
            if let Some(n) = prev {
                self.link_plain(c, n);
                self.sp[v as usize].pipes.push((c.min(n), c.max(n)));
            }
            prev = Some(c);
            let p = self.spar[st as usize];
            if p == NONE {
                let src = self.ssrc[st as usize];
                if src < SEED {
                    self.link_plain(src, c);
                    self.sp[v as usize].pipes.push((src.min(c), src.max(c)));
                    m.touched.push(src);
                }
                break;
            }
            st = p;
        }
    }

    fn mark(&mut self, v: u32) -> Mark {
        self.journal.clear();
        Mark {
            sp: self.sp[v as usize].clone(),
            new_cells: Vec::new(),
            hp: self.hpipes.len(),
            inj: self.injections.len(),
            ports: Vec::new(),
            wires: Vec::new(),
            closed: Vec::new(),
            jl: 0,
            touched: Vec::new(),
        }
    }

    fn undo(&mut self, v: u32, m: Mark) {
        while self.journal.len() > m.jl {
            let (c, pm, wm, wh, im) = self.journal.pop().unwrap();
            let i = c as usize;
            (self.pm[i], self.wm[i], self.wh[i], self.im[i]) = (pm, wm, wh, im);
        }
        for &c in &m.new_cells {
            self.owner[c as usize] = NONE;
        }
        for (u, sp, freed) in m.closed.into_iter().rev() {
            for c in freed {
                self.owner[c as usize] = u;
            }
            self.sp[u as usize] = sp;
        }
        self.sp[v as usize] = m.sp;
        for i in 0..self.sp[v as usize].cells.len() {
            let c = self.sp[v as usize].cells[i];
            self.owner[c as usize] = v;
        }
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
        self.grow_in(v, tmin, false)
    }

    /// [`Self::grow`]; with `reroute`, the column's tail is first cut down
    /// to the window, so the column can come back by another way (and with
    /// another frame).
    fn grow_in(&mut self, v: u32, tmin: u32, reroute: bool) -> Result<usize, Fail> {
        self.set_lane_ok(v);
        let mut m = self.mark(v);
        let d = self.d;
        // The column is chosen again after routing: its top may turn into
        // a path instead of branching (a branch off a column whose frame is
        // pinned must leave along one axis), if another column tile is free.
        // Output columns stay.
        let col_before = self.sp[v as usize].col;
        let elsewhere = col_before.is_some_and(|own| {
            (0..self.a as u32).any(|xy| {
                xy != own
                    && self.column_ok(v, xy)
                    && self.owner[self.cell(xy, self.top) as usize] == NONE
            })
        });
        if self.out_flag[v as usize] == FREE && (elsewhere || reroute) {
            self.sp[v as usize].col = None;
            if reroute && col_before.is_some() {
                let floor = self.r13_floor(v).max(tmin);
                self.prune_to(v, floor);
            }
        }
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
        let lb_of = |g: Goal, fix_lb: u32| match g {
            Goal::T => t_lb.unwrap_or(u32::MAX),
            Goal::Fix => fix_lb,
            _ => 1,
        };
        let mut done = 0usize;
        // Seed: with no cells yet, start from every cell that meets one goal.
        if self.sp[v as usize].cells.is_empty() && !goals.is_empty() {
            let need_col = self.owes_besides_wires(v)
                || self.sp[v as usize]
                    .pending
                    .iter()
                    .any(|&wi| !self.sp[self.d.other(wi, v) as usize].placed);
            self.fresh();
            for g in goals.clone() {
                let lb = lb_of(g, fix_lb);
                let mut seeds: Vec<(u32, u8, u8)> = Vec::new();
                for t in tmin..=self.top {
                    for xy in 0..self.a as u32 {
                        let c = self.cell(xy, t);
                        if !self.free(v, c) {
                            continue;
                        }
                        let (ps, k) = self.partners(v, c, g, lb);
                        for &(f, p) in &ps[..k] {
                            let s = match g {
                                Goal::Wire(wi) => match self.add_leg(p, f ^ 1) {
                                    None => continue,
                                    Some(r) => flip(r, u8::from(self.d.wires[wi as usize].2)),
                                },
                                _ => FREE,
                            };
                            seeds.push((c, f, s));
                        }
                    }
                }
                if seeds.is_empty() {
                    continue;
                }
                // Nearest pair: from this goal's cells to any other goal (or a column).
                let others: Vec<Goal> = goals.iter().copied().filter(|&x| x != g).collect();
                let hit = self.search(v, &seeds, tmin, |s, c, inf, fr| {
                    others.iter().any(|&o| {
                        let (ps, k) = s.partners(v, c, o, lb_of(o, fix_lb));
                        ps[..k].iter().any(|&(f, p)| s.meet_new(inf, fr, f, o, p))
                    }) || (need_col && s.col_new(v, c, inf, fr))
                });
                let end = match hit {
                    Some(st) => st,
                    None => {
                        // Just the seed cell: mark it as a lone search state.
                        let (c, f, s) = seeds[0];
                        let st = c * 9 + u32::from(f / 2) * 3 + u32::from(s);
                        self.spar[st as usize] = NONE;
                        self.ssrc[st as usize] = SEED + u32::from(f);
                        st
                    }
                };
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
            self.fresh();
            let mut met = None;
            'scan: for (gi, &g) in goals.iter().enumerate() {
                let lb = lb_of(g, fix_lb);
                for &c in &self.sp[v as usize].cells {
                    if self.t_of(c) >= tmin {
                        let (ps, k) = self.partners(v, c, g, lb);
                        for &(f, p) in &ps[..k] {
                            if self.meet_own(c, f, g, p) {
                                met = Some((gi, c, f, p));
                                break 'scan;
                            }
                        }
                    }
                }
            }
            if let Some((gi, c, f, p)) = met {
                let g = goals.remove(gi);
                self.realise(v, g, c, f, p, &mut m);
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
            let gs = goals.clone();
            let hit = self.search(v, &[], tmin, |s, c, inf, fr| {
                gs.iter().any(|&o| {
                    let (ps, k) = s.partners(v, c, o, lb_of(o, fix_lb));
                    ps[..k].iter().any(|&(f, p)| s.meet_new(inf, fr, f, o, p))
                })
            });
            match hit {
                Some(st) => self.claim_path(v, st, &mut m),
                None => break,
            }
        }
        if !goals.is_empty() && std::env::var_os("LATTICE_PLACE_DEBUG").is_some() {
            eprintln!(
                "grow {v}: unmet {goals:?} (top {}, tmin {tmin}, cells {})",
                self.top,
                self.sp[v as usize].cells.len()
            );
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
        if self.owes(v) {
            let top = self.top;
            self.fresh();
            let keep = col_before.filter(|&xy| {
                let c = self.cell(xy, top);
                self.owner[c as usize] == v && self.col_own(v, c)
            });
            let col = match keep {
                Some(xy) => Some(self.cell(xy, top)),
                None => {
                    self.sp[v as usize].col = None;
                    self.fresh();
                    let own_top = self.sp[v as usize]
                        .cells
                        .iter()
                        .copied()
                        .find(|&c| self.col_own(v, c));
                    match own_top {
                        Some(c) => Some(c),
                        None if self.sp[v as usize].cells.is_empty() => {
                            // A bare column: any free column tile at the top.
                            let c = (0..self.a as u32)
                                .map(|xy| self.cell(xy, top))
                                .find(|&c| self.free(v, c) && self.column_ok(v, self.xy_of(c)));
                            if let Some(c) = c {
                                self.owner[c as usize] = v;
                                self.sp[v as usize].cells.push(c);
                                m.new_cells.push(c);
                            }
                            c
                        }
                        None => {
                            let hit =
                                self.search(v, &[], tmin, |s, c, inf, fr| s.col_new(v, c, inf, fr));
                            hit.map(|st| {
                                self.claim_path(v, st, &mut m);
                                st / 9
                            })
                        }
                    }
                }
            };
            match col {
                Some(c) => {
                    self.sp[v as usize].col = Some(self.xy_of(c));
                    m.touched.push(c);
                }
                None => {
                    // Cells of this attempt do not count: they are undone.
                    let room = (0..self.a as u32).any(|xy| {
                        let c = self.cell(xy, top);
                        self.column_ok(v, xy)
                            && matches!(self.owner[c as usize], o if o == NONE || o == v)
                    });
                    if std::env::var_os("LATTICE_PLACE_DEBUG").is_some() {
                        let free: Vec<u32> = (0..self.a as u32)
                            .filter(|&xy| self.column_ok(v, xy))
                            .collect();
                        let own: Vec<u32> = free
                            .iter()
                            .map(|&xy| self.owner[self.cell(xy, top) as usize])
                            .collect();
                        eprintln!("no column for {v} at top {top}: column tiles {free:?} owners {own:?} r13 {}", self.r13_ok(v));
                    }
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
        // The search sees chains, not cycles through other spiders: check.
        self.fresh();
        let bad = m
            .touched
            .iter()
            .any(|&c| self.owner[c as usize] != NONE && !self.cell_ok(c));
        // A finished spider made only of turns may have no Z-type block
        // (its turns' colours are fixed by its neighbours): solve now.
        let bad = bad
            || {
                let mut done: Vec<u32> = m.closed.iter().map(|x| x.0).collect();
                if !self.owes(v) {
                    done.push(v);
                }
                done.into_iter().any(|u| {
                self.turns_only(u)
                    && matches!(self.block_types(), Err(e) if e.starts_with(&format!("spider {u} ")))
            })
            };
        if bad {
            if std::env::var_os("LATTICE_PLACE_DEBUG").is_some() {
                eprintln!("blocks: undo a grow of spider {v}");
            }
            self.undo(v, m);
            return Err(Fail::Blocks);
        }
        let closed: Vec<u32> = m.closed.iter().map(|x| x.0).collect();
        for u in closed {
            self.log(u, "close");
        }
        let moved = self.sp[v as usize].col.is_some() && self.sp[v as usize].col != col_before;
        Ok(done + usize::from(moved && col_before.is_some()))
    }

    /// Record a met goal at cell `c`, face `f`: the pipe of a wire, or an
    /// injection.
    fn realise(&mut self, v: u32, g: Goal, c: u32, f: u8, p: u32, m: &mut Mark) {
        let t = self.t_of(c);
        m.touched.push(c);
        self.save(c);
        match g {
            Goal::Wire(wi) => {
                let (a, _, had) = self.d.wires[wi as usize];
                let (ca, cb) = if a == v { (c, p) } else { (p, c) };
                self.hpipes.push((wi, ca, cb));
                self.save(p);
                m.touched.push(p);
                self.wm[c as usize] |= 1 << f;
                self.wm[p as usize] |= 1 << (f ^ 1);
                if had {
                    self.wh[c as usize] |= 1 << f;
                    self.wh[p as usize] |= 1 << (f ^ 1);
                }
                self.sp[v as usize].pending.retain(|&x| x != wi);
                let u = self.d.other(wi, v);
                self.sp[u as usize].pending.retain(|&x| x != wi);
                m.wires.push((u, wi));
            }
            Goal::T => {
                self.im[c as usize] |= 1 << f;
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
                self.im[c as usize] |= 1 << f;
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
            self.unlink_cell(c);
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
            // One fresh layer cannot change a frame (turns inside a layer
            // keep it); from the second try on, route in two or three.
            let tmin = (self.top + 1).saturating_sub(tries).max(1);
            res = match self.grow_in(v, tmin, tries > 1) {
                Ok(k) if k > 0 || !force => Ok(k),
                Err(Fail::NoRoom) => return Err(Fail::NoRoom),
                _ => Err(Fail::NoColumn),
            };
        }
        if res.is_err() && std::env::var_os("LATTICE_PLACE_DEBUG").is_some() {
            eprintln!(
                "place {v} (force {force}) failed at top {}: {}",
                self.top,
                match res {
                    Err(Fail::Blocks) => "blocks",
                    Err(Fail::NoRoom) => "no room",
                    _ => "no column",
                }
            );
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

    /// Block types for every owned cell: solve the frame bits of all links
    /// (parity union-find), then read each cell's letters off its links.
    /// Free choices are made so that every spider keeps a Z-type block.
    fn block_types(&self) -> Result<HashMap<u32, [u8; 3]>, String> {
        let cells: Vec<u32> = (0..self.owner.len() as u32)
            .filter(|&c| self.owner[c as usize] != NONE)
            .collect();
        let zero = (self.owner.len() * 6) as u32;
        let mut up: HashMap<u32, (u32, u8)> = HashMap::new();
        fn find(up: &mut HashMap<u32, (u32, u8)>, x: u32) -> (u32, u8) {
            let mut path = Vec::new();
            let mut y = x;
            loop {
                let (p, _) = *up.entry(y).or_insert((y, 0));
                if p == y {
                    break;
                }
                path.push(y);
                y = p;
            }
            let root = y;
            let mut acc = 0u8;
            for &z in path.iter().rev() {
                acc ^= up[&z].1;
                up.insert(z, (root, acc));
            }
            (root, if x == root { 0 } else { up[&x].1 })
        }
        let mut conflicts = 0usize;
        let mut first = None;
        let mut unite = |up: &mut HashMap<u32, (u32, u8)>, x: u32, y: u32, rel: u8, c: u32| {
            let (rx, px) = find(up, x);
            let (ry, py) = find(up, y);
            if rx == ry {
                if px ^ py != rel {
                    conflicts += 1;
                    first.get_or_insert(c);
                }
            } else if ry == zero {
                up.insert(rx, (ry, px ^ py ^ rel));
            } else {
                up.insert(ry, (rx, px ^ py ^ rel));
            }
        };
        for &c in &cells {
            let i = c as usize;
            let m = self.legmask(c);
            let ax = axes(m);
            if ax == 7 {
                return Err(format!("cell {c} has links on three axes"));
            }
            let faces: Vec<u8> = (0..6u8).filter(|&f| m >> f & 1 != 0).collect();
            let leg = |f: u8| c * 6 + u32::from(f);
            for &f in &faces {
                let bit = 1u8 << f;
                if (self.pm[i] | self.wm[i]) & bit != 0 {
                    let n = self.nb(c, f).unwrap();
                    let h = u8::from(self.wh[i] & bit != 0);
                    unite(&mut up, leg(f), n * 6 + u32::from(f ^ 1), h, c);
                } else if f == DOWN && self.im[i] & bit == 0 {
                    unite(&mut up, leg(f), zero, self.input_pin(c).unwrap(), c);
                } else if f == UP && self.im[i] & bit == 0 {
                    let k = self.virt(c).unwrap();
                    if k != FREE {
                        unite(&mut up, leg(f), zero, k, c);
                    }
                }
            }
            if faces.len() >= 3 {
                let normal = (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap();
                for &f in &faces {
                    unite(&mut up, leg(f), zero, enc(f / 2, normal), c);
                }
            } else if let [f1, f2] = faces[..] {
                unite(&mut up, leg(f1), leg(f2), tc(f1 / 2, f2 / 2), c);
            }
        }
        if conflicts > 0 {
            return Err(format!(
                "{conflicts} block orientation conflicts, e.g. at cell {}",
                first.unwrap()
            ));
        }
        // Free components default to 0; flipped where a spider needs a Z.
        let mut flipped: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut kinds: HashMap<u32, [u8; 3]> = HashMap::new();
        let kind_of = |up: &mut HashMap<u32, (u32, u8)>,
                       flipped: &std::collections::HashSet<u32>,
                       c: u32|
         -> ([u8; 3], Option<u32>) {
            let m = self.legmask(c);
            let faces: Vec<u8> = (0..6u8).filter(|&f| m >> f & 1 != 0).collect();
            let bit = |up: &mut HashMap<u32, (u32, u8)>, f: u8| {
                let (r, p) = find(up, c * 6 + u32::from(f));
                (p ^ u8::from(flipped.contains(&r)), r)
            };
            let (z, k, root) = match faces.len() {
                0 => (true, 2u8, None),
                n if n >= 3 => {
                    let ax = axes(m);
                    (true, (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap(), None)
                }
                _ => {
                    let f1 = faces[0];
                    let (s1, r) = bit(up, f1);
                    let chi = PERP[(f1 / 2) as usize][s1 as usize];
                    match faces.get(1) {
                        Some(&f2) if f2 / 2 != f1 / 2 => {
                            let b = 3 - f1 / 2 - f2 / 2;
                            (chi == b, b, Some(r))
                        }
                        _ => (true, chi, None),
                    }
                }
            };
            let (cz, co) = if z { (b'Z', b'X') } else { (b'X', b'Z') };
            let mut l = [cz; 3];
            l[k as usize] = co;
            (l, root.filter(|&r| find(up, r).0 != find(up, zero).0))
        };
        for _round in 0..4 {
            kinds.clear();
            let mut has_z = vec![false; self.sp.len()];
            let mut free_turns: Vec<Vec<u32>> = vec![Vec::new(); self.sp.len()];
            for &c in &cells {
                let (l, free_root) = kind_of(&mut up, &flipped, c);
                let v = self.owner[c as usize] as usize;
                if l.iter().filter(|&&x| x == b'Z').count() == 2 {
                    has_z[v] = true;
                } else if let Some(r) = free_root {
                    free_turns[v].push(r);
                }
                kinds.insert(c, l);
            }
            let missing: Vec<usize> = (0..self.sp.len())
                .filter(|&v| !has_z[v] && !self.sp[v].cells.is_empty())
                .collect();
            if missing.is_empty() {
                return Ok(kinds);
            }
            for v in missing {
                if let Some(&r) = free_turns[v].first() {
                    if !flipped.insert(r) {
                        flipped.remove(&r);
                    }
                } else {
                    return Err(format!(
                        "spider {v} has no Z-type block (all its cells are X-type turns)"
                    ));
                }
            }
        }
        Err("could not give every spider a Z-type block".into())
    }

    /// Is every cell of `u` a two-legged turn (the only blocks that can be
    /// forced to X type)?
    fn turns_only(&self, u: u32) -> bool {
        self.sp[u as usize].cells.iter().all(|&c| {
            let m = self.legmask(c);
            m.count_ones() == 2 && axes(m).count_ones() == 2
        })
    }

    /// End: drop top layers that hold only output columns.
    fn finish(mut self) -> Result<Placed, String> {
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
                    self.pm[(c - a) as usize] &= !(1 << UP);
                }
            }
            let keep = ((t - 1) * a) as usize;
            self.owner.truncate(keep);
            for m in [&mut self.pm, &mut self.wm, &mut self.wh, &mut self.im] {
                m.truncate(keep);
            }
            self.top -= 1;
        }
        for v in 0..self.sp.len() {
            if !self.sp[v].closed {
                let end = self.top;
                self.sp[v].end = end;
            }
        }
        // Trimming can leave an output spider with only turns, all forced
        // to X type: one layer back gives its column a straight block.
        let kinds = match self.block_types() {
            Err(e) if e.contains("no Z-type block") => {
                self.raise();
                self.block_types()?
            }
            k => k?,
        };
        let used = self.owner.iter().filter(|&&o| o != NONE).count();
        Ok(Placed {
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
            kinds,
            had: self.d.wires.iter().map(|w| w.2).collect(),
            patches: "XZ",
        })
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

/// Boards to place on, from a board search: its choice first, then its
/// other finalists by volume, each with the heuristic's volume and steps on
/// it. (A tight board can leave the placement no room to route.)
pub fn search_boards(r: &crate::search::SearchResult) -> Result<Vec<(Board, u64, u32)>, String> {
    let mut fins: Vec<&crate::search::Final> = r.finals.iter().collect();
    fins.sort_by_key(|f| (f.candidate != r.best, f.schedule.volume));
    let mut scheds: Vec<&crate::schedule::Schedule> = fins.iter().map(|f| &f.schedule).collect();
    if scheds.is_empty() {
        scheds.push(&r.schedule);
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for s in scheds {
        let bj = serde_json::to_string(&s.board).map_err(|e| e.to_string())?;
        if seen.insert(bj.clone()) {
            out.push((Board::from_json(&bj)?, s.volume, s.steps));
        }
    }
    Ok(out)
}

/// Place `d` on `b` with one order policy.
/// Read a finished schedule (the heuristic's or the fallback's output) as a
/// block volume, step by step: every patch owns its tile in each step it is
/// alive, every merge owns its region's lane tiles in its step (a T port or
/// S source tile in a region is left to the port: the injection comes from
/// the region cell beside it). A spider's cells are joined by a spanning
/// forest of plain pipes (region tiles to each other and to the spider's own
/// contacted patches, patches to themselves in the next step); a contact
/// with another spider's patch is that wire's pipe. Block types are then
/// solved as for a placement. The volume is the schedule's own, W * H * N.
pub fn from_schedule(
    s: &crate::schedule::Schedule,
    d: &Diagram,
    b: &Board,
) -> Result<Placed, String> {
    use crate::env::{Edge, MergeKind, Realise};
    if !s.complete {
        return Err("the schedule is not complete".into());
    }
    let n_steps = s.steps.max(1);
    let mut v = Vol::new(d, b, PlaceOptions::default())?;
    // Start from an empty volume of N layers.
    for sp in v.sp.iter_mut() {
        *sp = Sp::default();
        sp.placed = true;
        sp.closed = true;
    }
    for o in v.owner.iter_mut() {
        *o = NONE;
    }
    while v.top < n_steps {
        v.raise();
    }
    // The schedule's model measures Z on a patch's top and bottom edges.
    v.rot = u8::from(std::env::var_os("LATTICE_CONVERT_ROT0").is_none());
    let w = b.width as u32;
    let own = |v: &mut Vol, sp: u32, c: u32| -> Result<(), String> {
        match v.owner[c as usize] {
            NONE => {
                v.owner[c as usize] = sp;
                v.sp[sp as usize].cells.push(c);
                Ok(())
            }
            o if o == sp => Ok(()),
            o => Err(format!(
                "cell {:?} is used by spiders {o} and {sp}",
                v.xyz(c)
            )),
        }
    };
    // Patches.
    let mut span: Vec<(u32, u32, u32)> = Vec::new(); // (tile, first, last)
    for p in &s.patches {
        let xy = p.tile[1] * w + p.tile[0];
        let a = p.created.max(1);
        let z = p.removed.unwrap_or(n_steps).min(n_steps);
        for t in a..=z {
            let c = v.cell(xy, t);
            own(&mut v, p.spider, c)?;
        }
        span.push((xy, a, z));
    }
    // Regions. A region may pass a T port or S source tile (the schedule
    // uses them as lanes), but not the one its own state comes from.
    let lane = |v: &Vol, xy: u32| !matches!(v.cls[xy as usize], Class::Dead);
    let src_tile = |m: &crate::env::Merge| -> Option<u32> {
        match (m.t_port, m.s_source) {
            (Some(pi), _) => Some(b.idx(b.t_ports[pi as usize].pos) as u32),
            (None, Some(si)) => Some(b.idx(b.s_sources[si as usize].pos) as u32),
            _ => None,
        }
    };
    for m in &s.merges {
        for &xy in &m.region {
            if lane(&v, xy) && src_tile(m) != Some(xy) {
                let c = v.cell(xy, m.step);
                own(&mut v, m.owner, c)?;
            }
        }
    }
    // Candidate plain pipes, in order of preference.
    let mut cand: Vec<(u32, u32)> = Vec::new();
    let adj = |v: &Vol, c: u32, q: u32| -> bool { (0..4u8).any(|f| v.nb(c, f) == Some(q)) };
    // The region cell beside a tile, on the side the edge says (smooth:
    // above or below; rough: left or right; any: either).
    let beside = |v: &Vol, m: &crate::env::Merge, tile: u32, edge: Option<Edge>| -> Option<u32> {
        let target = v.cell(tile, m.step);
        m.region
            .iter()
            .filter(|&&xy| lane(v, xy) && src_tile(m) != Some(xy))
            .map(|&xy| v.cell(xy, m.step))
            .find(|&c| {
                (0..4u8).any(|f| {
                    let ok = match edge {
                        Some(Edge::Smooth) => f / 2 == 1,
                        Some(Edge::Rough) => f / 2 == 0,
                        None => true,
                    };
                    ok && v.nb(c, f) == Some(target)
                })
            })
    };
    let mut wires_done = vec![false; d.wires.len()];
    let mut hp: Vec<(u32, u32, u32)> = Vec::new();
    let mut inj: Vec<Injection> = Vec::new();
    for m in &s.merges {
        let cells: Vec<u32> = m
            .region
            .iter()
            .filter(|&&xy| lane(&v, xy) && src_tile(m) != Some(xy))
            .map(|&xy| v.cell(xy, m.step))
            .collect();
        for (i, &c) in cells.iter().enumerate() {
            for &q in &cells[i + 1..] {
                if adj(&v, c, q) {
                    cand.push((c, q));
                }
            }
        }
        let mut wanted: Vec<u32> = m
            .realises
            .iter()
            .filter_map(|r| {
                if let Realise::Wire(wi) = r {
                    Some(*wi)
                } else {
                    None
                }
            })
            .collect();
        for ct in &m.contacts {
            let p = &s.patches[ct.patch as usize];
            let (tile, ..) = span[ct.patch as usize];
            let c = beside(&v, m, tile, Some(ct.edge))
                .or_else(|| beside(&v, m, tile, None))
                .ok_or_else(|| {
                    format!(
                        "merge in step {} of spider {}: no region tile beside patch {}",
                        m.step, m.owner, p.id
                    )
                })?;
            let pc = v.cell(tile, m.step);
            if p.spider == m.owner {
                cand.push((c, pc));
                continue;
            }
            // Another spider's patch: a wire between the two.
            let wi = p
                .wire
                .filter(|wi| wanted.contains(wi))
                .or_else(|| {
                    wanted.iter().copied().find(|&wi| {
                        let (a, bb, _) = d.wires[wi as usize];
                        (a, bb) == (m.owner, p.spider) || (bb, a) == (m.owner, p.spider)
                    })
                })
                .ok_or_else(|| {
                    format!(
                        "merge in step {} of spider {}: contact with patch {} realises no wire",
                        m.step, m.owner, p.id
                    )
                })?;
            wanted.retain(|&x| x != wi);
            let (a, ..) = d.wires[wi as usize];
            let (ca, cb) = if a == m.owner { (c, pc) } else { (pc, c) };
            if wires_done[wi as usize] {
                return Err(format!("wire {wi} is realised twice"));
            }
            wires_done[wi as usize] = true;
            hp.push((wi, ca, cb));
        }
        if !wanted.is_empty() {
            return Err(format!(
                "merge in step {} of spider {}: wires {wanted:?} have no contact",
                m.step, m.owner
            ));
        }
        let src = match (m.t_port, m.s_source) {
            (Some(pi), _) => Some((InjKind::T, pi, b.idx(b.t_ports[pi as usize].pos) as u32)),
            (None, Some(si)) => Some((
                if m.kind == MergeKind::Fix {
                    InjKind::Fix
                } else {
                    InjKind::S
                },
                si,
                b.idx(b.s_sources[si as usize].pos) as u32,
            )),
            _ => None,
        };
        if let Some((kind, source, tile)) = src {
            let c = beside(&v, m, tile, None).ok_or_else(|| {
                format!(
                    "merge in step {} of spider {}: no region tile beside its source",
                    m.step, m.owner
                )
            })?;
            inj.push(Injection {
                spider: m.owner,
                kind,
                source,
                cell: c,
            });
        }
    }
    if let Some(wi) = wires_done.iter().position(|&x| !x) {
        return Err(format!("wire {wi} is never realised"));
    }
    for &(xy, a, z) in &span {
        for t in a..z {
            cand.push((v.cell(xy, t), v.cell(xy, t + 1)));
        }
    }
    // Spanning forest per spider.
    let mut up: HashMap<u32, u32> = HashMap::new();
    fn root(up: &mut HashMap<u32, u32>, mut x: u32) -> u32 {
        while let Some(&p) = up.get(&x) {
            if p == x {
                break;
            }
            let g = *up.get(&p).unwrap_or(&p);
            up.insert(x, g);
            x = p;
        }
        x
    }
    for (p, q) in cand {
        let (rp, rq) = (root(&mut up, p), root(&mut up, q));
        if rp == rq {
            continue;
        }
        up.insert(rp, rq);
        up.entry(rq).or_insert(rq);
        let o = v.owner[p as usize];
        v.link_plain(p, q);
        v.sp[o as usize].pipes.push((p, q));
    }
    for (i, sp) in v.sp.iter().enumerate() {
        if sp.cells.is_empty() {
            return Err(format!("spider {i} has no cells"));
        }
        let r = root(&mut up, sp.cells[0]);
        if sp.cells.iter().any(|&c| root(&mut up, c) != r) {
            return Err(format!("spider {i} is not one connected region"));
        }
    }
    for &(wi, ca, cb) in &hp {
        let f = v.face_to(ca, cb);
        let h = u8::from(d.wires[wi as usize].2);
        v.wm[ca as usize] |= 1 << f;
        v.wm[cb as usize] |= 1 << (f ^ 1);
        v.wh[ca as usize] |= h << f;
        v.wh[cb as usize] |= h << (f ^ 1);
    }
    for i in &inj {
        let src = match i.kind {
            InjKind::T => b.idx(b.t_ports[i.source as usize].pos),
            _ => b.idx(b.s_sources[i.source as usize].pos),
        } as u32;
        let f = v.face_to(i.cell, v.cell(src, v.t_of(i.cell)));
        v.im[i.cell as usize] |= 1 << f;
    }
    v.hpipes = hp;
    v.injections = inj;
    // Output spiders continue up from their output tile at the top.
    for (q, &(sp, _)) in d.outputs.iter().enumerate() {
        v.sp[sp as usize].col = Some(b.idx(b.outputs[q]) as u32);
    }
    for sp in v.sp.iter_mut() {
        sp.end = sp
            .cells
            .iter()
            .map(|&c| c / v.a as u32 + 1)
            .max()
            .unwrap_or(0);
    }
    v.splits = s
        .merges
        .iter()
        .filter(|m| m.kind == MergeKind::Split)
        .count();
    let used = v.owner.iter().filter(|&&o| o != NONE).count();
    let kinds = match v.block_types() {
        Err(_) if std::env::var_os("LATTICE_CONVERT_RAW").is_some() => HashMap::new(),
        k => k?,
    };
    Ok(Placed {
        order: "from schedule".into(),
        width: b.width,
        height: b.height,
        steps: v.top,
        volume: (b.width * b.height) as u64 * u64::from(v.top),
        cells_used: used,
        splits: v.splits,
        jobs: Vec::new(),
        spiders: v.sp,
        hpipes: v.hpipes,
        injections: v.injections,
        kinds,
        had: d.wires.iter().map(|w| w.2).collect(),
        patches: "ZX",
    })
}

pub fn place(d: &Diagram, b: &Board, o: &PlaceOptions) -> Result<Placed, String> {
    let mut v = Vol::new(d, b, o.clone())?;
    v.run()?;
    v.finish()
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
                    "kinds": cells.iter().map(|c| self.kinds.get(c).map_or("??".into(), |k| String::from_utf8_lossy(k).into_owned())).collect::<Vec<_>>(),
                    "pipes": s.pipes.iter().map(|&(a, b)| [self.xyt(a), self.xyt(b)]).collect::<Vec<_>>(),
                    "end": s.end,
                })
            })
            .collect();
        let wires: Vec<Value> = self
            .hpipes
            .iter()
            .map(|&(wi, ca, cb)| json!({"wire": wi, "a": self.xyt(ca), "b": self.xyt(cb), "hadamard": self.had[wi as usize]}))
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
            "blocks": "letters per cell for its x, y, t boundaries; qubit patches at inputs and outputs have the x, y boundary letters patches gives",
            "patches": self.patches,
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
