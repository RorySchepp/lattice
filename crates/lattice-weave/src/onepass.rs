//! The one-pass packer: it always finishes, and nothing it does is undone.
//!
//! Every open spider holds a **column**, a slot of its own from some step
//! on, upwards without end. Four operations build the volume:
//! - **open** a spider: a wire from a placed neighbour, through free cells,
//!   to a free slot, where its column starts;
//! - **connect** two open spiders by a wire;
//! - **take** a T state (once every R10 predecessor has ended), its S fix in
//!   a later step, or an S state; an output **turns** its column to the
//!   orientation the output needs once it owes nothing else;
//! - **close** a spider that owes nothing: what no link needs is cut off.
//!
//! Each is one search ([`Pack::search`]) over the built volume and
//! [`SPARE`] empty layers above it, the layers ranked before any other cost:
//! an empty layer is used only when the built volume has no way through.
//! Operations that fit the built volume go first; when none does, the one
//! that needs the fewest new layers goes.
//!
//! **Why it finishes.** Columns stand on slots and lanes are never held, so
//! the layers above the built volume are the ones [`crate::fresh`] settles:
//! any connection has a route through three of them. Should a search come
//! back empty, that route is taken. A spider opens only when a slot is
//! free; if none is, some open spider can finish what it owes: at most
//! [`crate::guarantee::width`] spiders are still waiting for one not yet
//! placed, and a board has a slot more than that (the new spider stands
//! beside the neighbours it lets close). Every operation
//! uses up a spider, a wire, a state, a turn or a close, so the pack ends.
//!
//! **Why the blocks are valid.** Every link has a frame bit (see
//! [`crate::place`]). A spider with a junction, an input or an output has all
//! its frames fixed; one without is a single chain, free up to one common
//! flip. A union-find with parity over the spiders keeps those flips, so a
//! search knows every frame a link may take and never returns a route that
//! breaks a block rule.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

use crate::board::{Board, Tile};
use crate::diagram::Diagram;
use crate::fresh;
use crate::place::{enc, tc, InjKind, Injection, Job, PlaceOptions, Placed, Sp as OutSp};

const NONE: u32 = u32::MAX;
/// A cell holding a T or S state in its step.
const STATE: u32 = u32::MAX - 1;
/// Empty layers offered above the built volume (any connection needs at
/// most three, see [`crate::fresh`]).
const SPARE: usize = 10;
/// Tasks that need one new layer (none needs fewer) compared before the
/// cheapest is taken.
const LOOKS: usize = 8;
const UP: u8 = 4;
const DOWN: u8 = 5;
/// `parent` of a search state that starts at source `x - SRC`.
const SRC: u32 = 1 << 31;

/// What a new link at a cell's face may be.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Leg {
    No,
    /// Its frame is this.
    Fix(u8),
    /// Its frame is this, and the spider's flip becomes `flip`.
    Pin {
        frame: u8,
        flip: u8,
    },
    /// Its frame is this one xor the spider's (free) flip.
    Rel(u8),
}

impl Leg {
    fn allows(self, frame: u8) -> bool {
        match self {
            Leg::No => false,
            Leg::Fix(x) | Leg::Pin { frame: x, .. } => x == frame,
            Leg::Rel(_) => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Goal {
    /// Meet spider `.0` by wire `.1`.
    Wire(u32, u32),
    T,
    S,
    Fix,
    /// A slot to stand a column on, turned to this frame (`None`: any).
    Column(Option<u8>),
}

/// Something an open spider owes that can be done now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Task {
    Wire(u32),
    T(u32),
    S(u32),
    Fix(u32),
    Turn(u32),
}

#[derive(Clone, Debug)]
struct Route {
    /// Layers above the built volume, then the cells' cost.
    key: (u32, f64),
    /// The owned cell it leaves, and by which face.
    start: (u32, u8),
    /// The frame of that first link, seen from the first new cell.
    first: u8,
    cells: Vec<u32>,
    /// The last link: its face, and the cell it meets (not for a column).
    end: Option<(u8, u32)>,
    /// For spiders sharing one free flip: the flip this route assumes.
    assume: Option<(u32, u8)>,
}

#[derive(Clone, Debug, Default)]
struct Sp {
    placed: bool,
    closed: bool,
    settled: bool,
    cells: BTreeSet<u32>,
    /// Column: tile and first layer.
    col: Option<(u32, usize)>,
    wires: Vec<u32>,
    t_at: Option<usize>,
    fix: bool,
    s: bool,
    end: usize,
    /// The highest layer that counts as built for it.
    top: usize,
}

struct Pack<'a> {
    d: &'a Diagram,
    b: &'a Board,
    o: &'a PlaceOptions,
    th: [f64; 7],
    a: usize,
    /// Per tile and face (0..4), the neighbour tile.
    beside: Vec<[u32; 4]>,
    port: Vec<u32>,
    near_port: Vec<bool>,
    /// Layers of the volume in use, and allocated.
    built: usize,
    cap: usize,
    own: Vec<u32>,
    /// Links per cell as face masks: pipes, wires (which are Hadamard),
    /// states, and the open ends (an input below, a column above).
    pm: Vec<u8>,
    wm: Vec<u8>,
    im: Vec<u8>,
    vm: Vec<u8>,
    /// Frame bit per face, up to the spider's flip.
    fb: Vec<u8>,
    sp: Vec<Sp>,
    /// Union-find with parity: spiders, then the fixed node, then one node
    /// per route.
    up: Vec<(u32, u8)>,
    assume: Option<(u32, u8)>,
    /// Which spider's column holds each tile.
    held: Vec<u32>,
    uses: Vec<BTreeSet<usize>>,
    hpipes: Vec<(u32, u32, u32)>,
    injections: Vec<Injection>,
    jobs: Vec<Job>,
    /// Tasks that did not fit the built volume, and its height then.
    tried: HashMap<(u8, u32), usize>,
    // Search scratch per state `cell * 6 + axis * 2 + frame`.
    stamp: Vec<u32>,
    dist: Vec<(u32, f64)>,
    parent: Vec<u32>,
    /// Cell costs of this search, per cell.
    price: Vec<(u32, u32, f64)>,
    /// Cells the goal can be reached from, frames aside.
    flood: Vec<u32>,
    gen: u32,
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

fn less(a: (u32, f64), b: (u32, f64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// Pack `d` on `b`, placing spiders in the order `order` (inputs first).
pub fn pack(d: &Diagram, b: &Board, order: &[u32], o: &PlaceOptions) -> Result<Placed, String> {
    let mut p = Pack::new(d, b, o)?;
    p.run(order)?;
    p.finish()
}

impl<'a> Pack<'a> {
    fn new(d: &'a Diagram, b: &'a Board, o: &'a PlaceOptions) -> Result<Pack<'a>, String> {
        let (w, h) = (b.width, b.height);
        let a = w * h;
        let n = d.n();
        if b.inputs.len() < d.inputs.len() {
            return Err("the board has too few input tiles".into());
        }
        if !b.outputs.is_empty() {
            return Err("the one-pass packer needs a board with free outputs".into());
        }
        let needs_t = (0..n as u32).any(|v| d.needs_t(v));
        if needs_t && b.t_ports.is_empty() {
            return Err("the board has no T factory".into());
        }
        fresh::needs(b, SPARE)?;
        let mut port = vec![NONE; a];
        for (i, p) in b.t_ports.iter().enumerate() {
            port[b.idx(p.pos)] = i as u32;
        }
        let beside: Vec<[u32; 4]> = (0..a)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let at = |ok: bool, j: usize| if ok { j as u32 } else { NONE };
                [
                    at(x + 1 < w, i + 1),
                    at(x > 0, i.wrapping_sub(1)),
                    at(y + 1 < h, i + w),
                    at(y > 0, i.wrapping_sub(w)),
                ]
            })
            .collect();
        let mut th = [0.0; 7];
        th.copy_from_slice(&o.route_costs[..7]);
        let mut p = Pack {
            d,
            b,
            o,
            th,
            a,
            near_port: beside
                .iter()
                .map(|s| s.iter().any(|&t| t != NONE && port[t as usize] != NONE))
                .collect(),
            beside,
            port,
            built: 1,
            cap: 0,
            own: Vec::new(),
            pm: Vec::new(),
            wm: Vec::new(),
            im: Vec::new(),
            vm: Vec::new(),
            fb: Vec::new(),
            sp: vec![Sp::default(); n],
            up: (0..=n as u32).map(|i| (i, 0)).collect(),
            assume: None,
            held: vec![NONE; a],
            uses: vec![BTreeSet::new(); b.t_ports.len()],
            hpipes: Vec::new(),
            injections: Vec::new(),
            jobs: Vec::new(),
            tried: HashMap::new(),
            stamp: Vec::new(),
            dist: Vec::new(),
            parent: Vec::new(),
            price: Vec::new(),
            flood: Vec::new(),
            gen: 0,
        };
        p.reserve(1 + SPARE);
        for (q, &(s, flag)) in d.inputs.iter().enumerate() {
            if p.sp[s as usize].placed {
                return Err(format!("spider {s} has two inputs (not supported)"));
            }
            let xy = b.idx(b.inputs[q]) as u32;
            p.stand(s, xy, 0, u8::from(flag));
            p.vm[xy as usize] |= 1 << DOWN;
            p.fb[xy as usize] |= u8::from(flag) << DOWN;
            p.pin(s, 0)?;
            p.sp[s as usize].placed = true;
        }
        Ok(p)
    }

    // ------------------------------------------------------------ frames

    fn find(&mut self, x: u32) -> (u32, u8) {
        let (mut y, mut p) = (x, 0);
        while self.up[y as usize].0 != y {
            p ^= self.up[y as usize].1;
            y = self.up[y as usize].0;
        }
        let (root, all) = (y, p);
        let mut y = x;
        while y != root {
            let (next, q) = self.up[y as usize];
            self.up[y as usize] = (root, p);
            p ^= q;
            y = next;
        }
        (root, all)
    }

    fn fixed(&self) -> u32 {
        self.d.n() as u32
    }

    /// Set flip(x) ^ flip(y) = rel.
    fn unite(&mut self, x: u32, y: u32, rel: u8) -> Result<(), String> {
        let ((rx, px), (ry, py)) = (self.find(x), self.find(y));
        if rx == ry {
            if px ^ py != rel {
                return Err("internal: a route broke an orientation".into());
            }
        } else if rx == self.fixed() {
            self.up[ry as usize] = (rx, px ^ py ^ rel);
        } else {
            self.up[rx as usize] = (ry, px ^ py ^ rel);
        }
        Ok(())
    }

    fn pin(&mut self, x: u32, flip: u8) -> Result<(), String> {
        self.unite(x, self.fixed(), flip)
    }

    /// The spider's flip, if fixed.
    fn flip(&mut self, v: u32) -> Option<u8> {
        let (r, p) = self.find(v);
        if r == self.fixed() {
            return Some(p);
        }
        self.assume.filter(|&(x, _)| x == r).map(|(_, f)| p ^ f)
    }

    fn mask(&self, c: u32) -> u8 {
        let c = c as usize;
        self.pm[c] | self.wm[c] | self.im[c] | self.vm[c]
    }

    /// A new link at face `f` of owned cell `c`, its spider's flip `flip`.
    fn leg(&self, c: u32, f: u8, flip: Option<u8>) -> Leg {
        let m = self.mask(c);
        if m >> f & 1 != 0 {
            return Leg::No;
        }
        let ax =
            |m: u8| u8::from(m & 3 != 0) | u8::from(m & 12 != 0) << 1 | u8::from(m & 48 != 0) << 2;
        let all = ax(m | 1 << f);
        if all == 7 {
            return Leg::No;
        }
        if m == 0 {
            return flip.map_or(Leg::Rel(0), Leg::Fix);
        }
        let g = m.trailing_zeros() as u8;
        let fg = self.fb[c as usize] >> g & 1;
        if m.count_ones() == 1 {
            let r = fg ^ tc(g / 2, f / 2);
            return flip.map_or(Leg::Rel(r), |x| Leg::Fix(r ^ x));
        }
        // A junction: every link's X boundary is normal to its plane.
        let n = (0..3u8).find(|&q| all >> q & 1 == 0).unwrap();
        let (frame, want) = (enc(f / 2, n), fg ^ enc(g / 2, n));
        match flip {
            Some(x) if x == want => Leg::Fix(frame),
            Some(_) => Leg::No,
            None => Leg::Pin { frame, flip: want },
        }
    }

    // ------------------------------------------------------------ volume

    fn nb(&self, c: u32, f: u8) -> Option<u32> {
        let a = self.a as u32;
        match f {
            UP => (c + a < (self.cap * self.a) as u32).then_some(c + a),
            DOWN => (c >= a).then(|| c - a),
            _ => {
                let xy = c % a;
                let t = self.beside[xy as usize][f as usize];
                (t != NONE).then(|| c - xy + t)
            }
        }
    }

    fn layer(&self, c: u32) -> usize {
        c as usize / self.a
    }

    fn cell(&self, xy: u32, l: usize) -> u32 {
        (l * self.a) as u32 + xy
    }

    /// Allocate `cap` layers, the columns growing into the new ones.
    fn reserve(&mut self, cap: usize) {
        if cap <= self.cap {
            return;
        }
        let old = self.cap;
        self.cap = cap;
        let n = cap * self.a;
        self.own.resize(n, NONE);
        for m in [
            &mut self.pm,
            &mut self.wm,
            &mut self.im,
            &mut self.vm,
            &mut self.fb,
        ] {
            m.resize(n, 0);
        }
        self.stamp.resize(6 * n, 0);
        self.dist.resize(6 * n, (0, 0.0));
        self.parent.resize(6 * n, 0);
        self.price.resize(n, (0, 0, 0.0));
        self.flood.resize(n, 0);
        for xy in 0..self.a as u32 {
            let v = self.held[xy as usize];
            if v != NONE && old > 0 {
                let frame = self.fb[self.cell(xy, old - 1) as usize] >> UP & 1;
                self.grow_column(v, xy, old, frame);
            }
        }
    }

    /// Column cells from layer `from` to the top, linked to the cell below
    /// if it is `v`'s and open above.
    fn grow_column(&mut self, v: u32, xy: u32, from: usize, frame: u8) {
        for l in from..self.cap {
            let c = self.cell(xy, l) as usize;
            self.own[c] = v;
            self.sp[v as usize].cells.insert(c as u32);
            if l > 0 && self.own[c - self.a] == v && self.vm[c - self.a] >> UP & 1 != 0 {
                let below = c - self.a;
                self.vm[below] &= !(1 << UP);
                self.pm[below] |= 1 << UP;
                self.pm[c] |= 1 << DOWN;
                self.fb[c] |= frame << DOWN;
            }
            self.vm[c] |= 1 << UP;
            self.fb[c] = self.fb[c] & !(1 << UP) | frame << UP;
        }
    }

    /// `v`'s column on `xy` from layer `l` on.
    fn stand(&mut self, v: u32, xy: u32, l: usize, frame: u8) {
        self.held[xy as usize] = v;
        self.sp[v as usize].col = Some((xy, l));
        self.grow_column(v, xy, l, frame);
        self.sp[v as usize].top = self.sp[v as usize].top.max(l);
    }

    fn drop_cell(&mut self, c: u32) {
        let v = self.own[c as usize];
        self.own[c as usize] = NONE;
        self.sp[v as usize].cells.remove(&c);
        for f in 0..6 {
            if self.pm[c as usize] >> f & 1 != 0 {
                let n = self.nb(c, f).unwrap() as usize;
                self.pm[n] &= !(1 << (f ^ 1));
                self.fb[n] &= !(1 << (f ^ 1));
            }
        }
        for m in [
            &mut self.pm,
            &mut self.wm,
            &mut self.im,
            &mut self.vm,
            &mut self.fb,
        ] {
            m[c as usize] = 0;
        }
    }

    /// The highest column cell with a link besides the column's own (or its
    /// first cell): the column is loose above it.
    fn column_need(&self, v: u32) -> Option<(u32, usize)> {
        let (xy, base) = self.sp[v as usize].col?;
        let l = (base..self.cap)
            .rev()
            .find(|&l| self.mask(self.cell(xy, l)) & 15 != 0)
            .unwrap_or(base);
        Some((xy, l))
    }

    /// Cut `v`'s column off above layer `l`.
    fn cut_column(&mut self, v: u32, l: usize) {
        let (xy, _) = self.sp[v as usize].col.take().unwrap();
        self.held[xy as usize] = NONE;
        for k in (l + 1..self.cap).rev() {
            self.drop_cell(self.cell(xy, k));
        }
        let c = self.cell(xy, l) as usize;
        self.vm[c] &= !(1 << UP);
        self.fb[c] &= !(1 << UP);
    }

    fn free_slot(&self, xy: u32) -> bool {
        self.b.tiles[xy as usize] == Tile::Slot && self.held[xy as usize] == NONE
    }

    /// May a T be taken from port `p` in step `t`?
    fn port_ok(&self, p: u32, t: usize) -> bool {
        let period = self.b.t_ports[p as usize].period as usize;
        let u = &self.uses[p as usize];
        !u.contains(&t)
            && u.range(..t)
                .next_back()
                .map_or(t > period, |&x| t - x >= period)
            && u.range(t + 1..).next().is_none_or(|&x| x - t >= period)
    }

    /// The first layer `v`'s T can be taken in: after its R10 predecessors
    /// have ended (`None`: one is open).
    fn t_from(&self, v: u32) -> Option<usize> {
        self.d.r10_preds[v as usize].iter().try_fold(0, |m, &s| {
            let s = &self.sp[s as usize];
            s.closed.then(|| m.max(s.end + 1))
        })
    }

    // ------------------------------------------------------------ search

    fn cost(&mut self, c: u32, tmin: usize) -> (u32, f64) {
        let p = self.price[c as usize];
        if p.0 == self.gen {
            return (p.1, p.2);
        }
        let k = self.cost_of(c, tmin);
        self.price[c as usize] = (self.gen, k.0, k.1);
        k
    }

    /// Mark the free cells the goal can be reached from (its own aside),
    /// frames ignored: a small flood from the goal that lets a hopeless
    /// search end at once and keeps the others out of dead ends.
    fn flood(&mut self, goal: Goal, after: usize, tmin: usize, limit: usize) {
        let gen = self.gen;
        let mut todo: Vec<u32> = Vec::new();
        let (lo, hi) = ((tmin * self.a) as u32, (limit * self.a) as u32);
        let add = |s: &mut Self, todo: &mut Vec<u32>, c: u32| {
            if (lo..hi).contains(&c) && s.own[c as usize] == NONE && s.flood[c as usize] != gen {
                s.flood[c as usize] = gen;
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
                        if self.own[c as usize] != NONE {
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

    fn cost_of(&self, c: u32, tmin: usize) -> (u32, f64) {
        let l = self.layer(c);
        let top = self.built - 1;
        let xy = c as usize % self.a;
        let owned = |f: u8| self.nb(c, f).is_some_and(|n| self.own[n as usize] != NONE);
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
        let x: f64 = self.th.iter().zip(f).map(|(a, b)| a * b).sum();
        (
            (l + 1).saturating_sub(self.built) as u32,
            (1.0 + x).max(0.05),
        )
    }

    fn on_path(&self, mut st: u32, c: u32) -> bool {
        loop {
            if st / 6 == c {
                return true;
            }
            st = self.parent[st as usize];
            if st >= SRC {
                return false;
            }
        }
    }

    /// The cheapest route from any cell of `from` to `goal`, using at most
    /// `extra` layers above the built volume; `lead`: the first link is this
    /// wire (the route opens a spider), else a pipe. States of a route are
    /// (cell, axis it came in along, frame of that link).
    fn search(
        &mut self,
        from: &[(u32, Option<bool>)],
        goal: Goal,
        after: usize,
        extra: usize,
    ) -> Option<Route> {
        let limit = (self.built + extra).min(self.cap);
        // The router looks this many layers down.
        let tmin = self.built.saturating_sub(self.window());
        self.gen += 1;
        let gen = self.gen;
        let mut heap: BinaryHeap<Reverse<Item>> = BinaryHeap::new();
        let mut starts: Vec<(u32, u8)> = Vec::new();
        let target = match goal {
            Goal::Wire(u, w) => {
                let f = self.flip(u);
                Some((u, u8::from(self.d.wires[w as usize].2), f))
            }
            _ => None,
        };
        self.flood(goal, after, tmin, limit);
        let over = |s: &Self, l: usize| (l + 1).saturating_sub(s.built) as u32;
        for &(v, lead) in from {
            let flip = self.flip(v);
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
                    let o = self.own[n as usize];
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
                            heap.push(Reverse(Item((over(self, l), 0.0), i, i)));
                        }
                        continue;
                    }
                    starts.push((c, f));
                    if meets {
                        heap.push(Reverse(Item((over(self, l), 0.0), i, i)));
                    }
                    if self.flood[n as usize] != gen {
                        continue;
                    }
                    let key = self.cost(n, tmin);
                    let h = u8::from(lead == Some(true));
                    for x in (0..2).filter(|&x| leg.allows(x)) {
                        self.relax(&mut heap, gen, n, f, x ^ h, key, i);
                    }
                }
            }
        }
        while let Some(Reverse(Item(key, st, par))) = heap.pop() {
            if st >= SRC {
                let start = starts[(st - SRC) as usize];
                let n = self.nb(start.0, start.1).unwrap();
                return Some(Route {
                    key,
                    start,
                    first: 0,
                    cells: Vec::new(),
                    end: Some((start.1, n)),
                    assume: self.assume,
                });
            }
            if self.dist[st as usize] != key || self.parent[st as usize] != par {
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
                        let ok = self.own[n as usize] == u
                            && self.leg(n, f ^ 1, uf).allows(s ^ tc(axis, f / 2) ^ h);
                        return ok.then_some(Some((f, n)));
                    }
                    (self.own[n as usize] == NONE
                        && self.meets(goal, n, after)
                        && !self.on_path(st, n))
                    .then_some(Some((f, n)))
                }),
            };
            if let Some(end) = found {
                let mut cells = Vec::new();
                let (mut x, mut first) = (st, s);
                while x < SRC {
                    cells.push(x / 6);
                    first = (x % 2) as u8;
                    x = self.parent[x as usize];
                }
                cells.reverse();
                return Some(Route {
                    key,
                    start: starts[(x - SRC) as usize],
                    first,
                    cells,
                    end,
                    assume: self.assume,
                });
            }
            for f in 0..6u8 {
                let Some(n) = self.nb(c, f) else { continue };
                // Only free cells inside the window are flooded.
                if self.flood[n as usize] != gen {
                    continue;
                }
                let k = self.cost(n, tmin);
                let key = (key.0.max(k.0), key.1 + k.1);
                let frame = s ^ tc(axis, f / 2);
                let i = (n * 6 + u32::from(f / 2) * 2 + u32::from(frame)) as usize;
                if self.stamp[i] == gen && !less(key, self.dist[i]) || self.on_path(st, n) {
                    continue;
                }
                self.relax(&mut heap, gen, n, f, frame, key, st);
            }
        }
        None
    }

    fn window(&self) -> usize {
        (3 * (self.b.width + self.b.height)).max(16)
    }

    #[allow(clippy::too_many_arguments)]
    fn relax(
        &mut self,
        heap: &mut BinaryHeap<Reverse<Item>>,
        gen: u32,
        c: u32,
        f: u8,
        frame: u8,
        key: (u32, f64),
        par: u32,
    ) {
        let st = c * 6 + u32::from(f / 2) * 2 + u32::from(frame);
        let i = st as usize;
        if self.stamp[i] == gen && !less(key, self.dist[i]) {
            return;
        }
        self.stamp[i] = gen;
        self.dist[i] = key;
        self.parent[i] = par;
        heap.push(Reverse(Item(key, st, par)));
    }

    /// Does free cell `n` give the state `goal` wants?
    fn meets(&self, goal: Goal, n: u32, after: usize) -> bool {
        let (l, xy) = (self.layer(n), n as usize % self.a);
        self.own[n as usize] == NONE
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
            && (self.layer(c) + 1..self.cap).all(|l| self.own[self.cell(xy, l) as usize] == NONE)
            && {
                let mut x = self.parent[st as usize];
                while x < SRC && (x / 6 % self.a as u32 != xy || x / 6 < c) {
                    x = self.parent[x as usize];
                }
                x >= SRC
            }
    }

    // -------------------------------------------------------- operations

    /// Build `r`, its cells `v`'s; `wire`: the wire it makes, at its first
    /// link if it opens `v`.
    fn build(&mut self, v: u32, r: &Route, goal: Goal, lead: Option<u32>) -> Result<(), String> {
        if let Some((root, x)) = r.assume {
            self.pin(root, x)?;
        }
        let node = self.up.len() as u32;
        self.up.push((node, 0));
        let had = |w: u32| u8::from(self.d.wires[w as usize].2);
        let first_h = lead.map_or(0, had);
        // Frames along the route, up to one flip of all (`node`).
        let mut frame = if r.cells.is_empty() {
            // One link between two owned cells, or a cell and a state.
            let (c, f) = r.start;
            let (vf, h) = (self.flip(self.own[c as usize]), first_h);
            let leg = self.leg(c, f, vf);
            match goal {
                Goal::Wire(u, w) => {
                    let uf = self.flip(u);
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
        let owner0 = self.own[c0 as usize];
        self.attach(c0, f0, frame ^ first_h, node)?;
        if lead.is_some() {
            self.unite(v, node, 0)?;
        }
        let bit = |f: u8| 1u8 << f;
        if let Some(w) = lead {
            self.wm[c0 as usize] |= bit(f0);
            self.hpipe(w, owner0, c0, r.cells[0]);
        } else if !r.cells.is_empty() {
            self.pm[c0 as usize] |= bit(f0);
        }
        let mut f = f0;
        for (i, &c) in r.cells.iter().enumerate() {
            self.own[c as usize] = v;
            self.sp[v as usize].cells.insert(c);
            let back = self.stored(v, node, frame);
            self.fb[c as usize] = back << (f ^ 1);
            if i == 0 && lead.is_some() {
                self.wm[c as usize] |= bit(f ^ 1);
            } else {
                self.pm[c as usize] |= bit(f ^ 1);
            }
            let next = match r.cells.get(i + 1) {
                Some(&n) => (0..6u8).find(|&g| self.nb(c, g) == Some(n)),
                None => r.end.map(|e| e.0),
            };
            let Some(g) = next else { continue };
            frame ^= tc(f / 2, g / 2);
            let out = self.stored(v, node, frame);
            self.fb[c as usize] |= out << g;
            if i + 1 < r.cells.len() {
                self.pm[c as usize] |= bit(g);
            }
            f = g;
        }
        let last = r.cells.last().copied().unwrap_or(c0);
        let high = r.cells.iter().copied().max().unwrap_or(c0).max(c0);
        let mut top = self.layer(high);
        match (goal, r.end) {
            (Goal::Wire(u, w), Some((g, n))) => {
                self.attach(n, g ^ 1, frame ^ had(w), node)?;
                self.wm[last as usize] |= bit(g);
                self.wm[n as usize] |= bit(g ^ 1);
                self.hpipe(w, v, last, n);
                let l = self.layer(n);
                self.sp[u as usize].top = self.sp[u as usize].top.max(l);
            }
            (Goal::Column(_), _) => {
                let xy = last % self.a as u32;
                let up = self.stored(v, node, frame ^ tc(f / 2, 2));
                let l = self.layer(last);
                self.stand(v, xy, l, up);
            }
            (_, Some((g, n))) => {
                self.im[last as usize] |= bit(g);
                self.own[n as usize] = STATE;
                let l = self.layer(n);
                let (kind, source) = match goal {
                    Goal::T => {
                        let p = self.port[n as usize % self.a];
                        self.uses[p as usize].insert(l + 1);
                        self.sp[v as usize].t_at = Some(l);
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

    /// Frame `x` of a route (up to `node`'s flip) as stored for spider `v`.
    fn stored(&mut self, v: u32, node: u32, x: u8) -> u8 {
        let ((rv, pv), (rn, pn)) = (self.find(v), self.find(node));
        debug_assert_eq!(rv, rn);
        x ^ pv ^ pn
    }

    /// Record frame `x` (up to `node`'s flip) for a new link of owned cell
    /// `c`, fixing what it fixes.
    fn attach(&mut self, c: u32, f: u8, x: u8, node: u32) -> Result<(), String> {
        let v = self.own[c as usize];
        let flip = self.flip(v);
        match self.leg(c, f, flip) {
            Leg::No => return Err("internal: a link does not fit its cell".into()),
            Leg::Fix(y) => {
                self.pin(node, x ^ y)?;
            }
            Leg::Pin { frame, flip } => {
                self.pin(v, flip)?;
                self.pin(node, x ^ frame)?;
            }
            Leg::Rel(r) => self.unite(v, node, r ^ x)?,
        }
        let s = self.stored(v, node, x);
        self.fb[c as usize] = self.fb[c as usize] & !(1 << f) | s << f;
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

    /// The built volume: up to the highest cell anything needs.
    fn measure(&mut self) {
        self.built = 1 + self
            .sp
            .iter()
            .filter(|s| s.placed)
            .map(|s| s.top)
            .max()
            .unwrap_or(0);
        self.reserve(self.built + SPARE);
    }

    fn log(&mut self, v: u32, what: &str) {
        self.jobs.push(Job {
            spider: v,
            what: what.into(),
            top: self.built as u32,
            cells: self.sp[v as usize].cells.len(),
        });
    }

    /// Open `v`, from a placed neighbour if it has one.
    fn open(&mut self, v: u32) -> Result<(), String> {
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
                let u = self.own[r.start.0 as usize];
                let of_u: Vec<_> = wires.iter().filter(|x| x.0 == u).collect();
                // Two wire types to one neighbour: the frames tell which.
                let flip = self.flip(u);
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
        } else {
            // On its own: the slot free from the earliest layer on.
            let (l, xy) = (0..self.a as u32)
                .filter(|&xy| self.free_slot(xy))
                .map(|xy| {
                    let used = (0..self.cap)
                        .rev()
                        .find(|&l| self.own[self.cell(xy, l) as usize] != NONE);
                    (used.map_or(0, |l| l + 1), xy)
                })
                .min()
                .ok_or("no free slot")?;
            self.stand(v, xy, l, 0);
            self.measure();
        }
        self.log(v, "open");
        Ok(())
    }

    fn task_route(&mut self, t: Task, extra: usize) -> Option<Route> {
        match t {
            Task::Wire(w) => {
                let (a, b, _) = self.d.wires[w as usize];
                let ((ra, _), (rb, _)) = (self.find(a), self.find(b));
                if ra != rb || ra == self.fixed() {
                    return self.search(&[(a, None)], Goal::Wire(b, w), 0, extra);
                }
                // One free flip for both: a route for either value.
                let mut best: Option<Route> = None;
                for x in 0..2 {
                    self.assume = Some((ra, x));
                    let r = self.search(&[(a, None)], Goal::Wire(b, w), 0, extra);
                    if let Some(r) = r {
                        if best.as_ref().is_none_or(|q| less(r.key, q.key)) {
                            best = Some(r);
                        }
                    }
                }
                self.assume = None;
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
                let after = self.sp[v as usize].t_at? + 1;
                self.search(&[(v, None)], Goal::Fix, after, extra)
            }
            Task::Turn(v) => {
                let want = self.output_flag(v);
                let (xy, need) = self.column_need(v)?;
                let c = self.cell(xy, need) as usize;
                let frame = self.fb[c] >> UP & 1;
                let base = self.sp[v as usize].col.unwrap().1;
                self.cut_column(v, need);
                let r = self.search(&[(v, None)], Goal::Column(Some(want)), 0, extra);
                // Only looking: the column stands again.
                self.restore(v, xy, base, need, frame);
                r
            }
        }
    }

    fn restore(&mut self, v: u32, xy: u32, base: usize, need: usize, frame: u8) {
        let c = self.cell(xy, need) as usize;
        self.vm[c] |= 1 << UP;
        self.fb[c] |= frame << UP;
        self.held[xy as usize] = v;
        self.sp[v as usize].col = Some((xy, base));
        self.grow_column(v, xy, need + 1, frame);
    }

    fn output_flag(&self, v: u32) -> u8 {
        u8::from(self.d.outputs.iter().find(|o| o.0 == v).unwrap().1)
    }

    /// The route the proof gives ([`crate::fresh`]): from the column of the
    /// task's spider, in the empty layers above everything built.
    fn proven(&mut self, t: Task) -> Result<Route, String> {
        let (v, mut at) = match t {
            Task::Wire(w) => (self.d.wires[w as usize].0, self.built),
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
            Task::S(v) | Task::Turn(v) => (v, self.built),
            Task::Fix(v) => (v, self.built.max(self.sp[v as usize].t_at.unwrap() + 1)),
        };
        let (xy, need) = self.column_need(v).ok_or("internal: no column")?;
        if matches!(t, Task::Turn(_)) {
            at = at.max(need + 1);
        }
        self.reserve(at + SPARE);
        let live: Vec<bool> = self.b.tiles.iter().map(|&t| t == Tile::Slot).collect();
        // Columns with a free flip take either frame: fix them.
        let frame = |s: &mut Self, v: u32| -> Result<u8, String> {
            if s.flip(v).is_none() {
                s.pin(v, 0)?;
            }
            let (xy, _) = s.sp[v as usize].col.ok_or("internal: no column")?;
            let c = s.cell(xy, at) as usize;
            Ok(s.fb[c] >> UP & 1 ^ s.flip(v).unwrap())
        };
        let from = frame(self, v)?;
        let goal = match t {
            Task::Wire(w) => {
                let (_, u, hadamard) = self.d.wires[w as usize];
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
        };
        let r = fresh::route(self.b, &live, xy as usize, from, goal, SPARE)
            .ok_or("internal: no route through empty layers")?;
        let mut cells: Vec<u32> = r
            .cells
            .iter()
            .map(|&(i, l)| self.cell(i as u32, at + l))
            .collect();
        let end = self.cell(r.meets as u32, at + r.layer);
        let turn = matches!(t, Task::Turn(_));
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

    fn do_task(&mut self, t: Task, r: &Route) -> Result<(), String> {
        let (v, goal, what) = match t {
            Task::Wire(w) => {
                let (a, b, _) = self.d.wires[w as usize];
                (a, Goal::Wire(b, w), "wire")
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
        };
        self.build(v, r, goal, None)?;
        if let Task::Turn(v) = t {
            // Its flip is what the output needs.
            let (xy, l) = self.sp[v as usize].col.unwrap();
            let up = self.fb[self.cell(xy, l) as usize] >> UP & 1;
            self.pin(v, up ^ self.output_flag(v))?;
        }
        self.log(v, what);
        Ok(())
    }

    /// What `v` owes that can be done now.
    fn tasks(&self, v: u32, out: &mut Vec<Task>) {
        let s = &self.sp[v as usize];
        if !s.placed || s.closed || s.settled {
            return;
        }
        for &w in &s.wires {
            // Listed once, by its first end.
            if self.d.wires[w as usize].0 == v && self.sp[self.d.other(w, v) as usize].placed {
                out.push(Task::Wire(w));
            }
        }
        if self.d.needs_t(v) {
            if s.t_at.is_none() {
                if self.t_from(v).is_some() {
                    out.push(Task::T(v));
                }
            } else if !s.fix {
                out.push(Task::Fix(v));
            }
        }
        if self.d.needs_s(v) && !s.s {
            out.push(Task::S(v));
        }
        if self.d.is_output[v as usize] && self.owes_nothing(v) {
            out.push(Task::Turn(v));
        }
    }

    fn owes_nothing(&self, v: u32) -> bool {
        let s = &self.sp[v as usize];
        s.placed
            && s.wires.is_empty()
            && (!self.d.needs_t(v) || s.fix)
            && (!self.d.needs_s(v) || s.s)
    }

    fn closable(&self, v: u32) -> bool {
        !self.sp[v as usize].closed
            && !self.d.is_output[v as usize]
            && self.owes_nothing(v)
            && self.d.r13_preds[v as usize]
                .iter()
                .all(|&s| self.sp[s as usize].closed)
    }

    /// Cut off everything of `v` that no link needs, keeping one block of Z
    /// type and a cell as late as its R13 predecessors' ends.
    fn close(&mut self, v: u32) {
        let floor = self.d.r13_preds[v as usize]
            .iter()
            .map(|&s| self.sp[s as usize].end)
            .max()
            .unwrap_or(0);
        self.reserve(floor + 1);
        let (xy, base) = self.sp[v as usize].col.unwrap();
        self.cut_column(v, self.cap - 1);
        let flip = self.flip(v);
        let mut keep: Vec<u32> = Vec::new();
        loop {
            // Leaves without a link of their own go, again and again.
            let cells: Vec<u32> = self.sp[v as usize].cells.iter().copied().collect();
            let mut left: HashMap<u32, u8> =
                cells.iter().map(|&c| (c, self.pm[c as usize])).collect();
            let held = |s: &Self, c: u32| s.mask(c) & !s.pm[c as usize] != 0 || keep.contains(&c);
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
            let z = left
                .iter()
                .any(|(&c, &m)| self.z_type(c, m | self.mask(c) & !self.pm[c as usize], flip));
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
            let s = &mut self.sp[v as usize];
            s.closed = true;
            s.end = end;
            s.top = end;
            break;
        }
        self.measure();
        self.log(v, "close");
    }

    /// Is a cell with these links a Z-type block? Only a two-legged turn
    /// can be X type; one whose spider's flip is still free may yet be.
    fn z_type(&self, c: u32, m: u8, flip: Option<u8>) -> bool {
        if m.count_ones() != 2 {
            return true;
        }
        let f = m.trailing_zeros() as u8;
        let g = 7 - m.leading_zeros() as u8;
        if f / 2 == g / 2 {
            return true;
        }
        let n = 3 - f / 2 - g / 2;
        flip.is_some_and(|x| self.fb[c as usize] >> f & 1 ^ x == enc(f / 2, n))
    }

    /// Everything that fits the built volume, and every close.
    fn settle(&mut self) -> Result<(), String> {
        loop {
            let mut changed = false;
            for v in 0..self.sp.len() as u32 {
                if self.closable(v) {
                    self.close(v);
                    changed = true;
                    continue;
                }
                let mut tasks = Vec::new();
                self.tasks(v, &mut tasks);
                for t in tasks {
                    if self.o.proof_only || self.tried.get(&task_key(t)) == Some(&self.built) {
                        continue;
                    }
                    if let Some(r) = self.task_route(t, 0) {
                        self.do_task(t, &r)?;
                        changed = true;
                    } else {
                        self.tried.insert(task_key(t), self.built);
                    }
                }
            }
            if !changed {
                return Ok(());
            }
        }
    }

    /// How much the spider of `t` nearest to closing still owes.
    fn left(&self, t: Task) -> usize {
        let owes = |v: u32| {
            let s = &self.sp[v as usize];
            s.wires.len()
                + usize::from(self.d.needs_t(v) && s.t_at.is_none())
                + usize::from(self.d.needs_t(v) && !s.fix)
                + usize::from(self.d.needs_s(v) && !s.s)
        };
        match t {
            Task::Wire(w) => {
                let (a, b, _) = self.d.wires[w as usize];
                owes(a).min(owes(b))
            }
            Task::T(v) | Task::S(v) | Task::Fix(v) | Task::Turn(v) => owes(v),
        }
    }

    /// Nothing fits: of the waiting tasks, the one that needs the fewest
    /// new layers (the best of the first [`LOOKS`] that need just one).
    fn force(&mut self) -> Result<(), String> {
        let mut tasks = Vec::new();
        for v in 0..self.sp.len() as u32 {
            self.tasks(v, &mut tasks);
        }
        // Spiders with the least left to do first: they free their slots.
        tasks.sort_by_key(|&t| self.left(t));
        let mut best: Option<(Route, Task)> = None;
        let mut near = 0;
        for &t in &tasks {
            if self.o.proof_only || near >= LOOKS {
                break;
            }
            // Nothing needing more new layers than the best so far.
            let extra = best.as_ref().map_or(SPARE, |b| b.0.key.0 as usize);
            if let Some(r) = self.task_route(t, extra) {
                near += usize::from(r.key.0 <= 1);
                if best.as_ref().is_none_or(|b| less(r.key, b.0.key)) {
                    best = Some((r, t));
                }
            }
        }
        if let Some((r, t)) = best {
            return self.do_task(t, &r);
        }
        let t = *tasks.first().ok_or(
            "every slot is taken and no open spider can finish: too few slots for this order",
        )?;
        let r = self.proven(t)?;
        self.do_task(t, &r)
    }

    fn run(&mut self, order: &[u32]) -> Result<(), String> {
        let n = self.sp.len();
        let mut seen: Vec<bool> = self.sp.iter().map(|s| s.placed).collect();
        for (v, s) in self.sp.iter_mut().enumerate().filter(|(_, s)| s.placed) {
            s.wires.clone_from(&self.d.spider_wires[v]);
        }
        let rest: Vec<u32> = (0..n as u32).collect();
        for &v in order.iter().chain(&rest) {
            if (v as usize) >= n || std::mem::replace(&mut seen[v as usize], true) {
                continue;
            }
            self.settle()?;
            while !(0..self.a as u32).any(|xy| self.free_slot(xy)) {
                self.force()?;
                self.settle()?;
            }
            self.open(v)?;
            self.over()?;
        }
        loop {
            self.settle()?;
            if self.sp.iter().all(|s| s.closed || s.settled) {
                return Ok(());
            }
            self.force()?;
            self.over()?;
        }
    }

    /// Give up on a pack that cannot count.
    fn over(&self) -> Result<(), String> {
        // A later close may still lower the top.
        let sure = self
            .sp
            .iter()
            .filter(|s| s.closed)
            .map(|s| s.end + 1)
            .max()
            .unwrap_or(0) as u32;
        if self.o.max_steps > 0 && sure > self.o.max_steps {
            return Err(format!("over the limit of {} steps", self.o.max_steps));
        }
        if let Some(b) = &self.o.beat {
            let lim = b.load(std::sync::atomic::Ordering::Relaxed);
            if self.b.volume(sure) > lim {
                return Err(format!("over the volume to beat ({lim})"));
            }
        }
        Ok(())
    }

    /// The finished volume: output columns cut at the last step.
    fn finish(mut self) -> Result<Placed, String> {
        let mut steps = self.built;
        for v in 0..self.sp.len() as u32 {
            if let Some((_, base)) = self.sp[v as usize].col {
                // A column's second cell is straight, so of Z type.
                let flip = self.flip(v);
                let z = self.sp[v as usize]
                    .cells
                    .iter()
                    .any(|&c| self.layer(c) < steps && self.z_type(c, self.mask(c), flip));
                if !z {
                    steps = steps.max(base + 2);
                }
            }
        }
        self.reserve(steps + 1);
        for v in 0..self.sp.len() as u32 {
            if let Some((xy, _)) = self.sp[v as usize].col {
                for l in (steps..self.cap).rev() {
                    self.drop_cell(self.cell(xy, l));
                }
                let c = self.cell(xy, steps - 1) as usize;
                self.vm[c] |= 1 << UP;
                let flag = self.output_flag(v);
                let flip = self.flip(v).unwrap_or(0);
                self.fb[c] = self.fb[c] & !(1 << UP) | (flag ^ flip) << UP;
                self.sp[v as usize].end = steps - 1;
            }
        }
        let mut kinds: HashMap<u32, [u8; 3]> = HashMap::new();
        for v in 0..self.sp.len() as u32 {
            let flip = self.flip(v).unwrap_or(0);
            // Spiders joined by one free flip agree through the root.
            let (_, p) = self.find(v);
            let flip = if self.flip(v).is_some() { flip } else { p };
            for &c in &self.sp[v as usize].cells {
                let m = self.mask(c);
                let f = m.trailing_zeros() as u8;
                let g = 7 - (m | 1).leading_zeros() as u8;
                let ax =
                    u8::from(m & 3 != 0) | u8::from(m & 12 != 0) << 1 | u8::from(m & 48 != 0) << 2;
                let chi = |f: u8| {
                    let x = self.fb[c as usize] >> f & 1 ^ flip;
                    (0..3u8)
                        .find(|&q| q != f / 2 && enc(f / 2, q) == x)
                        .unwrap()
                };
                let (z, k) = match m.count_ones() {
                    0 => (true, 2),
                    2 if f / 2 != g / 2 => {
                        let n = 3 - f / 2 - g / 2;
                        (chi(f) == n, n)
                    }
                    1 | 2 => (true, chi(f)),
                    _ => (true, (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap()),
                };
                let (cz, co) = if z { (b'Z', b'X') } else { (b'X', b'Z') };
                let mut t = [cz; 3];
                t[k as usize] = co;
                kinds.insert(c, t);
            }
        }
        let outputs = self
            .d
            .outputs
            .iter()
            .map(|o| self.sp[o.0 as usize].col.unwrap().0)
            .collect();
        let a = self.a as u32;
        let spiders: Vec<OutSp> = self
            .sp
            .iter()
            .map(|s| OutSp {
                placed: true,
                closed: s.closed,
                cells: s.cells.iter().copied().collect(),
                pipes: s
                    .cells
                    .iter()
                    .flat_map(|&c| {
                        let pm = self.pm[c as usize];
                        [0u8, 2, UP]
                            .into_iter()
                            .filter(move |&f| pm >> f & 1 != 0)
                            .map(move |f| (c, f))
                    })
                    .map(|(c, f)| (c, self.nb(c, f).unwrap()))
                    .collect(),
                end: s.cells.iter().map(|&c| c / a + 1).max().unwrap_or(1),
                ..OutSp::default()
            })
            .collect();
        Ok(Placed {
            order: self.o.order.label(),
            width: self.b.width,
            height: self.b.height,
            steps: steps as u32,
            volume: self.b.volume(steps as u32),
            cells_used: spiders.iter().map(|s| s.cells.len()).sum(),
            splits: 0,
            jobs: self.jobs,
            trace: Vec::new(),
            spiders,
            hpipes: self.hpipes,
            injections: self.injections,
            outputs,
            had: self.d.wires.iter().map(|w| w.2).collect(),
            kinds,
        })
    }
}

fn task_key(t: Task) -> (u8, u32) {
    match t {
        Task::Wire(x) => (0, x),
        Task::T(x) => (1, x),
        Task::S(x) => (2, x),
        Task::Fix(x) => (3, x),
        Task::Turn(x) => (4, x),
    }
}
