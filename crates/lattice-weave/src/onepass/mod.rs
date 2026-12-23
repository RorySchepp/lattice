//! The one-pass packer: it always finishes, and nothing it has built is undone.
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
//! Each is one search (`search.rs`) over the built volume and
//! [`SPARE`] empty layers above it, the layers ranked before the route's length:
//! an empty layer is used only when the built volume has no way through.
//! Operations that fit the built volume go first; when none does, the one
//! that needs the fewest new layers goes, unless a column can **step aside**:
//! move to another free slot, within the built volume, so that one fits.
//!
//! **Why it finishes.** Columns stand on slots and lanes are never held, so
//! the layers above the built volume are the ones [`crate::fresh`] settles:
//! any connection has a route through three of them. Should a search come
//! back empty, that route is taken. A spider opens only when a slot is
//! free; if none is, some open spider can finish what it owes: at most
//! [`crate::guarantee::width`] spiders are still waiting for one not yet
//! placed, and a board has a slot more than that (the new spider stands
//! beside the neighbours it lets close). A spider that finds no slot but can
//! do all it has to at once, its neighbours all placed, needs none: it
//! stands on a lane tile, joins them and closes before anything else is
//! routed. So does one with a neighbour that only waits for their wire, and
//! then it moves on to the slot that neighbour leaves (`start_on_lane`).
//! [`crate::fresh::lane_spots`] settles which lane tiles
//! reach everything, and [`crate::guarantee::slots`] counts the slots an
//! order then needs. Every operation
//! uses up a spider, a wire, a state, a turn or a close (a step aside is followed by
//! one that fits), so the pack ends.
//!
//! **Why every S fix can be decided in time.** Whether a T needs its S
//! depends on measurement results. A route may dip into older layers, and
//! what is joined there counts only once the results of the whole path are
//! known, up to its highest layer (`grid.rs`, `known`). So a fix waits, a
//! step longer than each, for the path of its own T and for every R10
//! predecessor, with all their wires, to be settled (`fix_from`).
//!
//! With free T states ([`Board::free_t`]) the fix takes no room: a patch off
//! the board joins the spider at the T port and waits there for those
//! results, then takes the T state and its S and is measured. The board only
//! sees the join. It comes once every R10 predecessor is settled, so what is
//! left to wait for is the way to the port, within the spider's own steps.
//!
//! **Why the blocks are valid.** Every link has a frame bit (see
//! [`crate::volume`]). A spider with a junction, an input or an output has all
//! its frames fixed; one without is a single chain, free up to one common
//! flip. A union-find with parity over the spiders keeps those flips, so a
//! search knows every frame a link may take and never returns a route that
//! breaks a block rule.
//!
//! **Files.** This one decides what to do next (`settle` what fits, else
//! `force` one task into new layers) and writes the result. `search.rs` finds
//! a route, `route.rs` one for a task, searched or from the proof;
//! `build.rs` changes the volume, `grid.rs` holds its cells and columns, and
//! `frames.rs` the orientations.

mod build;
mod frames;
mod grid;
mod route;
mod search;

use std::collections::{BTreeSet, HashMap};

use crate::board::Board;
use crate::diagram::Diagram;
use crate::fresh;
use crate::volume::{InjKind, Injection, Job, PackOptions, Packed, Region};
use frames::Flips;
use grid::Cell;
use search::{Route, Scratch};

const NONE: u32 = u32::MAX;
/// A cell holding a T or S state in its step.
const STATE: u32 = u32::MAX - 1;
/// Empty layers offered above the built volume (any connection needs at
/// most three, see [`crate::fresh`]).
const SPARE: usize = 10;
/// Tasks that need one new layer (none needs fewer) compared before the
/// cheapest is taken.
const LOOKS: usize = 8;
/// Lane tiles offered to a spider that starts on one.
const SPOTS: usize = 4;
const UP: u8 = 4;
const DOWN: u8 = 5;

/// Something an open spider owes that can be done now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Task {
    Wire(u32),
    T(u32),
    S(u32),
    Fix(u32),
    Turn(u32),
    /// From a lane tile, or another slot, to a free slot.
    Move(u32),
}

/// A spider while packing.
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
    /// The cell results on its region are pushed away from: where its
    /// column first stood.
    root: u32,
    /// The last layer with a result its T's sign depends on.
    t_known: usize,
    /// The last layer with a result that can flip it: of its wires while
    /// open, and of its R13 predecessors too once closed.
    known: usize,
    /// The highest layer that counts as built for it.
    top: usize,
}

#[derive(Clone)]
struct Pack<'a> {
    d: &'a Diagram,
    b: &'a Board,
    o: &'a PackOptions,
    /// Tiles per layer.
    a: usize,
    /// Per tile and face (0..4), the neighbour tile.
    beside: Vec<[u32; 4]>,
    port: Vec<u32>,
    /// Layers of the volume in use, and allocated.
    built: usize,
    cap: usize,
    vol: Vec<Cell>,
    sp: Vec<Sp>,
    flips: Flips,
    /// Which spider's column holds each tile.
    held: Vec<u32>,
    /// The lane tiles a brief spider can stand on, once one was needed.
    spots: Option<Vec<bool>>,
    /// Opening a brief spider: columns go on `spots`, not on slots.
    on_lane: bool,
    /// The slot a column that steps aside leaves: not for it to stand on.
    leaving: u32,
    /// The layers each T port hands a state over in.
    uses: Vec<BTreeSet<usize>>,
    hpipes: Vec<(u32, u32, u32)>,
    injections: Vec<Injection>,
    jobs: Vec<Job>,
    /// Tasks that did not fit the built volume, and its height then.
    tried: HashMap<Task, usize>,
    scratch: Scratch,
}

/// Pack `d` on `b`, placing spiders in the order `order` (inputs first).
pub fn pack(d: &Diagram, b: &Board, order: &[u32], o: &PackOptions) -> Result<Packed, String> {
    let mut p = Pack::new(d, b, o)?;
    p.run(order)?;
    p.finish()
}

impl<'a> Pack<'a> {
    fn new(d: &'a Diagram, b: &'a Board, o: &'a PackOptions) -> Result<Pack<'a>, String> {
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
        let mut p = Pack {
            d,
            b,
            o,
            a,
            beside,
            port,
            built: 1,
            cap: 0,
            vol: Vec::new(),
            sp: vec![Sp::default(); n],
            flips: Flips::new(n),
            held: vec![NONE; a],
            spots: None,
            on_lane: false,
            leaving: NONE,
            uses: vec![BTreeSet::new(); b.t_ports.len()],
            hpipes: Vec::new(),
            injections: Vec::new(),
            jobs: Vec::new(),
            tried: HashMap::new(),
            scratch: Scratch::default(),
        };
        p.reserve(1 + SPARE);
        for (q, &(s, flag)) in d.inputs.iter().enumerate() {
            if p.sp[s as usize].placed {
                return Err(format!("spider {s} has two inputs (not supported)"));
            }
            let xy = b.idx(b.inputs[q]) as u32;
            p.stand(s, xy, 0, u8::from(flag));
            p.sp[s as usize].root = xy;
            p.vol[xy as usize].open |= 1 << DOWN;
            p.vol[xy as usize].frames |= u8::from(flag) << DOWN;
            p.flips.pin(s, 0)?;
            p.sp[s as usize].placed = true;
        }
        Ok(p)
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
            let mut lane = false;
            while !(0..self.a as u32).any(|xy| self.free_slot(xy)) {
                lane = (self.is_brief(v) || self.is_handed(v)) && self.has_spot();
                if lane {
                    break;
                }
                self.force()?;
                self.settle()?;
            }
            if lane {
                self.start_on_lane(v)?;
            } else {
                self.open(v)?;
            }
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

    /// Can `v` do all it has to as soon as it is placed?
    fn is_brief(&self, v: u32) -> bool {
        let d = self.d;
        let wires = &d.spider_wires[v as usize];
        let ended = |s: &u32| self.sp[*s as usize].closed;
        !d.is_output[v as usize]
            && !wires.is_empty()
            && wires
                .iter()
                .all(|&w| self.sp[d.other(w, v) as usize].placed)
            && d.r13_preds[v as usize].iter().all(ended)
            && (!d.needs_t(v) || d.r10_preds[v as usize].iter().all(ended))
    }

    /// Will a neighbour of `v` close, and leave its slot, once they are joined?
    fn is_handed(&self, v: u32) -> bool {
        let d = self.d;
        d.spider_wires[v as usize].iter().any(|&w| {
            let u = d.other(w, v);
            let s = &self.sp[u as usize];
            s.placed
                && !s.closed
                && !d.is_output[u as usize]
                && s.wires.iter().all(|&x| d.other(x, u) == v)
                && (!d.needs_t(u) || s.fix)
                && (!d.needs_s(u) || s.s)
                && d.r13_preds[u as usize]
                    .iter()
                    .all(|&p| self.sp[p as usize].closed)
        })
    }

    /// Has the board a lane tile to start a spider on?
    fn has_spot(&mut self) -> bool {
        if self.spots.is_none() {
            let mut spots = vec![false; self.a];
            for i in fresh::lane_spots(self.b, SPOTS) {
                spots[i] = true;
            }
            self.spots = Some(spots);
        }
        self.spots.as_ref().unwrap().contains(&true)
    }

    /// Open `v` on a lane tile and join its placed neighbours; then do all else
    /// it has to and close it or, if it has to wait for something, move it to
    /// the slot a neighbour leaves.
    fn start_on_lane(&mut self, v: u32) -> Result<(), String> {
        let brief = self.is_brief(v);
        self.on_lane = true;
        let opened = self.open(v);
        self.on_lane = false;
        opened?;
        loop {
            let s = &self.sp[v as usize];
            let placed = |w: &&u32| self.sp[self.d.other(**w, v) as usize].placed;
            let wires = s.wires.iter().filter(placed);
            let mut tasks: Vec<Task> = wires.map(|&w| Task::Wire(w)).collect();
            if brief && self.d.needs_t(v) && s.t_at.is_none() {
                tasks.push(Task::T(v));
            } else if brief && self.d.needs_t(v) && !s.fix {
                tasks.push(Task::Fix(v));
            }
            if brief && self.d.needs_s(v) && !s.s {
                tasks.push(Task::S(v));
            }
            if tasks.is_empty() {
                break;
            }
            let mut best: Option<(Route, Task)> = None;
            for &t in tasks.iter().filter(|_| !self.o.proof_only) {
                let extra = best.as_ref().map_or(SPARE, |b| b.0.key.0 as usize);
                if let Some(r) = self.task_route(t, extra) {
                    if best.as_ref().is_none_or(|b| r.key < b.0.key) {
                        best = Some((r, t));
                    }
                }
            }
            let (r, t) = match best {
                Some(b) => b,
                None => (self.proven(tasks[0])?, tasks[0]),
            };
            self.do_task(t, &r)?;
        }
        if brief {
            self.close(v);
            return Ok(());
        }
        for u in 0..self.sp.len() as u32 {
            if self.closable(u) {
                self.close(u);
            }
        }
        if self.sp[v as usize].closed {
            return Ok(());
        }
        // An output that owes nothing else can arrive turned as it needs.
        if self.d.is_output[v as usize] && self.owes_nothing(v) && !self.o.proof_only {
            if let Some(r) = self.task_route(Task::Turn(v), SPARE) {
                return self.do_task(Task::Turn(v), &r);
            }
        }
        let t = Task::Move(v);
        let r = match self.task_route(t, SPARE) {
            Some(r) if !self.o.proof_only => r,
            _ => self.proven(t)?,
        };
        self.do_task(t, &r)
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
                    if self.o.proof_only || self.tried.get(&t) == Some(&self.built) {
                        continue;
                    }
                    if let Some(r) = self.task_route(t, 0) {
                        self.do_task(t, &r)?;
                        changed = true;
                    } else {
                        self.tried.insert(t, self.built);
                    }
                }
            }
            if !changed {
                return Ok(());
            }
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
                if best.as_ref().is_none_or(|b| r.key < b.0.key) {
                    best = Some((r, t));
                }
            }
        }
        if best.is_some() && self.step_aside(&tasks)? {
            return Ok(());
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

    /// Move one column to another free slot, through the built volume, if one
    /// of `tasks` then fits without a new layer. Tried on a copy, so a move
    /// that helps nothing is never made.
    fn step_aside(&mut self, tasks: &[Task]) -> Result<bool, String> {
        for v in 0..self.sp.len() as u32 {
            let s = &self.sp[v as usize];
            let Some((xy, _)) = s.col.filter(|_| !s.settled) else {
                continue;
            };
            let t = Task::Move(v);
            self.leaving = xy;
            let r = self.task_route(t, 0);
            self.leaving = NONE;
            let Some(r) = r else { continue };
            let mut moved = self.clone();
            moved.do_task(t, &r)?;
            moved.tried.clear();
            if moved.built <= self.built && tasks.iter().any(|&t| moved.task_route(t, 0).is_some())
            {
                *self = moved;
                return Ok(true);
            }
        }
        Ok(false)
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
            Task::T(v) | Task::S(v) | Task::Fix(v) | Task::Turn(v) | Task::Move(v) => owes(v),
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

    /// The first layer `v`'s T can be taken in: after its R10 predecessors
    /// have ended (`None`: one is open).
    fn t_from(&self, v: u32) -> Option<usize> {
        self.d.r10_preds[v as usize].iter().try_fold(0, |m, &s| {
            let s = &self.sp[s as usize];
            let known = if self.b.free_t { s.known } else { 0 };
            s.closed.then(|| m.max(s.end + 1).max(known))
        })
    }

    /// The first layer `v`'s S fix can be decided in: every result that can
    /// flip its T is in by then.
    fn fix_from(&self, v: u32) -> Option<usize> {
        let s = &self.sp[v as usize];
        let own = s.t_known.max(s.t_at?);
        let preds = self.d.r10_preds[v as usize].iter();
        Some(preds.fold(own, |m, &p| m.max(self.sp[p as usize].known)) + 1)
    }

    /// Give up on a pack above the step limit.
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
        Ok(())
    }

    /// The finished volume: output columns cut at the last step.
    fn finish(mut self) -> Result<Packed, String> {
        let mut steps = self.built;
        for v in 0..self.sp.len() as u32 {
            if let Some((_, base)) = self.sp[v as usize].col {
                // A column's second cell is straight, so of Z type.
                let flip = self.flips.of(v);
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
                self.vol[c].open |= 1 << UP;
                let flag = self.output_flag(v);
                let flip = self.flips.find(v).1;
                self.vol[c].frames = self.vol[c].frames & !(1 << UP) | (flag ^ flip) << UP;
                self.sp[v as usize].end = steps - 1;
            }
        }
        let mut kinds: HashMap<u32, [u8; 3]> = HashMap::new();
        for v in 0..self.sp.len() as u32 {
            // Spiders joined by one free flip agree through the root.
            let flip = self.flips.find(v).1;
            for &c in &self.sp[v as usize].cells {
                kinds.insert(c, self.letters(c, flip));
            }
        }
        let outputs = self
            .d
            .outputs
            .iter()
            .map(|o| self.sp[o.0 as usize].col.unwrap().0)
            .collect();
        for i in &mut self.injections {
            let s = &self.sp[i.spider as usize];
            if self.b.free_t && i.kind == InjKind::T {
                i.done = Some(s.t_known.max(s.t_at.unwrap()) as u32 + 1);
            }
        }
        let a = self.a as u32;
        let spiders: Vec<Region> = self
            .sp
            .iter()
            .map(|s| Region {
                cells: s.cells.iter().copied().collect(),
                pipes: s
                    .cells
                    .iter()
                    .flat_map(|&c| {
                        let pm = self.vol[c as usize].pipes;
                        [0u8, 2, UP]
                            .into_iter()
                            .filter(move |&f| pm >> f & 1 != 0)
                            .map(move |f| (c, f))
                    })
                    .map(|(c, f)| (c, self.nb(c, f).unwrap()))
                    .collect(),
                end: s.cells.iter().map(|&c| c / a + 1).max().unwrap_or(1),
            })
            .collect();
        Ok(Packed {
            width: self.b.width,
            height: self.b.height,
            steps: steps as u32,
            volume: self.b.volume(steps as u32),
            cells_used: spiders.iter().map(|s| s.cells.len()).sum(),
            jobs: self.jobs,
            spiders,
            hpipes: self.hpipes,
            injections: self.injections,
            outputs,
            had: self.d.wires.iter().map(|w| w.2).collect(),
            kinds,
        })
    }
}
