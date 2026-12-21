//! Spider-first placement in 3D spacetime: a first version of the compiler
//! described in `docs/spider-packer.md`.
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

/// Is a cell with links `m` (a face mask) a two-legged turn? Only such a
/// block can have its type forced to X by its frame; any other cell (a
/// leaf, a straight, a junction) is a Z-type block.
fn is_turn(m: u8) -> bool {
    m.count_ones() == 2 && axes(m).count_ones() == 2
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
#[derive(Clone, Debug, PartialEq)]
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
    /// A priority list of spiders, first tried first (spiders not in it
    /// come after, by index): the action space for a learned policy.
    Given(std::sync::Arc<[u32]>),
    /// A learned step-by-step policy: before each placement, every waiting
    /// spider is scored from the current state, `Σ wᵢ·fᵢ` over its
    /// [`STEP_FEATURES`], and the lowest score goes first (ties by index).
    Learned(std::sync::Arc<[f64]>),
    /// A step-by-step order with weights per spider, as a graph network
    /// that read the whole diagram sets them: waiting spider `v` scores
    /// `Σ wᵥᵢ·fᵢ + bᵥ` over its [`STEP_FEATURES`], lowest first. With a
    /// temperature, Gumbel noise of that scale is subtracted from every
    /// score, which draws orders from the policy (softmax of `-score / temp`).
    Net(std::sync::Arc<NetOrder>),
}

/// The weights of an [`Order::Net`] order.
#[derive(Clone, Debug, PartialEq)]
pub struct NetOrder {
    /// Per spider, [`STEP_FEATURES`]`.len()` weights then a bias.
    pub weights: Vec<f64>,
    /// Gumbel noise scale (0: the order the scores give).
    pub temp: f64,
    pub seed: u64,
}

/// Weights per spider in an [`NetOrder`]: one per step feature, then a bias.
pub const NET_STRIDE: usize = STEP_FEATURES.len() + 1;

/// One choice of the next spider, recorded with
/// [`PlaceOptions::trace`]: the spiders it was chosen among (the policy's
/// first few that had not failed to place, the chosen one included), their
/// [`STEP_FEATURES`] and which of them was placed.
#[derive(Clone, Debug, PartialEq)]
pub struct TraceStep {
    pub cands: Vec<u32>,
    pub feats: Vec<[f64; 13]>,
    pub chosen: usize,
}

/// Live counts of a long run, read from another thread (a GUI's progress):
/// packs queued and done, and for a board search which stage it is in
/// (0: packing boards with the greedy order, 1: the finalists with every
/// order), how many boards it screened and how many searches have started.
#[derive(Debug, Default)]
pub struct Progress {
    pub queued: std::sync::atomic::AtomicU64,
    pub done: std::sync::atomic::AtomicU64,
    pub stage: std::sync::atomic::AtomicU64,
    pub screened: std::sync::atomic::AtomicU64,
    pub searches: std::sync::atomic::AtomicU64,
}

/// Spiders kept per [`TraceStep`].
pub const TRACE_CANDIDATES: usize = 32;

/// The features of a waiting spider that a [`Order::Learned`] policy
/// weighs, read afresh before each placement:
/// - `col_delta`: live columns added by placing it now (its own, if it
///   will need one, minus the neighbours whose last wire it is), as for
///   the greedy order;
/// - `placed`, `unplaced`: shares of its neighbours already placed or not;
/// - `degree`: its wires, over 8 (at most 1);
/// - `closes`: share of its neighbours that placing it lets close;
/// - `t_ready`, `t_blocked`: it takes a T and every R10 predecessor has
///   ended, or one has not;
/// - `s`: it takes an S state;
/// - `r13_ready`: every R13 predecessor has closed;
/// - `unlocks`: spiders whose T waits on it (R10), over 4 (at most 1);
/// - `index`: its place in the front end's order, over the spider count;
/// - `output`: it carries an output;
/// - `tight_col_delta`: `col_delta` times the share of slots holding live
///   columns, so a policy can care more about columns when they run short.
pub const STEP_FEATURES: [&str; 13] = [
    "col_delta",
    "placed",
    "unplaced",
    "degree",
    "closes",
    "t_ready",
    "t_blocked",
    "s",
    "r13_ready",
    "unlocks",
    "index",
    "output",
    "tight_col_delta",
];

impl Order {
    pub fn label(&self) -> String {
        match self {
            Order::Greedy => "greedy".into(),
            Order::Frontier => "frontier".into(),
            Order::Index => "index".into(),
            Order::Shuffled(s) => format!("shuffled-{s}"),
            Order::Given(_) => "given".into(),
            Order::Learned(_) => "learned".into(),
            Order::Net(n) if n.temp > 0.0 => format!("net-{}", n.seed),
            Order::Net(_) => "net".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlaceOptions {
    pub order: Order,
    /// Give up once more than this many layers are needed (0: no limit),
    /// so a board search can drop boards that cannot win.
    pub max_steps: u32,
    /// Give up once the volume must exceed this shared bound, which other
    /// packs running at the same time may lower (a board search's best so
    /// far). A pack whose volume would tie or beat it is never stopped.
    pub beat: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    /// The router's cell costs (`None`: plain breadth-first search, every
    /// cell alike): one weight per [`ROUTE_FEATURES`] entry (`θ`). `Some`:
    /// a weighted search (Dijkstra), a cell of the built volume costing
    /// `max(0.05, 1 + Σ θᵢ·fᵢ)` with its features `fᵢ` in `0..=1`, and a
    /// spider's retry after the top rises first searching the whole
    /// window, cells in the new layers priced above any path that avoids
    /// them (see [`Vol::cell_cost`]). All zeros prices every built cell at 1.
    pub route_costs: Option<Vec<f64>>,
    /// Record every choice of the next spider ([`Placed::trace`]), for
    /// training a step-by-step policy.
    pub trace: bool,
    /// Counts packs queued and done ([`pack_all`]).
    pub progress: Option<std::sync::Arc<Progress>>,
    /// The pass that always finishes (see [`crate::guarantee`]): spiders
    /// are placed strictly in the [`Order::Given`] list, the next one only
    /// once it fits, waiting (the top rising) while open spiders finish
    /// what needs only time; inputs keep their input tiles; a job that the
    /// built volume cannot hold goes up into fresh layers, as many as it
    /// takes. On a board with more slots than the order's
    /// [`crate::guarantee::Width::slots`], the pack does not get stuck.
    pub safe: bool,
    /// A spider takes its T and S states only once all its wires are made
    /// (its last neighbour joined), so the rest of its life is waiting.
    pub t_last: bool,
}

/// Free slots the safe pass keeps before placing a spider that may
/// leave wires waiting.
const SAFE_RESERVE: usize = 1;

/// The router's default cell costs, `models/route/route-big.json`.
pub const DEFAULT_ROUTE_COSTS: [f64; 7] = [
    1.1114575730439646,
    13.656963275177223,
    -5.2265050845259555,
    2.115016470715648,
    1.2284022944811688,
    11.903612706144933,
    4.06818217321073,
];

/// The cell features the router's learned costs weigh
/// ([`PlaceOptions::route_costs`]), each in `0..=1`:
/// - `height`: height above the oldest layer the search sees, as a share
///   of the window's built layers;
/// - `top_layer`: in the top built layer (where columns start);
/// - `slot`, `port`: the tile's class (else a lane);
/// - `beside_port`: next to a T port tile;
/// - `crowd_plane`: share of the 4 neighbours in its layer that are owned;
/// - `crowd_vertical`: share of the cells above and below that are owned.
pub const ROUTE_FEATURES: [&str; 7] = [
    "height",
    "top_layer",
    "slot",
    "port",
    "beside_port",
    "crowd_plane",
    "crowd_vertical",
];

impl PlaceOptions {
    /// Does the router price cells (Dijkstra) instead of counting them?
    pub fn weighted(&self) -> bool {
        self.route_costs.is_some()
    }
}

impl Default for PlaceOptions {
    fn default() -> Self {
        PlaceOptions {
            order: Order::Greedy,
            max_steps: 0,
            beat: None,
            route_costs: Some(DEFAULT_ROUTE_COSTS.to_vec()),
            trace: false,
            progress: None,
            safe: false,
            t_last: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Dead,
    Slot,
    Lane,
    Port(u32),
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
    /// The T port's index; for an S state or fix, the cell the state is
    /// made in (a free cell beside `cell`, in the same step).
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
    /// The choices of the next spider, with [`PlaceOptions::trace`].
    pub trace: Vec<TraceStep>,
    spiders: Vec<Sp>,
    hpipes: Vec<(u32, u32, u32)>,
    injections: Vec<Injection>,
    /// Hadamard flag per wire.
    had: Vec<bool>,

    /// Block type per cell: letters for its x, y and t boundaries.
    kinds: HashMap<u32, [u8; 3]>,
}

struct Vol<'a> {
    d: &'a Diagram,
    b: &'a Board,
    o: PlaceOptions,
    /// Layers below the top the router searches.
    window: u32,
    /// `c / a` as a multiply and shift (`fdiv`), and per tile the faces
    /// (0..4) with a neighbour tile: the router's hottest arithmetic.
    am: u64,
    edges: Vec<u8>,
    /// Per tile, whether a neighbour tile is a T port (bit 0): T goals
    /// skip every other cell at once.
    near: Vec<u8>,
    /// The tiles with a T port beside them (`near` bit 0).
    port_near: Vec<u32>,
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
    /// Cells an S state is made in (in that step, no spider's).
    sbusy: Vec<bool>,
    jobs: Vec<Job>,
    trace: Vec<TraceStep>,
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
    /// Chain requirements per link `cell * 6 + face`, valid while stamped
    /// with the current `memo_gen`.
    memo: RefCell<Vec<(u32, Req)>>,
    memo_gen: std::cell::Cell<u32>,
    // Search scratch, per state `cell * 9 + axis * 3 + frame`.
    sstamp: Vec<u32>,
    /// Per cell, for the reachability pre-check.
    cstamp: Vec<u32>,
    /// Per cell: stamped with `tgen` when a search's `stop` may accept it.
    tstamp: Vec<u32>,
    tgen: u32,
    spar: Vec<u32>,
    ssrc: Vec<u32>,
    /// Weighted search: cost so far per state (valid while stamped).
    sdist: Vec<f64>,
    /// Layers from this one up are new (raised for the spider being
    /// placed) and priced as a last resort; `NONE`: none are.
    fresh_from: u32,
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

/// What a spider still owes, one bit per obligation ([`Vol::owed`]).
/// Its column closes once it owes nothing; every other question the
/// packer asks of a spider (does it need a column, has it work it can do
/// now, may its last wire let it close) is read off this one record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owed(u16);

impl Owed {
    /// Wires whose other end is placed (routable now), or not yet placed.
    const WIRE_PLACED: u16 = 1;
    const WIRE_UNPLACED: u16 = 2;
    /// Its T, the fix after its T and its S state, not taken.
    const T: u16 = 4;
    const FIX: u16 = 8;
    const S: u16 = 16;
    /// An output spider: it keeps its column (on its output tile) to the end.
    const OUTPUT: u16 = 32;
    /// An R13 predecessor still open; its cells below the closed ones' end.
    const R13: u16 = 64;
    const FLOOR: u16 = 128;
    /// Every cell a two-legged turn (see [`Vol::turns_only`]): it keeps its
    /// column until the column grows a straight cell (one raise: it waits
    /// only on time), so it can never end without a Z-type block.
    const STRAIGHT: u16 = 256;
    /// What a neighbour must not owe for its last wire to let it close.
    const BESIDES_WIRES: u16 = Self::T | Self::FIX | Self::S | Self::OUTPUT | Self::R13;
    /// What a spider placed now still owes after its first job, as far as
    /// the order can tell before routing, so it keeps a column.
    const KEEPS_COLUMN: u16 = Self::WIRE_UNPLACED | Self::T | Self::OUTPUT | Self::R13;

    fn has(self, m: u16) -> bool {
        self.0 & m != 0
    }
    fn nothing(self) -> bool {
        self.0 == 0
    }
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
        // The router searches this many layers below the top.
        let window = (3 * (w + h)).max(16) as u32;
        let near: Vec<u8> = (0..a)
            .map(|xy| {
                let (x, y) = (xy % w, xy / w);
                let mut m = 0u8;
                for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    if let Class::Port(_) = cls[ny as usize * w + nx as usize] {
                        m |= 1;
                    }
                }
                m
            })
            .collect();
        let mut v = Vol {
            d,
            b,
            o: o.clone(),
            window,
            am: fdiv_magic(a as u32),
            port_near: (0..a as u32)
                .filter(|&xy| near[xy as usize] & 1 != 0)
                .collect(),
            near,
            edges: (0..a)
                .map(|xy| {
                    let (x, y) = (xy % w, xy / w);
                    u8::from(x + 1 < w)
                        | u8::from(x > 0) << 1
                        | u8::from(y + 1 < h) << 2
                        | u8::from(y > 0) << 3
                })
                .collect(),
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
            sbusy: Vec::new(),
            jobs: Vec::new(),
            trace: Vec::new(),
            splits: 0,
            slots: 0,
            pm: Vec::new(),
            wm: Vec::new(),
            wh: Vec::new(),
            im: Vec::new(),
            journal: Vec::new(),
            in_flag: vec![FREE; a],
            out_flag: vec![FREE; n],
            lane_ok: Vec::new(),
            memo: RefCell::new(Vec::new()),
            memo_gen: std::cell::Cell::new(1),
            sstamp: Vec::new(),
            cstamp: Vec::new(),
            tstamp: Vec::new(),
            tgen: 0,
            spar: Vec::new(),
            ssrc: Vec::new(),
            sdist: Vec::new(),
            fresh_from: NONE,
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
    fn t_of(&self, c: u32) -> u32 {
        fdiv(c, self.am) + 1
    }
    /// Is cell `c` in a layer below `t` (`t_of(c) < t`, without the division)?
    fn below(&self, c: u32, t: u32) -> bool {
        c < t.saturating_sub(1) * self.a as u32
    }
    fn xy_of(&self, c: u32) -> u32 {
        c - fdiv(c, self.am) * self.a as u32
    }

    /// Add a layer; every live column grows into it.
    fn raise(&mut self) {
        self.top += 1;
        self.owner.extend(std::iter::repeat_n(NONE, self.a));
        self.sbusy.extend(std::iter::repeat_n(false, self.a));
        for m in [&mut self.pm, &mut self.wm, &mut self.wh, &mut self.im] {
            m.extend(std::iter::repeat_n(0, self.a));
        }
        self.sstamp.extend(std::iter::repeat_n(0, 9 * self.a));
        self.cstamp.extend(std::iter::repeat_n(0, self.a));
        self.tstamp.extend(std::iter::repeat_n(0, self.a));
        self.spar.extend(std::iter::repeat_n(NONE, 9 * self.a));
        self.ssrc.extend(std::iter::repeat_n(NONE, 9 * self.a));
        self.sdist.extend(std::iter::repeat_n(0.0, 9 * self.a));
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
        if o != NONE || self.sbusy[c as usize] {
            return false;
        }
        let xy = self.xy_of(c) as usize;
        match self.cls[xy] {
            Class::Slot | Class::Lane => self.res[xy] == NONE || self.res[xy] == v,
            // A T port tile is a lane, except in a layer it gives a state in.
            Class::Port(p) => !self.port_uses[p as usize].contains_key(&self.t_of(c)),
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
        // The safe pass keeps every lane free for paths: its board has a
        // slot for every column it needs.
        if self.o.safe {
            return;
        }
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
        let is_lane = |s: &Self, i: usize| matches!(s.cls[i], Class::Lane | Class::Port(_));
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
        // The factory holds at most one state; it starts empty and is full
        // `period` steps after it was last emptied. So its uses are valid
        // exactly when the first comes after step `period` and each next
        // one `period` steps or more after the one before; the existing
        // uses are valid, so only `t`'s neighbours need checking.
        let period = self.b.t_ports[p as usize].period;
        let uses = &self.port_uses[p as usize];
        if uses.contains_key(&t) {
            return false;
        }
        let before = uses
            .range(..t)
            .next_back()
            .map_or(t > period, |(&u, _)| t - u >= period);
        before
            && uses
                .range(t + 1..)
                .next()
                .is_none_or(|(&u, _)| u - t >= period)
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
        let near = self.near[self.xy_of(c) as usize];
        match g {
            Goal::T if near & 1 == 0 => return (out, 0),
            _ => {}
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
                // An S state is made in a free lane cell beside the
                // spider, in the step it is taken.
                Goal::S | Goal::Fix => {
                    let xy = self.xy_of(n) as usize;
                    (self.owner[n as usize] == NONE
                        && !self.sbusy[n as usize]
                        && self.cls[xy] == Class::Lane)
                        .then_some(n)
                }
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
        let q = fdiv(c, self.am);
        let xy = (c - q * a) as usize;
        let w = self.w as u32;
        match f {
            0 => (self.edges[xy] & 1 != 0).then(|| c + 1),
            1 => (self.edges[xy] & 2 != 0).then(|| c - 1),
            2 => (self.edges[xy] & 4 != 0).then(|| c + w),
            3 => (self.edges[xy] & 8 != 0).then(|| c - w),
            4 => (q + 1 < self.top).then(|| c + a),
            _ => (q > 0).then(|| c - a),
        }
    }

    /// The face of `c` towards the adjacent cell `n`.
    fn face_to(&self, c: u32, n: u32) -> u8 {
        // Adjacent cells: one layer apart, or one tile apart in a layer
        // (boards are at least 2 wide, so +-1 is along x).
        let (tc_, tn) = (fdiv(c, self.am), fdiv(n, self.am));
        if tn != tc_ {
            return if tn > tc_ { UP } else { DOWN };
        }
        if n == c + 1 || n + 1 == c {
            u8::from(n < c)
        } else {
            2 + u8::from(n < c)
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
        (self.sp[o as usize].col == Some(self.xy_of(c))).then(|| self.out_flag[o as usize])
    }

    /// The -t link of an input cell: its Hadamard flag.
    fn input_pin(&self, c: u32) -> Option<u8> {
        if self.t_of(c) != 1 || self.owner[c as usize] == NONE {
            return None;
        }
        let f = self.in_flag[self.xy_of(c) as usize];
        (f != FREE).then_some(f)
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
    ///
    /// `targets`, when given, holds every cell `stop` may accept (and maybe
    /// more); `stop` is then asked only about those.
    fn search(
        &mut self,
        v: u32,
        seeds: &[(u32, u8, u8)],
        tmin: u32,
        targets: Option<&[u32]>,
        mut stop: impl FnMut(&Self, u32, u8, u8) -> bool,
    ) -> Option<u32> {
        self.fresh();
        if !self.reachable(v, seeds, tmin, targets, &mut stop) {
            return None;
        }
        self.tgen += 1;
        let tg = self.tgen;
        if let Some(ts) = targets {
            for &c in ts {
                self.tstamp[c as usize] = tg;
            }
        }
        let all = targets.is_none();
        let mut stop = |s: &Self, c: u32, inf: u8, fr: u8| {
            (all || s.tstamp[c as usize] == tg) && stop(s, c, inf, fr)
        };
        if self.o.weighted() {
            return self.search_weighted(v, seeds, tmin, stop);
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
                    if self.below(n, tmin) || !self.free(v, n) {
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
                if self.below(n, tmin) || !self.free(v, n) {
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

    /// The router's price for claiming cell `c` in a search over layers
    /// `tmin..=top` with height weight `w`.
    ///
    /// A cell of the built volume costs `max(0.05, 1 + Σ θᵢ·fᵢ)` over its
    /// [`ROUTE_FEATURES`] `fᵢ`. A cell in a new
    /// layer (`t ≥ fresh_from`) costs `fresh`: one more than the most any
    /// path through built cells alone can cost (every built cell of the
    /// window at the highest built price), so the search takes a path with
    /// fewer new cells over any path with more, whatever its length, and
    /// uses new layers only where the built volume has no way through.
    fn cell_cost(&self, th: &[f64; 7], c: u32, tmin: u32, fresh: f64) -> f64 {
        let t = self.t_of(c);
        if t >= self.fresh_from {
            fresh
        } else {
            let f = self.route_features(c, tmin);
            let x: f64 = th.iter().zip(f).map(|(a, b)| a * b).sum();
            (1.0 + x).max(MIN_COST)
        }
    }

    /// The top layer of the built volume (below the new layers, if any).
    fn built_top(&self) -> u32 {
        if self.fresh_from == NONE {
            self.top
        } else {
            (self.fresh_from - 1).min(self.top)
        }
    }

    /// [`ROUTE_FEATURES`] of cell `c` for a search over `tmin..`.
    fn route_features(&self, c: u32, tmin: u32) -> [f64; 7] {
        let t = self.t_of(c);
        let bt = self.built_top();
        let xy = self.xy_of(c) as usize;
        let owned = |n: Option<u32>| n.is_some_and(|n| self.owner[n as usize] != NONE);
        let plane = (0..4u8).filter(|&f| owned(self.nb(c, f))).count();
        let vert = (4..6u8).filter(|&f| owned(self.nb(c, f))).count();
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        [
            f64::from(t.saturating_sub(tmin)) / f64::from(bt.saturating_sub(tmin).max(1)),
            b(t == bt),
            b(self.cls[xy] == Class::Slot),
            b(matches!(self.cls[xy], Class::Port(_))),
            b(self.near[xy] & 1 != 0),
            plane as f64 / 4.0,
            vert as f64 / 2.0,
        ]
    }

    /// The price of one new-layer cell (see [`Self::cell_cost`]).
    fn fresh_cost(&self, th: &[f64; 7], tmin: u32) -> f64 {
        if self.fresh_from == NONE {
            return 0.0;
        }
        let built_top = self.built_top();
        if built_top < tmin {
            return 1.0;
        }
        let cells = f64::from(built_top - tmin + 1) * self.a as f64;
        // Features are at most 1: only positive weights can add.
        let max_cost = (1.0 + th.iter().map(|x| x.max(0.0)).sum::<f64>()).max(MIN_COST);
        cells * max_cost + 1.0
    }

    /// [`Self::search`] with cell costs ([`Self::cell_cost`]): Dijkstra
    /// over the same states, the cheapest accepted state first (ties: the
    /// state reached first, so the result is deterministic).
    fn search_weighted(
        &mut self,
        v: u32,
        seeds: &[(u32, u8, u8)],
        tmin: u32,
        mut stop: impl FnMut(&Self, u32, u8, u8) -> bool,
    ) -> Option<u32> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        self.gen += 1;
        let gen = self.gen;
        let mut th = [0.0; ROUTE_FEATURES.len()];
        if let Some(c) = &self.o.route_costs {
            th.copy_from_slice(c);
        }
        let th = &th;
        let fresh = self.fresh_cost(th, tmin);
        // Costs are finite and non-negative, so their bits order like them.
        let mut q: BinaryHeap<(Reverse<u64>, Reverse<u64>, u32)> = BinaryHeap::new();
        let mut seq = 0u64;
        let mut relax =
            |s: &mut Self,
             st: u32,
             par: u32,
             src: u32,
             dist: f64,
             q: &mut BinaryHeap<(Reverse<u64>, Reverse<u64>, u32)>| {
                let i = st as usize;
                if s.sstamp[i] != gen || dist < s.sdist[i] {
                    s.sstamp[i] = gen;
                    s.sdist[i] = dist;
                    s.spar[i] = par;
                    s.ssrc[i] = src;
                    seq += 1;
                    q.push((Reverse(dist.to_bits()), Reverse(seq), st));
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
                    if self.below(n, tmin) || !self.free(v, n) {
                        continue;
                    }
                    if let Some(s) = self.add_leg(c, f) {
                        let d = self.cell_cost(th, n, tmin, fresh);
                        let st = n * 9 + u32::from(f / 2) * 3 + u32::from(s);
                        relax(self, st, NONE, c, d, &mut q);
                    }
                }
            }
        } else {
            for &(c, f, s) in seeds {
                let d = self.cell_cost(th, c, tmin, fresh);
                let st = c * 9 + u32::from(f / 2) * 3 + u32::from(s);
                relax(self, st, NONE, SEED + u32::from(f), d, &mut q);
            }
        }
        while let Some((Reverse(bits), _, st)) = q.pop() {
            let dist = f64::from_bits(bits);
            if dist > self.sdist[st as usize] {
                continue; // a stale entry: the state was reached cheaper
            }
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
                if self.below(n, tmin) || !self.free(v, n) {
                    continue;
                }
                let s2 = flip(s, tc(a_in, f / 2));
                let d = dist + self.cell_cost(th, n, tmin, fresh);
                let st2 = n * 9 + u32::from(f / 2) * 3 + u32::from(s2);
                relax(self, st2, st, NONE, d, &mut q);
            }
        }
        None
    }

    /// Cheap necessary condition for [`Self::search`]: is a cell that
    /// `stop` could accept (frames ignored) reachable at all?
    ///
    /// `targets`, when given, holds every cell `stop` could accept (and
    /// maybe more): when none of them is a free cell of the window that
    /// `stop` accepts, nothing is reachable, and the flood is skipped.
    fn reachable(
        &mut self,
        v: u32,
        seeds: &[(u32, u8, u8)],
        tmin: u32,
        targets: Option<&[u32]>,
        stop: &mut impl FnMut(&Self, u32, u8, u8) -> bool,
    ) -> bool {
        if let Some(ts) = targets {
            let any = ts
                .iter()
                .any(|&c| self.t_of(c) >= tmin && self.free(v, c) && stop(self, c, 6, FREE));
            if !any {
                return false;
            }
        }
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
                        if !self.below(n, tmin) && self.free(v, n) && self.cstamp[n as usize] != gen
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
                    if !self.below(n, tmin) && self.free(v, n) && self.cstamp[n as usize] != gen {
                        self.cstamp[n as usize] = gen;
                        q.push_back(n);
                    }
                }
            }
        }
        false
    }

    /// Push every cell of layers `tmin..=top` where goal `g` (step bound
    /// `lb`) could be met by a new path cell: beside a T port from step
    /// `lb` on, or beside the wire's other spider. `false` (nothing pushed
    /// that counts) for goals met beside a lane, which are everywhere.
    fn goal_cells(&self, v: u32, g: Goal, lb: u32, tmin: u32, out: &mut Vec<u32>) -> bool {
        match g {
            Goal::T => {
                for t in lb.max(tmin)..=self.top {
                    out.extend(self.port_near.iter().map(|&xy| self.cell(xy, t)));
                }
                true
            }
            Goal::Wire(wi) => {
                let u = self.d.other(wi, v);
                for &o in &self.sp[u as usize].cells {
                    if self.t_of(o) >= tmin {
                        out.extend((0..4u8).filter_map(|f| self.nb(o, f)));
                    }
                }
                true
            }
            Goal::S | Goal::Fix => false,
        }
    }

    /// The cells of the top layer (where a column may start).
    fn top_cells(&self, out: &mut Vec<u32>) {
        let top = self.top;
        out.extend((0..self.a as u32).map(|xy| self.cell(xy, top)));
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
            if !port {
                self.sbusy[i as usize] = false;
                continue;
            }
            let map = &mut self.port_uses[i as usize];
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

    /// What `v` still owes ([`Owed`]).
    fn owed(&self, v: u32) -> Owed {
        let (sp, d) = (&self.sp[v as usize], self.d);
        let bit = |on: bool, m: u16| if on { m } else { 0 };
        let mut o = bit(d.needs_t(v) && sp.t_done.is_none(), Owed::T)
            | bit(
                d.needs_t(v) && sp.t_done.is_some() && !sp.fix_done,
                Owed::FIX,
            )
            | bit(d.needs_s(v) && !sp.s_done, Owed::S)
            | bit(self.out_tile[v as usize].is_some(), Owed::OUTPUT)
            | bit(
                d.r13_preds[v as usize]
                    .iter()
                    .any(|&s| !self.sp[s as usize].closed),
                Owed::R13,
            )
            | bit(self.max_t(v) < self.r13_floor(v), Owed::FLOOR)
            | bit(!sp.cells.is_empty() && self.turns_only(v), Owed::STRAIGHT);
        for &wi in &sp.pending {
            let placed = self.sp[d.other(wi, v) as usize].placed;
            o |= bit(placed, Owed::WIRE_PLACED) | bit(!placed, Owed::WIRE_UNPLACED);
        }
        Owed(o)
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
        let keeps_tile = self.o.safe && col_before.is_some_and(|xy| self.res[xy as usize] == v);
        if self.out_flag[v as usize] == FREE && !keeps_tile && (elsewhere || reroute) {
            self.sp[v as usize].col = None;
            if reroute && col_before.is_some() {
                let floor = self.r13_floor(v).max(tmin);
                self.prune_to(v, floor);
            }
        }
        let mut goals: Vec<Goal> = self.ready_wires(v).into_iter().map(Goal::Wire).collect();
        let wired = self.phases_now(v);
        let t_lb = if wired && d.needs_t(v) && self.sp[v as usize].t_done.is_none() {
            self.t_bound(v)
        } else {
            None
        };
        if t_lb.is_some() {
            goals.push(Goal::T);
        }
        if wired && d.needs_s(v) && !self.sp[v as usize].s_done {
            goals.push(Goal::S);
        }
        let mut fix_lb = 0;
        if let Some(tt) = self.sp[v as usize].t_done {
            if !self.sp[v as usize].fix_done {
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
            let need_col = self.owed(v).has(Owed::BESIDES_WIRES | Owed::WIRE_UNPLACED);
            self.fresh();
            for g in goals.clone() {
                let lb = lb_of(g, fix_lb);
                let mut seeds: Vec<(u32, u8, u8)> = Vec::new();
                // Only cells beside the goal can meet it: list those when the
                // goal allows, in cell order (layer, then tile) like the scan.
                let mut cand = Vec::new();
                if self.goal_cells(v, g, lb, tmin, &mut cand) {
                    cand.sort_unstable();
                    cand.dedup();
                } else {
                    cand.extend(self.cell(0, tmin)..self.cell(0, self.top + 1));
                }
                for c in cand {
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
                if seeds.is_empty() {
                    continue;
                }
                // Nearest pair: from this goal's cells to any other goal (or a column).
                let others: Vec<Goal> = goals.iter().copied().filter(|&x| x != g).collect();
                let mut ts = Vec::new();
                let all = others
                    .iter()
                    .all(|&o| self.goal_cells(v, o, lb_of(o, fix_lb), tmin, &mut ts));
                if need_col {
                    self.top_cells(&mut ts);
                }
                let hit = self.search(v, &seeds, tmin, all.then_some(&ts[..]), |s, c, inf, fr| {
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
            // Record goals the tree already meets. S states (and fixes) come
            // last: one takes a free cell beside the tree, which could be the
            // tree's only way on to its other goals.
            self.fresh();
            let state = |g: &Goal| matches!(g, Goal::S | Goal::Fix);
            let defer = goals.iter().any(|g| !state(g));
            let mut met = None;
            'scan: for (gi, &g) in goals.iter().enumerate() {
                if defer && state(&g) {
                    continue;
                }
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
                if g == Goal::T {
                    goals.push(Goal::Fix);
                    fix_lb = self.t_of(c) + 1;
                }
                continue;
            }
            if goals.is_empty() {
                break;
            }
            let gs: Vec<Goal> = goals
                .iter()
                .copied()
                .filter(|g| !(defer && state(g)))
                .collect();
            let mut ts = Vec::new();
            let all = gs
                .iter()
                .all(|&o| self.goal_cells(v, o, lb_of(o, fix_lb), tmin, &mut ts));
            let hit = self.search(v, &[], tmin, all.then_some(&ts[..]), |s, c, inf, fr| {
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
        if !self.owed(v).nothing() {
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
                            let mut ts = Vec::new();
                            self.top_cells(&mut ts);
                            let hit = self.search(v, &[], tmin, Some(&ts[..]), |s, c, inf, fr| {
                                s.col_new(v, c, inf, fr)
                            });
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
        if bad {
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
                self.sbusy[p as usize] = true;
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
    /// keeping the region at least `floor` high, and never the last cell
    /// that is not a two-legged turn (see [`is_turn`]).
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
        // Legs as they will be once the gone cells are, and how many cells
        // are not turns.
        let mut legs: HashMap<u32, u8> = sp.cells.iter().map(|&c| (c, self.kept_legs(c))).collect();
        let mut straight = legs.values().filter(|&&m| !is_turn(m)).count();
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
            // Its neighbour loses the leg towards it.
            let n_legs = live
                .first()
                .map(|&n| (n, legs[&n] & !(1 << self.face_to(n, c))));
            let nt = |m: u8| usize::from(!is_turn(m));
            let after =
                n_legs.map_or(straight, |(n, m)| straight + nt(m) - nt(legs[&n])) - nt(legs[&c]);
            if after == 0 {
                continue;
            }
            straight = after;
            if let Some((n, m)) = n_legs {
                legs.insert(n, m);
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

    /// Placed, open and owing nothing.
    fn closable(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        sp.placed && !sp.closed && self.owed(v).nothing()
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
        self.top.saturating_sub(self.window).max(1)
    }

    /// May `v` take its T and S states now ([`PlaceOptions::t_last`])?
    fn phases_now(&self, v: u32) -> bool {
        !self.o.t_last || self.sp[v as usize].pending.is_empty()
    }

    /// Does `v` have work it could try now (a wire, a phase it may take,
    /// a column to move)?
    fn has_ready(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        if !sp.placed || sp.closed {
            return false;
        }
        let o = self.owed(v);
        o.has(Owed::WIRE_PLACED | Owed::FIX)
            || (self.phases_now(v)
                && (o.has(Owed::S) || (o.has(Owed::T) && self.t_bound(v).is_some())))
            || sp.col.is_some_and(|xy| !self.column_ok(v, xy))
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
    /// The safe pass, short of slots: make the waiting wires of the open
    /// spider closest to closing (fewest wires left).
    fn finish_some_wires(&mut self) -> bool {
        let mut ready: Vec<u32> = (0..self.sp.len() as u32)
            .filter(|&v| self.sp[v as usize].placed && self.owed(v).has(Owed::WIRE_PLACED))
            .collect();
        ready.sort_by_key(|&v| (self.sp[v as usize].pending.len(), v));
        ready.into_iter().any(|v| self.finish_wires(v))
    }

    /// Slots free at the top (no column, not reserved).
    fn free_slots(&self) -> usize {
        (0..self.a as u32)
            .filter(|&xy| {
                self.cls[xy as usize] == Class::Slot
                    && self.res[xy as usize] == NONE
                    && self.owner[self.cell(xy, self.top) as usize] == NONE
            })
            .count()
    }

    /// The safe pass's escape route: make every wire from `v` to a placed
    /// neighbour now, in fresh layers above the top where the built volume
    /// cannot hold it (the lanes of an empty layer join every column top).
    /// Returns whether it made any.
    fn finish_wires(&mut self, v: u32) -> bool {
        let mut made = false;
        let mut extra = 0u32;
        while self.owed(v).has(Owed::WIRE_PLACED) && extra < 64 {
            if let Ok(n) = self.grow_in(v, self.tmin(), false) {
                if n > 0 {
                    made = true;
                    continue;
                }
            }
            extra += 1;
            self.raise();
            let tmin = (self.top + 1).saturating_sub(extra.min(6)).max(1);
            let reroute = extra > 1 && self.free_slots() > 0;
            let r = self.grow_in(v, tmin, reroute);
            if std::env::var_os("LW_DEBUG").is_some() && extra < 4 {
                let ws: Vec<(u32, Option<u32>, bool)> = self
                    .ready_wires(v)
                    .iter()
                    .map(|&wi| {
                        let u = self.d.other(wi, v);
                        (u, self.sp[u as usize].col, self.d.wires[wi as usize].2)
                    })
                    .collect();
                if extra == 3 {
                    if let Some(&(u, _, _)) = ws.first() {
                        let geo = self
                            .search(v, &[], tmin, None, |s, c, _inf, _fr| {
                                (0..4u8).any(|f| s.nb(c, f).is_some_and(|n| s.owner[n as usize] == u))
                            })
                            .is_some();
                        let wi = self.ready_wires(v)[0];
                        let frame = self
                            .search(v, &[], tmin, None, |s, c, inf, fr| {
                                let (ps, k) = s.partners(v, c, Goal::Wire(wi), 1);
                                ps[..k].iter().any(|&(f, p)| s.meet_new(inf, fr, f, Goal::Wire(wi), p))
                            })
                            .is_some();
                        let ucells: Vec<u32> = self.sp[u as usize].cells.iter().copied().filter(|&c| self.t_of(c) >= tmin).collect();
                        let legs: Vec<(u32, u8)> = ucells.iter().map(|&c| (self.t_of(c), self.legmask(c))).collect();
                        let around = |s: &Self, x: u32| -> Vec<(String, u32)> {
                            let c = s.cell(x, s.top);
                            (0..4u8)
                                .filter_map(|f| s.nb(c, f))
                                .map(|n| (format!("{:?}", s.cls[s.xy_of(n) as usize]), s.owner[n as usize]))
                                .collect()
                        };
                        let (ux, vx) = (self.sp[u as usize].col.unwrap_or(0), self.sp[v as usize].col.unwrap_or(0));
                        eprintln!("    diag u {u}: reach ignoring frames {geo}, with frames {frame}, u cells {legs:?} top {}; u tile {:?} res {} around {:?}; v tile {:?} res {} around {:?}", self.top,
                            self.cls[ux as usize], self.res[ux as usize], around(self, ux), self.cls[vx as usize], self.res[vx as usize], around(self, vx));
                    }
                }
                eprintln!(
                    "  finish {v} try {extra}: {:?} col {:?} cells {} waiting {ws:?}",
                    r.as_ref().map_err(|e| format!("{e:?}")),
                    self.sp[v as usize].col,
                    self.sp[v as usize].cells.len()
                );
            }
            if let Ok(n) = r {
                made |= n > 0;
            }
            // From the other end: a neighbour may reach v where v cannot
            // reach it (its column's frame decides which sides it joins on).
            if self.owed(v).has(Owed::WIRE_PLACED) && extra > 1 {
                let others: Vec<u32> = self
                    .ready_wires(v)
                    .iter()
                    .map(|&wi| self.d.other(wi, v))
                    .collect();
                for u in others {
                    let reroute = self.free_slots() > 0;
                    if let Ok(n) = self.grow_in(u, tmin, reroute) {
                        made |= n > 0;
                    }
                }
            }
        }
        if made && self.closable(v) {
            self.close(v);
            self.log(v, "close");
        }
        made
    }

    fn place(&mut self, v: u32, force: bool) -> Result<usize, Fail> {
        let first = self.grow(v, self.tmin());
        let mut res = match first {
            Ok(k) if k > 0 || !force => Ok(k),
            Err(Fail::NoRoom) => return Err(Fail::NoRoom),
            _ => Err(Fail::NoColumn),
        };
        let mut tries = 0;
        let frontier = self.top;
        while res.is_err() && tries < 3 {
            tries += 1;
            self.raise();
            // Weighted router: the whole window, the new layers priced as a
            // last resort, so only what the built volume cannot hold goes
            // up; failing that, the plain retry below.
            if self.o.weighted() {
                self.fresh_from = frontier + 1;
                let r = self.grow_in(v, self.tmin(), tries > 1);
                self.fresh_from = NONE;
                match r {
                    Ok(k) if k > 0 || !force => {
                        res = Ok(k);
                        break;
                    }
                    Err(Fail::NoRoom) => return Err(Fail::NoRoom),
                    // Failed (undone by grow_in), or a forced job that did
                    // nothing: the plain retry, as before.
                    _ => {}
                }
            }
            // One fresh layer cannot change a frame (turns inside a layer
            // keep it); from the second try on, route in two or three.
            let tmin = (self.top + 1).saturating_sub(tries).max(1);
            res = match self.grow_in(v, tmin, tries > 1) {
                Ok(k) if k > 0 || !force => Ok(k),
                Err(Fail::NoRoom) => return Err(Fail::NoRoom),
                _ => Err(Fail::NoColumn),
            };
        }
        let k = res?;
        self.sp[v as usize].placed = true;
        if self.o.safe && self.free_slots() <= SAFE_RESERVE {
            self.finish_wires(v);
        }
        if self.owed(v).has(Owed::WIRE_PLACED) {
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
        match &self.o.order {
            Order::Index => {}
            Order::Given(list) => {
                let mut rank = vec![u32::MAX; self.sp.len()];
                for (i, &v) in list.iter().enumerate() {
                    if let Some(r) = rank.get_mut(v as usize) {
                        *r = (*r).min(i as u32);
                    }
                }
                c.sort_by_key(|&v| (rank[v as usize], v));
            }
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
            Order::Learned(w) => {
                let live = self.sp.iter().filter(|s| s.col.is_some()).count();
                let tight = live as f64 / self.slots.max(1) as f64;
                let mut key: Vec<(f64, u32)> = c
                    .iter()
                    .map(|&v| {
                        let f = self.step_features(v, tight);
                        (w.iter().zip(f).map(|(a, b)| a * b).sum(), v)
                    })
                    .collect();
                key.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                c = key.into_iter().map(|k| k.1).collect();
            }
            Order::Net(n) => {
                let live = self.sp.iter().filter(|s| s.col.is_some()).count();
                let tight = live as f64 / self.slots.max(1) as f64;
                let mut key: Vec<(f64, u32)> = c
                    .iter()
                    .map(|&v| {
                        let f = self.step_features(v, tight);
                        let w = n
                            .weights
                            .get(v as usize * NET_STRIDE..(v as usize + 1) * NET_STRIDE);
                        let mut s = w.map_or(0.0, |w| {
                            w[..13].iter().zip(f).map(|(a, b)| a * b).sum::<f64>() + w[13]
                        });
                        if let Some(r) = rng.as_mut() {
                            let u = ((r.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                            s += n.temp * (-u.ln()).ln();
                        }
                        (s, v)
                    })
                    .collect();
                key.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                c = key.into_iter().map(|k| k.1).collect();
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
        let mut rng = match &self.o.order {
            Order::Shuffled(s) => Some(Rng::new(*s)),
            Order::Net(n) if n.temp > 0.0 => Some(Rng::new(n.seed)),
            _ => None,
        };
        let mut stuck = 0;
        loop {
            if self.o.max_steps > 0 && self.top > self.o.max_steps {
                return Err(format!("over the limit of {} steps", self.o.max_steps));
            }
            let jobs_before = self.jobs.len();
            self.settle();
            if (0..self.sp.len()).all(|v| self.sp[v].closed || self.only_output(v as u32)) {
                return Ok(());
            }
            // Checked once the pack is known unfinished: a finished pack
            // may still drop its top layers in `finish`.
            if let Some(b) = &self.o.beat {
                let lim = b.load(std::sync::atomic::Ordering::Relaxed);
                if self.b.volume(self.top) > lim {
                    return Err(format!("over the volume to beat ({lim})"));
                }
            }
            // Place the next spider, links first when slots run short.
            let live = self.sp.iter().filter(|s| s.col.is_some()).count();
            let tight = 2 * live >= self.slots;
            let mut progressed = false;
            if self.o.safe {
                // Strictly in order: the next spider, once it fits; links,
                // T states and fixes whenever they can go.
                let settled = self.jobs.len() > jobs_before;
                let next: Vec<u32> = self.next_candidates(&mut rng).into_iter().take(1).collect();
                if std::env::var_os("LW_DEBUG").is_some() {
                    let placed = self.sp.iter().filter(|s| s.placed).count();
                    let live = self.sp.iter().filter(|s| s.col.is_some()).count();
                    eprintln!(
                        "top {} placed {placed} live {live} next {next:?} stuck {stuck}",
                        self.top
                    );
                }
                let progressed = (self.free_slots() > SAFE_RESERVE && self.try_in_order(&next))
                    || settled
                    || self.finish_some_wires()
                    || self.try_in_order(&next);
                if progressed {
                    stuck = 0;
                    continue;
                }
                stuck += 1;
                if std::env::var_os("LW_DEBUG").is_some() && stuck == 20 {
                    if let Some(&n) = next.first() {
                        let r = self.grow(n, self.tmin());
                        let ow = self.owed(n);
                        eprintln!("  stuck: next {n} grow {:?} owed {ow:?} free slots {} wires placed {} t {}",
                            r.as_ref().map_err(|e| format!("{e:?}")), self.free_slots(),
                            self.d.spider_wires[n as usize].iter().filter(|&&wi| self.sp[self.d.other(wi, n) as usize].placed).count(),
                            self.d.needs_t(n));
                        if let Ok(k) = r { let _ = k; }
                    }
                    let waiting: Vec<(u32, String, String, bool)> = (0..self.sp.len() as u32).filter(|&v| self.sp[v as usize].col.is_some() && !self.sp[v as usize].closed).map(|v| { let xy = self.sp[v as usize].col.unwrap() as usize; (v, format!("{:?}", self.owed(v)), format!("{:?}", self.cls[xy]), self.res[xy] == v) }).collect();
                    let slots_all = (0..self.a).filter(|&xy| self.cls[xy] == Class::Slot).count();
                    let by_col = (0..self.a as u32).filter(|&xy| self.cls[xy as usize] == Class::Slot && { let o = self.owner[self.cell(xy, self.top) as usize]; o != NONE && self.sp[o as usize].col == Some(xy) }).count();
                    let by_other = (0..self.a as u32).filter(|&xy| self.cls[xy as usize] == Class::Slot && { let o = self.owner[self.cell(xy, self.top) as usize]; o != NONE && self.sp[o as usize].col != Some(xy) }).count();
                    let reserved = (0..self.a).filter(|&xy| self.cls[xy] == Class::Slot && self.res[xy] != NONE).count();
                    eprintln!("  slots {slots_all}: columns {by_col}, other cells {by_other}, reserved {reserved}, live {}", waiting.len());
                }
                if std::env::var_os("LW_DEBUG").is_some() && stuck == 150 {
                    for v in 0..self.sp.len() as u32 {
                        let sp = &self.sp[v as usize];
                        if !sp.placed || sp.closed || self.out_tile[v as usize].is_some() && self.owed(v).0 == Owed::OUTPUT {
                            continue;
                        }
                        let r10: Vec<(u32, bool)> = self.d.r10_preds[v as usize].iter().map(|&x| (x, self.sp[x as usize].closed)).collect();
                        let r13: Vec<(u32, bool)> = self.d.r13_preds[v as usize].iter().map(|&x| (x, self.sp[x as usize].closed)).collect();
                        let _ = (&r10, &r13);
                        let lb = self.t_bound(v);
                        let col = sp.col;
                        let tmin = self.tmin();
                        let reach = self.search(v, &[], tmin, None, |s, c, _i, _f| s.near[s.xy_of(c) as usize] & 1 != 0).is_some();
                        let ports: Vec<(u32, Vec<u32>)> = (0..self.b.t_ports.len()).map(|p| (self.b.idx(self.b.t_ports[p].pos) as u32, self.port_uses[p].keys().rev().take(3).copied().collect())).collect();
                        eprintln!("  open {v}: owed {:?} lb {lb:?} col {col:?} top {} tmin {tmin} reach-near-port {reach} ports {ports:?}", self.owed(v), self.top);
                        break;
                    }
                }
                let refill = self.b.t_ports.iter().map(|p| p.period).max().unwrap_or(0);
                if stuck > 64 + 8 * (4 + refill) {
                    let live = self.sp.iter().filter(|s| s.col.is_some()).count();
                    return Err(format!(
                        "safe pass stuck at step {} with {live} live columns (a bug: it should always finish)",
                        self.top
                    ));
                }
                self.raise();
                continue;
            }
            let cands = self.next_candidates(&mut rng);
            let cheap: Vec<u32> = cands
                .iter()
                .copied()
                .filter(|&v| self.col_delta(v) <= 0)
                .collect();
            if self.try_in_order(&cheap) {
                progressed = true;
            }
            if !progressed && tight {
                progressed = self.force_one();
            }
            if !progressed && self.try_in_order(&cands) {
                progressed = true;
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
                // Empty layers while a factory refills are not stuck.
                let refill = self.b.t_ports.iter().map(|p| p.period).max().unwrap_or(0);
                if stuck > 4 + refill {
                    let live = self.sp.iter().filter(|s| s.col.is_some()).count();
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

    /// Place the first spider of `list` that fits; with
    /// [`PlaceOptions::trace`], record the choice.
    fn try_in_order(&mut self, list: &[u32]) -> bool {
        if !self.o.trace {
            return list.iter().any(|&v| self.place(v, false).is_ok());
        }
        let live = self.sp.iter().filter(|s| s.col.is_some()).count();
        let tight = live as f64 / self.slots.max(1) as f64;
        let feats: Vec<[f64; 13]> = list.iter().map(|&v| self.step_features(v, tight)).collect();
        for (i, &v) in list.iter().enumerate() {
            if self.place(v, false).is_ok() {
                // The chosen one and those ranked after it (the ones before
                // failed to place), as many as are kept.
                let end = (i + TRACE_CANDIDATES).min(list.len());
                self.trace.push(TraceStep {
                    cands: list[i..end].to_vec(),
                    feats: feats[i..end].to_vec(),
                    chosen: 0,
                });
                return true;
            }
        }
        false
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

    /// Of unplaced `v`'s wires: how many reach placed neighbours, and how
    /// many of those it would let close (their last wire, owing nothing
    /// else but the floor).
    fn placed_and_closes(&self, v: u32) -> (usize, usize) {
        let (mut placed, mut closes) = (0, 0);
        for &wi in &self.d.spider_wires[v as usize] {
            let u = self.d.other(wi, v);
            let su = &self.sp[u as usize];
            if su.placed {
                placed += 1;
                if su.pending.len() == 1 && !self.owed(u).has(Owed::BESIDES_WIRES) {
                    closes += 1;
                }
            }
        }
        (placed, closes)
    }

    /// Live columns added by placing `v` now: its own (if it will need
    /// one, [`Owed::KEEPS_COLUMN`]) minus the neighbours whose last wire it
    /// is.
    fn col_delta(&self, v: u32) -> i64 {
        let closes = self.placed_and_closes(v).1;
        i64::from(self.owed(v).has(Owed::KEEPS_COLUMN)) - closes as i64
    }

    /// [`STEP_FEATURES`] of waiting spider `v`; `tight` is the share of
    /// slots holding live columns.
    fn step_features(&self, v: u32, tight: f64) -> [f64; 13] {
        let ws = &self.d.spider_wires[v as usize];
        let deg = ws.len().max(1) as f64;
        let (placed, closes) = self.placed_and_closes(v);
        let col_delta = self.col_delta(v) as f64;
        let t = self.d.needs_t(v);
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        [
            col_delta,
            placed as f64 / deg,
            (ws.len() - placed) as f64 / deg,
            (ws.len() as f64 / 8.0).min(1.0),
            closes as f64 / deg,
            b(t && self.t_bound(v).is_some()),
            b(t && self.t_bound(v).is_none()),
            b(self.d.needs_s(v)),
            b(!self.owed(v).has(Owed::R13)),
            (self.d.r10_succ[v as usize].len() as f64 / 4.0).min(1.0),
            f64::from(v) / self.sp.len().max(1) as f64,
            b(self.out_tile[v as usize].is_some()),
            col_delta * tight,
        ]
    }

    /// A placed output spider whose only work left is keeping its column,
    /// which is on its output tile.
    fn only_output(&self, v: u32) -> bool {
        let sp = &self.sp[v as usize];
        sp.placed && self.owed(v).0 == Owed::OUTPUT && sp.col == self.out_tile[v as usize]
    }

    /// Block types for every owned cell: solve the frame bits of all links
    /// (parity union-find), then read each cell's letters off its links.
    fn block_types(&self) -> Result<HashMap<u32, [u8; 3]>, String> {
        let cells: Vec<u32> = (0..self.owner.len() as u32)
            .filter(|&c| self.owner[c as usize] != NONE)
            .collect();
        let zero = (self.owner.len() * 6) as u32;
        // Parity union-find over links (cell * 6 + face) and `zero`: per
        // entry its parent and its parity to the parent.
        let mut up: Vec<(u32, u8)> = (0..=zero).map(|x| (x, 0)).collect();
        // The root of `x` and `x`'s parity to it; every entry on the way
        // then points at the root.
        fn find(up: &mut [(u32, u8)], x: u32) -> (u32, u8) {
            let (mut y, mut px) = (x, 0u8);
            while up[y as usize].0 != y {
                px ^= up[y as usize].1;
                y = up[y as usize].0;
            }
            let root = y;
            let (mut y, mut p) = (x, px);
            while y != root {
                let (next, py) = up[y as usize];
                up[y as usize] = (root, p);
                p ^= py;
                y = next;
            }
            (root, px)
        }
        let mut conflicts = 0usize;
        let mut first = None;
        let mut unite = |up: &mut [(u32, u8)], x: u32, y: u32, rel: u8, c: u32| {
            let (rx, px) = find(up, x);
            let (ry, py) = find(up, y);
            if rx == ry {
                if px ^ py != rel {
                    conflicts += 1;
                    first.get_or_insert(c);
                }
            } else if ry == zero {
                up[rx as usize] = (ry, px ^ py ^ rel);
            } else {
                up[ry as usize] = (rx, px ^ py ^ rel);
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
        // Free components default to 0. Only a two-legged turn can come
        // out X type, and every spider keeps a cell that is not one
        // (`Owed::STRAIGHT`, `prune_to`, `finish`), so each has a Z-type
        // block.
        let mut kinds: HashMap<u32, [u8; 3]> = HashMap::new();
        let mut has_z = vec![false; self.sp.len()];
        for &c in &cells {
            let m = self.legmask(c);
            let faces: Vec<u8> = (0..6u8).filter(|&f| m >> f & 1 != 0).collect();
            let (z, k) = match faces[..] {
                [] => (true, 2u8),
                [f1, f2] if f1 / 2 != f2 / 2 => {
                    let chi =
                        PERP[(f1 / 2) as usize][find(&mut up, c * 6 + u32::from(f1)).1 as usize];
                    let b = 3 - f1 / 2 - f2 / 2;
                    (chi == b, b)
                }
                [f1] | [f1, _] => {
                    let chi =
                        PERP[(f1 / 2) as usize][find(&mut up, c * 6 + u32::from(f1)).1 as usize];
                    (true, chi)
                }
                _ => {
                    let ax = axes(m);
                    (true, (0..3u8).find(|&q| ax >> q & 1 == 0).unwrap())
                }
            };
            let (cz, co) = if z { (b'Z', b'X') } else { (b'X', b'Z') };
            let mut l = [cz; 3];
            l[k as usize] = co;
            has_z[self.owner[c as usize] as usize] |= z;
            kinds.insert(c, l);
        }
        debug_assert!(
            (0..self.sp.len()).all(|v| has_z[v] || self.sp[v].cells.is_empty()),
            "a spider has no Z-type block"
        );
        Ok(kinds)
    }

    /// Is every cell of `u` a two-legged turn (the only blocks that can be
    /// forced to X type), its legs counted as after a close
    /// ([`Self::kept_legs`])?
    fn turns_only(&self, u: u32) -> bool {
        self.sp[u as usize]
            .cells
            .iter()
            .all(|&c| is_turn(self.kept_legs(c)))
    }

    /// The links of owned cell `c` that outlast its spider's close: all
    /// but the +t link of a live column top, which an output keeps.
    fn kept_legs(&self, c: u32) -> u8 {
        let m = self.legmask(c);
        match self.virt(c) {
            Some(FREE) => m & !(1 << UP),
            _ => m,
        }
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
                // The cell below keeps its legs (its +t pipe becomes the
                // column's); `c` is a straight, so `v` must keep another
                // cell that is not a turn.
                self.sp[v as usize].col == Some(xy)
                    && self.owner[(c - a) as usize] == v
                    && !self.pinned_excl_col(v).contains(&c)
                    && self.sp[v as usize]
                        .cells
                        .iter()
                        .any(|&x| x != c && !is_turn(self.legmask(x)))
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
        let kinds = self.block_types()?;
        let used = self.owner.iter().filter(|&&o| o != NONE).count();
        Ok(Placed {
            order: self.o.order.label(),
            width: self.b.width,
            height: self.b.height,
            steps: self.top,
            volume: self.b.volume(self.top),
            cells_used: used,
            splits: self.splits,
            jobs: self.jobs,
            trace: self.trace,
            spiders: self.sp,
            hpipes: self.hpipes,
            injections: self.injections,
            kinds,
            had: self.d.wires.iter().map(|w| w.2).collect(),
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

/// Place `d` on `b` with one order policy.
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
    let jobs: Vec<(&Board, Order)> = portfolio().into_iter().map(|o| (b, o)).collect();
    let res = pack_all(d, &jobs, base, 1, None);
    let mut best: Option<Placed> = None;
    let mut log = Vec::new();
    for ((_, order), r) in jobs.iter().zip(res) {
        log.push((
            order.label(),
            r.as_ref().map(|p| p.volume).map_err(Clone::clone),
        ));
        if let Ok(p) = r {
            if best
                .as_ref()
                .is_none_or(|q| (p.volume, p.cells_used) < (q.volume, q.cells_used))
            {
                best = Some(p);
            }
        }
    }
    (best, log)
}

/// Pack each job (a board and an order) on `threads` threads, the jobs
/// started in the order given; the results come back in that order.
/// With `beat`, a pack stops once its volume must exceed the smallest
/// volume any pack has reached (which every finished pack lowers), so a
/// pack that ties or wins is never stopped. `base` gives the other options.
pub fn pack_all(
    d: &Diagram,
    jobs: &[(&Board, Order)],
    base: &PlaceOptions,
    threads: usize,
    beat: Option<&std::sync::Arc<std::sync::atomic::AtomicU64>>,
) -> Vec<Result<Placed, String>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    if let Some(p) = &base.progress {
        p.queued.fetch_add(jobs.len() as u64, Ordering::Relaxed);
    }
    let mut out: Vec<Option<Result<Placed, String>>> = (0..jobs.len()).map(|_| None).collect();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads.clamp(1, jobs.len().max(1)))
            .map(|_| {
                sc.spawn(|| {
                    let mut got = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((b, order)) = jobs.get(i) else { break };
                        let o = PlaceOptions {
                            order: order.clone(),
                            beat: beat.cloned(),
                            ..base.clone()
                        };
                        let r = place(d, b, &o);
                        if let Some(p) = &base.progress {
                            p.done.fetch_add(1, Ordering::Relaxed);
                        }
                        if let (Some(bt), Ok(p)) = (beat, &r) {
                            bt.fetch_min(p.volume, Ordering::Relaxed);
                        }
                        got.push((i, r));
                    }
                    got
                })
            })
            .collect();
        for h in handles {
            for (i, r) in h.join().expect("packing thread") {
                out[i] = Some(r);
            }
        }
    });
    out.into_iter().map(|r| r.expect("every job ran")).collect()
}

impl Placed {
    fn xyt(&self, c: u32) -> [u32; 3] {
        let a = (self.width * self.height) as u32;
        let xy = c % a;
        [xy % self.width as u32, xy / self.width as u32, c / a + 1]
    }

    /// The packed volume as a `lattice-schedule` file without its instructions
    /// (the Python schedule writer adds them): board, diagram, every spider's cells and
    /// pipes, the Hadamard pipe of each wire, the injections.
    pub fn to_json(&self, board_json: &str, diagram_json: &str) -> Result<Value, String> {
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
                // `from`: the T port's tile, or the tile the S state is made on.
                let from = if i.kind == InjKind::T {
                    board["t_ports"][i.source as usize]["pos"].clone()
                } else {
                    let [x, y, _] = self.xyt(i.source);
                    json!([x, y])
                };
                let mut o = json!({
                    "spider": i.spider,
                    "kind": match i.kind { InjKind::T => "T", InjKind::S => "S", InjKind::Fix => "fix" },
                    "from": from,
                    "cell": self.xyt(i.cell),
                });
                if i.kind == InjKind::T {
                    o["source"] = json!(i.source);
                }
                o
            })
            .collect();
        Ok(json!({
            "format": "lattice-schedule",
            "version": 5,
            "blocks": "letters per cell for its x, y, t boundaries; qubit patches at inputs and outputs have X boundaries on their x faces",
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

/// The multiplier for [`fdiv`] by `d` (Lemire, Kaser and Kurz, "Faster
/// remainder by direct computation", 2019): exact for every `u32` dividend.
/// The lowest price of a built cell under learned costs (Dijkstra needs
/// positive costs; negative weights could otherwise reach zero).
const MIN_COST: f64 = 0.05;

fn fdiv_magic(d: u32) -> u64 {
    assert!(d >= 2, "fdiv needs a divisor of 2 or more");
    u64::MAX / u64::from(d) + 1
}

/// `n / d` for the `d` whose [`fdiv_magic`] is `m`.
#[inline]
fn fdiv(n: u32, m: u64) -> u32 {
    ((u128::from(m) * u128::from(n)) >> 64) as u32
}

#[cfg(test)]
mod fdiv_tests {
    use super::{fdiv, fdiv_magic};
    use crate::rng::Rng;

    #[test]
    fn fdiv_is_exact() {
        let mut r = Rng::new(3);
        for d in (2..2000u32).chain([65_535, 1 << 20, u32::MAX]) {
            let m = fdiv_magic(d);
            for n in [0, 1, d - 1, d, d.saturating_add(1), u32::MAX, u32::MAX - 1] {
                assert_eq!(fdiv(n, m), n / d, "{n} / {d}");
            }
            for _ in 0..200 {
                let n = r.next_u64() as u32;
                assert_eq!(fdiv(n, m), n / d, "{n} / {d}");
            }
        }
    }
}
