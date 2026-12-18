//! The environment core (M2): state, actions, rules R1--R11 and R13, lazy
//! legal actions, routing, forced fixes and undo.
//!
//! Spec sections: "The spacetime model", "Actions", "What a piece may touch
//! and consume", "Forced fixes and sources", "Rules". R12 (safety) arrives
//! with the fallback in M4.
//!
//! State changes in place; every change is logged so [`Env::undo`] can step
//! back one action (End step included) without copying.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::board::{Board, Tile};
use crate::diagram::Diagram;
use crate::router::{Route, Router};

pub const NONE: u32 = u32::MAX;

// ------------------------------------------------------------------ types

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PatchKind {
    Input,
    Holder,
    Copy,
    Output,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Edge {
    Smooth,
    Rough,
}

impl Edge {
    fn of(hadamard: bool) -> Edge {
        if hadamard {
            Edge::Rough
        } else {
            Edge::Smooth
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effect {
    Touch,
    Create,
    Consume,
}

/// A patch. Patches never move: a Move creates a new patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Patch {
    pub kind: PatchKind,
    /// Owner spider (inputs and outputs: the spider of their wire).
    pub spider: u32,
    /// Copies: the wire they are tagged with.
    pub wire: u32,
    /// Inputs and outputs: the qubit.
    pub qubit: u32,
    pub tile: u32,
    pub alive: bool,
    pub created: u32,
    pub removed: u32,
    /// Step in which a merge last touched it (R5).
    pub touched: u32,
    /// A Close of its spider is pending at the end of this step.
    pub closing: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpiderState {
    pub holder: u32,
    pub closed: bool,
    pub close_step: u32,
    pub t_done: bool,
    pub s_done: bool,
    /// Step of the forced fix merge (0: none).
    pub fix_step: u32,
    /// Unrealised wires, unconsumed inputs and uncreated outputs.
    pub legs_left: u32,
    /// R10: spiders `s` with this spider in corr(s) not yet closed (as of the last step boundary).
    pub r10_wait: u32,
    /// R13: as R10 for the closing order.
    pub r13_wait: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WireState {
    pub realised: bool,
    /// The copy tagged with this wire, if any (at most one at a time).
    pub copy: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Factory {
    pub stock: u32,
    pub timer: u32,
}

/// A leg item of a piece (spec, "What a piece may touch and consume").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Leg {
    /// Consume this copy (tagged with a wire of the piece's spider).
    Copy(u32),
    /// Consume the holder of `s` on its last use, realising `wire`.
    Holder { s: u32, wire: u32 },
    /// Consume the input patch of this qubit.
    Input(u32),
    /// Create the output patch of this qubit.
    Output(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    /// Initialise a holder for `s` in |+> on a slot (router picks if `None`).
    Open {
        s: u32,
        slot: Option<u32>,
    },
    /// Split a copy tagged `wire` off the holder of `s`.
    Split {
        s: u32,
        wire: u32,
        slot: Option<u32>,
    },
    /// A piece of spider `t`.
    Piece {
        t: u32,
        legs: Vec<Leg>,
        t_state: bool,
        s_state: bool,
    },
    /// Move a holder or copy to another slot.
    Move {
        patch: u32,
        slot: Option<u32>,
    },
    /// Measure out the holder of `s` at the end of the step.
    Close {
        s: u32,
    },
    EndStep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionKind {
    Open,
    Split,
    Piece,
    Move,
    Close,
}

pub const KINDS: [ActionKind; 5] = [
    ActionKind::Open,
    ActionKind::Split,
    ActionKind::Piece,
    ActionKind::Move,
    ActionKind::Close,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Breaks a rule; the message names it.
    Illegal(String),
    /// Legal by the cheap conditions, but no region can be routed this step.
    Unroutable,
    /// R12: after this action the fallback could not finish (not enough slots).
    Unsafe,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Illegal(m) => write!(f, "illegal: {m}"),
            Refusal::Unroutable => write!(f, "no region can be routed this step"),
            Refusal::Unsafe => write!(
                f,
                "R12: the fallback could not finish from the resulting state"
            ),
        }
    }
}

macro_rules! bail {
    ($($t:tt)*) => { return Err(Refusal::Illegal(format!($($t)*))) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MergeKind {
    Split,
    Piece,
    Move,
    Fix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Contact {
    pub patch: u32,
    pub edge: Edge,
    pub effect: Effect,
}

/// What a merge realises.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Realise {
    Wire(u32),
    Input(u32),
    Output(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Merge {
    pub step: u32,
    pub kind: MergeKind,
    pub owner: u32,
    pub region: Vec<u32>,
    pub contacts: Vec<Contact>,
    pub t_port: Option<u32>,
    pub s_source: Option<u32>,
    pub realises: Vec<Realise>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Event {
    Open {
        step: u32,
        spider: u32,
        patch: u32,
    },
    Merge(u32),
    /// A spider closed: by Close (patch measured at the end of the step), by
    /// a last-use holder, or by the no-holder exception (`patch == NONE`).
    Close {
        step: u32,
        spider: u32,
        patch: u32,
    },
    EndStep {
        step: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixHandling {
    /// Each T is followed by a forced fix merge in the next step.
    Reserved,
    /// Fixes assumed done outside the board (comparison only).
    External,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub fix: FixHandling,
    /// Enforce R12 (every action keeps the state fallback-feasible).
    pub safety: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            fix: FixHandling::Reserved,
            safety: true,
        }
    }
}

impl Settings {
    pub fn with_fix(fix: FixHandling) -> Settings {
        Settings {
            fix,
            ..Settings::default()
        }
    }
}

/// How often R12 was checked and what it cost.
#[derive(Clone, Copy, Debug, Default)]
pub struct SafetyStats {
    pub checks: u64,
    /// Settled by the constant-time test.
    pub quick: u64,
    /// Needed the exact replay.
    pub exact: u64,
    pub refused: u64,
    pub nanos: u64,
}

// ------------------------------------------------------------------ undo log

enum U {
    Mark,
    Occ(u32, u32),
    Lane(u32, u32),
    Freed(u32, u32),
    Patch(u32, Patch),
    PatchPush,
    Spider(u32, SpiderState),
    Wire(u32, WireState),
    Input(u32, u32),
    Output(u32, u32),
    Factory(u32, Factory),
    TUsed(u32, u32),
    SUsed(u32, u32),
    MergePush,
    EventPush,
    Step(u32),
    ClosingPush,
    SlotPatches(u32),
    ClosingSet(Vec<u32>),
    TNowPush,
    TNowSet(Vec<u32>),
}

// ------------------------------------------------------------------ env

/// Board data computed once.
struct Geo {
    w: usize,
    tile: Vec<Tile>,
    is_output_tile: Vec<bool>,
    /// Lane tiles directly above/below (smooth) and left/right (rough) of each tile.
    smooth: Vec<Vec<u32>>,
    rough: Vec<Vec<u32>>,
    t_port_tile: Vec<u32>,
    s_tile: Vec<u32>,
    /// Slot tiles that are not reserved output tiles (the only creatable ones).
    slots: Vec<u32>,
}

pub struct Env {
    pub board: Board,
    pub diagram: Diagram,
    pub settings: Settings,
    geo: Geo,
    router: Router,

    // State.
    pub step: u32,
    occ: Vec<u32>,
    lane_used: Vec<u32>,
    slot_freed: Vec<u32>,
    pub patches: Vec<Patch>,
    pub spiders: Vec<SpiderState>,
    pub wires: Vec<WireState>,
    /// Patch of each input (NONE once consumed... the patch records it).
    pub input_patch: Vec<u32>,
    pub output_patch: Vec<u32>,
    pub factories: Vec<Factory>,
    t_used: Vec<u32>,
    s_used: Vec<u32>,
    pub merges: Vec<Merge>,
    pub events: Vec<Event>,
    /// Spiders closed during the current step (counters update at End step).
    pub(crate) closing: Vec<u32>,
    /// Spiders whose T piece ran in the current step (fixes go in the next).
    pub(crate) t_now: Vec<u32>,
    /// Patches alive on non-output slots: holders, copies, unconsumed inputs.
    pub(crate) slot_patches: u32,
    /// Slots that are not reserved output tiles (S in R12).
    slot_cap: u32,
    /// The fallback names the T port its piece uses (so its replay can track stock).
    pub(crate) pin_t_port: Option<u32>,
    pub safety_stats: SafetyStats,
    log: Vec<U>,
    /// Lane tiles known, this step, not to reach any free slot's lane (a
    /// failed Split or Move search reached them). Valid while `dead[t] ==
    /// dead_epoch`; the epoch changes at End step and whenever undo gives
    /// back lanes or slots.
    dead: Vec<u32>,
    dead_epoch: u32,
}

impl Env {
    pub fn new(board: Board, diagram: Diagram, settings: Settings) -> Result<Env, String> {
        let v = board.validate();
        if !v.is_empty() {
            return Err(format!("invalid board: {}", v[0]));
        }
        if board.inputs.len() != diagram.inputs.len()
            || board.outputs.len() != diagram.outputs.len()
        {
            return Err(format!(
                "board has {} inputs and {} outputs, diagram {} and {}",
                board.inputs.len(),
                board.outputs.len(),
                diagram.inputs.len(),
                diagram.outputs.len()
            ));
        }
        let (w, h) = (board.width, board.height);
        let n_tiles = w * h;
        let lane = |x: i64, y: i64| {
            board
                .is_lane(x, y)
                .then(|| (y as usize * w + x as usize) as u32)
        };
        let mut smooth = vec![vec![]; n_tiles];
        let mut rough = vec![vec![]; n_tiles];
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let i = y as usize * w + x as usize;
                smooth[i] = [lane(x, y - 1), lane(x, y + 1)]
                    .into_iter()
                    .flatten()
                    .collect();
                rough[i] = [lane(x - 1, y), lane(x + 1, y)]
                    .into_iter()
                    .flatten()
                    .collect();
            }
        }
        let mut is_output_tile = vec![false; n_tiles];
        for p in &board.outputs {
            is_output_tile[board.idx(*p)] = true;
        }
        let slots: Vec<u32> = (0..n_tiles)
            .filter(|&t| board.tiles[t] == Tile::Slot && !is_output_tile[t])
            .map(|t| t as u32)
            .collect();
        let geo = Geo {
            w,
            slots,
            tile: board.tiles.clone(),
            is_output_tile,
            smooth,
            rough,
            t_port_tile: board
                .t_ports
                .iter()
                .map(|t| board.idx(t.pos) as u32)
                .collect(),
            s_tile: board
                .s_sources
                .iter()
                .map(|s| board.idx(s.pos) as u32)
                .collect(),
        };
        let n = diagram.n();
        let spiders = (0..n as u32)
            .map(|s| SpiderState {
                holder: NONE,
                closed: false,
                close_step: 0,
                t_done: false,
                s_done: false,
                fix_step: 0,
                legs_left: diagram.legs(s) as u32,
                r10_wait: diagram.r10_preds[s as usize].len() as u32,
                r13_wait: diagram.r13_preds[s as usize].len() as u32,
            })
            .collect();
        let mut env = Env {
            router: Router::new(w, h),
            geo,
            settings,
            step: 1,
            occ: vec![0; n_tiles],
            lane_used: vec![0; n_tiles],
            slot_freed: vec![0; n_tiles],
            dead: vec![0; n_tiles],
            dead_epoch: 1,
            patches: vec![],
            spiders,
            wires: vec![
                WireState {
                    realised: false,
                    copy: NONE
                };
                diagram.wires.len()
            ],
            input_patch: vec![NONE; diagram.inputs.len()],
            output_patch: vec![NONE; diagram.outputs.len()],
            factories: board
                .t_ports
                .iter()
                .map(|t| Factory {
                    stock: t.initial_stock,
                    timer: t.rate,
                })
                .collect(),
            t_used: vec![0; board.t_ports.len()],
            s_used: vec![0; board.s_sources.len()],
            merges: vec![],
            events: vec![],
            closing: vec![],
            t_now: vec![],
            slot_patches: 0,
            slot_cap: board.free_slot_capacity() as u32,
            pin_t_port: None,
            safety_stats: SafetyStats::default(),
            log: vec![],
            board,
            diagram,
        };
        for q in 0..env.diagram.inputs.len() {
            let tile = env.board.idx(env.board.inputs[q]) as u32;
            let (s, _) = env.diagram.inputs[q];
            let p = env.patches.len() as u32;
            env.patches.push(Patch {
                kind: PatchKind::Input,
                spider: s,
                wire: NONE,
                qubit: q as u32,
                tile,
                alive: true,
                created: 0,
                removed: 0,
                touched: 0,
                closing: false,
            });
            env.occ[tile as usize] = p + 1;
            env.slot_patches += 1;
            env.input_patch[q] = p;
        }
        Ok(env)
    }

    pub fn width(&self) -> usize {
        self.geo.w
    }

    /// Steps completed so far (`N` once done).
    pub fn steps_done(&self) -> u32 {
        self.step - 1
    }

    pub fn is_done(&self) -> bool {
        self.closing.is_empty()
            && self.t_now.is_empty()
            && self
                .spiders
                .iter()
                .all(|s| s.closed && (s.fix_step == 0 || s.fix_step < self.step))
    }

    pub fn occupant(&self, tile: u32) -> u32 {
        self.occ[tile as usize].wrapping_sub(1)
    }

    pub fn lane_used_now(&self, tile: u32) -> bool {
        self.lane_used[tile as usize] == self.step
    }

    // ------------------------------------------------------------- logged setters

    fn set_occ(&mut self, t: u32, v: u32) {
        self.log.push(U::Occ(t, self.occ[t as usize]));
        self.occ[t as usize] = v;
    }
    fn set_lane(&mut self, t: u32) {
        self.log.push(U::Lane(t, self.lane_used[t as usize]));
        self.lane_used[t as usize] = self.step;
    }
    fn set_freed(&mut self, t: u32) {
        self.log.push(U::Freed(t, self.slot_freed[t as usize]));
        self.slot_freed[t as usize] = self.step;
    }
    fn patch_mut(&mut self, p: u32) -> &mut Patch {
        self.log.push(U::Patch(p, self.patches[p as usize]));
        &mut self.patches[p as usize]
    }
    fn spider_mut(&mut self, s: u32) -> &mut SpiderState {
        self.log.push(U::Spider(s, self.spiders[s as usize]));
        &mut self.spiders[s as usize]
    }
    fn wire_mut(&mut self, w: u32) -> &mut WireState {
        self.log.push(U::Wire(w, self.wires[w as usize]));
        &mut self.wires[w as usize]
    }
    fn set_input(&mut self, q: u32, v: u32) {
        self.log.push(U::Input(q, self.input_patch[q as usize]));
        self.input_patch[q as usize] = v;
    }
    fn set_output(&mut self, q: u32, v: u32) {
        self.log.push(U::Output(q, self.output_patch[q as usize]));
        self.output_patch[q as usize] = v;
    }
    fn factory_mut(&mut self, i: u32) -> &mut Factory {
        self.log.push(U::Factory(i, self.factories[i as usize]));
        &mut self.factories[i as usize]
    }
    fn use_t(&mut self, i: u32) {
        self.log.push(U::TUsed(i, self.t_used[i as usize]));
        self.t_used[i as usize] = self.step;
    }
    fn use_s(&mut self, i: u32) {
        self.log.push(U::SUsed(i, self.s_used[i as usize]));
        self.s_used[i as usize] = self.step;
    }
    fn push_event(&mut self, e: Event) {
        self.log.push(U::EventPush);
        self.events.push(e);
    }
    fn new_patch(&mut self, kind: PatchKind, spider: u32, wire: u32, qubit: u32, tile: u32) -> u32 {
        let p = self.patches.len() as u32;
        self.log.push(U::PatchPush);
        self.patches.push(Patch {
            kind,
            spider,
            wire,
            qubit,
            tile,
            alive: true,
            created: self.step,
            removed: 0,
            touched: 0,
            closing: false,
        });
        self.set_occ(tile, p + 1);
        if kind != PatchKind::Output {
            self.log.push(U::SlotPatches(self.slot_patches));
            self.slot_patches += 1;
        }
        p
    }
    fn remove_patch(&mut self, p: u32) {
        let step = self.step;
        let tile = self.patches[p as usize].tile;
        let pm = self.patch_mut(p);
        pm.alive = false;
        pm.removed = step;
        if pm.kind != PatchKind::Output {
            self.log.push(U::SlotPatches(self.slot_patches));
            self.slot_patches -= 1;
        }
        self.set_occ(tile, 0);
        self.set_freed(tile);
    }
    fn touch(&mut self, p: u32) {
        let step = self.step;
        self.patch_mut(p).touched = step;
    }

    /// Undo the last action (End step included). Returns false if there is none.
    pub fn undo(&mut self) -> bool {
        // Every action starts its log entries with a mark.
        if self.log.is_empty() {
            return false;
        }
        while let Some(u) = self.log.pop() {
            if matches!(u, U::Occ(..) | U::Lane(..) | U::Freed(..) | U::Step(..)) {
                self.dead_epoch += 1;
            }
            match u {
                U::Mark => break,
                U::Occ(t, v) => self.occ[t as usize] = v,
                U::Lane(t, v) => self.lane_used[t as usize] = v,
                U::Freed(t, v) => self.slot_freed[t as usize] = v,
                U::Patch(p, v) => self.patches[p as usize] = v,
                U::PatchPush => {
                    self.patches.pop();
                }
                U::Spider(s, v) => self.spiders[s as usize] = v,
                U::Wire(w, v) => self.wires[w as usize] = v,
                U::Input(q, v) => self.input_patch[q as usize] = v,
                U::Output(q, v) => self.output_patch[q as usize] = v,
                U::Factory(i, v) => self.factories[i as usize] = v,
                U::TUsed(i, v) => self.t_used[i as usize] = v,
                U::SUsed(i, v) => self.s_used[i as usize] = v,
                U::MergePush => {
                    self.merges.pop();
                }
                U::EventPush => {
                    self.events.pop();
                }
                U::Step(v) => self.step = v,
                U::ClosingPush => {
                    self.closing.pop();
                }
                U::ClosingSet(v) => self.closing = v,
                U::TNowPush => {
                    self.t_now.pop();
                }
                U::TNowSet(v) => self.t_now = v,
                U::SlotPatches(v) => self.slot_patches = v,
            }
        }
        true
    }

    /// Forget the undo history (keeps memory flat in long rollouts).
    pub fn clear_undo(&mut self) {
        self.log.clear();
    }

    // ------------------------------------------------------------- cheap conditions

    fn holder_usable(&self, s: u32) -> bool {
        let sp = &self.spiders[s as usize];
        if sp.holder == NONE || sp.closed {
            return false;
        }
        let h = &self.patches[sp.holder as usize];
        h.touched != self.step && !h.closing && !self.locked(s)
    }

    /// Holder locked by a T piece or fix (steps n and n+1).
    pub fn locked(&self, s: u32) -> bool {
        let f = self.spiders[s as usize].fix_step;
        f != 0 && self.step <= f
    }

    fn patch_free_to_use(&self, p: u32) -> bool {
        let pt = &self.patches[p as usize];
        pt.alive && pt.touched != self.step && !pt.closing
    }

    /// Everything a spider must have before it closes, except R13.
    fn complete(&self, s: u32) -> bool {
        let sp = &self.spiders[s as usize];
        sp.legs_left == 0
            && (!self.diagram.needs_t(s) || sp.t_done)
            && (!self.diagram.needs_s(s) || sp.s_done)
            && !self.locked(s)
            && !(sp.fix_step != 0 && self.step <= sp.fix_step)
    }

    fn r13_ok(&self, s: u32) -> bool {
        self.diagram.is_output[s as usize] || self.spiders[s as usize].r13_wait == 0
    }

    pub fn can_close(&self, s: u32) -> bool {
        let sp = &self.spiders[s as usize];
        sp.holder != NONE
            && !sp.closed
            && !self.patches[sp.holder as usize].closing
            && self.complete(s)
            && self.r13_ok(s)
    }

    /// Can `s` give its holder on its last use, for wire `w`?
    fn last_use_ok(&self, s: u32, w: u32) -> bool {
        let sp = &self.spiders[s as usize];
        sp.legs_left == 1
            && !self.wires[w as usize].realised
            && self.holder_usable(s)
            && (!self.diagram.needs_t(s) || sp.t_done)
            && (!self.diagram.needs_s(s) || sp.s_done)
            && !self.locked(s)
            && self.r13_ok(s)
    }

    fn creatable(&self, tile: u32) -> bool {
        let t = tile as usize;
        self.geo.tile[t] == Tile::Slot
            && self.occ[t] == 0
            && self.slot_freed[t] != self.step
            && !self.geo.is_output_tile[t]
    }

    /// Slots a patch could be created on this step.
    pub fn free_slots(&self) -> usize {
        self.geo
            .slots
            .iter()
            .filter(|&&t| self.creatable(t))
            .count()
    }

    /// Route from free side lanes `side` to any creation lane (Split, Move),
    /// using and filling the dead-lane cache.
    fn route_to_new_slot(&mut self, side: Vec<u32>, slot: Option<u32>) -> Result<Route, Refusal> {
        let ep = self.dead_epoch;
        if side.iter().all(|&l| self.dead[l as usize] == ep) {
            return Err(Refusal::Unroutable);
        }
        let terms = vec![side, self.creation_lanes(slot)];
        let r = self.route(&terms);
        if r.is_err() && slot.is_none() {
            for &t in &self.router.explored {
                self.dead[t as usize] = ep;
            }
        }
        r
    }

    /// Has the patch a free smooth-side lane this step (needed to split from
    /// it or move it)? A cheap pre-check before routing.
    pub fn side_free(&self, p: u32) -> bool {
        let t = self.patches[p as usize].tile;
        self.geo.smooth[t as usize]
            .iter()
            .any(|&l| self.lane_used[l as usize] != self.step)
    }

    /// Does an unrealised wire of `s` already have a copy waiting for it?
    pub fn awaited(&self, s: u32) -> bool {
        self.diagram.spider_wires[s as usize].iter().any(|&w| {
            let c = self.wires[w as usize].copy;
            c != NONE && self.patches[c as usize].spider != s
        })
    }

    fn any_creatable(&self) -> bool {
        self.geo.slots.iter().any(|&t| self.creatable(t))
    }

    fn t_port_ready(&self, i: usize) -> bool {
        self.factories[i].stock > 0
            && self.t_used[i] != self.step
            && self.lane_used[self.geo.t_port_tile[i] as usize] != self.step
    }

    fn s_ready(&self, i: usize) -> bool {
        self.s_used[i] != self.step && self.lane_used[self.geo.s_tile[i] as usize] != self.step
    }

    fn t_possible(&self, t: u32) -> bool {
        let sp = &self.spiders[t as usize];
        self.diagram.needs_t(t)
            && !sp.t_done
            && sp.r10_wait == 0
            && (0..self.factories.len()).any(|i| self.t_port_ready(i))
            && (self.settings.fix == FixHandling::External || !self.board.s_sources.is_empty())
    }

    fn s_possible(&self, t: u32) -> bool {
        self.diagram.needs_s(t)
            && !self.spiders[t as usize].s_done
            && (0..self.s_used.len()).any(|i| self.s_ready(i))
    }

    /// Leg items available to a piece of `t` right now (cheap conditions).
    pub fn available_legs(&self, t: u32) -> Vec<Leg> {
        let mut legs = Vec::new();
        for &w in &self.diagram.spider_wires[t as usize] {
            let ws = self.wires[w as usize];
            if ws.realised {
                continue;
            }
            let s = self.diagram.other(w, t);
            if ws.copy != NONE {
                let c = &self.patches[ws.copy as usize];
                if c.spider == s && self.patch_free_to_use(ws.copy) {
                    legs.push(Leg::Copy(ws.copy));
                }
            } else if self.last_use_ok(s, w) {
                legs.push(Leg::Holder { s, wire: w });
            }
        }
        for &q in &self.diagram.spider_inputs[t as usize] {
            let p = self.input_patch[q as usize];
            if p != NONE && self.patches[p as usize].alive && self.patch_free_to_use(p) {
                legs.push(Leg::Input(q));
            }
        }
        for &q in &self.diagram.spider_outputs[t as usize] {
            let tile = self.board.idx(self.board.outputs[q as usize]);
            if self.output_patch[q as usize] == NONE && self.occ[tile] == 0 {
                legs.push(Leg::Output(q));
            }
        }
        legs
    }

    /// Legal actions of one kind, from cheap conditions only (no routing).
    /// Slots are left to the router (`None`).
    pub fn legal(&self, kind: ActionKind) -> Vec<Action> {
        let mut out = Vec::new();
        let n = self.diagram.n() as u32;
        match kind {
            ActionKind::Open => {
                if self.any_creatable() {
                    for s in 0..n {
                        let sp = &self.spiders[s as usize];
                        if !sp.closed && sp.holder == NONE {
                            out.push(Action::Open { s, slot: None });
                        }
                    }
                }
            }
            ActionKind::Split => {
                if self.any_creatable() {
                    for s in 0..n {
                        if !self.holder_usable(s) {
                            continue;
                        }
                        for &w in &self.diagram.spider_wires[s as usize] {
                            let ws = self.wires[w as usize];
                            if !ws.realised && ws.copy == NONE {
                                out.push(Action::Split {
                                    s,
                                    wire: w,
                                    slot: None,
                                });
                            }
                        }
                    }
                }
            }
            ActionKind::Piece => {
                for t in 0..n {
                    let sp = &self.spiders[t as usize];
                    if sp.closed {
                        continue;
                    }
                    if sp.holder != NONE {
                        if !self.holder_usable(t) {
                            continue;
                        }
                        for leg in self.available_legs(t) {
                            out.push(Action::Piece {
                                t,
                                legs: vec![leg],
                                t_state: false,
                                s_state: false,
                            });
                        }
                        if self.t_possible(t) {
                            out.push(Action::Piece {
                                t,
                                legs: vec![],
                                t_state: true,
                                s_state: false,
                            });
                        }
                        if self.s_possible(t) {
                            out.push(Action::Piece {
                                t,
                                legs: vec![],
                                t_state: false,
                                s_state: true,
                            });
                        }
                    } else if sp.legs_left == 1 && !self.diagram.needs_t(t) && self.r13_ok(t) {
                        // No-holder exception: one piece does everything.
                        let need_s = self.diagram.needs_s(t);
                        if need_s && !self.s_possible(t) {
                            continue;
                        }
                        for leg in self.available_legs(t) {
                            out.push(Action::Piece {
                                t,
                                legs: vec![leg],
                                t_state: false,
                                s_state: need_s,
                            });
                        }
                    }
                }
            }
            ActionKind::Move => {
                if self.any_creatable() {
                    for (p, pt) in self.patches.iter().enumerate() {
                        if !pt.alive || !matches!(pt.kind, PatchKind::Holder | PatchKind::Copy) {
                            continue;
                        }
                        if pt.touched == self.step || pt.closing {
                            continue;
                        }
                        if pt.kind == PatchKind::Holder && self.locked(pt.spider) {
                            continue;
                        }
                        out.push(Action::Move {
                            patch: p as u32,
                            slot: None,
                        });
                    }
                }
            }
            ActionKind::Close => {
                for s in 0..n {
                    if self.can_close(s) {
                        out.push(Action::Close { s });
                    }
                }
            }
        }
        out
    }

    // ------------------------------------------------------------- applying

    /// Apply an action. On refusal the state is unchanged.
    pub fn apply(&mut self, a: &Action) -> Result<(), Refusal> {
        let mark = self.log.len();
        self.log.push(U::Mark);
        let r = match a {
            Action::Open { s, slot } => self.do_open(*s, *slot),
            Action::Split { s, wire, slot } => self.do_split(*s, *wire, *slot),
            Action::Piece {
                t,
                legs,
                t_state,
                s_state,
            } => self.do_piece(*t, legs, *t_state, *s_state),
            Action::Move { patch, slot } => self.do_move(*patch, *slot),
            Action::Close { s } => self.do_close(*s),
            Action::EndStep => self.do_end_step(),
        };
        // R12: the state after this action must stay fallback-feasible.
        // Closing only frees slots. Ending the step is checked too: ending it
        // with spiders left unclosed can leave too few slots.
        let r = match r {
            Ok(())
                if self.settings.safety
                    && !matches!(a, Action::Close { .. })
                    && !self.check_safety(*a == Action::EndStep) =>
            {
                Err(Refusal::Unsafe)
            }
            r => r,
        };
        if r.is_err() {
            // Roll back anything partially done, back to this action's mark.
            self.undo();
            debug_assert_eq!(self.log.len(), mark);
        }
        r
    }

    fn check_safety(&mut self, boundary: bool) -> bool {
        let t0 = std::time::Instant::now();
        let (ok, exact) = crate::safety::feasible(self, boundary);
        let st = &mut self.safety_stats;
        st.checks += 1;
        st.nanos += t0.elapsed().as_nanos() as u64;
        if exact {
            st.exact += 1;
        } else {
            st.quick += 1;
        }
        if !ok {
            st.refused += 1;
        }
        ok
    }

    /// Slots that are not reserved output tiles.
    pub fn board_slot_capacity(&self) -> u32 {
        self.slot_cap
    }

    /// Does the diagram fit the board: is the start state fallback-feasible?
    pub fn fits(&self) -> bool {
        crate::safety::Abs::now(self).replay().is_some()
    }

    fn check_spider(&self, s: u32) -> Result<(), Refusal> {
        if s as usize >= self.diagram.n() {
            bail!("no spider {s}");
        }
        Ok(())
    }

    fn check_slot(&self, slot: u32) -> Result<(), Refusal> {
        if slot as usize >= self.geo.tile.len() || !self.creatable(slot) {
            bail!("R4: tile {slot} is not a free slot this step");
        }
        Ok(())
    }

    fn do_open(&mut self, s: u32, slot: Option<u32>) -> Result<(), Refusal> {
        self.check_spider(s)?;
        let sp = self.spiders[s as usize];
        if sp.closed || sp.holder != NONE {
            bail!("Open: spider {s} is closed or already has a holder");
        }
        let tile = match slot {
            Some(t) => {
                self.check_slot(t)?;
                t
            }
            None => self
                .default_open_slot(s)
                .ok_or_else(|| Refusal::Illegal("R4: no free slot for Open".into()))?,
        };
        let p = self.new_patch(PatchKind::Holder, s, NONE, NONE, tile);
        self.spider_mut(s).holder = p;
        let step = self.step;
        self.push_event(Event::Open {
            step,
            spider: s,
            patch: p,
        });
        Ok(())
    }

    /// A free slot near the patches this spider will work with.
    pub fn default_open_slot(&self, s: u32) -> Option<u32> {
        let mut anchors: Vec<u32> = Vec::new();
        for &w in &self.diagram.spider_wires[s as usize] {
            let ws = self.wires[w as usize];
            if ws.realised {
                continue;
            }
            if ws.copy != NONE {
                anchors.push(self.patches[ws.copy as usize].tile);
            } else {
                let o = self.diagram.other(w, s);
                let h = self.spiders[o as usize].holder;
                if h != NONE {
                    anchors.push(self.patches[h as usize].tile);
                }
            }
        }
        for &q in &self.diagram.spider_inputs[s as usize] {
            let p = self.input_patch[q as usize];
            if p != NONE && self.patches[p as usize].alive {
                anchors.push(self.patches[p as usize].tile);
            }
        }
        for &q in &self.diagram.spider_outputs[s as usize] {
            anchors.push(self.board.idx(self.board.outputs[q as usize]) as u32);
        }
        let w = self.geo.w as i64;
        let xy = |t: u32| (t as i64 % w, t as i64 / w);
        let mut best: Option<(i64, u32)> = None;
        for &t in &self.geo.slots {
            if !self.creatable(t) {
                continue;
            }
            let (x, y) = xy(t);
            let d = if anchors.is_empty() {
                0
            } else {
                anchors
                    .iter()
                    .map(|&a| {
                        let (ax, ay) = xy(a);
                        (ax - x).abs() + (ay - y).abs()
                    })
                    .min()
                    .unwrap()
            };
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, t));
            }
        }
        best.map(|(_, t)| t)
    }

    /// Candidate contact lanes for a patch at `tile` on `edge`, free this step.
    fn contact_lanes(&self, tile: u32, edge: Edge) -> Vec<u32> {
        let v = match edge {
            Edge::Smooth => &self.geo.smooth[tile as usize],
            Edge::Rough => &self.geo.rough[tile as usize],
        };
        v.iter()
            .copied()
            .filter(|&l| self.lane_used[l as usize] != self.step)
            .collect()
    }

    /// Lanes beside (smooth side) any creatable slot, or a given slot.
    fn creation_lanes(&self, slot: Option<u32>) -> Vec<u32> {
        match slot {
            Some(s) => self.contact_lanes(s, Edge::Smooth),
            None => {
                let mut v = Vec::new();
                for &t in &self.geo.slots {
                    if self.creatable(t) {
                        v.extend(
                            self.geo.smooth[t as usize]
                                .iter()
                                .copied()
                                .filter(|&l| self.lane_used[l as usize] != self.step),
                        );
                    }
                }
                v.sort_unstable();
                v.dedup();
                v
            }
        }
    }

    /// The creatable slot served by a chosen creation lane.
    fn slot_for_lane(&self, lane: u32, slot: Option<u32>) -> u32 {
        if let Some(s) = slot {
            return s;
        }
        let w = self.geo.w as u32;
        let n = self.geo.tile.len() as u32;
        [lane.checked_sub(w), Some(lane + w).filter(|&t| t < n)]
            .into_iter()
            .flatten()
            .find(|&t| self.creatable(t))
            .expect("creation lane borders a free slot")
    }

    fn route(&mut self, terminals: &[Vec<u32>]) -> Result<Route, Refusal> {
        let step = self.step;
        let lane_used = &self.lane_used;
        let tile = &self.geo.tile;
        let free = |t: u32| tile[t as usize] == Tile::Lane && lane_used[t as usize] != step;
        self.router
            .route(terminals, &free)
            .ok_or(Refusal::Unroutable)
    }

    fn commit_merge(&mut self, m: Merge) {
        for &t in &m.region {
            self.set_lane(t);
        }
        let i = self.merges.len() as u32;
        self.log.push(U::MergePush);
        self.merges.push(m);
        self.push_event(Event::Merge(i));
    }

    fn do_split(&mut self, s: u32, w: u32, slot: Option<u32>) -> Result<(), Refusal> {
        self.check_spider(s)?;
        if w as usize >= self.diagram.wires.len()
            || !self.diagram.spider_wires[s as usize].contains(&w)
        {
            bail!("Split: wire {w} is not a wire of spider {s}");
        }
        if !self.holder_usable(s) {
            bail!("Split: the holder of {s} is missing, used this step, locked or closing (R5)");
        }
        let ws = self.wires[w as usize];
        if ws.realised || ws.copy != NONE {
            bail!("Split: wire {w} is realised or already has a copy");
        }
        if let Some(t) = slot {
            self.check_slot(t)?;
        }
        let h = self.spiders[s as usize].holder;
        let ht = self.patches[h as usize].tile;
        let side = self.contact_lanes(ht, Edge::Smooth);
        if side.is_empty() {
            return Err(Refusal::Unroutable);
        }
        let route = self.route_to_new_slot(side, slot)?;
        let tile = self.slot_for_lane(route.chosen[1], slot);
        let c = self.new_patch(PatchKind::Copy, s, w, NONE, tile);
        self.wire_mut(w).copy = c;
        self.touch(h);
        self.touch(c);
        let step = self.step;
        self.commit_merge(Merge {
            step,
            kind: MergeKind::Split,
            owner: s,
            region: route.tiles,
            contacts: vec![
                Contact {
                    patch: h,
                    edge: Edge::Smooth,
                    effect: Effect::Touch,
                },
                Contact {
                    patch: c,
                    edge: Edge::Smooth,
                    effect: Effect::Create,
                },
            ],
            t_port: None,
            s_source: None,
            realises: vec![],
        });
        Ok(())
    }

    fn do_move(&mut self, p: u32, slot: Option<u32>) -> Result<(), Refusal> {
        if p as usize >= self.patches.len() {
            bail!("Move: no patch {p}");
        }
        let pt = self.patches[p as usize];
        if !matches!(pt.kind, PatchKind::Holder | PatchKind::Copy) {
            bail!(
                "Move: only holders and copies move (patch {p} is {:?})",
                pt.kind
            );
        }
        if !self.patch_free_to_use(p) {
            bail!("Move: patch {p} is gone, used this step or closing (R5)");
        }
        if pt.kind == PatchKind::Holder && self.locked(pt.spider) {
            bail!("Move: the holder of {} is locked by a fix", pt.spider);
        }
        if let Some(t) = slot {
            self.check_slot(t)?;
        }
        let side = self.contact_lanes(pt.tile, Edge::Smooth);
        if side.is_empty() {
            return Err(Refusal::Unroutable);
        }
        let route = self.route_to_new_slot(side, slot)?;
        let tile = self.slot_for_lane(route.chosen[1], slot);
        let np = self.new_patch(pt.kind, pt.spider, pt.wire, NONE, tile);
        self.touch(p);
        self.touch(np);
        self.remove_patch(p);
        match pt.kind {
            PatchKind::Holder => self.spider_mut(pt.spider).holder = np,
            _ => self.wire_mut(pt.wire).copy = np,
        }
        let step = self.step;
        self.commit_merge(Merge {
            step,
            kind: MergeKind::Move,
            owner: pt.spider,
            region: route.tiles,
            contacts: vec![
                Contact {
                    patch: p,
                    edge: Edge::Smooth,
                    effect: Effect::Consume,
                },
                Contact {
                    patch: np,
                    edge: Edge::Smooth,
                    effect: Effect::Create,
                },
            ],
            t_port: None,
            s_source: None,
            realises: vec![],
        });
        Ok(())
    }

    fn do_close(&mut self, s: u32) -> Result<(), Refusal> {
        self.check_spider(s)?;
        let sp = self.spiders[s as usize];
        if sp.holder == NONE || sp.closed {
            bail!("Close: spider {s} has no holder or is closed");
        }
        if !self.complete(s) {
            bail!("Close: spider {s} has unrealised legs, missing T/S states or a pending fix");
        }
        if !self.r13_ok(s) {
            bail!("R13: spider {s} may not close before the spiders whose corrections reach it");
        }
        if self.patches[sp.holder as usize].closing {
            bail!("Close: already closing");
        }
        self.patch_mut(sp.holder).closing = true;
        self.mark_closed(s, sp.holder);
        Ok(())
    }

    fn mark_closed(&mut self, s: u32, patch: u32) {
        let step = self.step;
        let sm = self.spider_mut(s);
        sm.closed = true;
        sm.close_step = step;
        self.log.push(U::ClosingPush);
        self.closing.push(s);
        self.push_event(Event::Close {
            step,
            spider: s,
            patch,
        });
    }

    fn do_piece(
        &mut self,
        t: u32,
        legs: &[Leg],
        t_state: bool,
        s_state: bool,
    ) -> Result<(), Refusal> {
        self.check_spider(t)?;
        let d = &self.diagram;
        let sp = self.spiders[t as usize];
        if sp.closed {
            bail!("Piece: spider {t} is closed");
        }
        if legs.is_empty() && !t_state && !s_state {
            bail!("Piece: must touch a leg item or include a T or S state");
        }
        // Each leg realises a distinct item of t.
        let mut items: Vec<Realise> = Vec::with_capacity(legs.len());
        let mut terms: Vec<Vec<u32>> = Vec::with_capacity(legs.len() + 3);
        let mut contacts: Vec<Contact> = Vec::with_capacity(legs.len() + 1);
        let mut created_outputs: Vec<(u32, u32, Edge)> = Vec::new();
        let mut closes_by_holder: Vec<(u32, u32)> = Vec::new();

        let has_holder = sp.holder != NONE;
        if has_holder {
            if !self.holder_usable(t) {
                bail!("Piece: the holder of {t} is used this step, locked or closing (R5)");
            }
            let h = sp.holder;
            terms.push(self.contact_lanes(self.patches[h as usize].tile, Edge::Smooth));
            contacts.push(Contact {
                patch: h,
                edge: Edge::Smooth,
                effect: Effect::Touch,
            });
        }

        for &leg in legs {
            match leg {
                Leg::Copy(c) => {
                    if c as usize >= self.patches.len() {
                        bail!("Piece: no patch {c}");
                    }
                    let cp = self.patches[c as usize];
                    if cp.kind != PatchKind::Copy || !self.patch_free_to_use(c) {
                        bail!("Piece: patch {c} is not a usable copy (R5)");
                    }
                    let w = cp.wire;
                    let (a, b, had) = d.wires[w as usize];
                    let other = if cp.spider == a { b } else { a };
                    if other != t {
                        bail!("Piece: copy {c} may only be consumed by spider {other}");
                    }
                    if self.wires[w as usize].realised {
                        bail!("Piece: wire {w} is already realised");
                    }
                    items.push(Realise::Wire(w));
                    terms.push(self.contact_lanes(cp.tile, Edge::of(had)));
                    contacts.push(Contact {
                        patch: c,
                        edge: Edge::of(had),
                        effect: Effect::Consume,
                    });
                }
                Leg::Holder { s, wire } => {
                    self.check_spider(s)?;
                    if wire as usize >= d.wires.len() {
                        bail!("Piece: no wire {wire}");
                    }
                    let (a, b, had) = d.wires[wire as usize];
                    if !((a == s && b == t) || (a == t && b == s)) {
                        bail!("Piece: wire {wire} does not join {s} and {t}");
                    }
                    if !self.last_use_ok(s, wire) {
                        bail!("Piece: the holder of {s} cannot be given on its last use (legs, T/S, fix, R13 or R5)");
                    }
                    let h = self.spiders[s as usize].holder;
                    items.push(Realise::Wire(wire));
                    terms.push(self.contact_lanes(self.patches[h as usize].tile, Edge::of(had)));
                    contacts.push(Contact {
                        patch: h,
                        edge: Edge::of(had),
                        effect: Effect::Consume,
                    });
                    closes_by_holder.push((s, h));
                }
                Leg::Input(q) => {
                    if q as usize >= d.inputs.len() || d.inputs[q as usize].0 != t {
                        bail!("Piece: input {q} is not an input of spider {t}");
                    }
                    let p = self.input_patch[q as usize];
                    if p == NONE || !self.patch_free_to_use(p) {
                        bail!("Piece: input {q} is consumed or used this step");
                    }
                    let had = d.inputs[q as usize].1;
                    items.push(Realise::Input(q));
                    terms.push(self.contact_lanes(self.patches[p as usize].tile, Edge::of(had)));
                    contacts.push(Contact {
                        patch: p,
                        edge: Edge::of(had),
                        effect: Effect::Consume,
                    });
                }
                Leg::Output(q) => {
                    if q as usize >= d.outputs.len() || d.outputs[q as usize].0 != t {
                        bail!("Piece: output {q} is not an output of spider {t}");
                    }
                    let tile = self.board.idx(self.board.outputs[q as usize]) as u32;
                    if self.output_patch[q as usize] != NONE || self.occ[tile as usize] != 0 {
                        bail!("Piece: output {q} exists or its tile is occupied (R8)");
                    }
                    let had = d.outputs[q as usize].1;
                    items.push(Realise::Output(q));
                    terms.push(self.contact_lanes(tile, Edge::of(had)));
                    created_outputs.push((q, tile, Edge::of(had)));
                }
            }
        }
        let mut sorted = items.clone();
        sorted.sort_by_key(|r| match r {
            Realise::Wire(w) => (0, *w),
            Realise::Input(q) => (1, *q),
            Realise::Output(q) => (2, *q),
        });
        sorted.dedup();
        if sorted.len() != items.len() {
            bail!("Piece: two legs realise the same item");
        }
        if closes_by_holder
            .iter()
            .map(|x| x.0)
            .collect::<std::collections::HashSet<_>>()
            .len()
            != closes_by_holder.len()
        {
            bail!("Piece: the same holder given twice");
        }

        if t_state {
            if !d.needs_t(t) || sp.t_done {
                bail!("R11: spider {t} needs no T state now");
            }
            if !has_holder {
                bail!("Piece: a T piece needs a holder");
            }
            if sp.r10_wait != 0 {
                bail!("R10: spider {t} has a T piece before every spider s with t in corr(s) is closed");
            }
            let pin = self.pin_t_port;
            let ports: Vec<u32> = (0..self.factories.len())
                .filter(|&i| self.t_port_ready(i) && pin.is_none_or(|p| p as usize == i))
                .map(|i| self.geo.t_port_tile[i])
                .collect();
            if ports.is_empty() {
                bail!("R3/R6: no T port with stock is free this step");
            }
            terms.push(ports);
        }
        if s_state {
            if !d.needs_s(t) || sp.s_done {
                bail!("R11: spider {t} needs no S state now");
            }
            let ports: Vec<u32> = (0..self.s_used.len())
                .filter(|&i| self.s_ready(i))
                .map(|i| self.geo.s_tile[i])
                .collect();
            if ports.is_empty() {
                bail!("R3/R6: no S source is free this step");
            }
            terms.push(ports);
        }

        // No-holder exception.
        let exception = !has_holder;
        if exception {
            if d.needs_t(t) || items.len() as u32 != sp.legs_left || (d.needs_s(t) && !s_state) {
                bail!("Piece: spider {t} has no holder (Open it first) and this piece does not complete it");
            }
            if !self.r13_ok(t) {
                bail!("R13: spider {t} may not close yet");
            }
        }

        let route = self.route(&terms)?;
        let mut chosen = route.chosen.iter().copied();
        if has_holder {
            chosen.next();
        }
        for _ in legs {
            chosen.next();
        }
        let t_port = t_state.then(|| {
            let tile = chosen.next().unwrap();
            self.geo
                .t_port_tile
                .iter()
                .position(|&x| x == tile)
                .unwrap() as u32
        });
        let s_src = s_state.then(|| {
            let tile = chosen.next().unwrap();
            self.geo.s_tile.iter().position(|&x| x == tile).unwrap() as u32
        });

        // R9: the fixes of the next step must all be routable together.
        if t_state && self.settings.fix == FixHandling::Reserved {
            let mut next: Vec<u32> = self.t_now.clone();
            next.push(t);
            next.sort_unstable();
            if self.route_fixes(&next, &route.tiles).is_none() {
                // R9 depends on routing, like any region: not a cheap condition.
                return Err(Refusal::Unroutable);
            }
        }

        // Commit.
        let step = self.step;
        if has_holder {
            self.touch(sp.holder);
        }
        for c in contacts.iter().filter(|c| c.effect == Effect::Consume) {
            self.touch(c.patch);
            self.remove_patch(c.patch);
            let pt = self.patches[c.patch as usize];
            if pt.kind == PatchKind::Copy {
                self.wire_mut(pt.wire).copy = NONE;
            }
            if pt.kind == PatchKind::Input {
                self.set_input(pt.qubit, NONE);
            }
        }
        for &(q, tile, edge) in &created_outputs {
            let p = self.new_patch(PatchKind::Output, t, NONE, q, tile);
            self.touch(p);
            self.set_output(q, p);
            contacts.push(Contact {
                patch: p,
                edge,
                effect: Effect::Create,
            });
        }
        for &r in &items {
            if let Realise::Wire(w) = r {
                self.wire_mut(w).realised = true;
                let other = self.diagram.other(w, t);
                self.spider_mut(other).legs_left -= 1;
            }
            self.spider_mut(t).legs_left -= 1;
        }
        for &(s, h) in &closes_by_holder {
            self.spider_mut(s).holder = NONE;
            self.mark_closed(s, h);
        }
        if let Some(i) = t_port {
            self.use_t(i);
            self.factory_mut(i).stock -= 1;
            let fs = if self.settings.fix == FixHandling::Reserved {
                step + 1
            } else {
                0
            };
            let sm = self.spider_mut(t);
            sm.t_done = true;
            sm.fix_step = fs;
            if fs != 0 {
                self.log.push(U::TNowPush);
                self.t_now.push(t);
            }
        }
        if let Some(i) = s_src {
            self.use_s(i);
            self.spider_mut(t).s_done = true;
        }
        if exception {
            self.mark_closed(t, NONE);
        }
        self.commit_merge(Merge {
            step,
            kind: MergeKind::Piece,
            owner: t,
            region: route.tiles,
            contacts,
            t_port,
            s_source: s_src,
            realises: items,
        });
        Ok(())
    }

    /// Route the fix merges of `spiders` (sorted, fallback order) on empty
    /// lanes, each to its own S source. `extra_holder_free` lists tiles
    /// irrelevant here (kept for clarity of the call site). Returns the
    /// routes and S sources if all succeed.
    fn route_fixes(&mut self, spiders: &[u32], _region_now: &[u32]) -> Option<Vec<(Route, u32)>> {
        let n_tiles = self.geo.tile.len();
        let mut used = vec![false; n_tiles];
        let mut s_taken = vec![false; self.geo.s_tile.len()];
        let mut out = Vec::with_capacity(spiders.len());
        for &t in spiders {
            let h = self.spiders[t as usize].holder;
            if h == NONE {
                return None;
            }
            let ht = self.patches[h as usize].tile;
            let contact: Vec<u32> = self.geo.smooth[ht as usize].clone();
            let ports: Vec<u32> = (0..self.geo.s_tile.len())
                .filter(|&i| !s_taken[i])
                .map(|i| self.geo.s_tile[i])
                .collect();
            let tile = &self.geo.tile;
            let u = &used;
            let free = |x: u32| tile[x as usize] == Tile::Lane && !u[x as usize];
            let route = self.router.route(&[contact, ports], &free)?;
            let port_tile = route.chosen[1];
            let si = (0..self.geo.s_tile.len())
                .find(|&i| !s_taken[i] && self.geo.s_tile[i] == port_tile)?;
            s_taken[si] = true;
            for &x in &route.tiles {
                used[x as usize] = true;
            }
            out.push((route, si as u32));
        }
        Some(out)
    }

    fn do_end_step(&mut self) -> Result<(), Refusal> {
        let step = self.step;
        // Holders closed by Close are measured out now.
        let closing = self.closing.clone();
        for &s in &closing {
            let h = self.spiders[s as usize].holder;
            if h != NONE && self.patches[h as usize].closing {
                self.remove_patch(h);
                self.patch_mut(h).closing = false;
                self.spider_mut(s).holder = NONE;
            }
        }
        // Their corrections are known from the next step on (R10, R13).
        for &v in &closing {
            for &w in &self.diagram.r10_succ[v as usize].clone() {
                self.spider_mut(w).r10_wait -= 1;
            }
            for &u in &self.diagram.r13_succ[v as usize].clone() {
                self.spider_mut(u).r13_wait -= 1;
            }
        }
        self.log.push(U::ClosingSet(closing));
        self.closing.clear();
        // Factory timers.
        for i in 0..self.factories.len() {
            let tp = &self.board.t_ports[i];
            let (rate, storage) = (tp.rate, tp.storage);
            let f = self.factory_mut(i as u32);
            f.timer = f.timer.saturating_sub(1);
            if f.timer == 0 {
                f.stock = (f.stock + 1).min(storage);
                f.timer = rate;
            }
        }
        self.push_event(Event::EndStep { step });
        self.log.push(U::Step(step));
        self.dead_epoch += 1;
        self.step = step + 1;
        // Forced fix merges for last step's T pieces.
        let fixes = std::mem::take(&mut self.t_now);
        self.log.push(U::TNowSet(fixes.clone()));
        // Same order as the R9 check: by spider.
        let mut fixes = fixes;
        fixes.sort_unstable();
        if !fixes.is_empty() {
            let routes = self
                .route_fixes(&fixes, &[])
                .expect("R9 was checked when the T pieces ran");
            for (&t, (route, si)) in fixes.iter().zip(routes) {
                let h = self.spiders[t as usize].holder;
                self.touch(h);
                self.use_s(si);
                let st = self.step;
                self.commit_merge(Merge {
                    step: st,
                    kind: MergeKind::Fix,
                    owner: t,
                    region: route.tiles,
                    contacts: vec![Contact {
                        patch: h,
                        edge: Edge::Smooth,
                        effect: Effect::Touch,
                    }],
                    t_port: None,
                    s_source: Some(si),
                    realises: vec![],
                });
            }
        }
        Ok(())
    }

    /// Every legal action of every kind (cheap conditions), then End step.
    pub fn all_legal(&self) -> Vec<Action> {
        let mut v: Vec<Action> = KINDS.iter().flat_map(|&k| self.legal(k)).collect();
        v.push(Action::EndStep);
        v
    }

    /// A hashable fingerprint of the whole state (tests of undo).
    pub fn fingerprint(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.step.hash(&mut h);
        self.occ.hash(&mut h);
        self.lane_used.hash(&mut h);
        self.slot_freed.hash(&mut h);
        self.patches.hash(&mut h);
        self.spiders.hash(&mut h);
        self.wires.hash(&mut h);
        self.input_patch.hash(&mut h);
        self.output_patch.hash(&mut h);
        self.factories.hash(&mut h);
        self.t_used.hash(&mut h);
        self.s_used.hash(&mut h);
        self.merges.hash(&mut h);
        self.events.hash(&mut h);
        self.closing.hash(&mut h);
        self.t_now.hash(&mut h);
        h.finish()
    }
}
