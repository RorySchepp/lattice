//! What a pack takes and gives: its options, the router's learned cell
//! costs, the packed volume and its JSON.
//!
//! The volume is a grid of cells `(x, y, t)`, `1 <= t <= steps`. Every cell
//! is a block of lattice-surgery block diagrams: three basis letters (x, y, t
//! boundaries), not all equal, with no link along the odd axis. A link's
//! *frame* is one bit: which of the two axes across it carries the X boundary
//! (see [`enc`]). A straight cell keeps the frame, a turn changes it by
//! [`tc`], a junction (three or more links, on two axes) pins every link's X
//! boundary to its normal, a Hadamard pipe flips it, and inputs and outputs
//! pin it to their Hadamard flag.

use std::collections::HashMap;

use serde_json::{json, Value};

/// The two axes across a link along each axis.
const PERP: [[u8; 2]; 3] = [[1, 2], [0, 2], [0, 1]];

/// Frame bit of a link along `a` whose X boundary is normal to `chi`.
pub(crate) fn enc(a: u8, chi: u8) -> u8 {
    u8::from(PERP[a as usize][0] != chi)
}

/// Frame change between the two links of a two-link cell.
pub(crate) fn tc(a1: u8, a2: u8) -> u8 {
    if a1 == a2 {
        0
    } else {
        let n = 3 - a1 - a2;
        enc(a1, n) ^ enc(a2, n)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PackOptions {
    /// Give up once more than this many layers are needed (0: no limit).
    pub max_steps: u32,
    /// Take every route from the proof ([`crate::fresh`]) and never search
    /// (for tests).
    pub proof_only: bool,
}

/// The router's learned weights θ: a cell of the built volume costs
/// `max(0.05, 1 + Σ θᵢ·fᵢ)` over these features, each in `0..=1`:
/// - height above the oldest layer the search sees, as a share of the
///   window's built layers;
/// - in the top built layer (where columns start);
/// - the tile is a slot; the tile is a T port (else a lane);
/// - next to a T port tile;
/// - share of the 4 neighbours in its layer that are owned;
/// - share of the cells above and below that are owned.
pub(crate) const ROUTE_COSTS: [f64; 7] = [
    1.1114575730439646,
    13.656963275177223,
    -5.2265050845259555,
    2.115016470715648,
    1.2284022944811688,
    11.903612706144933,
    4.06818217321073,
];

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
    /// A free T's: the step at whose end the patch off the board, its S fix
    /// made, is measured out.
    pub done: Option<u32>,
}

/// One spider's part of the volume.
#[derive(Clone, Debug)]
pub(crate) struct Region {
    /// Cells owned, and the pipes between them (cell pairs).
    pub(crate) cells: Vec<u32>,
    pub(crate) pipes: Vec<(u32, u32)>,
    pub(crate) end: u32,
}

/// One logged job.
#[derive(Clone, Debug)]
pub struct Job {
    pub spider: u32,
    pub what: String,
    pub top: u32,
    pub cells: usize,
}

/// A packed volume.
#[derive(Clone, Debug)]
pub struct Packed {
    pub width: usize,
    pub height: usize,
    pub steps: u32,
    pub volume: u64,
    pub cells_used: usize,
    pub jobs: Vec<Job>,
    pub(crate) spiders: Vec<Region>,
    pub(crate) hpipes: Vec<(u32, u32, u32)>,
    pub(crate) injections: Vec<Injection>,
    /// The tile each qubit's output ended on.
    pub(crate) outputs: Vec<u32>,
    /// Hadamard flag per wire.
    pub(crate) had: Vec<bool>,
    /// Block type per cell: letters for its x, y and t boundaries.
    pub(crate) kinds: HashMap<u32, [u8; 3]>,
}

impl Packed {
    fn xyt(&self, c: u32) -> [u32; 3] {
        let a = (self.width * self.height) as u32;
        let xy = c % a;
        [xy % self.width as u32, xy / self.width as u32, c / a + 1]
    }

    /// The packed volume as a `lattice-schedule` file without its instructions
    /// (the Python schedule writer adds them): board, diagram, every spider's cells and
    /// pipes, the Hadamard pipe of each wire, the injections.
    pub fn to_json(&self, board_json: &str, diagram_json: &str) -> Result<Value, String> {
        let mut board: Value = serde_json::from_str(board_json).map_err(|e| e.to_string())?;
        // The schedule's board says where each output ended.
        let w = self.width as u32;
        board["outputs"] = json!(self
            .outputs
            .iter()
            .map(|&xy| [xy % w, xy / w])
            .collect::<Vec<_>>());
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
                if let Some(t) = i.done {
                    o["done"] = json!(t);
                }
                o
            })
            .collect();
        Ok(json!({
            "format": "lattice-schedule",
            "version": 5,
            "blocks": "letters per cell for its x, y, t boundaries; qubit patches at inputs and outputs have X boundaries on their x faces",
            "order": "given",
            "steps": self.steps,
            "volume": self.volume,
            "cells_used": self.cells_used,
            "board": board,
            "diagram": diagram,
            "spiders": spiders,
            "wires": wires,
            "injections": inj,
            "jobs": self.jobs.iter().map(|j| json!({"spider": j.spider, "job": j.what, "top": j.top})).collect::<Vec<_>>(),
        }))
    }
}
