//! What a pack takes and gives: its options and the router's cell costs,
//! the packed volume and its JSON, and many packs run in parallel.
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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde_json::{json, Value};

use crate::board::Board;
use crate::diagram::Diagram;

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

#[derive(Clone, Copy, Debug)]
pub struct PackOptions<'a> {
    /// Give up once more than this many layers are needed (0: no limit).
    pub max_steps: u32,
    /// Give up once the volume must exceed this shared bound, which other
    /// packs running at the same time may lower ([`pack_all`]). A pack whose
    /// volume would tie or beat it is never stopped.
    pub beat: Option<&'a AtomicU64>,
    /// The router's cell costs, one weight per [`ROUTE_FEATURES`] entry: a
    /// cell of the built volume costs `max(0.05, 1 + Σ θᵢ·fᵢ)`. All zeros
    /// price every built cell alike.
    pub route_costs: [f64; 7],
    /// A network that scales those costs, [`NET_LEN`] weights over
    /// [`NET_FEATURES`] (one hidden layer of [`NET_HIDDEN`]).
    pub price_net: Option<&'a [f32]>,
    /// Take every route from the proof ([`crate::fresh`]) and never search
    /// (for tests).
    pub proof_only: bool,
}

impl Default for PackOptions<'_> {
    fn default() -> Self {
        PackOptions {
            max_steps: 0,
            beat: None,
            route_costs: DEFAULT_ROUTE_COSTS,
            price_net: None,
            proof_only: false,
        }
    }
}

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
/// ([`PackOptions::route_costs`]), each in `0..=1`:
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

/// What the price network reads of a cell, each in `0..=1`: the
/// [`ROUTE_FEATURES`], then
/// - `demand`: wires open spiders still owe, weighed by nearness to their
///   columns;
/// - `between`: how much it lies on the way between columns that owe one
///   another a wire;
/// - `free_slots`: share of the slots within two tiles that are free;
/// - `beside_column`: share of its 4 neighbour tiles that hold a column;
/// - `port_need`: nearness to a T port, times the share of T still to take;
/// - `waiting`: share of the spiders not yet placed;
/// - `slots_taken`: share of the board's slots that hold a column;
/// - `near_top`: `1 / (1 + layers below the top)`;
/// - `new_layer`: layers above the built volume, as a share of the spare.
pub const NET_FEATURES: [&str; 16] = [
    "height",
    "top_layer",
    "slot",
    "port",
    "beside_port",
    "crowd_plane",
    "crowd_vertical",
    "demand",
    "between",
    "free_slots",
    "beside_column",
    "port_need",
    "waiting",
    "slots_taken",
    "near_top",
    "new_layer",
];
pub const NET_HIDDEN: usize = 16;
/// Weights of a price network.
pub const NET_LEN: usize = NET_HIDDEN * (NET_FEATURES.len() + 2) + 1;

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

/// Pack each job (a board and a spider order) on `threads` threads; the
/// results come back in the jobs' order. With `prune`, a pack stops once its
/// volume must exceed the smallest any pack has reached, so one that ties or
/// wins is never stopped. `base` gives the other options.
pub fn pack_all(
    d: &Diagram,
    jobs: &[(&Board, &[u32])],
    base: &PackOptions,
    threads: usize,
    prune: bool,
) -> Vec<Result<Packed, String>> {
    let (next, beat) = (AtomicUsize::new(0), AtomicU64::new(u64::MAX));
    let o = PackOptions {
        beat: prune.then_some(&beat),
        ..*base
    };
    let mut out: Vec<Option<Result<Packed, String>>> = (0..jobs.len()).map(|_| None).collect();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads.clamp(1, jobs.len().max(1)))
            .map(|_| {
                sc.spawn(|| {
                    let mut got = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((b, order)) = jobs.get(i) else { break };
                        let r = crate::onepass::pack(d, b, order, &o);
                        if let Ok(p) = &r {
                            beat.fetch_min(p.volume, Ordering::Relaxed);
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
