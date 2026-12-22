//! `lattice_weave._core`: the Rust core of Lattice Weave for Python.
//!
//! Every function takes and returns JSON text (the repository's file
//! formats), so the Python side (`lattice_weave.core`) is a thin layer and
//! a learning loop can call the packer many times without files. Long
//! calls release the GIL.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{json, Value};

use lattice_weave::board::FACTORY_PERIOD;
use lattice_weave::diagram::Diagram;
use lattice_weave::generate::{self, FamilySpec, Pattern};
use lattice_weave::volume::{
    pack_all, PackOptions, DEFAULT_ROUTE_COSTS, NET_FEATURES, NET_HIDDEN, NET_LEN, ROUTE_FEATURES,
};
use lattice_weave::Board;

fn err(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn parse(text: &str) -> PyResult<Value> {
    serde_json::from_str(text).map_err(err)
}

fn uo(v: &Value, k: &str, default: u64) -> u64 {
    v[k].as_u64().unwrap_or(default)
}

/// The steps a T factory takes per state (`period`, at least 1).
fn period(v: &Value) -> u32 {
    uo(v, "period", FACTORY_PERIOD as u64).max(1) as u32
}

fn pattern(v: &Value, k: &str) -> PyResult<Pattern> {
    match v[k].as_str().unwrap_or("single") {
        "single" => Ok(Pattern::Single),
        "paired" => Ok(Pattern::Paired),
        s => Err(err(format!(
            "{k}: unknown pattern {s:?} (single or paired)"
        ))),
    }
}

/// The board checks (B1--B3): one line per problem, none for a valid board.
#[pyfunction]
fn board_check(board: &str) -> PyResult<Vec<String>> {
    let b = Board::from_json(board).map_err(err)?;
    Ok(b.validate().iter().map(|v| v.to_string()).collect())
}

/// The board as text, one row per line.
#[pyfunction]
fn board_render(board: &str) -> PyResult<String> {
    Ok(Board::from_json(board).map_err(err)?.render())
}

/// A board of the family: `spec` is JSON with cols, rows (single or
/// paired), c, r, inputs, t_factories and period (steps per T state).
#[pyfunction]
fn board_family(spec: &str) -> PyResult<String> {
    let v = parse(spec)?;
    let b = generate::family(&FamilySpec {
        cols: pattern(&v, "cols")?,
        rows: pattern(&v, "rows")?,
        c: uo(&v, "c", 4) as usize,
        r: uo(&v, "r", 4) as usize,
        n_in: uo(&v, "inputs", 1) as usize,
        n_t: uo(&v, "t_factories", 2) as usize,
        period: period(&v),
    })
    .map_err(err)?;
    Ok(b.to_json())
}

/// Router costs: one finite weight per feature (`None`: the default
/// weights, [`DEFAULT_ROUTE_COSTS`]), then the price network's, if any.
fn check_costs(c: Option<Vec<f64>>) -> PyResult<([f64; 7], Option<Vec<f32>>)> {
    let Some(c) = c else {
        return Ok((DEFAULT_ROUTE_COSTS, None));
    };
    if let Some(x) = c.iter().find(|x| !x.is_finite()) {
        return Err(err(format!("route_costs must be finite numbers, not {x}")));
    }
    let n = ROUTE_FEATURES.len();
    if c.len() != n && c.len() != n + NET_LEN {
        return Err(err(format!(
            "route_costs needs {n} weights ({}), or those and a price network's {NET_LEN}, not {}",
            ROUTE_FEATURES.join(", "),
            c.len()
        )));
    }
    let (w, net) = c.split_at(n);
    let net = (!net.is_empty()).then(|| net.iter().map(|&x| x as f32).collect());
    Ok((w.try_into().expect("one weight per feature"), net))
}

/// The features a price network reads, and its hidden width.
#[pyfunction]
fn price_net_shape() -> (Vec<&'static str>, usize) {
    (NET_FEATURES.to_vec(), NET_HIDDEN)
}

/// The greedy spider order, fixed before packing
/// ([`lattice_weave::guarantee::greedy_order`]).
#[pyfunction]
#[pyo3(signature = (diagram, seed=None))]
fn greedy_order(diagram: &str, seed: Option<u64>) -> PyResult<Vec<u32>> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    Ok(lattice_weave::guarantee::greedy_order(&d, seed))
}

/// The most spiders an order holds open at once
/// ([`lattice_weave::guarantee::width`]).
#[pyfunction]
fn order_width(diagram: &str, order: Vec<u32>) -> PyResult<usize> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    Ok(lattice_weave::guarantee::width(&d, &order))
}

/// The empty layers each kind of connection needs in the worst case on a
/// board (JSON), as `fresh::needs`. ValueError: a case with no route.
#[pyfunction]
fn fresh_needs(py: Python<'_>, board: &str, most: usize) -> PyResult<String> {
    let b = Board::from_json(board).map_err(err)?;
    let n = py
        .detach(|| lattice_weave::fresh::needs(&b, most))
        .map_err(err)?;
    Ok(
        json!({"plain": n.plain, "hadamard": n.hadamard, "t": n.t, "s": n.s, "turn": n.turn})
            .to_string(),
    )
}

/// One route through `layers` empty layers with a column on every slot
/// (`fresh::route`): goal {"kind": wire|t|s|turn, "to", "frame", "hadamard"};
/// null when there is none.
#[pyfunction]
fn fresh_route(
    board: &str,
    from: (usize, usize),
    frame: u8,
    goal: &str,
    layers: usize,
) -> PyResult<String> {
    use lattice_weave::fresh::{route, Goal};
    let b = Board::from_json(board).map_err(err)?;
    let g = parse(goal)?;
    let tile = |x: usize, y: usize| {
        if x < b.width && y < b.height {
            Ok(y * b.width + x)
        } else {
            Err(err(format!("({x}, {y}) is off the board")))
        }
    };
    let bit = (uo(&g, "frame", 0) & 1) as u8;
    let goal = match g["kind"].as_str().unwrap_or("") {
        "wire" => Goal::Wire {
            to: tile(
                uo(&g["to"], "x", u64::from(u32::MAX)) as usize,
                uo(&g["to"], "y", u64::from(u32::MAX)) as usize,
            )?,
            frame: bit,
            hadamard: g["hadamard"].as_bool().unwrap_or(false),
        },
        "t" => Goal::T,
        "s" => Goal::S,
        "turn" => Goal::Turn { frame: bit },
        k => return Err(err(format!("unknown goal {k:?}"))),
    };
    let live: Vec<bool> = b
        .tiles
        .iter()
        .map(|&t| t == lattice_weave::Tile::Slot)
        .collect();
    let r = route(&b, &live, tile(from.0, from.1)?, frame & 1, goal, layers);
    Ok(r.map_or(Value::Null, |r| {
        json!({
            "cells": r.cells.iter().map(|&(i, l)| [i % b.width, i / b.width, l]).collect::<Vec<_>>(),
            "meets": [r.meets % b.width, r.meets / b.width],
            "layer": r.layer,
        })
    })
    .to_string())
}

/// The names of the cell features `route_costs` weighs, in order.
#[pyfunction]
fn route_features() -> Vec<&'static str> {
    ROUTE_FEATURES.to_vec()
}

/// Pack every board with every order, in parallel, and keep the smallest
/// volume (ties: fewer steps, fewer cells, then the earlier job; jobs run
/// board by board, each board's orders in turn). `boards` are board files,
/// `orders` lists of spider ids (any left out come last). With `prune`, a pack stops once it cannot
/// beat the best volume so far (its error then starts "over the volume to
/// beat"). Returns JSON: `{"best": job index or null, "volume": the best
/// pack as a lattice-schedule without instructions or null, "jobs":
/// [{"board", "volume", "steps", "error"}]}`.
#[pyfunction]
#[pyo3(signature = (diagram, boards, orders, max_steps=0, route_costs=None, threads=0, prune=true, proof_only=false))]
#[allow(clippy::too_many_arguments)]
fn pack(
    py: Python<'_>,
    diagram: &str,
    boards: Vec<String>,
    orders: Vec<Vec<u32>>,
    max_steps: u32,
    route_costs: Option<Vec<f64>>,
    threads: usize,
    prune: bool,
    proof_only: bool,
) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let bs: Vec<Board> = boards
        .iter()
        .map(|t| Board::from_json(t))
        .collect::<Result<_, _>>()
        .map_err(err)?;
    for b in &bs {
        if let Some(p) = b.validate().first() {
            return Err(err(format!("a board is invalid: {p}")));
        }
    }
    let (route_costs, net) = check_costs(route_costs)?;
    let o = PackOptions {
        max_steps,
        route_costs,
        price_net: net.as_deref(),
        proof_only,
        ..PackOptions::default()
    };
    let jobs: Vec<(&Board, &[u32])> = bs
        .iter()
        .flat_map(|b| orders.iter().map(move |o| (b, o.as_slice())))
        .collect();
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        threads
    };
    let res = py.detach(|| pack_all(&d, &jobs, &o, threads, prune));
    let best = res
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            let p = r.as_ref().ok()?;
            Some(((p.volume, p.steps, p.cells_used, i), p))
        })
        .min_by_key(|x| x.0)
        .map(|(k, p)| (k.3, p));
    let n = orders.len().max(1);
    let rows: Vec<Value> = res
        .iter()
        .enumerate()
        .map(|(i, r)| {
            json!({
                "board": i / n,
                "volume": r.as_ref().ok().map(|p| p.volume),
                "steps": r.as_ref().ok().map(|p| p.steps),
                "error": r.as_ref().err(),
            })
        })
        .collect();
    let volume = match best {
        Some((i, p)) => p.to_json(&bs[i / n].to_json(), diagram).map_err(err)?,
        None => Value::Null,
    };
    Ok(json!({"best": best.map(|b| b.0), "volume": volume, "jobs": rows}).to_string())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(board_check, m)?)?;
    m.add_function(wrap_pyfunction!(board_render, m)?)?;
    m.add_function(wrap_pyfunction!(board_family, m)?)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(route_features, m)?)?;
    m.add_function(wrap_pyfunction!(price_net_shape, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_order, m)?)?;
    m.add_function(wrap_pyfunction!(order_width, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_needs, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_route, m)?)?;
    Ok(())
}
