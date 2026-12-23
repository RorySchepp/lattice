//! `lattice_weave._core`: the Rust core of Lattice Weave for Python.
//!
//! Every function takes and returns JSON text (the repository's file
//! formats), so the Python side (`lattice_weave.core`) is a thin layer and
//! training can call the packer many times without files. Long calls
//! release the GIL.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{json, Value};

use lattice_weave::board::FACTORY_PERIOD;
use lattice_weave::diagram::Diagram;
use lattice_weave::generate::{self, FamilySpec, Pattern};
use lattice_weave::onepass;
use lattice_weave::volume::PackOptions;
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
        n_t: if v["t_factories"] == "every" {
            generate::EVERY_PORT
        } else {
            uo(&v, "t_factories", 2) as usize
        },
        period: period(&v),
    })
    .map_err(err)?;
    Ok(b.to_json())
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

/// The slots an order needs on a board with a lane spot
/// ([`lattice_weave::guarantee::slots`]).
#[pyfunction]
fn order_slots(diagram: &str, order: Vec<u32>) -> PyResult<usize> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    Ok(lattice_weave::guarantee::slots(&d, &order))
}

/// Has the board a lane tile a spider can do all it has to from
/// (`fresh::lane_spots`)?
#[pyfunction]
fn has_lane_spot(board: &str) -> PyResult<bool> {
    let b = Board::from_json(board).map_err(err)?;
    Ok(!lattice_weave::fresh::lane_spots(&b, 1).is_empty())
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

/// Pack one board in one order (spider ids; any left out come last). Returns
/// the pack as a lattice-schedule without instructions. ValueError: why it
/// did not pack.
#[pyfunction]
#[pyo3(signature = (diagram, board, order, max_steps=0, proof_only=false))]
fn pack(
    py: Python<'_>,
    diagram: &str,
    board: &str,
    order: Vec<u32>,
    max_steps: u32,
    proof_only: bool,
) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let b = Board::from_json(board).map_err(err)?;
    if let Some(p) = b.validate().first() {
        return Err(err(format!("the board is invalid: {p}")));
    }
    let o = PackOptions {
        max_steps,
        proof_only,
    };
    let p = py
        .detach(|| onepass::pack(&d, &b, &order, &o))
        .map_err(|e| err(format!("packing failed ({e})")))?;
    let volume = p.to_json(&b.to_json(), diagram).map_err(err)?;
    Ok(volume.to_string())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(board_check, m)?)?;
    m.add_function(wrap_pyfunction!(board_family, m)?)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_order, m)?)?;
    m.add_function(wrap_pyfunction!(order_width, m)?)?;
    m.add_function(wrap_pyfunction!(order_slots, m)?)?;
    m.add_function(wrap_pyfunction!(has_lane_spot, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_needs, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_route, m)?)?;
    Ok(())
}
