//! The core as one function, [`call`], for its two hosts: Python
//! (`crates/weave-py`) and the web page (`crates/weave-web`). Both pass a
//! name and JSON arguments on as they are, so a function added here is in
//! both. `lattice_weave.core` is the Python side, with the documentation.

use serde_json::{json, Value};

use crate::diagram::Diagram;
use crate::generate::{self, FamilySpec, Pattern};
use crate::volume::PackOptions;
use crate::{fresh, guarantee, onepass, Board, Tile};

fn msg(e: impl ToString) -> String {
    e.to_string()
}

fn uo(v: &Value, default: u64) -> u64 {
    v.as_u64().unwrap_or(default)
}

fn diagram(v: &Value) -> Result<Diagram, String> {
    Diagram::from_json(v.as_str().unwrap_or("")).map_err(msg)
}

fn board(v: &Value) -> Result<Board, String> {
    Board::from_json(v.as_str().unwrap_or("")).map_err(msg)
}

fn order(v: &Value) -> Result<Vec<u32>, String> {
    serde_json::from_value(v.clone()).map_err(|e| format!("not an order: {e}"))
}

fn pattern(v: &Value) -> Result<Pattern, String> {
    match v.as_str().unwrap_or("single") {
        "single" => Ok(Pattern::Single),
        "paired" => Ok(Pattern::Paired),
        s => Err(format!("unknown pattern {s:?} (single or paired)")),
    }
}

/// Calls the function `name`. Diagrams and boards are the text of their
/// files, everything else plain JSON; arguments left out are null.
pub fn call(name: &str, args: &[Value]) -> Result<Value, String> {
    let a = |i: usize| args.get(i).unwrap_or(&Value::Null);
    Ok(match name {
        "board_check" => {
            let problems = board(a(0))?.validate();
            json!(problems.iter().map(msg).collect::<Vec<_>>())
        }
        "board_family" => {
            let v = a(0);
            let b = generate::family(&FamilySpec {
                cols: pattern(&v["cols"]).map_err(|e| format!("cols: {e}"))?,
                rows: pattern(&v["rows"]).map_err(|e| format!("rows: {e}"))?,
                c: uo(&v["c"], 4) as usize,
                r: uo(&v["r"], 4) as usize,
                n_in: uo(&v["inputs"], 1) as usize,
                t_ports: v["t_ports"].as_bool().unwrap_or(true),
            })
            .map_err(msg)?;
            serde_json::from_str(&b.to_json()).map_err(msg)?
        }
        "greedy_order" => json!(guarantee::greedy_order(&diagram(a(0))?, a(1).as_u64())),
        "order_width" => json!(guarantee::width(&diagram(a(0))?, &order(a(1))?)),
        "order_slots" => json!(guarantee::slots(&diagram(a(0))?, &order(a(1))?)),
        "has_lane_spot" => json!(!fresh::lane_spots(&board(a(0))?, 1).is_empty()),
        "fresh_needs" => {
            let n = fresh::needs(&board(a(0))?, uo(a(1), 6) as usize).map_err(msg)?;
            json!({"plain": n.plain, "hadamard": n.hadamard, "t": n.t, "s": n.s, "turn": n.turn})
        }
        "fresh_route" => fresh_route(&board(a(0))?, a(1), a(2), a(3), uo(a(4), 0) as usize)?,
        "pack" => {
            let (d, b) = (diagram(a(0))?, board(a(1))?);
            if let Some(p) = b.validate().first() {
                return Err(format!("the board is invalid: {p}"));
            }
            let o = PackOptions {
                max_steps: uo(a(3), 0) as u32,
                proof_only: a(4).as_bool().unwrap_or(false),
            };
            let p = onepass::pack(&d, &b, &order(a(2))?, &o)
                .map_err(|e| format!("packing failed ({e})"))?;
            p.to_json(&b.to_json(), a(0).as_str().unwrap_or(""))
                .map_err(msg)?
        }
        _ => return Err(format!("the core has no function {name:?}")),
    })
}

/// One route through `layers` empty layers with a column on every slot
/// ([`fresh::route`]), null when there is none.
fn fresh_route(
    b: &Board,
    from: &Value,
    frame: &Value,
    goal: &Value,
    layers: usize,
) -> Result<Value, String> {
    let tile = |p: &Value| match (p[0].as_u64(), p[1].as_u64()) {
        (Some(x), Some(y)) if (x as usize) < b.width && (y as usize) < b.height => {
            Ok(y as usize * b.width + x as usize)
        }
        _ => Err(format!("{p} is off the board")),
    };
    let bit = |v: &Value| (uo(v, 0) & 1) as u8;
    let to = match goal["kind"].as_str().unwrap_or("") {
        "wire" => fresh::Goal::Wire {
            to: tile(&goal["to"])?,
            frame: bit(&goal["frame"]),
            hadamard: goal["hadamard"].as_bool().unwrap_or(false),
        },
        "t" => fresh::Goal::T,
        "s" => fresh::Goal::S,
        "turn" => fresh::Goal::Turn {
            frame: bit(&goal["frame"]),
        },
        k => return Err(format!("unknown goal {k:?}")),
    };
    let live: Vec<bool> = b.tiles.iter().map(|&t| t == Tile::Slot).collect();
    let r = fresh::route(b, &live, tile(from)?, bit(frame), to, layers);
    Ok(r.map_or(Value::Null, |r| {
        json!({
            "cells": r.cells.iter().map(|&(i, l)| [i % b.width, i / b.width, l]).collect::<Vec<_>>(),
            "meets": [r.meets % b.width, r.meets / b.width],
            "layer": r.layer,
        })
    }))
}

/// [`call`] with its arguments as the text of a JSON list, answering in JSON
/// text.
pub fn call_text(name: &str, args: &str) -> Result<String, String> {
    let args: Vec<Value> = serde_json::from_str(args).map_err(msg)?;
    call(name, &args).map(|v| v.to_string())
}
