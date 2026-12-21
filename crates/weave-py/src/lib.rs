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
use lattice_weave::place::{self as packer, NetOrder, Order, OrderLog, PlaceOptions};
use lattice_weave::search::{self as board_search, Key, SearchOptions};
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

fn parse_order(order: &str, given: Option<Vec<u32>>) -> PyResult<Option<Order>> {
    if let Some(g) = given {
        return Ok(Some(Order::Given(g.into())));
    }
    Ok(match order {
        "all" => None,
        "greedy" => Some(Order::Greedy),
        "frontier" => Some(Order::Frontier),
        "index" => Some(Order::Index),
        s => match s.strip_prefix("shuffled-").unwrap_or(s).parse() {
            Ok(seed) => Some(Order::Shuffled(seed)),
            Err(_) => return Err(err(format!("unknown order {s:?}"))),
        },
    })
}

/// A learned step-by-step order: one finite weight per step feature.
fn learned(w: Vec<f64>) -> PyResult<Order> {
    let n = packer::STEP_FEATURES.len();
    if w.len() != n {
        return Err(err(format!(
            "step_weights needs {n} weights ({}), not {}",
            packer::STEP_FEATURES.join(", "),
            w.len()
        )));
    }
    if let Some(x) = w.iter().find(|x| !x.is_finite()) {
        return Err(err(format!("step_weights must be finite numbers, not {x}")));
    }
    Ok(Order::Learned(w.into()))
}

/// One order of a JSON list for `pack` and `trace`: a name, a spider
/// priority list, `{"step_weights": [...]}` or `{"net_weights": [...],
/// "temp": t, "seed": s}` (per spider of the `n`, the step features'
/// weights then a bias).
fn order_value(x: &Value, n: usize) -> PyResult<Order> {
    match x {
        Value::String(s) if s != "all" => Ok(parse_order(s, None)?.expect("not all")),
        Value::Array(_) => Ok(Order::Given(
            serde_json::from_value::<Vec<u32>>(x.clone())
                .map_err(err)?
                .into(),
        )),
        Value::Object(m) if m.contains_key("step_weights") => {
            learned(serde_json::from_value(m["step_weights"].clone()).map_err(err)?)
        }
        Value::Object(m) if m.contains_key("net_weights") => {
            let w: Vec<f64> = serde_json::from_value(m["net_weights"].clone()).map_err(err)?;
            if w.len() != n * packer::NET_STRIDE {
                return Err(err(format!(
                    "net_weights needs {} per spider ({} spiders), not {} in all",
                    packer::NET_STRIDE,
                    n,
                    w.len()
                )));
            }
            if let Some(x) = w.iter().find(|x| !x.is_finite()) {
                return Err(err(format!("net_weights must be finite numbers, not {x}")));
            }
            let temp = m.get("temp").and_then(Value::as_f64).unwrap_or(0.0);
            if !(temp.is_finite() && temp >= 0.0) {
                return Err(err(format!("temp must be a number of at least 0, not {temp}")));
            }
            let seed = m.get("seed").and_then(Value::as_u64).unwrap_or(0);
            Ok(Order::Net(std::sync::Arc::new(NetOrder {
                weights: w,
                temp,
                seed,
            })))
        }
        _ => Err(err(format!(
            "an order is a name, a list of spider ids, {{\"step_weights\": [...]}} or {{\"net_weights\": [...]}}, not {x}"
        ))),
    }
}

/// Pack once with one order (JSON, as in `pack`'s list) and record every
/// choice of the next spider. Returns JSON: `{"volume", "steps", "error",
/// "trace": [{"c": [spider ids, the placed one first], "f": [their step
/// features]}]}`.
#[pyfunction]
#[pyo3(signature = (diagram, board, order, max_steps=0, route_costs=None))]
fn trace(
    py: Python<'_>,
    diagram: &str,
    board: &str,
    order: &str,
    max_steps: u32,
    route_costs: Option<Vec<f64>>,
) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let b = Board::from_json(board).map_err(err)?;
    if let Some(p) = b.validate().first() {
        return Err(err(format!("the board is invalid: {p}")));
    }
    let order = order_value(&parse(order)?, d.k.len())?;
    let o = PlaceOptions {
        order,
        max_steps,
        route_costs: check_costs(route_costs)?,
        trace: true,
        ..PlaceOptions::default()
    };
    Ok(match py.detach(|| packer::place(&d, &b, &o)) {
        Ok(p) => {
            let steps: Vec<Value> = p
                .trace
                .iter()
                .map(|t| json!({"c": t.cands, "f": t.feats}))
                .collect();
            json!({"volume": p.volume, "steps": p.steps, "error": null, "trace": steps})
        }
        Err(e) => json!({"volume": null, "steps": null, "error": e, "trace": []}),
    }
    .to_string())
}

/// Live counts of a long `pack` or `search`, readable from another thread
/// while it runs (for a GUI's progress).
#[pyclass]
#[derive(Default)]
struct Progress {
    inner: std::sync::Arc<packer::Progress>,
}

#[pymethods]
impl Progress {
    #[new]
    fn new() -> Self {
        Progress::default()
    }

    /// `{"queued", "done", "stage", "screened", "searches"}`: packs queued
    /// and done; for a board search its stage (0: boards packed with the
    /// greedy order, 1: the finalists with every order), the boards it
    /// screened and the searches started.
    fn snapshot(&self) -> std::collections::HashMap<&'static str, u64> {
        use std::sync::atomic::Ordering::Relaxed;
        let p = &self.inner;
        [
            ("queued", p.queued.load(Relaxed)),
            ("done", p.done.load(Relaxed)),
            ("stage", p.stage.load(Relaxed)),
            ("screened", p.screened.load(Relaxed)),
            ("searches", p.searches.load(Relaxed)),
        ]
        .into_iter()
        .collect()
    }
}

/// The names of the features a learned step-by-step order weighs, in order.
#[pyfunction]
fn step_features() -> Vec<&'static str> {
    packer::STEP_FEATURES.to_vec()
}

fn log_json(log: &OrderLog) -> Value {
    log.iter()
        .map(|(o, r)| json!({"order": o, "volume": r.as_ref().ok(), "error": r.as_ref().err()}))
        .collect()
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
/// paired), c, r, inputs, outputs, fixed (per qubit, whether its output
/// shares its input tile; default none), t_factories and period (steps
/// per T state).
#[pyfunction]
fn board_family(spec: &str) -> PyResult<String> {
    let v = parse(spec)?;
    let b = generate::family(&FamilySpec {
        cols: pattern(&v, "cols")?,
        rows: pattern(&v, "rows")?,
        c: uo(&v, "c", 4) as usize,
        r: uo(&v, "r", 4) as usize,
        n_in: uo(&v, "inputs", 1) as usize,
        n_out: uo(&v, "outputs", 1) as usize,
        fixed: match v.get("fixed") {
            None | Some(Value::Null) => vec![],
            Some(x) => serde_json::from_value(x.clone())
                .map_err(|_| err("fixed: expected a list of true or false"))?,
        },
        n_t: uo(&v, "t_factories", 2) as usize,
        period: period(&v),
    })
    .map_err(err)?;
    Ok(b.to_json())
}

/// The orders of the portfolio (`place` with order "all" tries each).
#[pyfunction]
fn portfolio() -> Vec<String> {
    packer::portfolio().iter().map(Order::label).collect()
}

/// Pack a diagram on a board. `order` is "all" (the portfolio; the best
/// volume wins), greedy, frontier, index or shuffled-SEED; `given`, a
/// priority list of spider ids, overrides it. `route_costs`, one weight
/// per `route_features()`, switches the router to a weighted search (see
/// `PlaceOptions::route_costs`). Returns JSON:
/// `{"volume": <lattice-schedule without instructions> or null, "log": [...]}`.
#[pyfunction]
#[pyo3(signature = (diagram, board, order="all", given=None, max_steps=0, route_costs=None, step_weights=None))]
#[allow(clippy::too_many_arguments)]
fn place(
    py: Python<'_>,
    diagram: &str,
    board: &str,
    order: &str,
    given: Option<Vec<u32>>,
    max_steps: u32,
    route_costs: Option<Vec<f64>>,
    step_weights: Option<Vec<f64>>,
) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let b = Board::from_json(board).map_err(err)?;
    if let Some(p) = b.validate().first() {
        return Err(err(format!("the board is invalid: {p}")));
    }
    let order = match step_weights {
        Some(w) if given.is_none() && order == "learned" => Some(learned(w)?),
        Some(_) => return Err(err("step_weights go with order \"learned\"")),
        None if order == "learned" => return Err(err("order \"learned\" needs step_weights")),
        None => parse_order(order, given)?,
    };
    let base = PlaceOptions {
        max_steps,
        route_costs: check_costs(route_costs)?,
        ..PlaceOptions::default()
    };
    let (best, log) = py.detach(|| match order {
        None => packer::place_best(&d, &b, &base),
        Some(order) => {
            let label = order.label();
            let o = PlaceOptions { order, ..base };
            match packer::place(&d, &b, &o) {
                Ok(p) => {
                    let v = p.volume;
                    (Some(p), vec![(label, Ok(v))])
                }
                Err(e) => (None, vec![(label, Err(e))]),
            }
        }
    });
    let volume = match best {
        Some(p) => p.to_json(&b.to_json(), diagram).map_err(err)?,
        None => Value::Null,
    };
    Ok(json!({"volume": volume, "log": log_json(&log)}).to_string())
}

/// Learned router costs: one finite weight per feature.
///
/// `None` gives the default weights ([`packer::DEFAULT_ROUTE_COSTS`]).
fn check_costs(c: Option<Vec<f64>>) -> PyResult<Vec<f64>> {
    let Some(c) = c else {
        return Ok(packer::DEFAULT_ROUTE_COSTS.to_vec());
    };
    let n = packer::ROUTE_FEATURES.len();
    if c.len() != n {
        return Err(err(format!(
            "route_costs needs {n} weights ({}), not {}",
            packer::ROUTE_FEATURES.join(", "),
            c.len()
        )));
    }
    if let Some(x) = c.iter().find(|x| !x.is_finite()) {
        return Err(err(format!("route_costs must be finite numbers, not {x}")));
    }
    Ok(c)
}

/// The fixed spider order of the pass that always finishes
/// ([`lattice_weave::guarantee::greedy_order`]).
#[pyfunction]
fn greedy_order(diagram: &str) -> PyResult<Vec<u32>> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    Ok(lattice_weave::guarantee::greedy_order(&d))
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
    packer::ROUTE_FEATURES.to_vec()
}

/// Start boards for the search: `seeds`, a list of `{cols, rows, c, r}`.
fn seeds(v: &Value) -> PyResult<Vec<Key>> {
    let Some(list) = v.get("seeds") else {
        return Ok(Vec::new());
    };
    let list = list
        .as_array()
        .ok_or_else(|| err("seeds: expected a list of {cols, rows, c, r}"))?;
    list.iter()
        .map(|s| {
            let n = |k: &str| {
                s[k].as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| err(format!("seeds: {k} must be a whole number")))
            };
            Ok(Key {
                cols: pattern(s, "cols")?,
                rows: pattern(s, "rows")?,
                c: n("c")?,
                r: n("r")?,
                n_t: 0,
                fixed: false,
            })
        })
        .collect()
}

/// The board search: picks the board (size and slot patterns) by packing.
/// `options` is JSON: t_factories, period, max_width, max_height,
/// finalists, threads, route_costs (the router's cell costs; see
/// `PlaceOptions::route_costs`), seeds (start boards, `{cols, rows, c, r}`
/// each, in place of the built-in ones). Other keys are refused.
/// Returns JSON: `{"board", "volume", "summary", "log"}`.
#[pyfunction]
#[pyo3(signature = (diagram, options="{}", progress=None))]
fn search(
    py: Python<'_>,
    diagram: &str,
    options: &str,
    progress: Option<PyRef<'_, Progress>>,
) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let v = parse(options)?;
    const KEYS: [&str; 8] = [
        "t_factories",
        "period",
        "max_width",
        "max_height",
        "finalists",
        "threads",
        "seeds",
        "route_costs",
    ];
    if let Some(k) = v
        .as_object()
        .and_then(|m| m.keys().find(|k| !KEYS.contains(&k.as_str())))
    {
        return Err(err(format!("unknown search option {k:?}")));
    }
    let dflt = SearchOptions::default();
    let o = SearchOptions {
        t_factories: uo(&v, "t_factories", dflt.t_factories as u64) as usize,
        period: period(&v),
        max_width: v["max_width"].as_u64().map(|x| x as usize),
        max_height: v["max_height"].as_u64().map(|x| x as usize),
        finalists: uo(&v, "finalists", dflt.finalists as u64).max(1) as usize,
        threads: uo(&v, "threads", 0) as usize,
        seeds: seeds(&v)?,
        route_costs: match v.get("route_costs") {
            None | Some(Value::Null) => check_costs(None)?,
            Some(x) => {
                let c: Vec<f64> = serde_json::from_value(x.clone())
                    .map_err(|_| err("route_costs: expected a list of numbers"))?;
                check_costs(Some(c))?
            }
        },
        progress: progress.map(|p| p.inner.clone()),
    };
    let r = py.detach(|| board_search::search(&d, &o)).map_err(err)?;
    let bj = r.board().to_json();
    let volume = r.placed.to_json(&bj, diagram).map_err(err)?;
    Ok(json!({
        "board": parse(&bj)?,
        "volume": volume,
        "summary": r.summary(),
        "log": log_json(&r.log),
    })
    .to_string())
}

/// Pack every board with every order, in parallel, and keep the smallest
/// volume (ties: fewer steps, fewer cells, then the earlier job; jobs run
/// board by board, each board's orders in turn). `boards` are board files;
/// `orders` is JSON, a list of order names (as for `place`, "all" left out),
/// spider priority lists, `{"step_weights": [...]}` (a learned order) or
/// `{"net_weights": [...], "temp", "seed"}` (weights per spider). With `prune`, a pack stops once it cannot beat
/// the best volume so far (its error then starts "over the volume to
/// beat"). Returns JSON: `{"best": job index or null, "volume": the best
/// pack as for `place` or null, "jobs": [{"board", "order", "volume",
/// "steps", "error"}]}`.
#[pyfunction]
#[pyo3(signature = (diagram, boards, orders, max_steps=0, route_costs=None, threads=0, prune=true, progress=None, safe=false, t_last=false, one_pass=false, proof_only=false))]
#[allow(clippy::too_many_arguments)]
fn pack(
    py: Python<'_>,
    diagram: &str,
    boards: Vec<String>,
    orders: &str,
    max_steps: u32,
    route_costs: Option<Vec<f64>>,
    threads: usize,
    prune: bool,
    progress: Option<PyRef<'_, Progress>>,
    safe: bool,
    t_last: bool,
    one_pass: bool,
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
    let os: Vec<Order> = match parse(orders)? {
        Value::Array(xs) => xs
            .iter()
            .map(|x| order_value(x, d.k.len()))
            .collect::<PyResult<_>>()?,
        _ => return Err(err("orders: expected a JSON list")),
    };
    let base = PlaceOptions {
        max_steps,
        route_costs: check_costs(route_costs)?,
        progress: progress.map(|p| p.inner.clone()),
        safe,
        t_last,
        one_pass,
        proof_only,
        ..PlaceOptions::default()
    };
    if safe && os.iter().any(|o| !matches!(o, Order::Given(_))) {
        return Err(err("the safe pass takes spider priority lists only"));
    }
    let jobs: Vec<(&Board, Order)> = bs
        .iter()
        .flat_map(|b| os.iter().map(move |o| (b, o.clone())))
        .collect();
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        threads
    };
    let beat = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
    let res = py.detach(|| packer::pack_all(&d, &jobs, &base, threads, prune.then_some(&beat)));
    let best = res
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            r.as_ref()
                .ok()
                .map(|p| ((p.volume, p.steps, p.cells_used, i), i))
        })
        .min()
        .map(|x| x.1);
    let n = os.len().max(1);
    let rows: Vec<Value> = res
        .iter()
        .enumerate()
        .map(|(i, r)| {
            json!({
                "board": i / n,
                "order": jobs[i].1.label(),
                "volume": r.as_ref().ok().map(|p| p.volume),
                "steps": r.as_ref().ok().map(|p| p.steps),
                "error": r.as_ref().err(),
            })
        })
        .collect();
    let volume = match best {
        Some(i) => res[i]
            .as_ref()
            .expect("the best pack")
            .to_json(&bs[i / n].to_json(), diagram)
            .map_err(err)?,
        None => Value::Null,
    };
    Ok(json!({"best": best, "volume": volume, "jobs": rows}).to_string())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(board_check, m)?)?;
    m.add_function(wrap_pyfunction!(board_render, m)?)?;
    m.add_function(wrap_pyfunction!(board_family, m)?)?;
    m.add_function(wrap_pyfunction!(portfolio, m)?)?;
    m.add_function(wrap_pyfunction!(place, m)?)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(route_features, m)?)?;
    m.add_function(wrap_pyfunction!(step_features, m)?)?;
    m.add_function(wrap_pyfunction!(trace, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_order, m)?)?;
    m.add_function(wrap_pyfunction!(order_width, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_needs, m)?)?;
    m.add_function(wrap_pyfunction!(fresh_route, m)?)?;
    m.add_class::<Progress>()?;
    Ok(())
}
