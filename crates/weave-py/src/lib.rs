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
use lattice_weave::place::{self as packer, Order, OrderLog, PlaceOptions};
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
/// paired), c, r, inputs, outputs, t_factories and period (steps per T
/// state).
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
/// priority list of spider ids, overrides it. `height_weight` switches the
/// router to a weighted search (see `PlaceOptions::height_weight`);
/// `route_costs`, one weight per `route_features()`, prices cells by their
/// features instead (see `PlaceOptions::route_costs`). Returns JSON:
/// `{"volume": <lattice-schedule without instructions> or null, "log": [...]}`.
#[pyfunction]
#[pyo3(signature = (diagram, board, order="all", given=None, external_fixes=false, max_steps=0, height_weight=None, route_costs=None))]
// The Python keyword arguments, one each.
#[allow(clippy::too_many_arguments)]
fn place(
    py: Python<'_>,
    diagram: &str,
    board: &str,
    order: &str,
    given: Option<Vec<u32>>,
    external_fixes: bool,
    max_steps: u32,
    height_weight: Option<f64>,
    route_costs: Option<Vec<f64>>,
) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let b = Board::from_json(board).map_err(err)?;
    if let Some(p) = b.validate().first() {
        return Err(err(format!("the board is invalid: {p}")));
    }
    let order = parse_order(order, given)?;
    let base = PlaceOptions {
        external_fixes,
        max_steps,
        height_weight: check_weight(height_weight)?,
        route_costs: check_costs(route_costs, height_weight)?,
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
        Some(p) => p
            .to_json(&b.to_json(), diagram, external_fixes)
            .map_err(err)?,
        None => Value::Null,
    };
    Ok(json!({"volume": volume, "log": log_json(&log)}).to_string())
}

/// The router's height weight: finite and not negative, or none.
fn check_weight(w: Option<f64>) -> PyResult<Option<f64>> {
    match w {
        Some(x) if !(x.is_finite() && x >= 0.0) => Err(err(format!(
            "height_weight must be a finite number >= 0, not {x}"
        ))),
        w => Ok(w),
    }
}

/// Learned router costs: one finite weight per feature, and not with a
/// height weight.
fn check_costs(c: Option<Vec<f64>>, w: Option<f64>) -> PyResult<Option<Vec<f64>>> {
    let Some(c) = c else { return Ok(None) };
    if w.is_some() {
        return Err(err("give height_weight or route_costs, not both"));
    }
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
    Ok(Some(c))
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
            })
        })
        .collect()
}

/// The board search: picks the board (size and slot patterns) by packing.
/// `options` is JSON: t_factories, period, external_fixes, max_width,
/// max_height, finalists, threads, height_weight (the router's cell
/// costs; see `PlaceOptions::height_weight`), seeds (start boards, `{cols, rows, c,
/// r}` each, in place of the built-in ones).
/// Returns JSON: `{"board", "volume", "summary", "log"}`.
#[pyfunction]
#[pyo3(signature = (diagram, options="{}"))]
fn search(py: Python<'_>, diagram: &str, options: &str) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let v = parse(options)?;
    let dflt = SearchOptions::default();
    let o = SearchOptions {
        t_factories: uo(&v, "t_factories", dflt.t_factories as u64) as usize,
        period: period(&v),
        external_fixes: v["external_fixes"].as_bool().unwrap_or(false),
        max_width: v["max_width"].as_u64().map(|x| x as usize),
        max_height: v["max_height"].as_u64().map(|x| x as usize),
        finalists: uo(&v, "finalists", dflt.finalists as u64).max(1) as usize,
        threads: uo(&v, "threads", 0) as usize,
        seeds: seeds(&v)?,
        height_weight: check_weight(v["height_weight"].as_f64())?,
        route_costs: match v.get("route_costs") {
            None | Some(Value::Null) => None,
            Some(x) => {
                let c: Vec<f64> = serde_json::from_value(x.clone())
                    .map_err(|_| err("route_costs: expected a list of numbers"))?;
                check_costs(Some(c), v["height_weight"].as_f64())?
            }
        },
    };
    let r = py.detach(|| board_search::search(&d, &o)).map_err(err)?;
    let bj = r.board().to_json();
    let volume = r
        .placed
        .to_json(&bj, diagram, o.external_fixes)
        .map_err(err)?;
    Ok(json!({
        "board": parse(&bj)?,
        "volume": volume,
        "summary": r.summary(),
        "log": log_json(&r.log),
    })
    .to_string())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(board_check, m)?)?;
    m.add_function(wrap_pyfunction!(board_render, m)?)?;
    m.add_function(wrap_pyfunction!(board_family, m)?)?;
    m.add_function(wrap_pyfunction!(portfolio, m)?)?;
    m.add_function(wrap_pyfunction!(place, m)?)?;
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(route_features, m)?)?;
    Ok(())
}
