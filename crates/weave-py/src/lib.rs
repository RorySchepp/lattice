//! `lattice_weave._core`: the Rust core of Lattice Weave for Python.
//!
//! Every function takes and returns JSON text (the repository's file
//! formats), so the Python side (`lattice_weave.core`) is a thin layer and
//! a learning loop can call the packer many times without files. Long
//! calls release the GIL.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::{json, Value};

use lattice_weave::diagram::Diagram;
use lattice_weave::generate::{self, FactorySpec, FamilySpec, Pattern};
use lattice_weave::place::{self as packer, Order, OrderLog, PlaceOptions};
use lattice_weave::search::{self as board_search, SearchOptions};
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

fn factory(v: &Value) -> FactorySpec {
    let d = FactorySpec::default();
    FactorySpec {
        period: uo(v, "period", d.period as u64).max(1) as u32,
        width: uo(v, "width", d.width as u64).max(1) as usize,
        depth: uo(v, "depth", d.depth as u64).max(1) as usize,
    }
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
/// paired), c, r, inputs, outputs, t_factories, s_sources and factory
/// (period, width, depth).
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
        n_s: uo(&v, "s_sources", 1) as usize,
        factory: factory(&v["factory"]),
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
/// priority list of spider ids, overrides it. Returns JSON:
/// `{"volume": <lattice-schedule without instructions> or null, "log": [...]}`.
#[pyfunction]
#[pyo3(signature = (diagram, board, order="all", given=None, external_fixes=false, max_steps=0))]
fn place(
    py: Python<'_>,
    diagram: &str,
    board: &str,
    order: &str,
    given: Option<Vec<u32>>,
    external_fixes: bool,
    max_steps: u32,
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

/// The board search: picks the board (size, patterns, T factories, S
/// sources) by packing. `options` is JSON: factory (period, width, depth),
/// external_fixes, max_width, max_height, max_t, max_s, finalists, threads.
/// Returns JSON: `{"board", "volume", "summary", "log"}`.
#[pyfunction]
#[pyo3(signature = (diagram, options="{}"))]
fn search(py: Python<'_>, diagram: &str, options: &str) -> PyResult<String> {
    let d = Diagram::from_json(diagram).map_err(err)?;
    let v = parse(options)?;
    let dflt = SearchOptions::default();
    let o = SearchOptions {
        factory: factory(&v["factory"]),
        external_fixes: v["external_fixes"].as_bool().unwrap_or(false),
        max_width: v["max_width"].as_u64().map(|x| x as usize),
        max_height: v["max_height"].as_u64().map(|x| x as usize),
        max_t: uo(&v, "max_t", dflt.max_t as u64) as usize,
        max_s: uo(&v, "max_s", dflt.max_s as u64) as usize,
        finalists: uo(&v, "finalists", dflt.finalists as u64).max(1) as usize,
        threads: uo(&v, "threads", 0) as usize,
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
    Ok(())
}
