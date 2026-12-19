//! `weave serve`: a local GUI. A small web server on this machine that
//! keeps diagrams and placements in memory and serves a control page
//! (`viz/app.html`) around the viewers (`viz/volume.html`, the 3D block
//! volume; `viz/viz.html`, layer by layer). Compiling circuits, the
//! schedule writer, the volume checker and the schedule replay are the
//! Python package's; they are run as `python -m lattice_weave.…`. Every
//! placement gets its schedule (`lattice-schedule`), which is what the
//! layer view shows and what ↓ downloads.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use lattice_weave::diagram::Diagram;
use lattice_weave::generate::{self, Factory, FamilySpec, Pattern, Placement};
use lattice_weave::place::{self, Order, PlaceOptions};
use lattice_weave::rng::Rng;
use lattice_weave::search::{self, SearchOptions, SearchResult};
use lattice_weave::Board;

const APP: &str = include_str!("../../../viz/app.html");

pub struct Options {
    pub port: u16,
    pub fixtures: Option<PathBuf>,
    pub python: Option<String>,
    pub open: bool,
}

struct DiagramEntry {
    id: usize,
    name: String,
    text: String,
    d: Diagram,
}

/// A placement: its `lattice-volume` file (null for an uploaded schedule),
/// its schedule (`lattice-schedule`), and what the GUI shows about it.
struct RunEntry {
    id: usize,
    name: String,
    file: Value,
    schedule: Option<Value>,
    schedule_error: Option<String>,
    check: Option<Vec<Value>>,
    replay: Option<Value>,
    info: Value,
}

#[derive(Default)]
struct State {
    diagrams: Vec<DiagramEntry>,
    runs: Vec<RunEntry>,
    /// Board search results, by diagram, options and fixes.
    searched: HashMap<String, Arc<SearchResult>>,
}

struct Ctx {
    state: Mutex<State>,
    fixtures: Option<PathBuf>,
    python: String,
}

type R = Result<Value, String>;

pub fn serve(o: Options) -> Result<(), String> {
    let fixtures = o.fixtures.or_else(|| {
        let p = PathBuf::from("crates/lattice-weave/tests/fixtures/diagrams");
        p.is_dir().then_some(p)
    });
    let python = o.python.unwrap_or_else(find_python);
    let addr = format!("127.0.0.1:{}", o.port);
    let server = Server::http(&addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    let url = format!("http://{addr}/");
    println!("GUI at {url}  (Ctrl-C to stop)");
    println!("  python: {python}");
    if let Some(f) = &fixtures {
        println!("  example diagrams: {}", f.display());
    }
    if o.open {
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else if cfg!(windows) {
            "explorer"
        } else {
            "xdg-open"
        };
        let _ = Command::new(opener).arg(&url).spawn();
    }
    let ctx = Arc::new(Ctx {
        state: Mutex::new(State::default()),
        fixtures,
        python,
    });
    for req in server.incoming_requests() {
        let ctx = ctx.clone();
        std::thread::spawn(move || handle(&ctx, req));
    }
    Ok(())
}

/// The repository's virtual environment if there is one, else `python3`.
fn find_python() -> String {
    for p in [".venv/bin/python", ".venv/Scripts/python.exe"] {
        if Path::new(p).exists() {
            return p.into();
        }
    }
    "python3".into()
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
}

fn handle(ctx: &Ctx, mut req: Request) {
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    let path = path.to_string();
    let query: HashMap<String, String> = query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let mut body = String::new();
    let _ = req.as_reader().read_to_string(&mut body);
    let method = req.method().clone();
    let html = |s: String| {
        Response::from_string(s).with_header(header("Content-Type", "text/html; charset=utf-8"))
    };
    let resp = match (method, path.as_str()) {
        (Method::Get, "/") => html(APP.to_string()),
        (Method::Get, "/view") => match view(ctx, &query) {
            Ok(s) => html(s),
            Err(e) => html(format!("<p>{}</p>", e.replace('<', "&lt;"))),
        },
        (Method::Get, p) if p.starts_with("/download/") => match download(ctx, &p[10..]) {
            Ok((name, text, mime)) => Response::from_string(text)
                .with_header(header("Content-Type", mime))
                .with_header(header(
                    "Content-Disposition",
                    &format!("attachment; filename=\"{name}\""),
                )),
            Err(e) => Response::from_string(e).with_status_code(404),
        },
        (_, p) if p.starts_with("/api/") => {
            let args: Value = if body.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&body).unwrap_or(json!({}))
            };
            let r = api(ctx, &p[5..], &args);
            let (code, v) = match r {
                Ok(v) => (200, v),
                Err(e) => (400, json!({ "error": e })),
            };
            Response::from_string(v.to_string())
                .with_status_code(code)
                .with_header(header("Content-Type", "application/json"))
        }
        _ => Response::from_string("not found").with_status_code(404),
    };
    let _ = req.respond(resp);
}

fn api(ctx: &Ctx, what: &str, a: &Value) -> R {
    match what {
        "state" => state(ctx),
        "fixture" => {
            let dir = ctx.fixtures.as_ref().ok_or("no example directory")?;
            let name = s(a, "name")?;
            if name.contains('/') || name.contains("..") {
                return Err("bad name".into());
            }
            let text =
                fs::read_to_string(dir.join(format!("{name}.json"))).map_err(|e| e.to_string())?;
            add_diagram(ctx, name, text)
        }
        "diagram" => {
            let text = s(a, "text")?;
            let name = a["name"].as_str().unwrap_or("uploaded").to_string();
            add_diagram(ctx, name, text)
        }
        "compile" => compile(ctx, a),
        "board" => board(ctx, a),
        "run" => run(ctx, a),
        "volume" => {
            let text = s(a, "text")?;
            let file: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            let name = a["name"].as_str().unwrap_or("uploaded").to_string();
            match file["format"].as_str() {
                Some("lattice-volume") => {
                    Ok(add_run(ctx, name, file, json!({ "mode": "uploaded" })))
                }
                Some("lattice-schedule") if file["instructions"].is_array() => {
                    Ok(add_schedule_run(ctx, name, file))
                }
                _ => Err(
                    "not a schedule (lattice-schedule) or placement (lattice-volume) file".into(),
                ),
            }
        }
        "check" => check(ctx, a),
        "delete" => {
            let id = u(a, "run")?;
            ctx.state.lock().unwrap().runs.retain(|r| r.id != id);
            state(ctx)
        }
        _ => Err(format!("unknown request {what}")),
    }
}

fn s(a: &Value, k: &str) -> Result<String, String> {
    a[k].as_str()
        .map(String::from)
        .ok_or(format!("missing {k}"))
}

fn u(a: &Value, k: &str) -> Result<usize, String> {
    a[k].as_u64()
        .map(|x| x as usize)
        .ok_or(format!("missing {k}"))
}

fn uo(a: &Value, k: &str, default: u64) -> u64 {
    a[k].as_u64().unwrap_or(default)
}

fn diagram_info(e: &DiagramEntry) -> Value {
    let v: Value = serde_json::from_str(&e.text).unwrap_or(Value::Null);
    json!({
        "id": e.id,
        "name": e.name,
        "level": v["level"],
        "stats": v["stats"],
        "source": { "name": v["source"]["name"], "qubits": v["source"]["qubits"], "gates": v["source"]["gates"], "t_count": v["source"]["t_count"] },
        "spiders": e.d.n(),
        "inputs": e.d.inputs.len(),
        "outputs": e.d.outputs.len(),
    })
}

fn run_info(r: &RunEntry) -> Value {
    let f = if r.file.is_null() {
        r.schedule.as_ref().unwrap_or(&Value::Null)
    } else {
        &r.file
    };
    let mut v = r.info.clone();
    v["id"] = json!(r.id);
    v["name"] = json!(r.name);
    for k in ["steps", "volume", "fixes", "cells_used", "splits", "order"] {
        v[k] = f[k].clone();
    }
    v["width"] = f["board"]["width"].clone();
    v["height"] = f["board"]["height"].clone();
    v["has_volume"] = json!(!r.file.is_null());
    v["operations"] = r
        .schedule
        .as_ref()
        .map_or(Value::Null, |s| s["operations"].clone());
    v["schedule_error"] = json!(r.schedule_error);
    v["check"] = match &r.check {
        None => Value::Null,
        Some(f) => json!({ "findings": f.len(), "first": f.first() }),
    };
    v["replay"] = r.replay.clone().unwrap_or(Value::Null);
    v
}

fn state(ctx: &Ctx) -> R {
    let st = ctx.state.lock().unwrap();
    let mut fixtures: Vec<String> = ctx
        .fixtures
        .as_ref()
        .and_then(|d| fs::read_dir(d).ok())
        .map(|it| {
            it.filter_map(|e| e.ok())
                .filter_map(|e| {
                    e.file_name()
                        .to_str()
                        .and_then(|n| n.strip_suffix(".json"))
                        .map(String::from)
                })
                .collect()
        })
        .unwrap_or_default();
    fixtures.sort();
    Ok(json!({
        "fixtures": fixtures,
        "diagrams": st.diagrams.iter().map(diagram_info).collect::<Vec<_>>(),
        "runs": st.runs.iter().map(run_info).collect::<Vec<_>>(),
    }))
}

fn add_diagram(ctx: &Ctx, name: String, text: String) -> R {
    let d = Diagram::from_json(&text)?;
    let mut st = ctx.state.lock().unwrap();
    let id = st.diagrams.len();
    st.diagrams.push(DiagramEntry { id, name, text, d });
    Ok(diagram_info(&st.diagrams[id]))
}

fn tmp(name: &str) -> PathBuf {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("weave-gui-{}-{t}-{name}", std::process::id()))
}

fn python(ctx: &Ctx, args: &[&str]) -> Result<(String, String, bool), String> {
    let out = Command::new(&ctx.python)
        .args(args)
        .output()
        .map_err(|e| format!("cannot run {}: {e} (set --python)", ctx.python))?;
    Ok((
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.success(),
    ))
}

fn compile(ctx: &Ctx, a: &Value) -> R {
    let level = a["level"].as_str().unwrap_or("fusion");
    if level != "fusion" && level != "clifford" {
        return Err("level is fusion or clifford".into());
    }
    let out = tmp("diagram.json");
    let out_s = out.to_string_lossy().into_owned();
    let mut args: Vec<String> = vec!["-m".into(), "lattice_weave.frontend".into()];
    let mut qasm_file = None;
    let name;
    if let Some(r) = a["random"].as_array() {
        let n: Vec<String> = r
            .iter()
            .map(|x| x.as_u64().unwrap_or(0).to_string())
            .collect();
        if n.len() != 3 {
            return Err("random needs qubits, depth and seed".into());
        }
        name = format!("random-{}q-{}d-s{}", n[0], n[1], n[2]);
        args.push("--random".into());
        args.extend(n);
    } else {
        let q = s(a, "qasm")?;
        name = a["name"]
            .as_str()
            .filter(|x| !x.is_empty())
            .unwrap_or("circuit")
            .to_string();
        let safe: String = name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let f = tmp(&format!("{safe}.qasm"));
        fs::write(&f, q).map_err(|e| e.to_string())?;
        args.push(f.to_string_lossy().into_owned());
        qasm_file = Some(f);
    }
    args.extend(["--level".into(), level.into(), "-o".into(), out_s]);
    if a["check_matrix"].as_bool().unwrap_or(false) {
        args.push("--check-matrix".into());
    }
    let argv: Vec<&str> = args.iter().map(String::as_str).collect();
    let (_, err, ok) = python(ctx, &argv)?;
    if let Some(f) = qasm_file {
        let _ = fs::remove_file(f);
    }
    if !ok {
        return Err(format!("front end failed: {}", err.trim()));
    }
    let text = fs::read_to_string(&out).map_err(|e| e.to_string())?;
    let _ = fs::remove_file(&out);
    let mut info = add_diagram(ctx, name, text)?;
    info["message"] = json!(err.trim());
    Ok(info)
}

fn get_diagram(ctx: &Ctx, a: &Value) -> Result<(Diagram, String, String), String> {
    let id = u(a, "diagram")?;
    let st = ctx.state.lock().unwrap();
    let e = st.diagrams.get(id).ok_or("no such diagram")?;
    Ok((e.d.clone(), e.text.clone(), e.name.clone()))
}

fn factory(a: &Value) -> Factory {
    let rate = uo(a, "rate", 1).max(1) as u32;
    let storage = uo(a, "storage", 1).max(1) as u32;
    {
        let mut f = Factory::FREE_MAGIC;
        f.rate = rate;
        f.storage = storage;
        f.initial_stock = uo(a, "stock", storage as u64) as u32;
        f
    }
}

fn make_board(d: &Diagram, a: &Value) -> Result<Board, String> {
    let (ni, no) = (d.inputs.len(), d.outputs.len());
    match a["kind"].as_str().unwrap_or("column") {
        "column" => {
            let c = uo(a, "columns", (d.n() + 8) as u64) as usize;
            generate::column_layout(c, ni, no, factory(a))
        }
        "family" => {
            let pat = |k: &str| match a[k].as_str().unwrap_or("single") {
                "paired" => Pattern::Paired,
                _ => Pattern::Single,
            };
            let placement = match a["placement"].as_str().unwrap_or("spread") {
                "top-bottom" => Placement::TopBottom,
                "near-inputs" => Placement::NearInputs,
                _ => Placement::Spread,
            };
            generate::family(&FamilySpec {
                cols: pat("cols"),
                rows: pat("rows"),
                c: uo(a, "c", 6) as usize,
                r: uo(a, "r", 4) as usize,
                n_in: ni,
                n_out: no,
                placement,
                n_t: uo(a, "t_ports", 2) as usize,
                n_s: uo(a, "s_sources", 1) as usize,
                factory: factory(a),
            })
        }
        "random" => Ok(generate::random_board(
            &mut Rng::new(uo(a, "seed", 0)),
            ni,
            no,
        )),
        "file" => Board::from_json(&s(a, "text")?),
        k => Err(format!("unknown board kind {k}")),
    }
}

fn external(a: &Value) -> bool {
    a["external_fixes"].as_bool().unwrap_or(false)
}

fn search_options(o: &Value, external_fixes: bool) -> SearchOptions {
    SearchOptions {
        n_t: uo(o, "t_ports", 2) as usize,
        n_s: uo(o, "s_sources", 1) as usize,
        factory: factory(o),
        external_fixes,
        max_width: o["max_width"].as_u64().map(|x| x as usize),
        max_height: o["max_height"].as_u64().map(|x| x as usize),
        finalists: uo(o, "finalists", 3) as usize,
        threads: 0,
        full: o["full"].as_bool().unwrap_or(false),
        quick_all: search::QUICK_ALL,
    }
}

fn is_search(a: &Value) -> bool {
    a["board"]["kind"].as_str().unwrap_or("search") == "search"
}

/// The board search for a request (cached).
fn searched(ctx: &Ctx, a: &Value) -> Result<(Arc<SearchResult>, f64), String> {
    let (d, _, _) = get_diagram(ctx, a)?;
    let key = format!("{}|{}|{}", u(a, "diagram")?, a["board"], external(a));
    if let Some(r) = ctx.state.lock().unwrap().searched.get(&key) {
        return Ok((r.clone(), 0.0));
    }
    let t0 = std::time::Instant::now();
    let r = Arc::new(search::search(
        &d,
        &search_options(&a["board"], external(a)),
    )?);
    let secs = t0.elapsed().as_secs_f64();
    ctx.state.lock().unwrap().searched.insert(key, r.clone());
    Ok((r, secs))
}

fn board_value(b: &Board) -> Result<Value, String> {
    serde_json::from_str::<Value>(&b.to_json()).map_err(|e| e.to_string())
}

/// The board for a request; with the board search, its choice and summary.
fn board(ctx: &Ctx, a: &Value) -> R {
    let (d, _, _) = get_diagram(ctx, a)?;
    let (b, extra) = if is_search(a) {
        let (r, secs) = searched(ctx, a)?;
        let extra = json!({
            "search": r.summary(), "label": r.candidates[r.best].label(), "seconds": secs,
        });
        (r.board().clone(), extra)
    } else {
        (make_board(&d, &a["board"])?, json!({}))
    };
    let problems = b.validate();
    let mut v = json!({
        "board": board_value(&b)?,
        "text": b.render(),
        "width": b.width, "height": b.height,
        "slots": b.count(lattice_weave::Tile::Slot),
        "problems": problems.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
    });
    if let (Some(o), Some(x)) = (v.as_object_mut(), extra.as_object()) {
        o.extend(x.clone());
    }
    Ok(v)
}

/// Place a diagram: with the board search, its choice (every order on its
/// best boards); on another board, every order or the one asked for.
fn run(ctx: &Ctx, a: &Value) -> R {
    let (d, text, dname) = get_diagram(ctx, a)?;
    let ext = external(a);
    let order = match a["order"].as_str().unwrap_or("all") {
        "all" => None,
        "greedy" => Some(Order::Greedy),
        "frontier" => Some(Order::Frontier),
        "index" => Some(Order::Index),
        s => Some(Order::Shuffled(
            s.parse().map_err(|_| format!("unknown order {s:?}"))?,
        )),
    };
    let t0 = std::time::Instant::now();
    let (p, log, b, label) = if is_search(a) && order.is_none() {
        let (r, _) = searched(ctx, a)?;
        (
            r.placed.clone(),
            r.log.clone(),
            r.board().clone(),
            Some(r.candidates[r.best].label()),
        )
    } else {
        let b = if is_search(a) {
            searched(ctx, a)?.0.board().clone()
        } else {
            make_board(&d, &a["board"])?
        };
        let problems = b.validate();
        if let Some(p) = problems.first() {
            return Err(format!("the board is invalid: {p}"));
        }
        let base = PlaceOptions {
            external_fixes: ext,
            ..PlaceOptions::default()
        };
        let (best, log) = match order {
            None => place::place_best(&d, &b, &base),
            Some(order) => {
                let o = PlaceOptions { order, ..base };
                match place::place(&d, &b, &o) {
                    Ok(p) => {
                        let v = p.volume;
                        (Some(p), vec![(order.label(), Ok(v))])
                    }
                    Err(e) => (None, vec![(order.label(), Err(e))]),
                }
            }
        };
        let Some(p) = best else {
            let why = log
                .iter()
                .filter_map(|(o, r)| r.as_ref().err().map(|e| format!("{o}: {e}")))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(format!(
                "no order found room on this {}x{} board ({why})",
                b.width, b.height
            ));
        };
        (p, log, b, None)
    };
    let file = p.to_json(&b.to_json(), &text, ext)?;
    let info = json!({
        "mode": "placement", "diagram": dname, "board": label,
        "seconds": t0.elapsed().as_secs_f64(),
        "orders": log.iter().map(|(o, r)| json!({"order": o, "volume": r.as_ref().ok(), "error": r.as_ref().err()})).collect::<Vec<_>>(),
    });
    let name = a["name"]
        .as_str()
        .filter(|x| !x.is_empty())
        .map(String::from)
        .unwrap_or_else(|| match order {
            Some(o) => format!("{dname} · {}", o.label()),
            None => dname.clone(),
        });
    Ok(add_run(ctx, name, file, info))
}

fn add_run(ctx: &Ctx, name: String, file: Value, info: Value) -> Value {
    let (schedule, schedule_error) = match make_schedule(ctx, &file) {
        Ok(s) => (Some(s), None),
        Err(e) => (None, Some(e)),
    };
    push_run(ctx, name, file, schedule, schedule_error, info)
}

fn add_schedule_run(ctx: &Ctx, name: String, schedule: Value) -> Value {
    let info = json!({ "mode": "uploaded schedule" });
    push_run(ctx, name, Value::Null, Some(schedule), None, info)
}

fn push_run(
    ctx: &Ctx,
    name: String,
    file: Value,
    schedule: Option<Value>,
    schedule_error: Option<String>,
    info: Value,
) -> Value {
    let mut st = ctx.state.lock().unwrap();
    let id = st.runs.iter().map(|r| r.id + 1).max().unwrap_or(0);
    st.runs.push(RunEntry {
        id,
        name,
        file,
        schedule,
        schedule_error,
        check: None,
        replay: None,
        info,
    });
    run_info(st.runs.last().unwrap())
}

/// The schedule of a placement, from the Python schedule writer.
fn make_schedule(ctx: &Ctx, file: &Value) -> Result<Value, String> {
    let f = tmp("vol.json");
    let o = tmp("schedule.json");
    fs::write(&f, file.to_string()).map_err(|e| e.to_string())?;
    let (fs_, os_) = (
        f.to_string_lossy().into_owned(),
        o.to_string_lossy().into_owned(),
    );
    let (_, err, ok) = python(ctx, &["-m", "lattice_weave.schedule", &fs_, "-o", &os_])?;
    let _ = fs::remove_file(&f);
    let text = fs::read_to_string(&o);
    let _ = fs::remove_file(&o);
    if !ok {
        return Err(format!(
            "schedule writer failed: {}",
            err.trim().lines().last().unwrap_or("no output")
        ));
    }
    serde_json::from_str(&text.map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

/// The checks on a placement: the volume checker (block rules, order,
/// meaning) and the schedule replay (the schedule run on a state vector
/// against the source circuit).
fn check(ctx: &Ctx, a: &Value) -> R {
    let id = u(a, "run")?;
    let (file, schedule) = {
        let st = ctx.state.lock().unwrap();
        let r = st.runs.iter().find(|r| r.id == id).ok_or("no such run")?;
        (r.file.clone(), r.schedule.clone())
    };
    let findings = if file.is_null() {
        None
    } else {
        let f = tmp("run.json");
        fs::write(&f, file.to_string()).map_err(|e| e.to_string())?;
        let fs_ = f.to_string_lossy().into_owned();
        let (out, err, _) = python(ctx, &["-m", "lattice_weave.volume_check", &fs_, "--json"])?;
        let _ = fs::remove_file(&f);
        let v: Value = serde_json::from_str(out.trim()).map_err(|_| {
            format!(
                "checker failed: {}",
                err.trim().lines().last().unwrap_or("no output")
            )
        })?;
        Some(v["findings"].as_array().cloned().unwrap_or_default())
    };
    let replay = match &schedule {
        None => json!({ "status": "error", "message": "no schedule" }),
        Some(s) => {
            let f = tmp("schedule.json");
            fs::write(&f, s.to_string()).map_err(|e| e.to_string())?;
            let fs_ = f.to_string_lossy().into_owned();
            let (out, err, ok) = python(ctx, &["-m", "lattice_weave.schedule_replay", &fs_])?;
            let _ = fs::remove_file(&f);
            let line = out.trim().lines().last().unwrap_or("").to_string();
            let message = line
                .split_once(": ")
                .map_or(line.as_str(), |x| x.1)
                .to_string();
            let status = if ok {
                "equal"
            } else if message.starts_with("too large") {
                "too large"
            } else if message.is_empty() {
                "error"
            } else {
                "differs"
            };
            let message = if message.is_empty() {
                err.trim().lines().last().unwrap_or("no output").to_string()
            } else {
                message
            };
            json!({ "status": status, "message": message })
        }
    };
    let mut st = ctx.state.lock().unwrap();
    let r = st
        .runs
        .iter_mut()
        .find(|r| r.id == id)
        .ok_or("no such run")?;
    r.check = findings;
    r.replay = Some(replay);
    Ok(run_info(r))
}

/// The viewer: mode `3d` (the default) shows the last selected placement in
/// the 3D viewer; mode `layers` shows one or two layer by layer.
fn view(ctx: &Ctx, q: &HashMap<String, String>) -> Result<String, String> {
    let ids: Vec<usize> = q
        .get("runs")
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default();
    let layers = q.get("mode").is_some_and(|m| m == "layers");
    let st = ctx.state.lock().unwrap();
    let mut runs = vec![];
    for id in ids.iter().take(2) {
        let r = st.runs.iter().find(|r| r.id == *id).ok_or("no such run")?;
        // The layer view shows the schedule; the 3D view needs the volume.
        runs.push(match (&r.schedule, layers) {
            (Some(s), true) => json!({ "name": r.name, "schedule": s }),
            _ => json!({ "name": r.name, "volume": r.file }),
        });
    }
    if layers {
        if runs.is_empty() {
            return Ok(super::viz_template().to_string());
        }
        return super::viz_page_values(runs);
    }
    Ok(match runs.last() {
        Some(r) if r["volume"].is_null() => {
            return Err("this run is an uploaded schedule: open it in Layers (the 3D view needs the placement file)".into())
        }
        Some(r) => super::volume_page(&r["volume"]),
        None => super::volume_page(&Value::Null),
    })
}

/// Downloads: `ID.json` the schedule, `ID.lli` its instructions as text,
/// `ID.vol.json` the placement (volume) file.
fn download(ctx: &Ctx, what: &str) -> Result<(String, String, &'static str), String> {
    let (id, kind) = if let Some(x) = what.strip_suffix(".vol.json") {
        (x, "volume")
    } else if let Some(x) = what.strip_suffix(".lli") {
        (x, "text")
    } else if let Some(x) = what.strip_suffix(".json") {
        (x, "schedule")
    } else {
        return Err("bad download".into());
    };
    let id: usize = id.parse().map_err(|_| "bad id".to_string())?;
    let st = ctx.state.lock().unwrap();
    let r = st.runs.iter().find(|r| r.id == id).ok_or("no such run")?;
    let missing = || {
        r.schedule_error
            .clone()
            .unwrap_or_else(|| "this run has no schedule".into())
    };
    Ok(match kind {
        "volume" if r.file.is_null() => {
            return Err("this run is an uploaded schedule: no placement file".into())
        }
        "volume" => (
            format!("placement-{id}.vol.json"),
            r.file.to_string() + "\n",
            "application/json",
        ),
        "text" => {
            let s = r.schedule.as_ref().ok_or_else(missing)?;
            let lines: Vec<&str> = s["instructions"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            (
                format!("schedule-{id}.lli"),
                lines.join("\n") + "\n",
                "text/plain; charset=utf-8",
            )
        }
        _ => (
            format!("schedule-{id}.json"),
            r.schedule.as_ref().ok_or_else(missing)?.to_string() + "\n",
            "application/json",
        ),
    })
}
