//! `lattice serve`: a local GUI. A small web server on this machine that
//! keeps diagrams and runs in memory and serves a control page (`viz/app.html`)
//! around the viewers (`viz/viz.html` for schedules, `viz/volume.html` for
//! spider placements). Compiling circuits and the checkers are the Python
//! package's; they are run as `python -m lattice.…`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use lattice_core::audit::{audit, audit_file};
use lattice_core::diagram::Diagram;
use lattice_core::env::{Env, FixHandling, Settings};
use lattice_core::generate::{self, Factory, FamilySpec, Pattern, Placement};
use lattice_core::heuristic;
use lattice_core::rng::Rng;
use lattice_core::rollout::{default_max_steps, rollout_then_fallback, Weights};
use lattice_core::safety;
use lattice_core::schedule::Schedule;
use lattice_core::search::{self, SearchOptions};
use lattice_core::Board;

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

/// What a run produced: a schedule, or a spider placement (a
/// `lattice-volume` file).
enum Output {
    Schedule(Schedule),
    Volume(Value),
}

struct RunEntry {
    id: usize,
    name: String,
    out: Output,
    audit: Vec<Value>,
    check: Option<Vec<Value>>,
    info: Value,
}

#[derive(Default)]
struct State {
    diagrams: Vec<DiagramEntry>,
    runs: Vec<RunEntry>,
    /// Boards chosen by the board search, by diagram, options and fixes.
    searched: HashMap<String, Board>,
    /// The search's finalist boards (choice first) with the heuristic's
    /// volume and steps on each, for placements.
    finalists: HashMap<String, Vec<(Board, u64, u32)>>,
}

struct Ctx {
    state: Mutex<State>,
    fixtures: Option<PathBuf>,
    python: String,
}

type R = Result<Value, String>;

pub fn serve(o: Options) -> Result<(), String> {
    let fixtures = o.fixtures.or_else(|| {
        let p = PathBuf::from("crates/lattice-core/tests/fixtures/diagrams");
        p.is_dir().then_some(p)
    });
    let python = o.python.unwrap_or_else(find_python);
    let addr = format!("127.0.0.1:{}", o.port);
    let server = Server::http(&addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    let url = format!("http://{addr}/");
    println!("lattice GUI at {url}  (Ctrl-C to stop)");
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
            Ok((name, text)) => Response::from_string(text)
                .with_header(header("Content-Type", "application/json"))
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
        "search" => search_boards(ctx, a),
        "schedule" => {
            let text = s(a, "text")?;
            let sch = Schedule::from_json(&text)?;
            let findings = audit_file(&sch)?;
            let name = a["name"]
                .as_str()
                .unwrap_or("uploaded schedule")
                .to_string();
            let info = json!({ "mode": "uploaded" });
            Ok(add_run(
                ctx,
                name,
                sch,
                findings.iter().map(to_value).collect(),
                info,
            ))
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

fn to_value<T: serde::Serialize>(x: &T) -> Value {
    serde_json::to_value(x).unwrap_or(Value::Null)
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
    let mut v = r.info.clone();
    v["id"] = json!(r.id);
    v["name"] = json!(r.name);
    match &r.out {
        Output::Schedule(sch) => {
            v["steps"] = json!(sch.steps);
            v["volume"] = json!(sch.volume);
            v["complete"] = json!(sch.complete);
            v["fixes"] = json!(sch.fixes);
            v["merges"] = json!(sch.merges.len());
            v["width"] = sch.board["width"].clone();
            v["height"] = sch.board["height"].clone();
        }
        Output::Volume(f) => {
            v["steps"] = f["steps"].clone();
            v["volume"] = f["volume"].clone();
            v["complete"] = json!(true);
            v["fixes"] = f["fixes"].clone();
            v["width"] = f["board"]["width"].clone();
            v["height"] = f["board"]["height"].clone();
            v["cells_used"] = f["cells_used"].clone();
            v["splits"] = f["splits"].clone();
            v["order"] = f["order"].clone();
            v["kind"] = json!("volume");
        }
    }
    v["audit"] = json!(r.audit.len());
    v["check"] = match &r.check {
        None => Value::Null,
        Some(f) => json!({ "findings": f.len(), "first": f.first() }),
    };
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
    std::env::temp_dir().join(format!("lattice-gui-{}-{t}-{name}", std::process::id()))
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
    let mut args: Vec<String> = vec!["-m".into(), "lattice.frontend".into()];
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

fn search_options(o: &Value, fix: FixHandling) -> SearchOptions {
    SearchOptions {
        n_t: uo(o, "t_ports", 2) as usize,
        n_s: uo(o, "s_sources", 1) as usize,
        factory: factory(o),
        fix,
        max_width: o["max_width"].as_u64().map(|x| x as usize),
        max_height: o["max_height"].as_u64().map(|x| x as usize),
        finalists: uo(o, "finalists", 3) as usize,
        threads: 0,
        full: o["full"].as_bool().unwrap_or(false),
        quick_all: search::QUICK_ALL,
    }
}

/// The board for a request: `a["board"]`, with kind `search` (the default)
/// the board the board search chooses (cached).
fn request_board(ctx: &Ctx, a: &Value) -> Result<Board, String> {
    let (d, text, _) = get_diagram(ctx, a)?;
    let b = &a["board"];
    if b["kind"].as_str().unwrap_or("search") != "search" {
        return make_board(&d, b);
    }
    let fix = settings(a).fix;
    let key = format!("{}|{}|{:?}", u(a, "diagram")?, b, fix);
    if let Some(board) = ctx.state.lock().unwrap().searched.get(&key) {
        return Ok(board.clone());
    }
    let r = search::search(&text, &search_options(b, fix))?;
    let board = r.candidates[r.best].board.clone();
    ctx.state
        .lock()
        .unwrap()
        .searched
        .insert(key, board.clone());
    Ok(board)
}

fn make_board(d: &Diagram, a: &Value) -> Result<Board, String> {
    let (ni, no) = (d.inputs.len(), d.outputs.len());
    match a["kind"].as_str().unwrap_or("column") {
        "column" => {
            let c = uo(a, "columns", (d.n() + 8) as u64) as usize;
            generate::column_layout(c, ni, no, factory(a))
        }
        "column-min" => {
            // The narrowest column layout the diagram fits.
            for c in 2..=(4 * d.n() + 16) {
                if let Ok(b) = generate::column_layout(c, ni, no, factory(a)) {
                    let env = Env::new(b.clone(), d.clone(), settings(a))?;
                    if env.fits() {
                        return Ok(b);
                    }
                }
            }
            Err("no column layout fits".into())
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

fn settings(a: &Value) -> Settings {
    Settings::with_fix(if a["external_fixes"].as_bool().unwrap_or(false) {
        FixHandling::External
    } else {
        FixHandling::Reserved
    })
}

fn board(ctx: &Ctx, a: &Value) -> R {
    let (d, _, _) = get_diagram(ctx, a)?;
    let b = request_board(ctx, a)?;
    let problems = b.validate();
    let mut v = json!({
        "board": serde_json::from_str::<Value>(&b.to_json()).map_err(|e| e.to_string())?,
        "text": b.render(),
        "width": b.width, "height": b.height,
        "problems": problems.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
    });
    if problems.is_empty() {
        let env = Env::new(b, d, settings(a))?;
        v["fits"] = json!(env.fits());
        v["fallback_steps"] = json!(safety::predict(&env));
        v["slots"] = json!(env.board_slot_capacity());
    }
    Ok(v)
}

fn run(ctx: &Ctx, a: &Value) -> R {
    if a["mode"].as_str() == Some("placement") {
        return place_run(ctx, a);
    }
    let (d, text, dname) = get_diagram(ctx, a)?;
    let b = request_board(ctx, a)?;
    let mut env = Env::new(b, d, settings(a))?;
    if !env.fits() {
        return Err(format!(
            "{dname} does not fit this {}x{} board: the fallback cannot finish from the start",
            env.board.width, env.board.height
        ));
    }
    let seed = uo(a, "seed", 1);
    let mode = a["mode"].as_str().unwrap_or("random");
    let max = match mode {
        "fallback" => 0,
        _ => a["max_steps"]
            .as_u64()
            .map(|x| x as u32)
            .unwrap_or_else(|| default_max_steps(&env.diagram)),
    };
    let (random_steps, fallback_steps, predicted, extra) = if mode == "heuristic" {
        let bound = safety::predict(&env);
        let h = heuristic::run(&mut env)?;
        (
            0,
            h.fallback_steps,
            bound,
            json!({ "heuristic_steps": h.greedy_steps, "bound": h.bound }),
        )
    } else {
        let mut rng = Rng::new(seed);
        let h = rollout_then_fallback(&mut env, &mut rng, &Weights::default(), max);
        if let Some(e) = h.error {
            return Err(format!("fallback failed: {e}"));
        }
        (h.random.steps, h.fallback_steps, h.predicted, json!({}))
    };
    let sch = Schedule::from_env(&env, &text)?;
    let findings: Vec<Value> = audit(&env.board, &env.diagram, &sch)
        .iter()
        .map(to_value)
        .collect();
    let st = &env.safety_stats;
    let mut info = json!({
        "mode": mode, "seed": seed, "diagram": dname,
        "random_steps": random_steps, "fallback_steps": fallback_steps, "predicted": predicted,
        "r12": { "checks": st.checks, "exact": st.exact, "refused": st.refused,
                 "ns": st.nanos as f64 / st.checks.max(1) as f64 },
    });
    if let (Some(o), Some(x)) = (info.as_object_mut(), extra.as_object()) {
        o.extend(x.clone());
    }
    let name = a["name"]
        .as_str()
        .filter(|x| !x.is_empty())
        .map(String::from)
        .unwrap_or_else(|| match mode {
            "random" => format!("{dname} · random · seed {seed}"),
            m => format!("{dname} · {m}"),
        });
    Ok(add_run(ctx, name, sch, findings, info))
}

/// M6: the board search. Adds the chosen schedule and, beside it, the
/// fallback's on the same board; returns the summary and the chosen board.
fn search_boards(ctx: &Ctx, a: &Value) -> R {
    let (_, text, dname) = get_diagram(ctx, a)?;
    let opts = search_options(&a["options"], settings(a).fix);
    let t0 = std::time::Instant::now();
    let r = search::search(&text, &opts)?;
    let secs = t0.elapsed().as_secs_f64();
    let best = &r.candidates[r.best];
    let label = best.label();
    let mut ids = vec![];
    let info =
        json!({ "mode": format!("search: {}", best.policy), "diagram": dname, "board": label });
    let v = add_run(
        ctx,
        format!("{dname} · search · {} on {label}", best.policy),
        r.schedule.clone(),
        vec![],
        info,
    );
    ids.push(v["id"].clone());
    if best.policy != "fallback" {
        if let Some(f) = r.fallback_on_best() {
            let info = json!({ "mode": "fallback", "diagram": dname, "board": label });
            let v = add_run(
                ctx,
                format!("{dname} · fallback on {label}"),
                f.clone(),
                vec![],
                info,
            );
            ids.push(v["id"].clone());
        }
    }
    Ok(json!({
        "summary": r.summary(),
        "runs": ids,
        "seconds": secs,
        "board": serde_json::from_str::<Value>(&best.board.to_json()).map_err(|e| e.to_string())?,
        "board_text": best.board.render(),
        "label": label,
    }))
}

/// Spider placement: on the requested board, or with the board search on
/// its choice and, if the placement gets stuck there, its other finalists.
fn place_run(ctx: &Ctx, a: &Value) -> R {
    use lattice_core::place::{self, PlaceOptions};
    let (d, text, dname) = get_diagram(ctx, a)?;
    let external = a["external_fixes"].as_bool().unwrap_or(false);
    let b = &a["board"];
    let boards: Vec<(Board, Option<(u64, u32)>)> =
        if b["kind"].as_str().unwrap_or("search") == "search" {
            let fix = settings(a).fix;
            let key = format!("{}|{}|{:?}", u(a, "diagram")?, b, fix);
            let cached = ctx.state.lock().unwrap().finalists.get(&key).cloned();
            let list = match cached {
                Some(l) => l,
                None => {
                    let r = search::search(&text, &search_options(b, fix))?;
                    let l = place::search_boards(&r)?;
                    ctx.state.lock().unwrap().finalists.insert(key, l.clone());
                    l
                }
            };
            list.into_iter()
                .map(|(b, v, n)| (b, Some((v, n))))
                .collect()
        } else {
            vec![(make_board(&d, b)?, None)]
        };
    let base = PlaceOptions {
        external_fixes: external,
        ..PlaceOptions::default()
    };
    let t0 = std::time::Instant::now();
    let mut errors = Vec::new();
    for (i, (board, heur)) in boards.iter().enumerate() {
        let (best, log) = place::place_best(&d, board, &base);
        let Some(p) = best else {
            let why = log
                .iter()
                .filter_map(|(o, r)| r.as_ref().err().map(|e| format!("{o}: {e}")))
                .next()
                .unwrap_or_default();
            errors.push(format!(
                "board {} ({}x{}): {why}",
                i + 1,
                board.width,
                board.height
            ));
            continue;
        };
        let mut file = p.to_json(&board.to_json(), &text, external)?;
        if let Some((hv, hs)) = heur {
            file["compare"] = json!({"heuristic_volume": hv, "heuristic_steps": hs});
        }
        let info = json!({
            "mode": "placement", "diagram": dname,
            "heuristic_volume": heur.map(|h| h.0), "heuristic_steps": heur.map(|h| h.1),
            "board_fallback": i, "seconds": t0.elapsed().as_secs_f64(),
            "orders": log.iter().map(|(o, r)| json!({"order": o, "volume": r.as_ref().ok()})).collect::<Vec<_>>(),
        });
        let name = format!("{dname} · placement");
        return Ok(add_output(ctx, name, Output::Volume(file), vec![], info));
    }
    Err(format!(
        "the placement found no room on any board: {}",
        errors.join("; ")
    ))
}

fn add_run(ctx: &Ctx, name: String, schedule: Schedule, audit: Vec<Value>, info: Value) -> Value {
    add_output(ctx, name, Output::Schedule(schedule), audit, info)
}

fn add_output(ctx: &Ctx, name: String, out: Output, audit: Vec<Value>, info: Value) -> Value {
    let mut st = ctx.state.lock().unwrap();
    let id = st.runs.iter().map(|r| r.id + 1).max().unwrap_or(0);
    st.runs.push(RunEntry {
        id,
        name,
        out,
        audit,
        check: None,
        info,
    });
    run_info(st.runs.last().unwrap())
}

fn check(ctx: &Ctx, a: &Value) -> R {
    let id = u(a, "run")?;
    let samples = uo(a, "samples", 8);
    let (text, volume) = {
        let st = ctx.state.lock().unwrap();
        match &st
            .runs
            .iter()
            .find(|r| r.id == id)
            .ok_or("no such run")?
            .out
        {
            Output::Schedule(sch) => (sch.to_json(), false),
            Output::Volume(f) => (f.to_string(), true),
        }
    };
    let f = tmp("run.json");
    fs::write(&f, text).map_err(|e| e.to_string())?;
    let fs_ = f.to_string_lossy().into_owned();
    let samples_s = samples.to_string();
    let (out, err, _) = if volume {
        python(ctx, &["-m", "lattice.volume_check", &fs_, "--json"])?
    } else {
        python(
            ctx,
            &[
                "-m",
                "lattice.checker",
                &fs_,
                "--json",
                "--samples",
                &samples_s,
            ],
        )?
    };
    let _ = fs::remove_file(&f);
    let v: Value = serde_json::from_str(out.trim()).map_err(|_| {
        format!(
            "checker failed: {}",
            err.trim().lines().last().unwrap_or("no output")
        )
    })?;
    let findings = v["findings"].as_array().cloned().unwrap_or_default();
    let mut st = ctx.state.lock().unwrap();
    let r = st
        .runs
        .iter_mut()
        .find(|r| r.id == id)
        .ok_or("no such run")?;
    r.check = Some(findings);
    Ok(run_info(r))
}

fn view(ctx: &Ctx, q: &HashMap<String, String>) -> Result<String, String> {
    let ids: Vec<usize> = q
        .get("runs")
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default();
    let st = ctx.state.lock().unwrap();
    // In mode 3d (the default for a bare /view link is 2d) a placement is
    // shown alone in the 3D viewer, the last one selected; in mode 2d it is
    // shown layer by layer in the schedule viewer, beside the other run.
    let three_d = q.get("mode").is_some_and(|m| m == "3d");
    for id in ids.iter().take(2).rev().filter(|_| three_d) {
        let r = st.runs.iter().find(|r| r.id == *id).ok_or("no such run")?;
        if let Output::Volume(f) = &r.out {
            return Ok(super::volume_page(f));
        }
    }
    let mut runs = vec![];
    for id in ids.iter().take(2) {
        let r = st.runs.iter().find(|r| r.id == *id).ok_or("no such run")?;
        // The checker's findings once it has run, else the audit's.
        let findings = r.check.clone().unwrap_or_else(|| r.audit.clone());
        match &r.out {
            Output::Schedule(sch) => {
                runs.push(json!({ "name": r.name, "schedule": sch, "findings": findings }))
            }
            // The volume checker's findings are not schedule findings.
            Output::Volume(f) => {
                runs.push(json!({ "name": r.name, "schedule": f, "findings": null }))
            }
        }
    }
    if runs.is_empty() {
        return Ok(super::viz_template().to_string());
    }
    super::viz_page_values(runs)
}

fn download(ctx: &Ctx, id: &str) -> Result<(String, String), String> {
    let id: usize = id
        .trim_end_matches(".json")
        .parse()
        .map_err(|_| "bad id".to_string())?;
    let st = ctx.state.lock().unwrap();
    let r = st.runs.iter().find(|r| r.id == id).ok_or("no such run")?;
    Ok(match &r.out {
        Output::Schedule(sch) => (format!("run-{id}.json"), sch.to_json() + "\n"),
        Output::Volume(f) => (format!("run-{id}.vol.json"), f.to_string() + "\n"),
    })
}
