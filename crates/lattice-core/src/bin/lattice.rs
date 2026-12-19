//! Command-line tool for the lattice core.
//!
//! ```text
//! lattice board check FILE...
//! lattice board show FILE
//! lattice board family --cols single --rows paired -c 6 -r 4 --inputs 3 --outputs 3 [-o FILE]
//! lattice board column --columns 6 --inputs 3 --outputs 3 [-o FILE]
//! lattice board random --seed 7 --inputs 3 --outputs 3 [-o FILE]
//! lattice rollout DIAGRAM [--board FILE | --random-board SEED] [--policy random|heuristic|fallback] [--seed N] [-o SCHEDULE]
//! lattice search DIAGRAM [--t-ports 2 --s-sources 1 --max-width W] [-o SCHEDULE] [--viz page.html]
//! lattice place DIAGRAM [--board FILE] [--order all|greedy|index] [-o VOLUME]
//! lattice audit SCHEDULE...
//! lattice stress DIAGRAM... --rollouts 10000
//! lattice bench DIAGRAM [--board FILE] [--policy random|heuristic] [--seconds 5]
//! lattice viz SCHEDULE [SCHEDULE] -o view.html
//! ```

use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use lattice_core::audit::{audit, audit_file, Finding};
use lattice_core::diagram::Diagram;
use lattice_core::env::{Env, FixHandling, Settings};
use lattice_core::frame;

#[path = "lattice/serve.rs"]
mod serve;
use lattice_core::generate::{self, Factory, FamilySpec, Pattern, Placement};
use lattice_core::rng::Rng;
use lattice_core::rollout::{default_max_steps, random_rollout, rollout_then_fallback, Weights};
use lattice_core::schedule::Schedule;
use lattice_core::search::{self, SearchOptions};
use lattice_core::Board;

#[derive(Parser)]
#[command(name = "lattice", about = "Learned lattice-surgery router: core tools")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Board files: check, show and generate.
    #[command(subcommand)]
    Board(BoardCmd),
    /// One random legal rollout, handed over to the fallback after
    /// --max-steps steps; writes the schedule and audits it.
    Rollout {
        diagram: String,
        #[command(flatten)]
        run: RunArgs,
        /// random (then the fallback), heuristic (M6) or fallback.
        #[arg(long, default_value = "random")]
        policy: String,
        /// Stop at the step cap instead of handing over to the fallback.
        #[arg(long)]
        no_fallback: bool,
        /// Write the schedule here.
        #[arg(short, long)]
        output: Option<String>,
        /// Also write a viewer page for the run here.
        #[arg(long)]
        viz: Option<String>,
    },
    /// M6 board search: screen the family's candidate boards with the
    /// heuristic, compile the best three with every policy, keep the
    /// smallest-volume clean schedule.
    Search {
        diagram: String,
        #[arg(long, default_value_t = 2)]
        t_ports: usize,
        #[arg(long, default_value_t = 1)]
        s_sources: usize,
        /// Factory rate (steps per magic state) and storage.
        #[arg(long, default_value_t = 1)]
        rate: u32,
        #[arg(long, default_value_t = 1)]
        storage: u32,
        /// Assume fixes are done off the board (comparison only).
        #[arg(long)]
        external_fixes: bool,
        /// Size limit, in tiles.
        #[arg(long)]
        max_width: Option<usize>,
        #[arg(long)]
        max_height: Option<usize>,
        #[arg(long, default_value_t = 3)]
        finalists: usize,
        /// Screening threads (0: one per core).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Screen every candidate board (slower; the default is the quick
        /// search: seed boards and their better neighbours).
        #[arg(long)]
        full: bool,
        /// Write the chosen schedule here.
        #[arg(short, long)]
        output: Option<String>,
        /// Write the chosen board here.
        #[arg(long)]
        board_out: Option<String>,
        /// Write a viewer page: the chosen schedule beside the fallback's on the same board.
        #[arg(long)]
        viz: Option<String>,
        /// Print the summary as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Spider-first placement in 3D spacetime (first version; see
    /// docs/spider-placement-plan.md). Without --board, uses the board the
    /// quick board search picks for the heuristic, and compares volumes.
    Place {
        diagram: String,
        #[arg(long)]
        board: Option<String>,
        /// all (the portfolio), greedy, index or a shuffle seed.
        #[arg(long, default_value = "all")]
        order: String,
        /// Layers below the top searched by the router (0: automatic).
        #[arg(long, default_value_t = 0)]
        window: u32,
        #[arg(long)]
        external_fixes: bool,
        /// Write the volume file here.
        #[arg(short, long)]
        output: Option<String>,
        /// Write a 3D viewer page for the volume here.
        #[arg(long)]
        viz: Option<String>,
        /// Print a JSON summary.
        #[arg(long)]
        json: bool,
    },
    /// Read a finished schedule as a block volume (a `lattice-volume` file,
    /// as `place` writes): its patches and merge regions become spacetime
    /// cells, its contacts pipes, with block types. Same volume, W * H * N.
    Convert {
        schedule: String,
        /// Write the volume file here.
        #[arg(short, long)]
        output: Option<String>,
        /// Write a 3D viewer page for the volume here.
        #[arg(long)]
        viz: Option<String>,
    },
    /// Write a self-contained viewer page (open it in a browser, no server)
    /// for one schedule or spider placement, or two side by side, with their audit findings.
    Viz {
        files: Vec<String>,
        #[arg(short, long, default_value = "view.html")]
        output: String,
    },
    /// Track the Pauli frame through a complete schedule with random
    /// outcomes: the fix decisions and the output corrections.
    Frame {
        file: String,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Take the outcomes from this file instead: a JSON object listing the
        /// -1 outcomes, `{"merge": [..], "patch": [..], "holder": [..],
        /// "external_fix": [..]}` (merge indices, patch ids, spider ids).
        #[arg(long)]
        outcomes: Option<String>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Audit schedule files (R1--R11, R13, legs). Exits 1 on any finding.
    Audit { files: Vec<String> },
    /// Many audited random rollouts on random boards, each handed over to the
    /// fallback after a random number of steps (the M2 and M4 acceptance run).
    Stress {
        diagrams: Vec<String>,
        #[arg(long, default_value_t = 10000)]
        rollouts: u64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// A local GUI in the browser: pick or compile a circuit, make a board,
    /// run, check and view (http://127.0.0.1:PORT/).
    Serve {
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Directory of example diagrams (default: the repository's fixtures).
        #[arg(long)]
        examples: Option<String>,
        /// Python with the lattice package, for compiling circuits and the
        /// checker (default: .venv/bin/python if present, else python3).
        #[arg(long)]
        python: Option<String>,
        /// Open the page in the default browser.
        #[arg(long)]
        open: bool,
    },
    /// Actions per second of random rollouts.
    Bench {
        diagram: String,
        #[command(flatten)]
        run: RunArgs,
        /// random or heuristic.
        #[arg(long, default_value = "random")]
        policy: String,
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
    },
}

#[derive(Args)]
struct RunArgs {
    /// Board file. Default: the board the board search (M6) chooses.
    #[arg(long)]
    board: Option<String>,
    /// Use a random board with this seed instead.
    #[arg(long, conflicts_with = "board")]
    random_board: Option<u64>,
    /// Use the roomy column layout (a slot column per spider plus 8) instead.
    #[arg(long, conflicts_with_all = ["board", "random_board"])]
    column_layout: bool,
    /// Choose the board with the full search (every candidate) instead of
    /// the quick search.
    #[arg(long, conflicts_with_all = ["board", "random_board", "column_layout"])]
    full_search: bool,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Assume fixes are done off the board (comparison only).
    #[arg(long)]
    external_fixes: bool,
    /// Stop after this many steps (default 40 + 4 per spider + 2 per wire).
    #[arg(long)]
    max_steps: Option<u32>,
}

impl RunArgs {
    fn settings(&self) -> Settings {
        Settings::with_fix(if self.external_fixes {
            FixHandling::External
        } else {
            FixHandling::Reserved
        })
    }

    fn board(&self, d: &Diagram, text: &str) -> Result<Board, String> {
        let (i, o) = (d.inputs.len(), d.outputs.len());
        match (&self.board, self.random_board) {
            (Some(path), _) => load(path),
            (None, Some(seed)) => Ok(generate::random_board(&mut Rng::new(seed), i, o)),
            (None, None) if self.column_layout => {
                generate::column_layout(d.n() + 8, i, o, Factory::FREE_MAGIC)
            }
            (None, None) => {
                let opts = SearchOptions {
                    fix: self.settings().fix,
                    full: self.full_search,
                    ..SearchOptions::default()
                };
                let r = search::search(text, &opts)?;
                let best = &r.candidates[r.best];
                eprintln!(
                    "board: {} (chosen by the board search: {} steps by the {}, volume {})",
                    best.label(),
                    best.steps,
                    best.policy,
                    best.volume
                );
                Ok(best.board.clone())
            }
        }
    }

    fn max_steps(&self, d: &Diagram) -> u32 {
        self.max_steps.unwrap_or(default_max_steps(d))
    }
}

const VIZ_TEMPLATE: &str = include_str!("../../viz/viz.html");
const VOLUME_VIZ: &str = include_str!("../../viz/volume.html");
const VIZ_SLOT: &str = r#"<script id="lattice-data" type="application/json">null</script>"#;

/// Fill the viewer page with runs (name, schedule, audit findings).
fn viz_page(runs: &[(String, Schedule, Vec<Finding>)]) -> Result<String, String> {
    let runs: Vec<serde_json::Value> = runs
        .iter()
        .map(|(name, s, f)| serde_json::json!({ "name": name, "schedule": s, "findings": f }))
        .collect();
    viz_page_values(runs)
}

/// A finished schedule as a `lattice-volume` file.
fn schedule_volume(s: &Schedule) -> Result<serde_json::Value, String> {
    let board_json = s.board.to_string();
    let diagram_json = s.diagram.to_string();
    let b = Board::from_json(&board_json)?;
    let d = Diagram::from_json(&diagram_json)?;
    let p = lattice_core::place::from_schedule(s, &d, &b)?;
    let mut file = p.to_json(&board_json, &diagram_json, s.fixes == "external")?;
    file["source"] = serde_json::json!("schedule");
    Ok(file)
}

/// The 3D viewer page filled with a `lattice-volume` file.
fn volume_page(file: &serde_json::Value) -> String {
    // Inside <script>, "<" must not open a tag.
    let data = serde_json::to_string(file)
        .unwrap_or_default()
        .replace('<', "\\u003c");
    VOLUME_VIZ.replacen(
        VIZ_SLOT,
        &format!(r#"<script id="lattice-data" type="application/json">{data}</script>"#),
        1,
    )
}

fn viz_template() -> &'static str {
    VIZ_TEMPLATE
}

fn viz_page_values(runs: Vec<serde_json::Value>) -> Result<String, String> {
    let data = serde_json::json!({ "format": "lattice-viz", "version": 1, "runs": runs });
    // Inside <script>, "<" must not open a tag.
    let json = serde_json::to_string(&data)
        .map_err(|e| e.to_string())?
        .replace('<', "\\u003c");
    let slot = format!(r#"<script id="lattice-data" type="application/json">{json}</script>"#);
    if !VIZ_TEMPLATE.contains(VIZ_SLOT) {
        return Err("viewer template has no data slot".into());
    }
    Ok(VIZ_TEMPLATE.replacen(VIZ_SLOT, &slot, 1))
}

fn write_viz(runs: &[(String, Schedule, Vec<Finding>)], path: &str) -> Result<(), String> {
    fs::write(path, viz_page(runs)?).map_err(|e| format!("{path}: {e}"))?;
    eprintln!("viewer written to {path}");
    Ok(())
}

fn load_diagram(path: &str) -> Result<(Diagram, String), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let d = Diagram::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
    Ok((d, text))
}

fn run(cmd: Cmd) -> Result<bool, String> {
    match cmd {
        Cmd::Board(_) => unreachable!(),
        Cmd::Rollout {
            diagram,
            run,
            policy,
            no_fallback,
            output,
            viz,
        } => {
            let (d, text) = load_diagram(&diagram)?;
            let board = run.board(&d, &text)?;
            let max = run.max_steps(&d);
            let mut env = Env::new(board, d, run.settings())?;
            if !env.fits() {
                println!(
                    "{diagram}: does not fit the {}x{} board (the fallback cannot finish from the start)",
                    env.board.width, env.board.height
                );
                return Ok(false);
            }
            let mut rng = Rng::new(run.seed);
            let (out, hand) = if policy == "heuristic" || policy == "fallback" {
                let mut o = lattice_core::rollout::Outcome::default();
                if policy == "heuristic" {
                    let h = lattice_core::heuristic::run(&mut env)?;
                    println!(
                        "  heuristic: {} steps ({} greedy, {} replaced by fallback steps); the fallback alone takes {}; {} actions refused",
                        h.steps, h.greedy_steps, h.fallback_steps, h.bound, h.refused
                    );
                    o.actions = h.actions;
                    o.illegal = h.illegal;
                } else {
                    let cap = 4 * lattice_core::safety::fallback_bound(&env.diagram, &env.board);
                    lattice_core::safety::fallback_finish(&mut env, cap)?;
                }
                (o, None)
            } else if policy != "random" {
                return Err(format!(
                    "unknown policy {policy} (random, heuristic, fallback)"
                ));
            } else if no_fallback {
                (
                    random_rollout(&mut env, &mut rng, &Weights::default(), max),
                    None,
                )
            } else {
                let h = rollout_then_fallback(&mut env, &mut rng, &Weights::default(), max);
                (h.random.clone(), Some(h))
            };
            let s = Schedule::from_env(&env, &text)?;
            let findings = audit(&env.board, &env.diagram, &s);
            if let Some(h) = &hand {
                if let Some(e) = &h.error {
                    println!("  fallback failed: {e}");
                } else if h.fallback_steps > 0 {
                    println!(
                        "  handed over after {} random steps; the fallback took {} more (replay predicted {})",
                        out.steps,
                        h.fallback_steps,
                        h.predicted.map_or("none".into(), |p| p.to_string())
                    );
                }
            }
            let st = &env.safety_stats;
            println!(
                "  R12: {} checks ({} quick, {} exact), {} refused, {:.0} ns on average",
                st.checks,
                st.quick,
                st.exact,
                st.refused,
                st.nanos as f64 / st.checks.max(1) as f64
            );
            println!(
                "{}: {} in {} steps, {} actions, volume {} ({}x{}x{}), {} audit findings",
                diagram,
                if env.is_done() { "done" } else { "not done" },
                env.steps_done(),
                out.actions,
                s.volume,
                env.board.width,
                env.board.height,
                s.steps,
                findings.len()
            );
            for f in &findings {
                println!("  {f}");
            }
            for m in &out.illegal {
                println!("  offered but refused: {m}");
            }
            if let Some(path) = output {
                fs::write(&path, s.to_json() + "\n").map_err(|e| format!("{path}: {e}"))?;
            }
            if let Some(path) = viz {
                write_viz(&[(diagram.clone(), s, findings.clone())], &path)?;
            }
            let fb_ok = hand.is_none_or(|h| h.error.is_none());
            Ok(findings.is_empty() && out.illegal.is_empty() && fb_ok)
        }
        Cmd::Search {
            diagram,
            t_ports,
            s_sources,
            rate,
            storage,
            external_fixes,
            max_width,
            max_height,
            finalists,
            threads,
            full,
            output,
            board_out,
            viz,
            json,
        } => {
            let text = fs::read_to_string(&diagram).map_err(|e| format!("{diagram}: {e}"))?;
            let opts = SearchOptions {
                n_t: t_ports,
                n_s: s_sources,
                factory: {
                    let mut f = Factory::FREE_MAGIC;
                    f.rate = rate;
                    f.storage = storage;
                    f.initial_stock = storage;
                    f
                },
                fix: if external_fixes {
                    FixHandling::External
                } else {
                    FixHandling::Reserved
                },
                max_width,
                max_height,
                finalists,
                threads,
                full,
                quick_all: search::QUICK_ALL,
            };
            let t0 = Instant::now();
            let r = search::search(&text, &opts)?;
            let dt = t0.elapsed().as_secs_f64();
            let best = &r.candidates[r.best];
            if json {
                println!("{}", serde_json::to_string_pretty(&r.summary()).unwrap());
            } else {
                for sz in &r.smallest {
                    println!(
                        "smallest {}/{}: {}",
                        sz.cols,
                        sz.rows,
                        sz.m.map_or("does not fit".into(), |m| format!("{m} slots"))
                    );
                }
                let mut order: Vec<usize> = (0..r.candidates.len()).collect();
                order.sort_by_key(|&i| (r.candidates[i].heuristic_volume, i));
                println!(
                    "{} candidates screened in {dt:.2} s; the best by heuristic volume:",
                    r.candidates.len()
                );
                for &i in order.iter().take(8) {
                    let c = &r.candidates[i];
                    println!(
                        "  {:>3} {:<44} heuristic {:>4} steps V={:<8}{}",
                        i,
                        c.label(),
                        c.heuristic_steps,
                        c.heuristic_volume,
                        c.fallback_steps
                            .map_or(String::new(), |f| format!(" fallback {f} steps (finalist)"))
                    );
                }
                println!(
                    "chosen: {} by the {}: {} steps, volume {}",
                    best.label(),
                    best.policy,
                    r.schedule.steps,
                    r.schedule.volume
                );
            }
            if let Some(path) = output {
                fs::write(&path, r.schedule.to_json() + "\n")
                    .map_err(|e| format!("{path}: {e}"))?;
            }
            if let Some(path) = board_out {
                fs::write(&path, best.board.to_json() + "\n")
                    .map_err(|e| format!("{path}: {e}"))?;
            }
            if let Some(path) = viz {
                let mut runs = vec![(
                    format!("{} · {} on {}", diagram, best.policy, best.label()),
                    r.schedule.clone(),
                    vec![],
                )];
                if let Some(f) = r.fallback_on_best() {
                    if best.policy != "fallback" {
                        runs.push((
                            format!("{diagram} · fallback on the same board"),
                            f.clone(),
                            vec![],
                        ));
                    }
                }
                write_viz(&runs, &path)?;
            }
            Ok(true)
        }
        Cmd::Place {
            diagram,
            board,
            order,
            window,
            external_fixes,
            output,
            viz,
            json,
        } => {
            use lattice_core::place::{self, Order, PlaceOptions};
            let (d, text) = load_diagram(&diagram)?;
            let t0 = Instant::now();
            // Boards to try: the given one, or the search's choice and then
            // its other finalists (a tight board can leave the placement
            // without room to route).
            let boards: Vec<(Board, Option<(u64, u32)>)> = match &board {
                Some(path) => vec![(load(path)?, None)],
                None => {
                    let mut opts = SearchOptions::default();
                    if external_fixes {
                        opts.fix = FixHandling::External;
                    }
                    let r = search::search(&text, &opts)?;
                    place::search_boards(&r)?
                        .into_iter()
                        .map(|(b, v, n)| (b, Some((v, n))))
                        .collect()
                }
            };
            let t_search = t0.elapsed().as_secs_f64();
            let base = PlaceOptions {
                order: Order::Greedy,
                window,
                external_fixes,
            };
            let t1 = Instant::now();
            let one = match order.as_str() {
                "all" => None,
                "greedy" => Some(Order::Greedy),
                "frontier" => Some(Order::Frontier),
                "index" => Some(Order::Index),
                s => Some(Order::Shuffled(
                    s.parse().map_err(|_| format!("unknown order {s:?}"))?,
                )),
            };
            let mut found = None;
            let mut fallback = 0usize;
            for (i, (b, heur)) in boards.iter().enumerate() {
                let (best, log) = match one {
                    None => place::place_best(&d, b, &base),
                    Some(order) => {
                        let o = PlaceOptions {
                            order,
                            ..base.clone()
                        };
                        match place::place(&d, b, &o) {
                            Ok(p) => {
                                let v = p.volume;
                                (Some(p), vec![(order.label(), Ok(v))])
                            }
                            Err(e) => (None, vec![(order.label(), Err(e))]),
                        }
                    }
                };
                match best {
                    Some(p) => {
                        found = Some((p, log, b.clone(), *heur));
                        fallback = i;
                        break;
                    }
                    None => {
                        eprintln!("board {}x{} ({}):", b.width, b.height, i + 1);
                        for (o, r) in &log {
                            eprintln!("  {o}: {}", r.as_ref().err().unwrap());
                        }
                    }
                }
            }
            let t_place = t1.elapsed().as_secs_f64();
            let Some((p, log, b, heur)) = found else {
                return Err("no order finished on any board".into());
            };
            if fallback > 0 {
                eprintln!(
                    "placed on the search's finalist board {} ({}x{}): the first {fallback} left no room to route",
                    fallback + 1,
                    b.width,
                    b.height
                );
            }
            let mut file = p.to_json(&b.to_json(), &text, external_fixes)?;
            if let Some((hv, hs)) = heur {
                file["compare"] =
                    serde_json::json!({"heuristic_volume": hv, "heuristic_steps": hs});
            }
            if let Some(path) = &viz {
                let page = volume_page(&file);
                fs::write(path, page).map_err(|e| format!("{path}: {e}"))?;
                eprintln!("viewer written to {path}");
            }
            if let Some(path) = &output {
                fs::write(path, serde_json::to_string(&file).unwrap())
                    .map_err(|e| format!("{path}: {e}"))?;
            }
            let area = (b.width * b.height) as u64;
            if json {
                let summary = serde_json::json!({
                    "width": b.width, "height": b.height, "steps": p.steps, "volume": p.volume,
                    "cells_used": p.cells_used, "splits": p.splits, "order": p.order,
                    "heuristic_volume": heur.map(|h| h.0), "heuristic_steps": heur.map(|h| h.1),
                    "seconds_search": t_search, "seconds_place": t_place, "board_fallback": fallback,
                    "orders": log.iter().map(|(o, r)| serde_json::json!({"order": o, "volume": r.as_ref().ok(), "error": r.as_ref().err()})).collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            } else {
                println!("board {}x{}", b.width, b.height);
                for (o, r) in &log {
                    match r {
                        Ok(v) => println!("  {o:<12} volume {v} ({} steps)", v / area),
                        Err(e) => println!("  {o:<12} failed: {e}"),
                    }
                }
                println!(
                    "placement: {} steps, volume {}, {:.0}% of cells used, {} splits ({:.2} s)",
                    p.steps,
                    p.volume,
                    100.0 * p.cells_used as f64 / p.volume as f64,
                    p.splits,
                    t_place
                );
                if let Some((hv, hs)) = heur {
                    println!(
                        "heuristic on the same board: {hs} steps, volume {hv} (placement is {:+.1}%)",
                        100.0 * (p.volume as f64 / hv as f64 - 1.0)
                    );
                }
            }
            Ok(true)
        }
        Cmd::Convert {
            schedule,
            output,
            viz,
        } => {
            let text = fs::read_to_string(&schedule).map_err(|e| format!("{schedule}: {e}"))?;
            let s = Schedule::from_json(&text).map_err(|e| format!("{schedule}: {e}"))?;
            let file = schedule_volume(&s).map_err(|e| format!("{schedule}: {e}"))?;
            println!(
                "{schedule}: {} steps, volume {}, {} cells used",
                file["steps"], file["volume"], file["cells_used"]
            );
            if let Some(path) = &viz {
                fs::write(path, volume_page(&file)).map_err(|e| format!("{path}: {e}"))?;
                eprintln!("viewer written to {path}");
            }
            if let Some(path) = &output {
                fs::write(path, serde_json::to_string(&file).unwrap())
                    .map_err(|e| format!("{path}: {e}"))?;
            }
            Ok(true)
        }
        Cmd::Viz { files, output } => {
            if files.is_empty() || files.len() > 2 {
                return Err("give one schedule or placement, or two to compare".into());
            }
            let mut runs = vec![];
            for f in &files {
                let text = fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
                let v: serde_json::Value =
                    serde_json::from_str(&text).map_err(|e| format!("{f}: {e}"))?;
                if v["format"] == "lattice-volume" {
                    // A spider placement: shown layer by layer (the volume
                    // checker, not the schedule audit, applies to it).
                    println!("{f}: spider placement (check it with lattice.volume_check)");
                    runs.push(serde_json::json!({ "name": f, "schedule": v, "findings": null }));
                    continue;
                }
                let s = Schedule::from_json(&text).map_err(|e| format!("{f}: {e}"))?;
                let findings = audit_file(&s).map_err(|e| format!("{f}: {e}"))?;
                println!("{f}: {} audit findings", findings.len());
                runs.push(serde_json::json!({ "name": f, "schedule": s, "findings": findings }));
            }
            fs::write(&output, viz_page_values(runs)?).map_err(|e| format!("{output}: {e}"))?;
            eprintln!("viewer written to {output}");
            Ok(true)
        }
        Cmd::Serve {
            port,
            examples,
            python,
            open,
        } => {
            serve::serve(serve::Options {
                port,
                fixtures: examples.map(Into::into),
                python,
                open,
            })?;
            Ok(true)
        }
        Cmd::Frame {
            file,
            seed,
            outcomes,
            json,
        } => {
            let text = fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
            let s = Schedule::from_json(&text).map_err(|e| format!("{file}: {e}"))?;
            let d =
                Diagram::from_json(&s.diagram.to_string()).map_err(|e| format!("{file}: {e}"))?;
            let f = if let Some(path) = outcomes {
                let text = fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let v: serde_json::Value =
                    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
                let set = |k: &str| -> std::collections::HashSet<u64> {
                    v.get(k)
                        .and_then(|a| a.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                        .unwrap_or_default()
                };
                let (m, p, h, e) = (
                    set("merge"),
                    set("patch"),
                    set("holder"),
                    set("external_fix"),
                );
                frame::track(&d, &s, &mut |x| match x {
                    frame::Measured::Merge(i) => m.contains(&(i as u64)),
                    frame::Measured::Patch(i) => p.contains(&(i as u64)),
                    frame::Measured::Holder(i) => h.contains(&(i as u64)),
                    frame::Measured::ExternalFix(i) => e.contains(&(i as u64)),
                })?
            } else {
                let mut rng = Rng::new(seed);
                frame::track(&d, &s, &mut |_| rng.unit() < 0.5)?
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&f).map_err(|e| e.to_string())?
                );
                return Ok(true);
            }
            println!("{file}: {} outcomes drawn (seed {seed})", f.measured);
            for x in &f.fixes {
                println!(
                    "  T piece of spider {} at step {}: r = {} -> {}",
                    x.spider,
                    x.step,
                    x.r,
                    if x.applied { "fix applied" } else { "no fix" }
                );
            }
            for o in &f.outputs {
                let p = match (o.x, o.z) {
                    (false, false) => "I",
                    (true, false) => "X",
                    (false, true) => "Z",
                    (true, true) => "XZ",
                };
                println!(
                    "  output q{} (spider {}, {:?} edge): apply {p}",
                    o.qubit, o.spider, o.edge
                );
            }
            Ok(true)
        }
        Cmd::Audit { files } => {
            let mut ok = true;
            for f in &files {
                let text = fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
                let s = Schedule::from_json(&text).map_err(|e| format!("{f}: {e}"))?;
                let findings = audit_file(&s).map_err(|e| format!("{f}: {e}"))?;
                if findings.is_empty() {
                    println!(
                        "{f}: ok ({}, {} steps, volume {})",
                        if s.complete { "complete" } else { "partial" },
                        s.steps,
                        s.volume
                    );
                } else {
                    ok = false;
                    for x in findings {
                        println!("{f}: {x}");
                    }
                }
            }
            Ok(ok)
        }
        Cmd::Stress {
            diagrams,
            rollouts,
            seed,
        } => {
            let ds: Vec<(Diagram, String)> = diagrams
                .iter()
                .map(|p| load_diagram(p))
                .collect::<Result<_, _>>()?;
            if ds.is_empty() {
                return Err("no diagrams".into());
            }
            let t0 = Instant::now();
            let (mut done, mut actions, mut bad, mut unfit, mut handed) =
                (0u64, 0u64, 0u64, 0u64, 0u64);
            let (mut checks, mut nanos, mut exact) = (0u64, 0u64, 0u64);
            for i in 0..rollouts {
                let (d, text) = &ds[(i % ds.len() as u64) as usize];
                let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(i));
                let board = generate::random_board(&mut rng, d.inputs.len(), d.outputs.len());
                let fix = if i % 4 == 3 {
                    FixHandling::External
                } else {
                    FixHandling::Reserved
                };
                let max = default_max_steps(d);
                let mut env = Env::new(board, d.clone(), Settings::with_fix(fix))?;
                if !env.fits() {
                    unfit += 1;
                    continue;
                }
                let random_steps = rng.range(0, max as usize) as u32;
                let h =
                    rollout_then_fallback(&mut env, &mut rng, &Weights::default(), random_steps);
                let out = &h.random;
                let s = Schedule::from_env(&env, text)?;
                let mut findings: Vec<String> = audit(&env.board, &env.diagram, &s)
                    .iter()
                    .map(|f| f.to_string())
                    .collect();
                if let Some(e) = &h.error {
                    findings.push(format!("fallback: {e}"));
                } else if !env.is_done() {
                    findings.push("not done".into());
                }
                if h.fallback_steps > 0 && h.predicted != Some(h.fallback_steps) {
                    findings.push(format!(
                        "replay predicted {:?}, the fallback took {}",
                        h.predicted, h.fallback_steps
                    ));
                }
                done += env.is_done() as u64;
                handed += (h.fallback_steps > 0) as u64;
                actions += out.actions;
                checks += env.safety_stats.checks;
                nanos += env.safety_stats.nanos;
                exact += env.safety_stats.exact;
                if !findings.is_empty() || !out.illegal.is_empty() {
                    bad += 1;
                    if bad <= 5 {
                        println!(
                            "rollout {i} ({}):",
                            diagrams[(i % ds.len() as u64) as usize]
                        );
                        for f in findings.iter().take(5) {
                            println!("  {f}");
                        }
                        for m in out.illegal.iter().take(5) {
                            println!("  offered but refused: {m}");
                        }
                    }
                }
            }
            let fit = rollouts - unfit;
            println!(
                "{rollouts} rollouts ({unfit} boards too small), {done}/{fit} finished, {handed} via the fallback, {actions} actions, {bad} with rule breaks, {:.1} s",
                t0.elapsed().as_secs_f64()
            );
            println!(
                "R12: {checks} checks, {exact} exact, {:.0} ns on average",
                nanos as f64 / checks.max(1) as f64
            );
            Ok(bad == 0 && done == fit)
        }
        Cmd::Bench {
            diagram,
            run,
            policy,
            seconds,
        } => {
            let (d, text) = load_diagram(&diagram)?;
            let board = run.board(&d, &text)?;
            if policy == "heuristic" {
                let (w, h) = (board.width, board.height);
                let t0 = Instant::now();
                let (mut n, mut actions, mut refused, mut steps) = (0u64, 0u64, 0u64, 0u64);
                while t0.elapsed().as_secs_f64() < seconds {
                    let mut env = Env::new(board.clone(), d.clone(), run.settings())?;
                    let out = lattice_core::heuristic::run(&mut env)?;
                    n += 1;
                    actions += out.actions;
                    refused += out.refused;
                    steps += out.steps as u64;
                }
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "{diagram} on {w}x{h}: {n} heuristic runs ({:.1} steps each, {:.1} ms each), {actions} actions applied and {refused} refused in {dt:.2} s: {:.0} actions/s ({:.0} attempts/s)",
                    steps as f64 / n as f64,
                    1000.0 * dt / n as f64,
                    actions as f64 / dt,
                    (actions + refused) as f64 / dt
                );
                return Ok(true);
            }
            if policy != "random" {
                return Err(format!("unknown policy {policy} (random, heuristic)"));
            }
            let max = run.max_steps(&d);
            let (w, h) = (board.width, board.height);
            let t0 = Instant::now();
            let (mut n, mut actions, mut done, mut steps) = (0u64, 0u64, 0u64, 0u64);
            let (mut checks, mut nanos) = (0u64, 0u64);
            let mut rng = Rng::new(run.seed);
            while t0.elapsed().as_secs_f64() < seconds {
                let mut env = Env::new(board.clone(), d.clone(), run.settings())?;
                let out = random_rollout(&mut env, &mut rng, &Weights::default(), max);
                n += 1;
                actions += out.actions;
                done += out.done as u64;
                steps += out.steps as u64;
                checks += env.safety_stats.checks;
                nanos += env.safety_stats.nanos;
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "{diagram} on {w}x{h}: {n} rollouts ({done} finished, {:.1} steps on average), {actions} actions in {dt:.2} s: {:.0} actions/s",
                steps as f64 / n as f64,
                actions as f64 / dt
            );
            println!(
                "R12: {checks} checks, {:.0} ns on average",
                nanos as f64 / checks.max(1) as f64
            );
            Ok(true)
        }
    }
}

#[derive(Subcommand)]
enum BoardCmd {
    /// Check board files against B1--B4. Exits 1 if any is invalid.
    Check { files: Vec<String> },
    /// Print a board as text: S slot, . lane, # dead, I/O inputs/outputs, T port, s S source.
    Show { file: String },
    /// A board of the parametrised family used by the board search.
    Family {
        #[arg(long, default_value = "single")]
        cols: Pattern,
        #[arg(long, default_value = "single")]
        rows: Pattern,
        /// Slot columns.
        #[arg(short)]
        c: usize,
        /// Slot rows.
        #[arg(short)]
        r: usize,
        #[arg(long, default_value = "spread")]
        placement: Placement,
        #[arg(long, default_value_t = 1)]
        t_ports: usize,
        #[arg(long, default_value_t = 1)]
        s_sources: usize,
        #[command(flatten)]
        io: Io,
    },
    /// The simple three-row column layout.
    Column {
        #[arg(long)]
        columns: usize,
        #[command(flatten)]
        io: Io,
    },
    /// A random valid board (with dead tiles and varied factories), seeded.
    Random {
        #[arg(long)]
        seed: u64,
        #[arg(long)]
        inputs: usize,
        #[arg(long)]
        outputs: usize,
        #[arg(short, long)]
        output: Option<String>,
    },
}

#[derive(Args)]
struct Io {
    #[arg(long)]
    inputs: usize,
    #[arg(long)]
    outputs: usize,
    /// Factory rate (steps per T state); default free magic.
    #[arg(long, default_value_t = 1)]
    rate: u32,
    #[arg(long, default_value_t = 1)]
    storage: u32,
    #[arg(long)]
    stock: Option<u32>,
    /// Write the board here instead of printing it.
    #[arg(short, long)]
    output: Option<String>,
}

impl Io {
    fn factory(&self) -> Factory {
        {
            let mut f = Factory::FREE_MAGIC;
            f.rate = self.rate;
            f.storage = self.storage;
            f.initial_stock = self.stock.unwrap_or(self.storage);
            f
        }
    }
}

fn emit(b: &Board, out: &Option<String>) -> ExitCode {
    let v = b.validate();
    if !v.is_empty() {
        for x in v {
            eprintln!("generated board is invalid: {x}");
        }
        return ExitCode::FAILURE;
    }
    match out {
        Some(path) => {
            if let Err(e) = fs::write(path, b.to_json() + "\n") {
                eprintln!("error: {path}: {e}");
                return ExitCode::FAILURE;
            }
            eprintln!(
                "{}: {}x{}, {} slots",
                path,
                b.width,
                b.height,
                b.count(lattice_core::Tile::Slot)
            );
            eprint!("{}", b.render());
        }
        None => println!("{}", b.to_json()),
    }
    ExitCode::SUCCESS
}

fn load(path: &str) -> Result<Board, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    Board::from_json(&text).map_err(|e| format!("{path}: {e}"))
}

fn main() -> ExitCode {
    let cmd = match Cli::parse().cmd {
        Cmd::Board(cmd) => cmd,
        other => {
            return match run(other) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    };
    match cmd {
        BoardCmd::Check { files } => {
            let mut ok = true;
            for f in &files {
                match load(f) {
                    Err(e) => {
                        ok = false;
                        eprintln!("{e}");
                    }
                    Ok(b) => {
                        let v = b.validate();
                        if v.is_empty() {
                            println!("{f}: valid ({}x{})", b.width, b.height);
                        } else {
                            ok = false;
                            for x in v {
                                println!("{f}: {x}");
                            }
                        }
                    }
                }
            }
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        BoardCmd::Show { file } => match load(&file) {
            Ok(b) => {
                print!("{}", b.render());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        BoardCmd::Family {
            cols,
            rows,
            c,
            r,
            placement,
            t_ports,
            s_sources,
            io,
        } => {
            let spec = FamilySpec {
                cols,
                rows,
                c,
                r,
                n_in: io.inputs,
                n_out: io.outputs,
                placement,
                n_t: t_ports,
                n_s: s_sources,
                factory: io.factory(),
            };
            match generate::family(&spec) {
                Ok(b) => emit(&b, &io.output),
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        BoardCmd::Column { columns, io } => {
            match generate::column_layout(columns, io.inputs, io.outputs, io.factory()) {
                Ok(b) => emit(&b, &io.output),
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        BoardCmd::Random {
            seed,
            inputs,
            outputs,
            output,
        } => {
            let b = generate::random_board(&mut Rng::new(seed), inputs, outputs);
            emit(&b, &output)
        }
    }
}
