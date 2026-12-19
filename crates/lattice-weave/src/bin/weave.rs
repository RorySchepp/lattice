//! `weave`, the Lattice Weave command-line tool.
//!
//! ```text
//! weave board check FILE...
//! weave board show FILE
//! weave board family --cols single --rows paired -c 6 -r 4 --inputs 3 --outputs 3 [-o FILE]
//! weave board column --columns 6 --inputs 3 --outputs 3 [-o FILE]
//! weave board random --seed 7 --inputs 3 --outputs 3 [-o FILE]
//! weave place DIAGRAM [--board FILE] [--order all|greedy|frontier|index|SEED] [-o VOLUME] [--viz page.html]
//! weave viz VOLUME|SCHEDULE [VOLUME|SCHEDULE] [--layers] -o view.html
//! weave serve [--port 8765] [--open]
//! ```

use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use lattice_weave::diagram::Diagram;

#[path = "weave/serve.rs"]
mod serve;
use lattice_weave::generate::{self, Factory, FamilySpec, Pattern, Placement};
use lattice_weave::place::{self, Order, PlaceOptions};
use lattice_weave::rng::Rng;
use lattice_weave::search::{self, SearchOptions};
use lattice_weave::Board;

#[derive(Parser)]
#[command(
    name = "weave",
    about = "Lattice Weave: a lattice-surgery spider compiler"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Board files: check, show and generate.
    #[command(subcommand)]
    Board(BoardCmd),
    /// Pack a diagram's spiders into 3D spacetime. Without --board, the
    /// board search picks the board: it packs every candidate board of the
    /// family once (greedy order) and the best few with every order.
    Place {
        diagram: String,
        /// Place on this board instead of searching.
        #[arg(long)]
        board: Option<String>,
        /// all (the portfolio), greedy, frontier, index or a shuffle seed.
        #[arg(long, default_value = "all")]
        order: String,
        /// Layers below the top searched by the router (0: automatic).
        #[arg(long, default_value_t = 0)]
        window: u32,
        /// Fixes done off the board (for comparison only).
        #[arg(long)]
        external_fixes: bool,
        /// Keep every spider Z (no recolouring).
        #[arg(long)]
        no_recolour: bool,
        /// No Hadamard boxes (Hadamard pipes may touch blocks TQEC cannot
        /// build).
        #[arg(long)]
        no_boxes: bool,
        #[command(flatten)]
        search: SearchArgs,
        /// Write the volume file here.
        #[arg(short, long)]
        output: Option<String>,
        /// Write the chosen board here.
        #[arg(long)]
        board_out: Option<String>,
        /// Write a 3D viewer page for the volume here.
        #[arg(long)]
        viz: Option<String>,
        /// Print the board search's candidates too.
        #[arg(long)]
        candidates: bool,
        /// Print a JSON summary.
        #[arg(long)]
        json: bool,
    },
    /// Write a self-contained viewer page (open it in a browser, no server)
    /// for a placement: the 3D view, or with --layers layer by layer (one
    /// schedule or placement, or two side by side).
    Viz {
        files: Vec<String>,
        #[arg(long)]
        layers: bool,
        #[arg(short, long, default_value = "view.html")]
        output: String,
    },
    /// A local GUI in the browser: pick or compile a circuit, place it,
    /// check and view (http://127.0.0.1:PORT/).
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
}

/// Board search options (used without --board).
#[derive(Args)]
struct SearchArgs {
    #[arg(long, default_value_t = 2)]
    t_ports: usize,
    #[arg(long, default_value_t = 1)]
    s_sources: usize,
    /// Factory rate (steps per magic state) and storage.
    #[arg(long, default_value_t = 1)]
    rate: u32,
    #[arg(long, default_value_t = 1)]
    storage: u32,
    /// Size limit, in tiles.
    #[arg(long)]
    max_width: Option<usize>,
    #[arg(long)]
    max_height: Option<usize>,
    /// Boards that get every order.
    #[arg(long, default_value_t = 3)]
    finalists: usize,
    /// Threads (0: one per core).
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Pack every candidate board (slower; the default is the quick
    /// search: seed boards and their better neighbours).
    #[arg(long)]
    full: bool,
}

const VIZ_TEMPLATE: &str = include_str!("../../viz/viz.html");
const VOLUME_VIZ: &str = include_str!("../../viz/volume.html");
const VIZ_SLOT: &str = r#"<script id="lattice-data" type="application/json">null</script>"#;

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

/// The layer viewer page filled with runs (`{"name", "volume"}`).
fn viz_page_values(runs: Vec<serde_json::Value>) -> Result<String, String> {
    let data = serde_json::json!({ "format": "lattice-viz", "version": 2, "runs": runs });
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

fn load_diagram(path: &str) -> Result<(Diagram, String), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let d = Diagram::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
    Ok((d, text))
}

fn parse_order(s: &str) -> Result<Option<Order>, String> {
    Ok(match s {
        "all" => None,
        "greedy" => Some(Order::Greedy),
        "frontier" => Some(Order::Frontier),
        "index" => Some(Order::Index),
        s => Some(Order::Shuffled(
            s.parse().map_err(|_| format!("unknown order {s:?}"))?,
        )),
    })
}

fn run(cmd: Cmd) -> Result<bool, String> {
    match cmd {
        Cmd::Board(_) => unreachable!(),
        Cmd::Place {
            diagram,
            board,
            order,
            window,
            external_fixes,
            no_recolour,
            no_boxes,
            search: sa,
            output,
            board_out,
            viz,
            candidates,
            json,
        } => {
            let (d, text) = load_diagram(&diagram)?;
            let one = parse_order(&order)?;
            let base = PlaceOptions {
                order: Order::Greedy,
                window,
                external_fixes,
                recolour: !no_recolour,
                boxes: !no_boxes,
                ..PlaceOptions::default()
            };
            let t0 = Instant::now();
            let mut summary = serde_json::Value::Null;
            let mut label = None;
            let (p, log, b) = match &board {
                Some(path) => {
                    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                    let b = Board::from_json(&text).map_err(|e| format!("{path}: {e}"))?;
                    let (best, log) = match one {
                        None => place::place_best(&d, &b, &base),
                        Some(order) => {
                            let o = PlaceOptions {
                                order,
                                ..base.clone()
                            };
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
                        for (o, r) in &log {
                            eprintln!("  {o}: {}", r.as_ref().err().unwrap());
                        }
                        return Err("no order finished on this board".into());
                    };
                    (p, log, b)
                }
                None => {
                    if one.is_some() {
                        return Err(
                            "--order needs --board (the board search tries every order)".into()
                        );
                    }
                    let mut f = Factory::FREE_MAGIC;
                    f.rate = sa.rate;
                    f.storage = sa.storage;
                    f.initial_stock = sa.storage;
                    let opts = SearchOptions {
                        n_t: sa.t_ports,
                        n_s: sa.s_sources,
                        factory: f,
                        external_fixes,
                        max_width: sa.max_width,
                        max_height: sa.max_height,
                        finalists: sa.finalists,
                        threads: sa.threads,
                        full: sa.full,
                        quick_all: search::QUICK_ALL,
                        recolour: !no_recolour,
                        boxes: !no_boxes,
                    };
                    let r = search::search(&d, &opts)?;
                    if candidates && !json {
                        println!("{} candidate boards packed:", r.candidates.len());
                        let mut idx: Vec<usize> = (0..r.candidates.len()).collect();
                        idx.sort_by_key(|&i| (r.candidates[i].volume, i));
                        for i in idx {
                            let c = &r.candidates[i];
                            println!(
                                "  {}{:<48} greedy {:>6}{}",
                                if i == r.best { "* " } else { "  " },
                                c.label(),
                                c.screen_volume,
                                if c.finalist {
                                    format!("  best {:>6} ({})", c.volume, c.order)
                                } else {
                                    String::new()
                                }
                            );
                        }
                    }
                    summary = r.summary();
                    label = Some(r.candidates[r.best].label());
                    let b = r.board().clone();
                    (r.placed, r.log, b)
                }
            };
            let secs = t0.elapsed().as_secs_f64();
            let file = p.to_json(&b.to_json(), &text, external_fixes)?;
            if let Some(path) = &board_out {
                fs::write(path, b.to_json() + "\n").map_err(|e| format!("{path}: {e}"))?;
            }
            if let Some(path) = &viz {
                fs::write(path, volume_page(&file)).map_err(|e| format!("{path}: {e}"))?;
                eprintln!("viewer written to {path}");
            }
            if let Some(path) = &output {
                fs::write(path, serde_json::to_string(&file).unwrap())
                    .map_err(|e| format!("{path}: {e}"))?;
            }
            let area = (b.width * b.height) as u64;
            if json {
                let out = serde_json::json!({
                    "width": b.width, "height": b.height, "steps": p.steps, "volume": p.volume,
                    "cells_used": p.cells_used, "splits": p.splits, "order": p.order,
                    "seconds": secs, "search": summary,
                    "orders": log.iter().map(|(o, r)| serde_json::json!({"order": o, "volume": r.as_ref().ok(), "error": r.as_ref().err()})).collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                match &label {
                    Some(l) => println!("board {l}"),
                    None => println!("board {}x{}", b.width, b.height),
                }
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
                    secs
                );
            }
            Ok(true)
        }
        Cmd::Viz {
            files,
            layers,
            output,
        } => {
            let max = if layers { 2 } else { 1 };
            if files.is_empty() || files.len() > max {
                return Err(if layers {
                    "give one placement, or two to compare".into()
                } else {
                    "give one placement (or two with --layers)".into()
                });
            }
            let mut vols = vec![];
            for f in &files {
                let text = fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
                let v: serde_json::Value =
                    serde_json::from_str(&text).map_err(|e| format!("{f}: {e}"))?;
                let key = match v["format"].as_str() {
                    Some("lattice-volume") => "volume",
                    Some("lattice-schedule") if v["spiders"].is_array() => "schedule",
                    _ => {
                        return Err(format!(
                            "{f}: not a schedule (lattice-schedule version 3) or placement (lattice-volume) file"
                        ))
                    }
                };
                vols.push(serde_json::json!({ "name": f, key: v }));
            }
            let page = if layers {
                viz_page_values(vols)?
            } else {
                // A schedule holds the whole volume: the 3D view reads it as one.
                let r = &vols[0];
                volume_page(if r["volume"].is_null() {
                    &r["schedule"]
                } else {
                    &r["volume"]
                })
            };
            fs::write(&output, page).map_err(|e| format!("{output}: {e}"))?;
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
                b.count(lattice_weave::Tile::Slot)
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
