//! Command-line tool for the lattice core.
//!
//! ```text
//! lattice board check FILE...
//! lattice board show FILE
//! lattice board family --cols single --rows paired -c 6 -r 4 --inputs 3 --outputs 3 [-o FILE]
//! lattice board column --columns 6 --inputs 3 --outputs 3 [-o FILE]
//! lattice board random --seed 7 --inputs 3 --outputs 3 [-o FILE]
//! ```

use std::fs;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};
use lattice_core::generate::{self, Factory, FamilySpec, Pattern, Placement};
use lattice_core::rng::Rng;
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
        Factory {
            rate: self.rate,
            storage: self.storage,
            initial_stock: self.stock.unwrap_or(self.storage),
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
    let Cmd::Board(cmd) = Cli::parse().cmd;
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
