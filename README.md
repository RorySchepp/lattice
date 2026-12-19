# lattice

A compiler that turns a Clifford+T circuit into a lattice-surgery schedule with
the smallest spacetime volume, with a learned policy choosing the layout in
space and time and fixed rules plus a separate checker keeping every output
correct.

* Specification: [`docs/spec.tex`](docs/spec.tex) ([PDF](docs/spec.pdf))
* File formats: [`docs/formats.md`](docs/formats.md)

## Status

| Milestone | State |
|---|---|
| M0 front end (circuit → graph-like diagram + XY gflow) | done |
| M1 board format, checks B1–B4, generators | done |
| M2 environment core (state, actions, R1–R11 and R13, undo, router, audit) | done |
| M3 visualizer (single offline page: board, diagram, input circuit, spacetime in 2D and 3D, T timeline, measures) | done |
| M4 fallback, feasibility check (R12), frame tracking | done |
| M5 checker: replay, rebuild, matrix, outcome sampling, mutation tests | done |
| M6 baseline heuristic and board search | done |
| M7 learning interface: incremental encodings, masks, parallel environments, batched model calls | skipped for now |
| Spider-first placement in 3D spacetime ([plan](docs/spider-placement-plan.md)) | first version, block rules enforced and checked |

## Layout

```
python/lattice/frontend.py   M0: circuit -> diagram JSON (PyZX)
python/lattice/checker.py    M5: the checker (no code shared with the Rust core)
python/lattice/mutate.py     M5: broken schedules for testing the checker
python/lattice/volume_check.py  checker for spider-placement volumes
python/tests/                Python tests
crates/lattice-core/         Rust core
  src/board.rs               M1: board format and checks B1-B4
  src/generate.rs            M1: board families, column layout, random boards
  src/diagram.rs             M2: diagram file, R10/R13 orders from the gflow
  src/router.rs              M2: shortest-path region router
  src/env.rs                 M2: environment state, actions, rules, undo
  src/schedule.rs            M2: schedule file
  src/audit.rs               M2: independent check of a schedule
  src/rollout.rs             M2: random legal rollouts; M4: hand-over to the fallback
  src/safety.rs              M4: the fallback, its slot-count replay, R12
  src/frame.rs               M4: Pauli frame tracking
  src/heuristic.rs           M6: the baseline heuristic (never longer than the fallback)
  src/search.rs              M6: the board search
  src/place.rs               spider-first placement in 3D spacetime (first version)
  src/bin/lattice.rs         command-line tool
  src/bin/lattice/serve.rs   local GUI server (`lattice serve`)
  viz/viz.html               M3: the viewer page (`lattice viz` fills it in; schedules and placements)
  viz/app.html               the local GUI page (`lattice serve`)
  viz/volume.html            3D viewer for placement volumes (`lattice place --viz`)
  viz/check-all.sh           M3: headless replay check of viewer pages
  tests/fixtures/diagrams/   diagrams from the front end for tests and benchmarks
```

## Use

### Local GUI

Everything below is also available in a browser page served on this machine
(127.0.0.1 only): pick an example, paste QASM or generate a random circuit,
choose and preview a board (fits? fallback steps? volume?) or search for the
smallest-volume board, run the heuristic, the random policy, the fallback
or the spider placement, check each run (schedules with the M5 checker,
placements with the volume checker), and view one schedule or two side by
side. A placement can be viewed layer by layer in the same viewer (its
cells on slot tiles drawn as patches, its lane cells in each step as that
step's region; side by side with a schedule) or as blocks in the 3D viewer:
the "Placement view" switch above the viewer picks one. `lattice viz` also
takes placement files. Install the Python package first (the compile and check
buttons use it), then:

```bash
cargo run --release --bin lattice -- serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures),
`--python PATH` (default: `.venv/bin/python`, else `python3`).

### Command line

```bash
uv venv && . .venv/bin/activate && uv pip install -e '.[dev]'
```

```bash
lattice-frontend circuit.qasm --level clifford -o diagram.json --check-matrix
```

```bash
cargo run --release --bin lattice -- board family --cols single --rows paired -c 6 -r 4 --inputs 4 --outputs 4 --placement spread --t-ports 2 --s-sources 1 -o board.json
```

```bash
cargo run --release --bin lattice -- board check board.json
```

A random legal rollout, handed over to the fallback after `--max-steps`
steps (`--no-fallback` stops there instead), written as a schedule and
audited. If the diagram does not fit the board (the fallback cannot finish
from the start), it says so and exits 1:

```bash
cargo run --release --bin lattice -- rollout diagram.json --board board.json -o schedule.json
```

```bash
cargo run --release --bin lattice -- audit schedule.json
```

The checker (M5) is separate from the Rust core and shares no code with it.
It replays the board rules, rebuilds the ZX diagram from the merges and
compares it with the diagram and (up to 8 qubits) with the circuit's matrix.
It also samples random measurement outcomes, applies the frame rules and
checks that the corrected output is the circuit:

```bash
lattice-check schedule.json --samples 8 --viz checked.html
```

One viewer page per kind of broken schedule (23 kinds), each with the
checker's findings:

```bash
python -m lattice.mutate schedule.json mutations/
```

Without `--board`, `--random-board` or `--column-layout`, `rollout` and
`bench` run on the board the board search chooses (below; `--full-search`
for the full search); the GUI's default layout is the board search too.

The baseline heuristic (M6) on one board. It never takes more steps than
the fallback on that board: a step that would leave the fallback unable to
finish within the fallback's own length is undone and replaced by a fallback
step. `--policy fallback` runs the fallback alone; the default is random:

```bash
cargo run --release --bin lattice -- rollout diagram.json --board board.json --policy heuristic -o schedule.json
```

The board search (M6) screens the board family with the heuristic, compiles
the three smallest heuristic volumes with the heuristic and the fallback,
audits them and keeps the smallest volume. By default it is the quick
search: with more than 300 candidate boards it screens a seed board per
pattern pair and slack, then every shape of the best seed's pattern pair and
slack, then better neighbouring boards until none improves, abandoning any
run that can no longer win. On circuits of 8 to 40 qubits that is 6 to 30
times faster than screening every board, and gives the same board on
37 of 43 test circuits (at worst 4.4% more volume). `--full` screens every board. `--viz` shows the chosen
schedule beside the fallback's on the same board; `--json` prints every
board screened:

```bash
cargo run --release --bin lattice -- search diagram.json --t-ports 2 --s-sources 1 -o schedule.json --board-out board.json --viz search.html
```

A viewer page for one schedule, or two side by side, with the audit's
findings (open the HTML file in a browser; no server). Pages with findings
open at the first fault. Its 3D spacetime view stands the board's tiles up
over the steps: patches are columns from creation to removal, merges are
the lane tiles they used in their step. Select a spider (in any view, or by
clicking a block) to see its holder, copies and merges, and the other
spiders' merges that touch them, over its lifetime; "Build up to the current
step" grows the volume as you play through the steps:

```bash
cargo run --release --bin lattice -- viz schedule.json [other.json] -o view.html
```

### Spider-first placement (first version)

A second compiler, following [`docs/spider-placement-plan.md`](docs/spider-placement-plan.md):
spiders are placed one at a time as connected regions of spacetime cells.
Each placement routes a tree (breadth-first search over free cells, the
past included) to one cell next to every placed neighbour (one pipe per
wire, Hadamard or plain as the wire is), to a T port after the spider's R10 predecessors have ended
and then an S source for the fix (or an S source for an S spider), and, if
the spider still owes anything, to a column on a slot at the top. Spiders
may be split: a neighbour or phase that cannot be reached yet is joined
later from the column (a link). The top rises only when a job cannot be
routed in the volume built so far. Several placement orders are tried and
the smallest volume is kept.

The router enforces the block rules of lattice-surgery block diagrams: every
cell is a block with X/Z boundaries on its x, y and t faces, no link along
its odd axis (so no cell has links on all three axes), letters that match
across plain pipes and swap across Hadamard pipes, and the right orientation
at inputs and outputs (each wire's and boundary's Hadamard flag is honoured).
It tracks one frame bit per link and routes over (cell, incoming axis,
frame) so a path's two ends agree. Output is a `lattice-volume` file (every
spider's cells, block types and pipes, the wires' pipes, the injections),
with its own checker, which also reads the volume back as a ZX diagram and
compares it with the input:

```bash
cargo run --release --bin lattice -- place diagram.json -o volume.json --viz volume.html
```

```bash
python -m lattice.volume_check volume.json
```

Without `--board` it uses the board the quick search picks for the
heuristic and prints both volumes; if the placement gets stuck on that
board, it tries the search's other finalist boards. On the 43 test circuits
every placement passes the checker, block rules and meaning included, all
on the searched board. Volume is 12% to 91% below the heuristic's (median
54%; Clifford level median 50%, fusion level 61%; fusion scale circuits of
8 to 40 qubits drop from hundreds or thousands of steps to 53 to 161).

The packer is built not to corner itself: T port and S source tiles are
lanes except in a layer they give a state; a spider's own output tile at
the top keeps its +t link free (a path may end there, not pass through);
when no slot is free, a waiting spider's column may sit on a lane tile
whose loss keeps the lanes connected and touching every slot, port and
column; a finished spider whose blocks would all be X-type turns is
rerouted. With all orders tried it finished every test circuit on 8
random boards each (dead tiles, some with no free slot) in the tests, and
900 of 900 in a wider run; a single fixed order failed in under 1% of
random boards, where waiting spiders outnumber the places they can wait.
Still not
modelled: port reaction time beyond one step, and a board family of its own.

Fix decisions and output corrections for a complete schedule, with random
measurement outcomes (`--json` for machine use):

```bash
cargo run --release --bin lattice -- frame schedule.json --seed 1
```

`lattice rollout … --viz view.html` writes one straight from a rollout. The
page can also open schedule files itself (button or drag and drop).

The M2/M4 acceptance run (10,000 audited rollouts on random boards, each
handed over to the fallback after a random number of steps; it also reports
the R12 check's average time) and the benchmark:

```bash
cargo run --release --bin lattice -- stress crates/lattice-core/tests/fixtures/diagrams/*.json --rollouts 10000
```

```bash
cargo run --release --bin lattice -- bench crates/lattice-core/tests/fixtures/diagrams/bench20-clifford.json
```

```bash
cargo run --release --bin lattice -- bench crates/lattice-core/tests/fixtures/diagrams/bench20-clifford.json --policy heuristic
```

## Tests

```bash
cargo test
```

```bash
cargo build --release --bin lattice && python -m pytest
```

(The checker's tests check schedules made by the Rust tool.)

Viewer pages replay in headless Chromium (needs Node with Playwright):

```bash
crates/lattice-core/viz/check-all.sh
```
