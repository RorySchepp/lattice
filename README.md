# Lattice Weave

A lattice-surgery spider compiler. It turns a Clifford+T circuit into a ZX
diagram, then weaves the diagram's spiders into lattice-surgery spacetime:
each spider becomes a connected region of spacetime cells (blocks with X/Z
boundaries), wires become plain or Hadamard pipes, and T and S phases
become injections from ports on the board edge. The goal is the smallest
spacetime volume W × H × N; a separate checker, sharing no code with the
compiler, reads each result back as a ZX diagram and compares it with the
input.

* Plan and design notes: [`docs/spider-placement-plan.md`](docs/spider-placement-plan.md)
* File formats: [`docs/formats.md`](docs/formats.md)
* Original specification (schedule model, now superseded): [`docs/spec.tex`](docs/spec.tex)

```text
python/lattice_weave/frontend.py      circuit -> diagram JSON (PyZX), with gflow orders
python/lattice_weave/volume_check.py  the checker: block rules, order, meaning
python/lattice_weave/readers.py       board and diagram readers for the checker
python/lattice_weave/schedule.py      volume -> step-by-step schedule (LS instructions)
python/lattice_weave/schedule_replay.py  replays a schedule and compares it with the circuit
python/lattice_weave/tqec_export.py   the schedule's blocks as a TQEC block graph, and the TQEC checks
crates/lattice-weave/                 Rust core
  src/board.rs        board format and checks B1-B4
  src/generate.rs     board families, column layout, random boards
  src/diagram.rs      diagram file
  src/colour.rs       spider colours (Z or X) that make most Hadamard wires plain
  src/place.rs        the spider packer
  src/search.rs       the board search (boards ranked by packing)
  src/bin/weave.rs    the `weave` command
  src/bin/weave/serve.rs  local GUI server (`weave serve`)
  viz/app.html        the GUI page
  viz/volume.html     3D volume viewer
  viz/viz.html        layer viewer (board per layer, diagram, circuit, spacetime)
```

## Use

```bash
uv venv && . .venv/bin/activate && uv pip install -e '.[dev]'
```

### Local GUI

A browser page served on this machine (127.0.0.1 only). Set the circuit (an
example, QASM, a random circuit or a diagram file), the board (the board
search by default) and the packing order, then press **Compile**: it
compiles the circuit, picks the board, packs the spiders and writes the
schedule, then checks it (the volume checker, the schedule replayed
against the circuit, and TQEC's reading of its blocks: badges volume ✓,
= circuit ✓, TQEC = schedule ✓ and TQEC logic ✓; **Stim** also compiles the
blocks with TQEC to a surface-code circuit and checks it in Stim). The
schedule is the only file: view it as a 3D block volume or layer by layer
with each step's instructions (two side by side), download it (JSON, its
instructions as text, or its blocks as a TQEC block graph) and open it
again later.

The schedule's blocks are exactly what TQEC is given: the schedule file
carries them as a TQEC block graph (`tqec`), and the TQEC check reads that
graph back with TQEC and compares it with the schedule. By default the
packer recolours spiders (each Z or X, so most Hadamard wires become plain)
and gives every Hadamard pipe left along x or y a box, so every Hadamard
pipe sits on blocks TQEC can build (the two switches under Packing turn
this off). The TQEC checks need TQEC's GitHub code, pinned as an extra:

```bash
uv pip install -e '.[dev,tqec]'
```

```bash
cargo run --release --bin weave -- serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures),
`--python PATH` (default: `.venv/bin/python`, else `python3`).

### Command line

```bash
weave-frontend circuit.qasm --level clifford -o diagram.json --check-matrix
```

Place on the board the board search picks, writing the volume file and a 3D
viewer page (`--candidates` lists the boards tried, `--json` a summary):

```bash
cargo run --release --bin weave -- place diagram.json -o volume.json --viz volume.html
```

```bash
weave-check volume.json
```

As a step-by-step schedule of lattice-surgery operations (the LS-instruction
style of latticesurgery.com), replayed on a state vector and compared with
the source circuit by a checker that shares no code with the writer:

```bash
weave-schedule volume.json -o schedule.json
weave-replay schedule.json
cargo run --release --bin weave -- viz --layers schedule.json -o layers.html
```

The schedule (`lattice-schedule`, see [`docs/formats.md`](docs/formats.md))
is the output: the whole volume (board, blocks, pipes, injections), the
instruction list and the same blocks as a TQEC block graph, so the viewers
and the checks read it alone. `--lli` writes the instructions alone as
text.

The block graph for TQEC (`BlockGraph.from_json`), and the TQEC checks
(read back, TQEC's logic, and with `--stim always` the Stim check):

```bash
weave-tqec schedule.json -o blocks.tqec.json
weave-tqec schedule.json --check --stim always
```

The Stim check says "not run" where TQEC has not built a feature yet: to
simulate, TQEC fills some ports with Y-basis states, which it cannot yet
compile or join to a port beside a block. TQEC's GitHub code (6a88133) also
compiles a four-block chain wrongly (a Hadamard pipe along y, a pipe one
step down, a pipe along x): TQEC accepts it and its own ZX reading is
right, but its compiled observable is not deterministic in Stim
(`test_tqec.py::test_known_tqec_issue`). Some schedules contain that
chain and fail the Stim check for that reason, e.g. clifford-q3-s1.

```bash
cargo run --release --bin weave -- viz --layers volume.json [other.json] -o layers.html
```

On a board of your own, with every order or one (`greedy`, `frontier`,
`index` or a shuffle seed):

```bash
cargo run --release --bin weave -- board family --cols single --rows paired -c 6 -r 4 --inputs 4 --outputs 4 --t-ports 2 --s-sources 1 -o board.json
```

```bash
cargo run --release --bin weave -- place diagram.json --board board.json --order all -o volume.json
```

### Board search

Candidate boards come from a parametrised family (single or paired slot
rows and columns, sizes from the smallest that fits up to twice that,
three port placements). Each is packed once with the greedy order, giving
up as soon as it cannot beat the best so far; the three smallest then get
every order and the smallest volume wins. With more than 300 candidates the
quick search packs seed boards and then better neighbours (`--full` packs
all). On the 43 test circuits (2 to 40 qubits) every placement passes the
checker; volume is a median 42% below packing on the old heuristic's
board choice and 75% below the old heuristic compiler.

### How the packer works

Following [`docs/spider-placement-plan.md`](docs/spider-placement-plan.md):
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


## Tests

```bash
cargo test
```

```bash
cargo build --release --bin weave && python -m pytest
```

(The checker's tests check placements made by the Rust tool.)

Viewer pages replay in headless Chromium (needs Node with Playwright):

```bash
crates/lattice-weave/viz/check-all.sh
```
