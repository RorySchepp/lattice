# Lattice Weave

A lattice-surgery spider compiler. It turns a Clifford+T circuit into a ZX
diagram, then weaves the diagram's spiders into lattice-surgery spacetime:
each spider becomes a connected region of spacetime cells (blocks with X/Z
boundaries), wires become plain or Hadamard pipes, and T and S phases
become injections: T states from T factories on the board, S states made
in free lane cells beside the spider that takes them. The goal is
the smallest spacetime volume (W × H + 15 × T factories) × N; a separate checker, sharing no
code with the compiler, reads each result back as a ZX diagram and compares
it with the input.

* Design: [`docs/spider-packer.md`](docs/spider-packer.md)
* File formats: [`docs/formats.md`](docs/formats.md)
* Training the board network: [`docs/board-net.md`](docs/board-net.md)
* How the ZX diagram is made: [`docs/zx-partial-clifford.md`](docs/zx-partial-clifford.md)

```text
crates/lattice-weave/     the Rust core
  src/board.rs            board format and checks (B1-B3), T factories
  src/generate.rs         the board family
  src/diagram.rs          diagram file
  src/guarantee.rs        the greedy spider order and an order's width
  src/fresh.rs            the route proof
  src/onepass/            the packer: mod (what next), search, route, build, grid, frames
  src/volume.rs           the packed volume, pack options, the router's learned weights
crates/weave-py/          Python bindings of the core (lattice_weave._core)
python/lattice_weave/
  single.py               the compile: order, board, one pack
  core.py                 the core with Python values (pack, boards, orders)
  cli.py                  the `weave` command
  serve.py                the local GUI server (`weave serve`)
  bench.py                `weave bench`
  frontend.py             circuit -> diagram JSON (PyZX), with gflow orders
  schedule.py             volume -> instructions (LS-instruction style)
  corrections.py          what undoes each measurement result of -1
  outcome_check.py        checks that every one is undone, in time
  verify.py               `weave-verify`: schedule = circuit for every result, by ZX
  volume_check.py         the checker: block rules, order, factories, meaning
  schedule_replay.py      replays a schedule and compares it with the circuit
  readers.py              board and diagram readers for the checker
  models.py               finds the files in models/
  board_net/              the board network: chooses the board
  board_model/            the boards to choose among, where inputs go, circuit features
  viz/                    GUI page and the viewer (board by step, 3D volume)
bench/diagrams/           scale circuits (8-32 qubits) for `weave bench`
models/board/             the trained board network
tools/                    viewer and GUI checks (check-all.sh)
```

## Use

Needs Python 3.11+ and a Rust toolchain; `pip install` builds the core with
maturin.

```bash
uv venv && . .venv/bin/activate && uv pip install -e '.[dev]'
```

### How a compile runs

1. **ZX**: the circuit becomes a simplified ZX diagram.
2. **Flow**: which spider must come before which.
3. **Order**: greedy, the spider that adds the fewest open spiders next.
4. **Width**: the most spiders the order holds open at once. A board needs that
   many slots, plus one.
5. **Board**: the board network's choice among every board with one to three
   times the needed slots and 1, 2, 4, 8 or 16 T factories.
6. **Pack**, once, with a router whose weights were learned. It always finishes
   on such a board ([`docs/spider-packer.md`](docs/spider-packer.md)).

### Local GUI

A browser page served on this machine (127.0.0.1 only). It shows a compile's
steps, then its schedule. Outputs have no tiles of their own: each ends on any
slot, and the schedule says which. The choices:

* **ZX:** partial Clifford (the default), fusion or Clifford.
* **Order:** greedy, or greedy with random ties (a new seed gives another
  order).
* **Board:** which trained board network to use.

The board is drawn as in Litinski's *A Game of Surface Codes*: patches with
solid (Z) and dashed (X) edges, and a blue rectangle where two are merged. A
Hadamard wire is a solid edge merged with a dashed one. Point at a merge to see
its wire.

Click a step's name for its other settings. In the 3D tab, **ZX diagram** makes
the blocks see-through and draws the diagram inside them: spiders as nodes,
their cells as lines, and each wire and T or S state where it is made.

The ZX tab shows the spiders left to right in the order they finish, the step
below, and Hadamard wires in blue. **Order** puts an arrowhead on each wire,
from the spider that finishes first to the one that finishes later: filled if
gflow needs that order, hollow if only this schedule has it. The other options follow the measurement
results `m` along classical wires: a T they turn around, `T^((-1)^m)`, to its
fix `S^m`, and the Paulis `X^m`, `Z^m` they decide on other spiders (those that
stay on their own spider are left out). Each names its step (`m264 @ step 8`).
Magenta ones go to a spider in gflow's correction set, orange ones to another
that is still in use at that step, which may finish earlier than the measured
one. Select a spider to see only its own.

The Steps tab draws the whole schedule as one ZX diagram in time: step 1, its
corrections, step 2, and so on. A spider is a row of nodes joined by plain
wires, a node in each step in which it does something; Hadamard wires are blue, and T and S are spiders joined to a node. A
measurement result is a variable, 0 for +1 and 1 for -1: a spider `aπ` where it
is measured, and one with the same phase for each correction, with a classical
wire between them. For any values of the variables the diagram is the circuit.
Corrections happen during a step; here they are moved to its end. Results that
are corrected on their own spider are left out, but for the last measurement of
each piece that ends. The instructions may correct that one at once, on a
Hadamard wire not yet joined to the other spider; it is drawn with the
corrections at the end of the step that do the same. Click a result to
see its classical wires and the Hadamard wires its corrections go through, or a
spider to follow it; a checkbox shows all classical wires.

The schedule is the only file: view it as a 3D block volume or layer by
layer (two side by side), download it (JSON, or its instructions as text)
and open it again later.

```bash
weave serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures).

The board networks are the `.npz` files in `models/board`, and run without
PyTorch. `--models DIR` uses another folder; `--model FILE` sets the one
selected at the start.

### Command line

```bash
weave-frontend circuit.qasm -o diagram.json --check-matrix
```

Compile a diagram, as the GUI does, and write the schedule with a viewer page
and the checks (`--json` prints a summary, `--lli` writes the instructions as
text):

```bash
weave place diagram.json -o schedule.json --viz view.html --check
```

```bash
weave viz schedule.json [other.json] -o view.html
```

```bash
weave-check schedule.json
```

```bash
weave-replay schedule.json
```

Prove a schedule of any size right whatever its measurements give, and show
the corrections that reach beyond the spider that was measured:

```bash
weave-verify schedule.json --explain
```

The schedule (`lattice-schedule`, see [`docs/formats.md`](docs/formats.md))
holds the whole volume (board, blocks, pipes, injections) and the
instruction list, so the viewers and all checks read it alone.

With random ties (`weave place --help` lists the other options):

```bash
weave place diagram.json --order greedy-random --seed 7 -o schedule.json
```

### From Python

```python
from lattice_weave import core, models, single
network = single.load_scorer(models.default())
r = single.compile_safe(diagram, network)            # {"board", "schedule", "summary"}
s = core.pack(diagram, r["board"], order, instructions=False)
print(s["steps"], s["volume"])
```

`core.pack` packs an order of your own (a list of spider ids) on a board;
`core.greedy_order` and `core.order_width` give an order and the slots it needs
(width plus one).

### T factories

The board network also chooses the number of T factories (1, 2, 4, 8 or 16). Each
sits off the board, beside its port: a lane tile on the board's edge. A
factory holds one T state, is empty at the start and is full 10 steps after it
was last used (`--period`).

### Board network

Chooses the board for the greedy order, for one pack, and learns
from the one-pass packer. One command makes the data, trains and tests it, and can be
stopped and carried on ([`docs/board-net.md`](docs/board-net.md)):

```
weave-board-net run -o runs/board-net
```

### Benchmark

```bash
weave bench --set fixtures
```

```bash
weave bench --set scale -o results.json
```

Compiles each diagram, checks every schedule and prints the board, factories,
steps, volume and time. It takes the options of `weave place`, so
`--model FILE` measures another board network.

## Tests

```bash
cargo test
```

```bash
python -m pytest
```

Viewer pages replay in headless Chromium (needs Node with Playwright):

```bash
tools/check-all.sh
```
