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
* Training the price network: [`docs/price-net.md`](docs/price-net.md)
* How the ZX diagram is made: [`docs/zx-auto.md`](docs/zx-auto.md)

```text
crates/lattice-weave/     the Rust core
  src/board.rs            board format and checks (B1-B3), T factories
  src/generate.rs         the board family
  src/diagram.rs          diagram file
  src/guarantee.rs        the greedy spider order and an order's width
  src/fresh.rs            the route proof
  src/onepass/            the packer: mod (what next), search, route, build, grid, frames
  src/volume.rs           the packed volume, pack options, parallel packs
crates/weave-py/          Python bindings of the core (lattice_weave._core)
python/lattice_weave/
  single.py               the compile: order, board, one pack
  core.py                 the core with Python values (pack, boards, orders)
  cli.py                  the `weave` command
  serve.py                the local GUI server (`weave serve`)
  bench.py                `weave bench`
  frontend.py             circuit -> diagram JSON (PyZX), with gflow orders
  schedule.py             volume -> instructions (LS-instruction style)
  volume_check.py         the checker: block rules, order, factories, meaning
  schedule_replay.py      replays a schedule and compares it with the circuit
  readers.py              board and diagram readers for the checker
  models.py               finds the files in models/
  route_costs.py          the router's weight files
  board_net/              the board network: chooses order and board together
  board_model/            the boards to choose among, input layouts, the first picker
  order_model/            the learned spider order
  viz/                    GUI page and the viewer (board by step, 3D volume)
bench/diagrams/           scale circuits (8-32 qubits) for `weave bench`
models/                   board picker, spider order and router weights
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
3. **Order and board**: one spider order and one board. The most spiders the
   order holds open at once, plus one, is the number of slots the board needs;
   only boards with that many are considered.
4. **Pack**, once. It always finishes on such a board
   ([`docs/spider-packer.md`](docs/spider-packer.md)).

### Local GUI

A browser page served on this machine (127.0.0.1 only). It shows a compile's
steps, then its schedule. Outputs have no tiles of their own: each ends on any
slot, and the schedule says which. Three steps have choices, each starting on
the learned one:

* **Spider order:** automatic (a board network chooses it with the board;
  greedy without one), greedy, learned, greedy with random ties, frontier, flow
  or a priority list.
* **Board:** the learned picker's choice among every board with one to three
  times the needed slots; or your own, by size or from a board file. A board
  of your own needs enough slots, lanes on both axes of every slot and, if
  there are T spiders, a T factory; otherwise it is refused, with the reason.
  The **inputs** can go on any slots: spread apart (the default), on the left,
  in the centre, at the edge or near the T factories, or the best of all of
  them, which packs the board once per layout.
* **Router weights:** learned, set by hand (one per cell feature) or constant
  (every built cell costs the same).

The board is drawn as in Litinski's *A Game of Surface Codes*: patches with
solid (Z) and dashed (X) edges, and a blue rectangle where two are merged. A
Hadamard wire is a solid edge merged with a dashed one. Point at a merge to see
its wire.

Click a step's name for its other settings. In the 3D tab, **ZX diagram** makes
the blocks see-through and draws the diagram inside them: spiders as nodes,
their cells as lines, and each wire and T or S state where it is made.

The schedule is the only file: view it as a 3D block volume or layer by
layer (two side by side), download it (JSON, or its instructions as text)
and open it again later.

```bash
weave serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures).

The models are files in `models/board` and `models/order` (`.npz`) and
`models/route` (`.json`), and run without PyTorch. `--models DIR` uses another
folder; `--model FILE` and `--order-model FILE` set the files selected at the
start.

### Command line

```bash
weave-frontend circuit.qasm -o diagram.json --check-matrix
```

Compile a diagram, as the GUI does, and write the schedule with a viewer page
and both checks (`--json` prints a summary, `--lli` writes the instructions as
text, `--board-out` the board):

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

The schedule (`lattice-schedule`, see [`docs/formats.md`](docs/formats.md))
holds the whole volume (board, blocks, pipes, injections) and the
instruction list, so the viewers and both checks read it alone.

With an order, a priority list or a board of your own (`weave place --help`
lists the rest):

```bash
weave place diagram.json --order frontier -o schedule.json
```

```bash
weave place diagram.json --given 4,0,2,1,3 -o schedule.json
```

```bash
weave place diagram.json --board board.json -o schedule.json
```

```bash
weave board check board.json
```

### From Python

```python
from lattice_weave import core, models, single
picker = single.load_scorer(models.default(models.BOARD))
r = single.compile_safe(diagram, picker)             # {"board", "schedule", "summary"}
s = core.pack(diagram, [r["board"]], [order], instructions=False)["schedule"]
print(s["steps"], s["volume"])
```

`core.pack` packs orders of your own (lists of spider ids) on boards of your
own and keeps the smallest volume; `core.greedy_order` and `core.order_width`
give an order and the slots it needs (width plus one).

### T factories

The picker also chooses the number of T factories (1, 2, 4, 8 or 16). Each
sits off the board, beside its port: a lane tile on the board's edge. A
factory holds one T state, is empty at the start and is full 10 steps after it
was last used (`--period`).

### Board network

Chooses the spider order and the board together, for one pack, and learns
from the one-pass packer. One command makes the data, trains and tests it, and can be
stopped and carried on ([`docs/board-net.md`](docs/board-net.md)):

```
weave-board-net run -o runs/board-net
```

### Older models

`models/board/board-graph.npz` (the board picker used until a board network is
installed), `models/order/order.npz` (the learned order) and
`models/route/route-big.json` (the router's weights, also built in) were
trained on an earlier packer. That packer, its board search and the training
code were removed; they are in the git history up to `0b0daa6`.

### Benchmark

```bash
weave bench --set fixtures
```

```bash
weave bench --set scale -o results.json
```

Compiles each diagram, checks every schedule and prints the board, factories,
steps, volume and time. It takes the options of `weave place`, so
`--model FILE` measures another picker.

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
