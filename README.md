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
* Learned models, measured: [`docs/model-performance.md`](docs/model-performance.md)

```text
crates/lattice-weave/     the Rust core
  src/board.rs            board format and checks (B1-B3), T factories
  src/generate.rs         the board family
  src/diagram.rs          diagram file
  src/place.rs            the spider packer
  src/search.rs           the board search (boards ranked by packing)
crates/weave-py/          Python bindings of the core (lattice_weave._core)
python/lattice_weave/
  core.py                 the core with Python values (search, place, boards)
  cli.py                  the `weave` command
  serve.py                the local GUI server (`weave serve`)
  frontend.py             circuit -> diagram JSON (PyZX), with gflow orders
  schedule.py             volume -> instructions (LS-instruction style)
  volume_check.py         the checker: block rules, order, factories, meaning
  schedule_replay.py      replays a schedule and compares it with the circuit
  readers.py              board and diagram readers for the checker
  bench.py                `weave bench`
  board_model/            learned board picker: features, data set, PyTorch model
  order_model/            learned placement order: graph network policy, imitation + REINFORCE
  route_model/            learned router costs: cell features, CMA-ES tuning
  board_net/              board network that reads the spider order (docs/board-net.md)
  viz/                    GUI page and the viewer (board by step, 3D volume)
bench/diagrams/           scale circuits (8-32 qubits) for `weave bench`
tools/                    viewer acceptance (check-all.sh, check.js)
```

## Use

Needs Python 3.11+ and a Rust toolchain; `pip install` builds the core with
maturin.

```bash
uv venv && . .venv/bin/activate && uv pip install -e '.[dev]'
```

### Local GUI

A browser page served on this machine (127.0.0.1 only). It compiles with
the **safe single pass**, laid out as eight steps: circuit, ZX
simplification, flow, spider order, width, board, pack and check. The order
is fixed from the graph before any board; its width (the most spiders it
holds open at once) plus one spare is the number of slots a board needs.
Outputs have no tiles of their own: each ends on any slot, and the schedule
says which. Three steps have choices, each starting on the learned one:

* **Spider order:** automatic (a board network chooses it with the board;
  greedy without one), greedy, learned, greedy with random ties, frontier, flow
  or a priority list.
* **Board:** the learned picker's choice among every board with one to three
  times the needed slots; or your own, by size or from a board file. A note
  says so when your board misses the safety criterion (enough slots, lanes on
  both axes of every slot, a T factory if there are T spiders); it is then
  packed with the ordinary rules, which may fail.
  The **inputs** can go on any slots: spread apart (the default), on the left,
  in the centre, at the edge or near the T factories, or the best of all of
  them, which packs the board once per layout.
* **Router weights:** learned, set by hand (one per cell feature) or constant
  (every built cell costs the same).

In the viewer's 3D volume, **ZX diagram** makes the blocks see-through and draws
the diagram inside them: spiders as nodes, their cells as lines, and each wire
and T or S state where it is made.

The schedule is the only file: view it as a 3D block volume or layer by
layer (two side by side), download it (JSON, or its instructions as text)
and open it again later.

```bash
weave serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures).

The models run without PyTorch, from exported files (training writes the
`.npz` beside the `.pt`): `models/board/*.npz`, `models/order/*.npz` and
`models/route/*.json`. `--models DIR` uses another folder; `--model FILE` and
`--order-model FILE` set the files selected at the start. In Python,
`single.compile_safe(diagram, single.load_scorer(path), order="frontier")`
runs the same pass.

### Command line

```bash
weave-frontend circuit.qasm --level clifford -o diagram.json --check-matrix
```

Pack on the board the board search picks and write the schedule, with a
viewer page (board step by step, 3D volume, diagram, circuit) and both checks (`--candidates` lists the boards tried, `--json`
prints a summary, `--lli` writes the instructions as text):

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

On a board of your own (`--board-out` saves the one the search picked),
with every order or one (`greedy`, `frontier`, `index`, `shuffled-N`), or a
spider priority list:

```bash
weave place diagram.json --board board.json --order greedy -o schedule.json
```

```bash
weave place diagram.json --given 4,0,2,1,3 -o schedule.json
```

`--safe` packs with the pass that always finishes (one fixed order on boards
sized to its width; see `docs/spider-packer.md` §6a). A compile whose board
search finds no board falls back to it by itself. The GUI compiles with the
safe single pass (see Local GUI).

```bash
weave place diagram.json --safe -o schedule.json --check
```

```bash
weave board check board.json
```

### From Python

```python
from lattice_weave import core
r = core.search(diagram_json)                  # {"board", "schedule", "summary"}
s = core.place(diagram_json, r["board"], given=[4, 0, 2, 1, 3], instructions=False)
print(s["steps"], s["volume"])
```

`core.place` raises `ValueError` when no order fits the board.

### Fixed qubits

A qubit whose line does nothing but pass through (in Bernstein-Vazirani and
Deutsch-Jozsa circuits, most of them) becomes one spider holding both its
input and its output, and can sit on one fixed tile for the whole volume
instead of an input tile, an output tile and a route between them. The
board search tries boards with fixed qubits and without, and keeps the
smaller volume; `core.fixed_qubits(diagram)` lists them, and
`core.board_family(..., fixed=...)` builds such a board.

### T factories and the board search

The number of T factories is chosen for you (`--t-factories auto`, the
default, and **Auto** in the GUI): the search runs with 8, then with fewer
and more (1, 2, 4, 16) for as long as the volume drops, then with the
counts halfway from the best to its neighbours, and the smallest volume wins. Give a number to set it yourself. In Python, pass
`t_factories="auto"`; `core.search` alone uses 2. Each factory sits
off the board, beside its port: a lane tile on the board's edge. A factory
holds one T state, is empty at the start and is full 10 steps after it was
last used (`--period`). The board search walks board sizes and slot
patterns from small boards, packing each greedily and keeping a step only
while it lowers the volume; the best three get every order.

### Learned board picker

The trained models are in `models/` and the data they were trained on in
`data/` (about 280 MB), so the commands below run on a fresh clone.
`models/board/board-cost.pt` is the newest board picker and `models/order/order.pt` the
order model; [`docs/model-performance.md`](docs/model-performance.md)
compares them. A checkpoint is a Python pickle: load only ones you trust.

`lattice_weave.board_model` lets a PyTorch model propose the boards the
board search starts from, read off the diagram alone. The search still
walks and packs from them, so a poor model costs volume or time, never
correctness. Training is a separate step (`pip install -e '.[ml]'` adds
PyTorch):

```bash
weave-board-data -o data/boards.jsonl --circuits 2000 --include fixtures --include scale
weave-board-train data/boards.jsonl -o models/board/board.pt
weave-board-eval models/board/board.pt --data data/boards.jsonl     # held-out diagrams
weave-board-eval models/board/board.pt --set scale
```

`weave-board-data` runs the search on random Clifford+T circuits and
records every board it packed, plus a grid of boards around its choice and
a few drawn at random, each packed greedily: the targets. The model
predicts a board's log greedy volume from diagram features (counts, the
widest cut along the order, gflow depth) and board features; the picker
proposes the boards it scores lowest. A picker is any object with
`propose(diagram, t_factories, period)` returning board keys
(`board_model.picker.BoardPicker`); `search_with(diagram, picker)` runs
the search from them.

Boards the greedy order fails to pack teach the model a second output, the
chance that a board fails; the picker ranks those boards last. To learn
from a model's own mistakes on larger circuits, pack the boards it likes
and train on everything:

```bash
weave-board-data -o data/dense.jsonl --circuits 100 --qubits 8-32 --depth 500-1200 --t-factories 4 \
  --grid 0 --random-boards 10 --finalists 1 --propose models/board/board-cost.pt
weave-board-train data/boards.jsonl data/dense.jsonl -o models/board/board-2.pt
```

Without the walk, `pack_top(diagram, ModelPicker(path), k)` packs only the
model's k best boards, each with every order, in parallel (the full search
only if none packs). To see whether the walk still earns its time:

```bash
weave-board-eval models/board/board-cost.pt --set scale --no-walk 1,2,3,5
weave-board-eval models/board/board-cost.pt --data data/boards.jsonl --no-walk 1,2,3,5
```

The extra table gives each k's volume against the built-in search and
against the model plus the walk, how many came within 1% of the latter,
how often it fell back, and the time.

The model's volume counts the factories' tiles, so it can also choose the
T factory count: `search_with(diagram, picker, t_choices=[1, 2, 4, 8])`
(and `pack_top(..., t_choices=...)`) score the boards of every count
together and use the count of the best one. Train on data with several
counts (`weave-board-data --t-factories N`, one run per count); the
checkpoint records the counts it saw and warns about others. `--oracle`
runs the built-in search at every count, to see how often the model
chose the best one:

```bash
weave-board-eval models/board/board-cost.pt --set scale --t-choices 1,2,4,8 --oracle --no-walk 3
```

The GUI's safe single pass uses the graph scorer's exported `.npz` to pick
its one safe board (see Local GUI).

### Board network

Chooses the spider order and the board together, for one pack, and learns
from the one-pass packer. One command makes the data, trains and tests it, and can be
stopped and carried on ([`docs/board-net.md`](docs/board-net.md)):

```
weave-board-net run -o runs/board-net
```

### Learned placement order

`lattice_weave.order_model` trains a PyTorch policy that chooses the order
the packer places spiders in (`core.place(..., given=[...])`), the biggest
single lever on the volume. A graph network over the ZX diagram scores each
spider; sorting the scores is the order, and the scores also define a
Plackett-Luce distribution to sample orders from (`pip install -e '.[ml]'`):

```bash
weave-order-data -o data/orders.jsonl --circuits 2000 --shuffles 16
weave-order-train data/orders.jsonl -o models/order/order.pt          # imitation, then REINFORCE
weave-order-eval models/order/order.pt --data data/orders.jsonl --samples 8
weave-order-eval models/order/order.pt --set scale --samples 8
```

`weave-order-data` packs each diagram's board (from the board search) with
the portfolio and extra shuffled orders and records the sequence each pack
placed spiders in; the best ones are the imitation targets. Training then
draws orders from the policy, packs them in parallel threads, and rewards
`-log(volume / best known)`. `order_model.order.place_with(diagram, board,
ModelOrder(path, samples=8))` packs with the policy's orders and keeps the
best.

### Learned router costs

`lattice_weave.route_model` tunes the router's cell prices. With
`route_costs` (one weight per `core.route_features()`: height in the
window, top layer, slot, port, beside a port, crowding in the layer and
above/below), the router finds paths by Dijkstra, a cell of the built
volume costing `max(0.05, 1 + Σ θᵢ·fᵢ)` and new layers only as a last
resort. All zeros prices every cell alike.
There are only seven weights, and the packer is not differentiable, so
CMA-ES tunes them on packed volumes (numpy, no PyTorch):

```bash
weave-order-data -o data/orders.jsonl --circuits 2000 --shuffles 0   # circuits and boards
weave-route-tune -o models/route/route.json --data data/orders.jsonl --generations 60
weave-route-eval models/route/route.json --data data/orders.jsonl          # its held-out circuits
weave-route-eval models/route/route.json --set scale --orders portfolio
weave place circuit.json --route-costs models/route/route-big.json
```

Each generation packs `--batch` training circuits with every candidate
and scores `log(volume / volume with the default weights)`, the same circuits for all
candidates. `--orders portfolio` tunes for the best of every order (slower
than the default, greedy). The router still checks every rule, so the
weights can cost volume but never give a wrong layout.

The packer uses `models/route/route-big.json`'s weights by default (built in
as `DEFAULT_ROUTE_COSTS`; the breadth-first router is gone).

`models/route/route-big.json` is the newer set of weights, tuned on bigger
circuits (`--orders portfolio --init models/route/route.json --popsize 12
--batch 64 --hours 5.9 --eval-every 4 --max-eval 120 --sigma 0.8`) on
`data/orders-medium.jsonl`, `-long` and `-dense`, and on 1,500 circuits that
are not in the repository but can be made again:

```bash
weave-order-data -o data/orders-auto-big.jsonl --circuits 1200 --qubits 12-40 --depth 200-1200 \
  --shuffles 0 --board-model models/board/board-cost.pt --seed 71
weave-order-data -o data/orders-auto-small.jsonl --circuits 300 --qubits 4-16 --depth 20-200 \
  --shuffles 0 --board-model models/board/board-cost.pt --seed 72
```

On 188 circuits kept out of the tuning it gives 2.1% smaller
volumes than breadth-first routing, against 0.7% for `route.json`.

### Learned step-by-step order

`order="learned"` with `step_weights` (one weight per
`core.step_features()`) lets a policy choose the next spider at every
step, from the state the packer is in then: before each placement every
waiting spider gets the score `Σ wᵢ·fᵢ` over its features (the live
columns it adds, the shares of its neighbours placed and unplaced, the
neighbours it lets close, whether its T can be taken yet, its S state,
whether its R13 predecessors have closed, how many spiders wait on it,
its place in the front end's order, whether it is an output, and the
column count again scaled by how full the slots are), and the lowest
goes first. Unlike a `given` list, the choice is made afresh as the
volume fills. The same CMA-ES tunes the weights, each candidate packing
alone against the reference orders (no PyTorch):

```bash
weave-route-tune --what step -o models/step/step.json --data data/orders.jsonl --generations 150
weave-route-eval models/step/step.json --set scale --orders portfolio
```

```python
from lattice_weave.route_model import costs
w = costs.load("models/step/step.json", "step")
core.place(diagram, board, "learned", step_weights=w)
core.pack(diagram, [board], core.portfolio() + [{"step_weights": w}])   # beside the portfolio
```

The step network (`lattice_weave.step_model`, PyTorch) does the same with
weights per spider: a graph network reads the whole diagram once, as the
order model does, and gives every spider its own weights for those
features and a bias (`{"net_weights": [...]}` orders; with `"temp"` and
`"seed"`, orders drawn from it). It learns from results: every training
circuit is packed with the built-in orders and with the network's own
orders, each circuit's best pack is replayed with `core.trace`, which
records every choice of the next spider and what it was chosen among, and
the network learns to make those choices; then again, from where it was.
`models/order/step-net.pt` had three such rounds. `weave place --order-model
models/order/step-net.pt` and the GUI's learned order take it as they take the
order model.

```bash
weave-step-train data/orders*.jsonl -o models/order/step-net.pt --held-out-from models/step/step.json --rounds 3 --samples 6 --epochs 6
weave-step-eval models/order/step-net.pt --data data/orders-medium.jsonl data/orders-long.jsonl data/orders-dense.jsonl --set scale --limit 120
```

`models/board/board-graph.pt` is a board picker that reads the whole diagram the
same way and predicts, for every candidate board, its volume and the
chance it fails (`weave-board-graph-train`, with a ranking loss over each
diagram's boards). `ModelPicker`, `--model` and the GUI take it as they take
`board-cost.pt`:

```bash
weave-board-graph-train data/boards*.jsonl -o models/board/board-graph.pt \
    --held-out-from models/board/board-cost.pt --compare models/board/board-cost.pt --epochs 40 --rank-loss 0.5
```

### Benchmark

```bash
weave bench --set fixtures
```

```bash
weave bench --set scale -o results.json
```

Packs each diagram with the board search, checks every schedule and prints
the board, factories, steps, volume, winning order and time.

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
