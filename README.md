# Lattice Weave

A lattice-surgery spider compiler. It turns a Clifford+T circuit into a ZX
diagram, then weaves the diagram's spiders into lattice-surgery spacetime:
each spider becomes a connected region of spacetime cells (blocks with X/Z
boundaries), wires become plain or Hadamard pipes, and T and S phases
become injections: T states from T factories on the board, S states made
in free lane cells beside the spider that takes them. The goal is
the smallest spacetime volume W × H × N; a separate checker, sharing no
code with the compiler, reads each result back as a ZX diagram and compares
it with the input.

* Design: [`docs/spider-packer.md`](docs/spider-packer.md)
* File formats: [`docs/formats.md`](docs/formats.md)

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
  viz/                    GUI page, 3D viewer, layer viewer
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

A browser page served on this machine (127.0.0.1 only). Set the circuit (an
example, QASM, a random circuit or a diagram file), the board (the board
search by default, or a fixed board) and the packing order, then press
**Compile**: it compiles the circuit, picks the board, packs the spiders and
writes the schedule, then checks it (the volume checker, and the schedule
replayed against the circuit). The schedule is the only file: view it as a
3D block volume or layer by layer with each step's instructions (two side
by side), download it (JSON, or its instructions as text) and open it again
later.

```bash
weave serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures).

### Command line

```bash
weave-frontend circuit.qasm --level clifford -o diagram.json --check-matrix
```

Pack on the board the board search picks and write the schedule, with a 3D
viewer page and both checks (`--candidates` lists the boards tried, `--json`
prints a summary, `--lli` writes the instructions as text):

```bash
weave place diagram.json -o schedule.json --viz volume.html --check
```

```bash
weave viz --layers schedule.json [other.json] -o layers.html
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

### T factories and the board search

A T port is fed by a factory on the board (5×3 tiles by default): it holds
one T state, is empty at the start and is full 10 steps after it was last
used (`--period`). Factories take up board area, so the board search
chooses how many: it walks board sizes, slot patterns, the number of T
factories (up to `--max-t`, 6) from small boards, packing each greedily and keeping a step only while it lowers
the volume; the best three get every order.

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
