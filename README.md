# Lattice Weave

A lattice-surgery spider compiler. It turns a Clifford+T circuit into a ZX
diagram, then weaves the diagram's spiders into lattice-surgery spacetime:
each spider becomes a connected region of spacetime cells (blocks with X/Z
boundaries), wires become plain or Hadamard pipes, and T and S phases
become injections: T states from ports on the board's edge, S states made
in free lane cells beside the spider that takes them. T states are free:
every edge lane tile has one ready each step, and the S fix a T may need is made
off the board. The goal is
the smallest spacetime volume W × H × N; a separate checker, sharing no
code with the compiler, reads each result back as a ZX diagram and compares
it with the input.

* Design: [`docs/spider-packer.md`](docs/spider-packer.md)
* File formats: [`docs/formats.md`](docs/formats.md)
* Training the board network: [`docs/board-net.md`](docs/board-net.md)
* How the ZX diagram is made: [`docs/zx-partial-clifford.md`](docs/zx-partial-clifford.md)

## Status and limits

Version 0.1.0. It works from end to end on Clifford+T circuits, and every
schedule below is proven to be its circuit (`weave bench --set scale`, on an
Apple silicon Mac):

| Diagram | Qubits | Spiders | Board | Steps | Volume | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| scale-q8-clifford | 8 | 35 | 8 x 9 | 23 | 1,656 | 0.2 |
| scale-q8-fusion | 8 | 188 | 7 x 7 | 49 | 2,401 | 0.2 |
| scale-q12-clifford | 12 | 61 | 10 x 11 | 34 | 3,740 | 0.4 |
| scale-q12-fusion | 12 | 244 | 7 x 11 | 46 | 3,542 | 0.4 |
| scale-q16-clifford | 16 | 83 | 12 x 13 | 42 | 6,552 | 0.8 |
| scale-q16-fusion | 16 | 345 | 10 x 11 | 51 | 5,610 | 0.6 |
| scale-q24-clifford | 24 | 145 | 12 x 19 | 68 | 15,504 | 3.1 |
| scale-q24-fusion | 24 | 477 | 13 x 11 | 64 | 9,152 | 1.3 |
| scale-q32-clifford | 32 | 149 | 16 x 17 | 118 | 32,096 | 6.8 |

* **T states are free.** Making them and their S fixes takes no room and no
  time in these volumes. Compare only with volumes counted the same way.
* **Results are known one step later.** A slower decoder is not modelled, nor
  are errors.
* **The board is a good one, not the best.** On its validation circuits the
  network's choice is about 10% larger on average than the best board tried.
* **One input and one output a spider.** The front end makes such diagrams; the
  packer refuses others.
* **Only Clifford+T**: phases that are multiples of π/4.

## Files

```text
crates/lattice-weave/     the Rust core
  src/board.rs            board format and checks (B1-B3)
  src/generate.rs         the board family
  src/diagram.rs          diagram file
  src/guarantee.rs        the greedy spider order and an order's width
  src/fresh.rs            the route proof
  src/onepass/            the packer: mod (what next), search, route, build, grid, frames
  src/volume.rs           the packed volume, pack options
  src/api.rs              what Python and the web page call
crates/weave-py/          Python bindings of the core (lattice_weave._core)
crates/weave-web/         the core as WebAssembly, for the web page
python/lattice_weave/
  single.py               the compile: order, board, one pack
  core.py                 the core with Python values (pack, boards, orders)
  cli.py                  the `weave` command
  serve.py                the local GUI server (`weave serve`)
  blender.py              runs Blender for the 3D view's pictures
  latex.py                runs LaTeX for the PDFs of figures
  bench.py                `weave bench`
  frontend.py             circuit -> diagram JSON (PyZX), with gflow orders
  schedule.py             volume -> instructions
  corrections.py          what undoes each measurement result of -1
  outcome_check.py        checks that every one is undone, in time
  verify.py               `weave-verify`: schedule = circuit for every result, by ZX
  volume_check.py         the checker: block rules, order, T ports, meaning
  schedule_replay.py      replays a schedule and compares it with the circuit
  readers.py              board and diagram readers for the checker
  models.py               finds the network files
  networks/board/         the trained board network
  board_net/              the board network: chooses the board
  board_model/            the boards to choose among, where inputs go, circuit features
  viz/                    GUI page, the viewer (board by step, 3D volume), its Blender script,
                          and latticeboard.sty, the LaTeX package for boards
bench/diagrams/           scale circuits (8-32 qubits) for `weave bench`
tools/                    viewer and GUI checks (check-all.sh)
site/                     the web page: the GUI with the compiler in the browser
```

## Use

Needs Python 3.11+ and Rust 1.85+; `pip install` builds the core with
maturin.

```bash
uv venv && . .venv/bin/activate && uv pip install -e '.[dev]'
```

Add `-c constraints.txt` for the exact versions the tests pass with. A plain
`pip install .` gives the commands and the board network; the example circuits
and `weave bench` need the repository, so `-e`.

### How a compile runs

1. **ZX**: the circuit becomes a simplified ZX diagram.
2. **Flow**: which spider must come before which.
3. **Order**: greedy, the spider that adds the fewest open spiders next.
4. **Width**: the most spiders the order holds open at once. A board needs that
   many slots, plus one.
5. **Board**: the board network's choice among every board with one to three
   times the needed slots.
6. **Pack**, once, each route the one that adds the fewest steps, then the
   shortest. It always finishes on such a board ([`docs/spider-packer.md`](docs/spider-packer.md)).

### Local GUI

A browser page served on this machine (127.0.0.1 only). It shows a compile's
steps, then its schedule. Outputs have no tiles of their own: each ends on any
slot, and the schedule says which. The choices:

* **ZX:** partial Clifford (the default), fusion or Clifford.
* **Order:** greedy, or greedy with random ties (a new seed gives another
  order).
* **Board:** which trained board network to use.
* **Check:** the volume and outcome checkers. **Verify**, one of its settings,
  also proves that the schedule is its circuit, at any size, or says that it
  could not in a minute.

Click a step's name for its other settings.

A schedule's buttons save it (**Save**), its instructions (**Text**), its ZX
diagram as a file the GUI opens again (**ZX**), and the viewer showing it as one
page to open or send (**Page**).

T states are free: there is one at every edge tile each step, each S fix is
made off the board beside it, and the volume is the board's alone.

The viewer has three pages: **ZX + 3D**, **Board** and **Export**.

**ZX + 3D** has the ZX diagram beside the volume. Click a spider or a wire in
the diagram, or a block or a Hadamard in the volume, and it stands out in both;
the bar above tells of it, with the spiders it merges with. Below them is time:
a row for each spider, from its first step to its last, with the merges of the
one selected. The volume is always the whole one, or the window of steps that
**Steps** sets: move its ends, or drag the bar between them to move both. A drag
along the step numbers of the time rows sets it too, and **Zoom 3D** sets it to
the steps of what is selected. A click on a step's number goes to that step, and
the spiders that are on the board then have a blue ring.

The ZX diagram is drawn as PyZX draws one: green spiders with their phases, each
on the line of the qubit it comes from and in the order of the circuit, inputs
on the left and outputs on the right, and Hadamard wires in blue. A wire that
would run behind a spider bends round it. The volume is drawn as pipes, time
going up: blue sides are Z edges, red ones X edges, a yellow band is a Hadamard,
and a T or S state is a tan block.

**Board** has the board at a step, with the results, the corrections, the
spiders and the instructions beside it. It is drawn as patches with
solid (Z) and dashed (X) edges, and a blue rectangle where two are merged. A
cell that is also there the step before or after is a patch, labelled with its
spider. Those there for one step only are ancillas: a plain
box where they are joined, of whichever spiders, which measures the product of
the edges it is merged with. Every edge lane tile is a T port with a state ready each step;
one is drawn, outside the board, in the steps that use it: its state is a patch
`|m⟩`, and an ancilla merges with it to take it. Click a
tile for its spider, or a merge for its wire and whether it is a Hadamard. Below
the board are the tiles over time, the schedule step by step, or the circuit.

**Export** has the figures, pictures and files to save.

**Blender** makes a picture of the 3D view with light and shadow, from the same
side and of the same steps and with the same faded spiders, on a clear background; the step
axis is left out. With [Blender](https://www.blender.org)
installed, **Render** makes it in the background and shows it, to save as a
picture or as a `.blend` file to change. An **Animation** is a film (`.mp4`) of
the volume built up step by step under the Board page's picture of each step,
which moves up with it. **Save
script** gives a Python script that makes the same anywhere, also from the web
page or a saved viewer page:

```bash
blender --background --python FILE.py
```

**LaTeX** writes the circuit, the ZX diagram, the board at any steps, the steps
or the table of results as a figure for a paper or as a whole document, to copy
or save. With LaTeX installed, it is compiled here as soon as it is chosen or
changed, and the PDF shown. The circuit is
quantikz (plain TikZ if it is large), and the ZX diagram and the steps are TikZ.

Boards are written with the package
[latticeboard.sty](python/lattice_weave/viz/latticeboard.sty), so that they can
be read and changed by hand, or written without a schedule. The page saves it;
keep it beside your `.tex` file. Its first lines say what each command does:

```latex
\begin{latticeboard}[title={step 2}]{5}{3}   % 5 tiles wide, 3 high
  \patch{7}{ZX}{(0,0) (1,0)}                 % spider 7, a patch on each tile
  \patch{4}{XZ}{(4,2)}
  \ancilla{(1,1)--(3,1)--(3,2)}              % one ancilla, along its tiles
  \merge{(1,0)--(1,1), (3,2)--(4,2)}         % what is merged in this step
\end{latticeboard}
```

**Step by step**, on the Board page, draws the whole schedule as one ZX diagram in time: step 1, its
corrections, step 2, and so on. A spider is a row of nodes joined by plain
wires, a node in each step in which it does something. Where it splits or its
parts merge, it has a node on each of the rows, joined by a plain wire. A Hadamard is a yellow box on a wire, where one spider ends and the next
begins, and T and S are spiders joined to a node. A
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

The schedule is the only file: view it in 3D or layer by
layer (two side by side), download it (JSON, or its instructions as text)
and open it again later.

```bash
weave serve --open
```

Options: `--port 8765`, `--examples DIR` (default: the test fixtures),
`--blender PATH` (default: `$BLENDER`, or where it is usually installed).

#### On the web

`site/` puts the same GUI on a web page, <https://roryschepp.github.io/lattice/>.
There is no server: the same Python runs in the visitor's browser (Pyodide), with
the Rust core as WebAssembly, so circuits stay on their computer. A change to the
GUI or the compiler needs no change in `site/`.

```bash
rustup target add wasm32-unknown-unknown
python site/build.py && python -m http.server -d site/dist
```

`.github/workflows/site.yml` builds and checks the page, and publishes it from
`main` once the repository's Settings > Pages > Source is "GitHub Actions". The
versions of Python and of the packages in the browser are pinned in
`site/build.py`.

The board networks are the `.npz` files in
`python/lattice_weave/networks/board`, and run without
PyTorch. `--models DIR` uses another folder; `--model FILE` sets the one
selected at the start.

### Command line

```bash
weave-frontend circuit.qasm -o diagram.json --check-matrix
```

Compile a diagram and write the schedule with a viewer page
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
`core.greedy_order` and `core.order_slots` give an order and the slots it needs.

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

Compiles each diagram, checks every schedule and prints the board,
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

## License

[MIT](LICENSE)
