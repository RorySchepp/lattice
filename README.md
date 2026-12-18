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
| M2 environment core | next |

## Layout

```
python/lattice/frontend.py   M0: circuit -> diagram JSON (PyZX)
python/tests/                Python tests
crates/lattice-core/         Rust core: boards (M1), later the environment
  src/board.rs               board format and checks B1-B4
  src/generate.rs            board families, column layout, random boards
  src/bin/lattice.rs         command-line tool
```

## Use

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

## Tests

```bash
cargo test
```

```bash
python -m pytest
```
