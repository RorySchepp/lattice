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
| M3 | next |

## Layout

```
python/lattice/frontend.py   M0: circuit -> diagram JSON (PyZX)
python/tests/                Python tests
crates/lattice-core/         Rust core
  src/board.rs               M1: board format and checks B1-B4
  src/generate.rs            M1: board families, column layout, random boards
  src/diagram.rs             M2: diagram file, R10/R13 orders from the gflow
  src/router.rs              M2: shortest-path region router
  src/env.rs                 M2: environment state, actions, rules, undo
  src/schedule.rs            M2: schedule file
  src/audit.rs               M2: independent check of a schedule
  src/rollout.rs             M2: random legal rollouts
  src/bin/lattice.rs         command-line tool
  tests/fixtures/diagrams/   diagrams from the front end for tests and benchmarks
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

A random legal rollout, written as a schedule and audited:

```bash
cargo run --release --bin lattice -- rollout diagram.json --board board.json -o schedule.json
```

```bash
cargo run --release --bin lattice -- audit schedule.json
```

The M2 acceptance run (10,000 audited rollouts on random boards) and the
benchmark:

```bash
cargo run --release --bin lattice -- stress crates/lattice-core/tests/fixtures/diagrams/*.json --rollouts 10000
```

```bash
cargo run --release --bin lattice -- bench crates/lattice-core/tests/fixtures/diagrams/bench20-clifford.json
```

## Tests

```bash
cargo test
```

```bash
python -m pytest
```
