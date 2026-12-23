# File formats

All files are JSON. Each has a `format` name and a `version`; readers reject
anything else.

## Diagram (`lattice-diagram`, version 1)

Written by the front end (`weave-frontend`). A graph-like ZX diagram:
green spiders, Hadamard wires between spiders, and an XY-plane gflow.

```json
{
  "format": "lattice-diagram", "version": 1,
  "level": "partial-clifford",
  "source": {"name": "qft4", "qubits": 4, "gates": 31, "t_count": 12, "qasm": "OPENQASM 2.0;\n..."},
  "stats": {"spiders": 20, "wires": 27, "t_spiders": 12, "s_spiders": 2, "inputs": 4, "outputs": 4},
  "spiders": [{"id": 0, "k": 1, "row": 3.0, "qubit": 0.0}, ...],
  "wires": [{"id": 0, "a": 0, "b": 3, "hadamard": true}, ...],
  "inputs":  [{"qubit": 0, "spider": 0, "hadamard": false}, ...],
  "outputs": [{"qubit": 0, "spider": 17, "hadamard": true}, ...],
  "order": [0, 1, 2, ...],
  "corr": [[3, 5], ...],
  "odd_corr": [[0, 7], ...]
}
```

| Field | Meaning |
|---|---|
| `spiders[i].k` | Phase `k·π/4`, `k` in 0..7. Odd: one T piece. 2 or 6: one S piece. 0 or 4: nothing. |
| `spiders[i].row`, `.qubit` | Where PyZX places the spider: how far along the circuit, and on which qubit's line. Only for drawing; may be missing. |
| `wires` | Wires between spiders, `a < b`, no parallel wires. Always Hadamard in graph-like form. |
| `inputs`, `outputs` | One per qubit, in qubit order. `hadamard` is whether the boundary wire carries a Hadamard (touched on the rough edge). A spider can carry several boundary wires. |
| `order` | The flow's total order. Spider ids are assigned in this order, so it is always `0..n-1`. |
| `corr[v]` | XY-plane gflow correction set `g(v)`. Empty for output spiders (spiders with an output wire). |
| `odd_corr[v]` | `Odd(corr(v))` over spider wires only (boundaries excluded). |
| `source` | The input circuit: name, qubit and gate counts, T count, and the circuit itself as OpenQASM 2 (`qasm`), which the viewer draws. |
| `level` | The simplification: `partial-clifford`, `fusion` or `clifford`. |

Guarantees, checked by `lattice_weave.frontend.verify`, independently of PyZX:
for every non-output spider `v`, `corr[v]` is non-empty, excludes `v` and
input spiders, `v ∈ Odd(corr[v])`, and every `w ∈ corr[v] ∪ Odd(corr[v])`,
`w ≠ v`, comes later in `order`.

Derived sets used by the rules:

* R10 (T after its X frame is final): `t` waits for every `s` with `t ∈ corr[s]`.
* R13 (closing order): non-output `v` waits for every `s` with `v ∈ corr[s] ∪ odd_corr[s]`.

## Board (`lattice-board`, version 4)

Made by `core.board_family`, checked by `core.board_check`.

```json
{
  "format": "lattice-board", "version": 4,
  "width": 4, "height": 3,
  "tiles": ["S.S.", "....", "S.S."],
  "inputs": [[0, 0], [0, 2]],
  "outputs": [[2, 0], [2, 2]],
  "t_ports": [{"pos": [3, 1], "period": 10}]
}
```

Drawn with inputs `I`, outputs `O` and the T port `T`:

```
I.O.
...T
I.O.
```

* Positions are `[x, y]`, `x` to the right, `y` downward, from 0.
* `tiles`: one string per row; `S` slot, `.` lane, `#` dead.
* `inputs[q]`, `outputs[q]`: the tile of qubit `q`'s input or output patch.
  A board to pack on may leave `outputs` empty: each output then ends on any
  slot, and the schedule's board lists where.
* `t_ports`: a T factory, off the board beside its port `pos` (a lane tile
  on the board's edge), through which it hands over its states. It holds
  one T state: empty at the start, full `period` steps (default 10) after
  it was last emptied.
* `free_t` (default false): T states are free. The volume leaves the
  factories out, and a T's S fix is made on a patch off the board beside the
  port, so there is no `fix` injection. A T injection's `done` is the step at
  whose end that patch is finished.

S states need no board feature: each is made in a free lane cell beside the
spider that takes it, in the step it takes it (see `injections` below).

Validity: B1 lanes are connected; B2 ports are distinct lane tiles on the
board's edge and `period` is at least 1; B3 input and output tiles are
slots, no two inputs on one tile and no two outputs. An output may be on an
input tile, which is free again after the first step.

## Schedule (`lattice-schedule`, version 5)

The one output file: `weave place -o`, the GUI's compile and download, both
viewers, the checker and the replay all use it. It holds the packed volume
(the board, the diagram, every spider's cells and pipes, the wires and the
injections) and the instructions that run it. The packer (Rust) writes the
volume part; the schedule writer (`python/lattice_weave/schedule.py`) adds
the instructions. Cells are `[x, y, t]` with `t` from 1 to `steps`.

```json
{
  "format": "lattice-schedule", "version": 5,
  "order": "given", "steps": 14, "volume": 490, "cells_used": 295,
  "board": { "format": "lattice-board", ... },
  "diagram": { "format": "lattice-diagram", ... },
  "spiders": [
    {"id": 0, "cells": [[1, 0, 1], [2, 0, 1]], "kinds": ["ZXZ", "ZXZ"],
     "pipes": [[[1, 0, 1], [2, 0, 1]]], "end": 3}
  ],
  "wires": [{"wire": 0, "a": [2, 0, 1], "b": [3, 0, 1], "hadamard": true}],
  "injections": [{"spider": 4, "kind": "T", "source": 0, "from": [0, 3], "cell": [0, 4, 2]},
                 {"spider": 6, "kind": "S", "from": [1, 5], "cell": [1, 4, 3]}],
  "jobs": [{"spider": 0, "job": "...", "top": 3}],
  "operations": 542,
  "instructions": ["Step 1", "# block 0,0,1 of spider 0", "Input 0 1", ...]
}
```

* `volume`: (width × height + 15 × T factories) × `steps`. Each factory
  counts as 15 tiles (5×3) though it sits off the board. Version 4 files
  left the factories out; the checker still accepts them.
* `spiders[v].cells`: the spider's cells; `kinds`: per cell, the boundary
  letters (X or Z) on its x, y and t faces; `pipes`: plain links between
  the spider's own cells; `end`: the last step the spider needs.
* `wires`: one pipe per diagram wire, between a cell of each end spider in
  one step, Hadamard or plain as the wire is.
* `injections`: `T`, `S` or `fix` (the S correction after a T) into `cell`,
  from the tile `from` beside it in the same step: for `T`, the tile of T
  port number `source`; for `S` and `fix`, the free lane cell the S state is
  made in (it holds only that state in that step).
* `jobs`: the packer's log (what each routing step did, and the top layer).
* `instructions`: the lattice-surgery operations, below.

`weave-check schedule.json [--json]` checks the volume it holds: block
rules, order rules (T after its predecessors, the fix after the T, outputs
last), factory timing (one state per factory, `period` steps apart) and
meaning (the volume read as a ZX diagram equals the input diagram). With
`--json` it prints `{"file": ..., "findings": [{"rule", "message", "at"}]}`.
`weave-replay schedule.json` reads only `instructions` and the circuit in
`diagram.source.qasm` and shares no code with the writer.

`weave-verify schedule.json` proves the instructions for every measurement
result (below).

### Instructions (LS-instruction style)

The style of liblsqecc, the compiler behind latticesurgery.com: one
instruction per line, `#` starts a comment (`# block x,y,t of spider v`
before each block's operations gives where they happen).

```text
Step 1
Input 0 1
HGate 1
Init 2 +
Init 3 +
MultiBodyMeasure 2:Z,3:Z -> m1
If m1 LogicalPauli 3 X
MultiBodyMeasure 1:Z,2:Z -> m2
...
RequestMagicState 37 37
# spider 3: phase 1*pi/4
Init 40 +  # fix slot of spider 3
If m7^m9 SGate 40
...
Output 0 46
```

| Instruction | Meaning |
|---|---|
| `Step t` | The volume's step `t` starts (ours). |
| `Input q p`, `Output q p` | Circuit qubit `q` enters as patch `p` / leaves as patch `p` (ours). |
| `Init p 0\|+` | New patch in \|0> or \|+>. |
| `RequestMagicState p p`, `RequestYState p p` | New patch in \|T> or \|Y>. |
| `MultiBodyMeasure p:P,q:Q -> m` | Measure the Pauli product; `m` names the result. |
| `MeasureSinglePatch p P -> m` | Measure `P` on `p`; the patch ends. |
| `HGate p`, `SGate p`, `LogicalPauli p X\|Z` | The gate on `p`. |
| `If m... G` | Gate `G` if the results ask for it (ours). |

How a volume becomes a schedule: each block is a spider of its majority
letter (as the checker reads it). A link from the step below brings its
patch in and a link to the step above carries one out; a link within a step
(plain or Hadamard pipe) is a Bell pair; an injection is a T or Y state patch
carrying the spider's phase, and a reserved fix slot is a \|+> patch (an S
makes it a Y state when the T was turned around; leaving the slot out is
wrong whenever it feeds an X block). The spider fuses its incoming
patches two at a time (measure `P⊗P`, then the second patch in the other
basis) and fans out to its outgoing ones, or is measured out.

**Results of -1.** Every measurement names its result (`-> m7`), and the
lines right after it undo a -1, so that the patches are again as after a +1
and nothing is carried forward:

```text
MultiBodyMeasure 1:Z,2:Z -> m2
If m2 LogicalPauli 2 X
If m2 LogicalPauli 3 X
MeasureSinglePatch 9 X -> m7
# m7 turns the T of spider 3 into its inverse: its S fix decides by it
...
Init 40 +  # fix slot of spider 3
If m7^m9 SGate 40
MultiBodyMeasure 31:X,40:X -> m12
If m12&m7^m9 LogicalPauli 31 Z
```

`m7^m9` holds if an odd number of them are -1, `a&b` if both sides hold.

* Most corrections are *simple*: they stay on the measured spider or a wire
  just leaving it. Others pass through a neighbour and land on other
  spiders' patches. The viewer and `weave-verify --explain` show only those.
* A flip that turns a T into its inverse cannot be undone by a Pauli. It
  decides the spider's S fix instead, in a later step. The packer places the
  fix after every result that can turn the T around.
* The Paulis are written where they act, to show why the result is right. On
  hardware they would be tracked in software, not applied.

**Free T states.** The board only joins its spider to a patch beyond the
port. The rest happens on that patch and its two helpers, marked `# off the
board`, at the end of the step in which the results it waits for are known:

```text
Init 42 +  # off the board, for the T of spider 6
MultiBodyMeasure 40:Z,42:Z -> m71      the board's only part
...
RequestMagicState 43 43  # off the board
MultiBodyMeasure 42:Z,43:Z -> m75      -1: the T is turned around
Init 44 +  # fix slot of spider 6, off the board
If m75 SGate 44                        and this turns it back
MultiBodyMeasure 42:Z,44:Z -> m77
MeasureSinglePatch 42 X -> m79         at most a Z on the spider is left
```

That this takes the board no time is the assumption TopoLS and SpiderLS make
too; everything else is checked as before.

Three checks read the instructions alone:

* The outcome checker (`outcome_check.py`; part of `weave place --check`,
  `weave bench` and the GUI's check) proves that each -1 is undone on the
  spot and each S fix decided in time by the right results.
* `weave-verify` runs it, then joins the schedule with all results +1 to the
  inverse of the circuit and reduces the ZX diagram: only plain wires left
  means equal. Together that covers every run, at any size. The rewriting is
  not complete, so it may also end undecided, which is not a pass.
* `weave-replay` runs the schedule on a state vector, with all results +1 or
  (`--random SEED`) random ones and their corrections, and compares the map
  with the circuit's unitary up to a scalar (`--max-patches`, default 22,
  bounds the patches alive at once). It reads the circuit itself: `id`, `h`,
  `s`, `sdg`, `t`, `tdg`, `x`, `y`, `z`, `sx`, `sxdg`, `rx`, `ry`, `rz`, `p`,
  `u1`, `cx`, `cz`, `swap`, `ccx` and `ccz`. With anything else it says so and
  compares nothing.

Not covered: errors and decoding, a decoder slower than one step, and patch
positions on the board (`weave-check` has those).

## Viewer page data (`lattice-viz`, version 3)

`weave viz` (and `weave place --viz`) writes the viewer (`python/lattice_weave/viz/viz.html`)
with this JSON in its `<script id="lattice-data">` element (`<` escaped as
`\u003c`):

```json
{"format": "lattice-viz", "version": 3,
 "runs": [{"name": "s.json", "schedule": {"format": "lattice-schedule", ...}}]}
```

One run, or two shown side by side on one step control. Each run has a
board view by step, a 3D view of the volume built up to the current step,
the diagram and the circuit.
