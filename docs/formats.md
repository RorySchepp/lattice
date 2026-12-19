# File formats

All files are JSON. Each has a `format` name and a `version`; readers reject
anything else. The specification is `docs/spec.tex` (PDF alongside).

## Diagram (`lattice-diagram`, version 1)

Written by the front end (`weave-frontend`). A graph-like ZX diagram:
green spiders, Hadamard wires between spiders, and an XY-plane gflow.

```json
{
  "format": "lattice-diagram", "version": 1,
  "level": "fusion", "requested_level": "clifford", "fallback": "no XY-plane gflow at clifford level; fell back to fusion",
  "source": {"name": "qft4", "qubits": 4, "gates": 31, "t_count": 12, "qasm": "OPENQASM 2.0;\n..."},
  "stats": {"spiders": 20, "wires": 27, "t_spiders": 12, "s_spiders": 2, "inputs": 4, "outputs": 4},
  "spiders": [{"id": 0, "k": 1}, ...],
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
| `spiders[i].colour` | Optional, `"Z"` (default) or `"X"`. The front end writes Z spiders only; the packer recolours them and writes the colours into the volume's diagram, with every flag toggled to match (an X spider is a Z spider with a Hadamard on every leg). The packer reads a recoloured diagram back as all-Z. |
| `wires` | Wires between spiders, `a < b`, no parallel wires. Always Hadamard in graph-like form (before recolouring). |
| `inputs`, `outputs` | One per qubit, in qubit order. `hadamard` is whether the boundary wire carries a Hadamard (touched on the rough edge). A spider can carry several boundary wires. |
| `order` | The fallback's total order. Spider ids are assigned in this order, so it is always `0..n-1`. |
| `corr[v]` | XY-plane gflow correction set `g(v)`. Empty for output spiders (spiders with an output wire). |
| `odd_corr[v]` | `Odd(corr(v))` over spider wires only (boundaries excluded). |
| `source` | The input circuit: name, qubit and gate counts, T count, and the circuit itself as OpenQASM 2 (`qasm`), which the viewer draws. |
| `fallback` | Set when the clifford level had no XY-plane gflow and fusion was used instead. |

Guarantees, checked by `lattice_weave.frontend.verify`, independently of PyZX:
for every non-output spider `v`, `corr[v]` is non-empty, excludes `v` and
input spiders, `v ∈ Odd(corr[v])`, and every `w ∈ corr[v] ∪ Odd(corr[v])`,
`w ≠ v`, comes later in `order`.

Derived sets used by the rules:

* R10 (T after its X frame is final): `t` waits for every `s` with `t ∈ corr[s]`.
* R13 (closing order): non-output `v` waits for every `s` with `v ∈ corr[s] ∪ odd_corr[s]`.

## Board (`lattice-board`, version 1)

Written and checked by `weave board …` (M1).

```json
{
  "format": "lattice-board", "version": 1,
  "name": "column-3",
  "width": 5, "height": 3,
  "tiles": ["S.S.S", ".....", "S.S.S"],
  "inputs": [[0, 0], [0, 2]],
  "outputs": [[4, 0], [4, 2]],
  "t_ports": [{"pos": [0, 1], "rate": 1, "storage": 1, "initial_stock": 1}],
  "s_sources": [{"pos": [4, 1]}]
}
```

* Positions are `[x, y]`, `x` to the right, `y` downward, from 0.
* `tiles`: one string per row; `S` slot, `.` lane, `#` dead.
* `inputs[q]`, `outputs[q]`: the tile of qubit `q`'s input or output patch.
* `t_ports`: a factory outside the board delivering through `pos` (a lane
  tile on the edge): one T state every `rate` steps, at most `storage` held,
  `initial_stock` at the start. Free magic is `rate = storage = initial_stock = 1`.
* `s_sources`: one S state per step through `pos` (a lane tile).

Validity (B1–B4): lanes connected; every slot has a lane above or below and a
lane left or right; ports are lanes and T ports lie on the edge; input and
output tiles are slots and all distinct.

## Volume (`lattice-volume`, version 1)

Written by `weave place -o` (`src/place.rs`), read by the checker
(`weave-check`, `python/lattice_weave/volume_check.py`) and both viewers.
Cells are `[x, y, t]` with `t` from 1 to `steps`; the board and diagram are
embedded, so a volume file can be checked alone.

```json
{
  "format": "lattice-volume", "version": 1,
  "fixes": "reserved",
  "order": "greedy", "steps": 14, "volume": 490, "cells_used": 295, "splits": 8,
  "board": { "format": "lattice-board", ... },
  "diagram": { "format": "lattice-diagram", ... },
  "spiders": [
    {"id": 0, "cells": [[1, 0, 1], [2, 0, 1]], "kinds": ["ZXZ", "ZXZ"],
     "pipes": [[[1, 0, 1], [2, 0, 1]]], "end": 3}
  ],
  "wires": [{"wire": 0, "a": [2, 0, 1], "b": [3, 0, 1], "hadamard": true}],
  "injections": [{"spider": 4, "kind": "T", "source": 0, "cell": [0, 4, 2]}],
  "jobs": [{"spider": 0, "job": "...", "top": 3}]
}
```

* `spiders[v].colour`: `"Z"` or `"X"` (as in the diagram); `cells`: the
  spider's cells; `kinds`: per cell, the boundary letters (X or Z) on its
  x, y and t faces (an X spider's blocks are mostly X); `pipes`: plain links
  between the spider's own cells; `end`: the last step the spider needs.
* `wires`: one pipe per diagram wire, between a cell of each end spider,
  Hadamard or plain as the wire is in the (recoloured) diagram. A Hadamard
  pipe along x or y has a `box`: the cell at one end that is a two-link
  block of the other colour (an identity), so neither end has equal x and y
  letters (TQEC builds no Hadamard pipe on such a block). Without boxes
  (`--no-boxes`) there is no `box` and that guarantee does not hold.
* `injections`: `T`, `S` or `fix` (the S correction after a T) from T port
  or S source number `source`, into `cell`. The injected state is in the
  spider's basis: Z states for a Z spider, the same states turned by a
  Hadamard for an X spider (joined by an X-type merge).
* `jobs`: the packer's log (what each routing step did, and the top layer).
* Optional `patches`: `"XZ"` (default) or `"ZX"`, the x/y boundary letters
  of qubit patches at inputs and outputs.

The packer recolours spiders and adds boxes by default; `weave place
--no-recolour --no-boxes` packs every spider as Z with no boxes (smaller
volumes; Hadamard pipes may then touch blocks TQEC cannot build). The GUI
has the same two switches under Packing.

`weave-check volume.json [--json]` checks the block rules, the order rules
(T after its predecessors, the fix after the T, outputs last) and the
meaning (the volume read as a ZX diagram equals the input diagram). With
`--json` it prints `{"file": ..., "findings": [{"rule", "message", "at"}]}`.

## Schedule (`lattice-schedule`, version 3)

The only file a user sees: the GUI makes one per compile, its viewers draw
it, Check runs the checks on it, ↓ downloads it and Open reads it back.
Written by `weave-schedule volume.json -o schedule.json`
(`python/lattice_weave/schedule.py`). It holds everything a volume file
does (below) plus the instructions, so the board, the layer view, the 3D
view and the volume checker all read it directly:

```json
{
  "format": "lattice-schedule", "version": 3,
  "fixes": "reserved", "order": "greedy", "steps": 7, "volume": 210, "cells_used": 103, "splits": 4,
  "board": { "format": "lattice-board", ... },
  "diagram": { "format": "lattice-diagram", ... },
  "spiders": [...], "wires": [...], "injections": [...], "jobs": [...],
  "operations": 542,
  "instructions": ["Step 1", "# block 0,0,1 of spider 0", "Input 0 1", ...],
  "tqec": {"name": "r3-s1", "cubes": [...], "pipes": [...], "ports": {...}}
}
```

* Everything but `format`, `version`, `operations`, `instructions` and
  `tqec` is as in the volume file.
* `tqec`: the same blocks as a TQEC block graph, in TQEC's JSON form
  (`BlockGraph.from_dict`; `BlockGraph.from_json` reads it from a file):
  every cell a cube with its letters swapped X <-> Z (TQEC names a block's
  colour the other way round), every link a pipe (`OXZ`-style kinds, `H`
  for Hadamard), and ports `in<q>` below each input cell, `out<q>` above
  each output cell, and `T<v>`, `S<v>`, `fix<v>` (spider `v`) on the T port
  or S source tile beside each injection. `weave-tqec schedule.json
  --check` reads it back (with TQEC when installed) and compares it with
  the schedule's blocks, compares TQEC's ZX reading with the diagram, and
  with `--stim always` compiles it with TQEC and checks the circuit in
  Stim.
* `instructions`: the lattice-surgery operations, below. `weave-schedule
  --lli` writes them alone as text.
* `weave-replay schedule.json` reads only `instructions` and the circuit in
  `diagram.source.qasm` and shares no code with the writer; `weave-check
  schedule.json` checks the volume it holds; `weave viz [--layers]
  schedule.json` draws it.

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
MultiBodyMeasure 2:Z,3:Z
MultiBodyMeasure 1:Z,2:Z
MeasureSinglePatch 2 X
...
RequestMagicState 37 37
# spider 3: phase 1*pi/4
Init 40 +  # fix slot of spider 3: RequestYState instead if its T measurement asks
...
Output 0 46
```

| Instruction | Meaning |
|---|---|
| `Step t` | The volume's step `t` starts (ours). |
| `Input q p`, `Output q p` | Circuit qubit `q` enters as patch `p` / leaves as patch `p` (ours). |
| `Init p 0\|+` | New patch in \|0> or \|+>. |
| `RequestMagicState p p`, `RequestYState p p` | New patch in \|T> or \|Y>. |
| `MultiBodyMeasure p:P,q:Q` | Measure the Pauli product. |
| `MeasureSinglePatch p P` | Measure `P` on `p`; the patch ends. |
| `HGate p`, `SGate p`, `LogicalPauli p Z` | The gate on `p` (`LogicalPauli` is a Pauli-frame correction). |

How a volume becomes a schedule: each block is a spider of its majority
letter (as the checker reads it). A link from the step below brings its
patch in and a link to the step above carries one out; a link within a step
(plain or Hadamard pipe) is a Bell pair; an injection is a T or Y state patch
carrying the spider's phase, and a reserved fix slot is a \|+> patch (a Y
state when the T measurement asks for the S correction; leaving it out is
wrong whenever the slot feeds an X block). The spider fuses its incoming
patches two at a time (measure `P⊗P`, then the second patch in the other
basis) and fans out to its outgoing ones, or is measured out.

Every measurement is meant with outcome +1. `weave-replay` runs the schedule
on a state vector with every outcome post-selected to +1 and compares the
map with the circuit's unitary up to a scalar (`--max-patches`, default 22,
bounds the patches alive at once). Not covered yet: other outcomes and their
Pauli-frame corrections, and patch positions on the board.

## Viewer page data (`lattice-viz`, version 2)

`weave viz --layers` writes `viz/viz.html` with this JSON in its
`<script id="lattice-data">` element (`<` escaped as `\u003c`):

```json
{"format": "lattice-viz", "version": 2,
 "runs": [{"name": "volume.json", "volume": {"format": "lattice-volume", ...}}]}
```

One run, or two shown side by side on one step control. `weave viz` without
`--layers` (and `weave place --viz`) writes `viz/volume.html` with the
volume file itself in that element.
