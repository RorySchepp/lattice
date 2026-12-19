# File formats

All files are JSON. Each has a `format` name and a `version`; readers reject
anything else. The specification is `docs/spec.tex` (PDF alongside).

## Diagram (`lattice-diagram`, version 1)

Written by the front end (`lattice-frontend`, M0). A graph-like ZX diagram:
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
| `wires` | Wires between spiders, `a < b`, no parallel wires. Always Hadamard in graph-like form. |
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

## Schedule (`lattice-schedule`, version 1)

Written by `lattice rollout` (M2; since M4 the run is finished by the
fallback) and checked by `lattice audit`. The board
and the diagram are embedded, so a schedule file can be checked alone.

```json
{
  "format": "lattice-schedule", "version": 1,
  "fixes": "reserved",
  "complete": true,
  "steps": 50, "volume": 8850,
  "board": { "format": "lattice-board", ... },
  "diagram": { "format": "lattice-diagram", ... },
  "patches": [
    {"id": 0, "kind": "input", "spider": 0, "qubit": 0, "tile": [0, 0], "created": 0, "removed": 3},
    {"id": 4, "kind": "holder", "spider": 2, "tile": [2, 0], "created": 1, "removed": 6},
    {"id": 5, "kind": "copy", "spider": 2, "wire": 3, "tile": [4, 2], "created": 2, "removed": 4},
    {"id": 9, "kind": "output", "spider": 7, "qubit": 0, "tile": [58, 0], "created": 9}
  ],
  "opens": [{"step": 1, "spider": 2, "patch": 4}],
  "closes": [{"step": 6, "spider": 2, "patch": 4}, {"step": 7, "spider": 3}],
  "merges": [
    {
      "step": 2, "kind": "split", "owner": 2,
      "region": [61, 62],
      "contacts": [
        {"patch": 4, "edge": "smooth", "effect": "touch"},
        {"patch": 5, "edge": "smooth", "effect": "create"}
      ],
      "t_port": null, "s_source": null, "realises": []
    }
  ]
}
```

* `fixes`: `reserved` (each T piece in step `n` is followed by a forced fix
  merge of kind `fix` in step `n + 1`) or `external` (fixes assumed done off
  the board; for comparison only).
* `steps` is `N`; `volume` is `W · H · N`. `complete` is false for a run cut
  short.
* `patches`: every patch ever on the board. Patches never move: a Move
  consumes one patch and creates another. `kind` is `input`, `holder`,
  `copy` or `output`; copies carry the `wire` they are tagged with, inputs and
  outputs their `qubit`. `created` is the step of the event that made it
  (0 for inputs); `removed`, if present, the step it was consumed in or
  measured out at the end of.
* `opens`: holders initialised in `|+⟩` by Open.
* `closes`: the step each spider's holder left the board: measured out at the
  end of the step by Close, or given on its last use (`patch` is the holder
  in both cases), or no patch for a spider done by one piece without a
  holder. R10 and R13 count a spider as closed from the next step.
* `merges`, in step order. `kind`: `piece`, `split`, `move` or `fix`.
  `region` lists lane tiles as row-major indices (`y · W + x`). Each contact
  names a patch, the edge the region touches (`smooth`: above or below;
  `rough`: left or right) and whether the merge `touch`es, `consume`s or
  `create`s it. `t_port` and `s_source` index the board's lists. `realises`
  lists the leg items a piece completes: `{"wire": w}`, `{"input": q}` or
  `{"output": q}`.

## Frame report (`lattice frame --json`)

The result of Pauli frame tracking (M4, spec "Pauli frame and corrections")
over a complete schedule, for one draw of the measurement outcomes:

```json
{
  "x": [false, true, ...], "z": [true, false, ...],
  "fixes": [{"spider": 2, "step": 4, "r": 6, "applied": true}],
  "outputs": [{"qubit": 0, "spider": 4, "edge": "rough", "x": true, "z": true}],
  "measured": 69
}
```

* `x`, `z`: each spider's final frame bits.
* `fixes`: one per T piece, in step order. `r` is the phase still needed
  after the T state, in units of π/4; the fix (an S state in the next step)
  is applied when `r` is 2 or 6.
* `outputs`: the Pauli `X^x Z^z` to apply to each output qubit, already
  swapped for outputs created on a rough edge.
* `measured`: outcomes drawn. One per merge (an unapplied fix has none), one
  per patch a merge consumed, and one per holder measured out by Close.
  With `"fixes": "external"`, each applied fix also counts as one outcome.

Choices the spec leaves open: a T piece's merge outcome is the bit `m` of the
T rule and does not also flip `z` the generic way; spiders with `k` = 4 or 6
start with `z = 1` (the phase table's "Pauli frame update"); in each step the
merges come first, then the patches they consumed, then the step's closes.
The S rule ("if the final `x_v = 1`, `z_v ^= 1`") is applied when a
non-output spider closes, and for an output spider only at the end of the
run: R13 does not order output spiders, so corrections can still reach one
after it closes. The checker's sampling (M5) confirms these rules.

## Checker findings (`lattice-check --json`)

The checker (M5, `python/lattice/checker.py`) prints one JSON object per
schedule, `{"file": ..., "findings": [...]}`; each finding has the same shape
as in the viewer data below: `rule`, `message` and `at`. Rules: `Format`,
`Board` (B1–B4), `R1`–`R11`, `R13`, `Complete` (something never done or done
twice), `Rebuild` (the merges do not fuse back into the diagram), `Matrix`
(the rebuilt diagram is not the circuit) and `Sampling` (with some outcomes,
the corrected output is wrong). `lattice-check --viz page.html` writes a
viewer page with these findings.

## Viewer page data (`lattice-viz`, version 1)

`weave viz` and `lattice rollout --viz` write `viz/viz.html` with this JSON
in its `<script id="lattice-data">` element (`<` escaped as `\u003c`):

```json
{
  "format": "lattice-viz", "version": 1,
  "runs": [
    {
      "name": "schedule.json",
      "schedule": { "format": "lattice-schedule", ... },
      "findings": [
        {"rule": "R2", "message": "merge 1 (step 1, Split of 6): lane tile 75 used twice in the step",
         "at": {"step": 1, "merge": 1, "spider": 6}}
      ]
    }
  ]
}
```

One run, or two shown side by side on one step control. `findings` are the
audit's (or the checker's, for pages it writes); `at` may give any of `step`, `merge` (index into `merges`),
`patch`, `spider` and `tile` (row-major index). A file of this format can also
be opened from the page.
