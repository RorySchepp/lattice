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
  "source": {"name": "qft4", "qubits": 4, "gates": 31, "t_count": 12},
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
| `fallback` | Set when the clifford level had no XY-plane gflow and fusion was used instead. |

Guarantees, checked by `lattice.frontend.verify`, independently of PyZX:
for every non-output spider `v`, `corr[v]` is non-empty, excludes `v` and
input spiders, `v ∈ Odd(corr[v])`, and every `w ∈ corr[v] ∪ Odd(corr[v])`,
`w ≠ v`, comes later in `order`.

Derived sets used by the rules:

* R10 (T after its X frame is final): `t` waits for every `s` with `t ∈ corr[s]`.
* R13 (closing order): non-output `v` waits for every `s` with `v ∈ corr[s] ∪ odd_corr[s]`.

## Board (`lattice-board`, version 1)

Written and checked by `lattice board …` (M1).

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
