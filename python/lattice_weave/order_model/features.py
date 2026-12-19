"""Per-spider features and edges for the ordering policy.

Plain Python (no PyTorch). A diagram becomes ``Graph``: one feature row per
spider (``SPIDER_FEATURES``), the same global row for every spider
(``GLOBAL_FEATURES``, the diagram and the board), and two edge lists, the
wires and the gflow dependencies (``corr`` and ``odd_corr``, from the
corrected spider to the later one).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

Json = dict[str, Any]

SPIDER_FEATURES = [
    "input", "output", "t", "s", "pi", "degree", "boundaries", "position",
    "depth_from_start", "depth_to_end", "corr", "odd_corr", "r10_preds", "r13_preds",
    "input_neighbours", "output_neighbours", "t_neighbours", "span_mean", "span_min",
    "span_max",
]
GLOBAL_FEATURES = [
    "spiders", "wires", "qubits", "t_spiders", "flow_depth", "width", "height", "slots",
    "t_factories", "period",
]


@dataclass
class Graph:
    """A diagram on a board, ready for the policy."""

    x: list[list[float]]          # per spider: SPIDER_FEATURES + GLOBAL_FEATURES
    wires: list[tuple[int, int]]  # undirected, each once
    flow: list[tuple[int, int]]   # gflow dependency: (earlier, later)
    inputs: set[int]              # input spiders: placed before the order starts

    @property
    def n(self) -> int:
        return len(self.x)


def _log(x: float) -> float:
    return math.log1p(max(0.0, float(x)))


def graph(d: Json, board: Json | None = None, t_factories: int = 2, period: int = 10) -> Graph:
    """Features of a ``lattice-diagram`` on a ``lattice-board`` (both as
    dicts). Counts are ``log1p``; positions and spans are fractions of the
    order."""
    n = len(d["spiders"])
    k = [s["k"] for s in d["spiders"]]
    ins = {b["spider"] for b in d["inputs"]}
    outs = {b["spider"] for b in d["outputs"]}
    nb: list[list[int]] = [[] for _ in range(n)]
    wires = []
    for w in d["wires"]:
        a, b = w["a"], w["b"]
        nb[a].append(b)
        nb[b].append(a)
        wires.append((a, b))
    bounds = [0] * n
    for b in d["inputs"] + d["outputs"]:
        bounds[b["spider"]] += 1
    corr = d.get("corr") or [[] for _ in range(n)]
    odd = d.get("odd_corr") or [[] for _ in range(n)]
    succ = [set(corr[v]) | set(odd[v]) for v in range(n)]
    for v in range(n):
        succ[v].discard(v)
    r10 = [0] * n
    r13 = [0] * n
    flow = []
    for s in range(n):
        for t in corr[s]:
            if t != s:
                r10[t] += 1
        for t in succ[s]:
            r13[t] += 1
            flow.append((s, t))
    # Ids follow the order and successors come later: two passes.
    to_end = [0] * n
    for v in reversed(range(n)):
        to_end[v] = 1 + max((to_end[w] for w in succ[v]), default=0)
    from_start = [1] * n
    for v in range(n):
        for w in succ[v]:
            from_start[w] = max(from_start[w], from_start[v] + 1)
    depth = max(to_end, default=1)
    scale = max(1, n - 1)
    slots = sum(row.count("S") for row in board["tiles"]) if board else 0
    glob = [
        _log(n), _log(len(wires)), _log(len(d["inputs"])), _log(sum(x % 2 for x in k)),
        _log(depth), _log(board["width"] if board else 0), _log(board["height"] if board else 0),
        _log(slots), _log(t_factories), _log(period),
    ]
    x = []
    for v in range(n):
        spans = [(u - v) / scale for u in nb[v]] or [0.0]
        x.append([
            float(v in ins), float(v in outs), float(k[v] % 2 == 1), float(k[v] in (2, 6)),
            float(k[v] == 4), _log(len(nb[v])), float(bounds[v]), v / scale,
            from_start[v] / depth, to_end[v] / depth, _log(len(corr[v])), _log(len(odd[v])),
            _log(r10[v]), _log(r13[v]), _log(sum(u in ins for u in nb[v])),
            _log(sum(u in outs for u in nb[v])), _log(sum(k[u] % 2 == 1 for u in nb[v])),
            sum(spans) / len(spans), min(spans), max(spans),
        ] + glob)
    return Graph(x=x, wires=wires, flow=flow, inputs=ins)


def placed_sequence(schedule: Json) -> list[int]:
    """The order a pack placed spiders in: each spider's first ``place``
    job (input spiders start placed and are not in it)."""
    seq, seen = [], set()
    for j in schedule.get("jobs", []):
        if j["job"] == "place" and j["spider"] not in seen:
            seen.add(j["spider"])
            seq.append(j["spider"])
    return seq


def full_order(seq: list[int], n: int) -> list[int]:
    """A priority list for ``core.place(given=...)``: ``seq`` first, then
    any spider not in it (inputs, mostly) by id."""
    seen = set(seq)
    return list(seq) + [v for v in range(n) if v not in seen]
