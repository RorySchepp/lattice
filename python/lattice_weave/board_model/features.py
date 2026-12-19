"""Numbers that describe a diagram and a board, for the board model.

Plain Python (no PyTorch), so the data set records them and they can be
recomputed when the lists change: the data set keeps each diagram too.
"""

from __future__ import annotations

import math
from typing import Any

Json = dict[str, Any]

DIAGRAM_FEATURES = [
    "spiders", "wires", "inputs", "outputs", "t_spiders", "s_spiders",
    "boundary_hadamards", "degree_mean", "degree_max", "degree_std",
    "cut_max", "cut_mean", "flow_depth", "t_depth", "clifford",
]

BOARD_FEATURES = [
    "cols_paired", "rows_paired", "c", "r", "width", "height", "area",
    "slots", "t_factories", "period",
]


def needs_t(d: Json) -> bool:
    """Does the diagram need T states (a spider with an odd phase)?"""
    return any(s["k"] % 2 == 1 for s in d["spiders"])


def diagram_features(d: Json) -> Json:
    """Features of a ``lattice-diagram`` (see docs/formats.md).

    * cut: wires that cross each cut of the spider order (ids are the
      order), the width the routing needs at its busiest;
    * flow depth: the longest chain of the gflow dependencies (``corr`` and
      ``odd_corr``), a lower bound on how the spiders must follow each
      other in time; t depth counts only T spiders along such a chain.
    """
    n = len(d["spiders"])
    k = [s["k"] for s in d["spiders"]]
    deg = [0] * n
    span = [0] * (n + 1)
    for w in d["wires"]:
        a, b = sorted((w["a"], w["b"]))
        deg[a] += 1
        deg[b] += 1
        span[a] += 1
        span[b] -= 1
    cuts, run = [], 0
    for i in range(max(n - 1, 0)):
        run += span[i]
        cuts.append(run)
    is_t = [x % 2 == 1 for x in k]
    succ: list[set[int]] = [set() for _ in range(n)]
    for key in ("corr", "odd_corr"):
        for v, ws in enumerate(d.get(key) or []):
            succ[v].update(w for w in ws if w != v)
    # Ids follow the order and every successor comes later: one backward pass.
    depth, tdepth = [1] * n, [int(t) for t in is_t]
    for v in reversed(range(n)):
        if succ[v]:
            depth[v] = 1 + max(depth[w] for w in succ[v])
            tdepth[v] = int(is_t[v]) + max(tdepth[w] for w in succ[v])
    mean = sum(deg) / n if n else 0.0
    bounds = d["inputs"] + d["outputs"]
    return {
        "spiders": n,
        "wires": len(d["wires"]),
        "inputs": len(d["inputs"]),
        "outputs": len(d["outputs"]),
        "t_spiders": sum(is_t),
        "s_spiders": sum(x in (2, 6) for x in k),
        "boundary_hadamards": sum(bool(b["hadamard"]) for b in bounds),
        "degree_mean": mean,
        "degree_max": max(deg, default=0),
        "degree_std": math.sqrt(sum((x - mean) ** 2 for x in deg) / n) if n else 0.0,
        "cut_max": max(cuts, default=0),
        "cut_mean": sum(cuts) / len(cuts) if cuts else 0.0,
        "flow_depth": max(depth, default=0),
        "t_depth": max(tdepth, default=0),
        "clifford": int(d.get("level") == "clifford"),
    }


def board_features(key: Json, t_factories: int, period: int) -> Json:
    """Features of a family board: ``key`` holds cols, rows, c, r, width
    and height (as ``space.candidates`` and the data set give them)."""
    return {
        "cols_paired": int(key["cols"] == "paired"),
        "rows_paired": int(key["rows"] == "paired"),
        "c": key["c"],
        "r": key["r"],
        "width": key["width"],
        "height": key["height"],
        "area": key["width"] * key["height"],
        "slots": key["c"] * key["r"],
        "t_factories": t_factories,
        "period": period,
    }


def vector(diagram_feats: Json, board_feats: Json) -> list[float]:
    """The model's input before scaling: ``log1p`` of every feature (all
    are counts or sizes, spread over orders of magnitude)."""
    vals = [diagram_feats[f] for f in DIAGRAM_FEATURES] + [board_feats[f] for f in BOARD_FEATURES]
    return [math.log1p(float(x)) for x in vals]
