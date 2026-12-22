"""Several ZX diagrams of one circuit, and the judge that picks one.

Every version means the same circuit; they differ in how many spiders,
wires and T states they have. They come from two steps:

1. **Merge phases** in the circuit (``merge_phases``): fewer T.
2. **Remove Clifford spiders** (``rewrite``): local complementations and
   pivots, the one that adds the fewest wires first, up to a limit. A low
   limit keeps wires few, a high one removes more spiders.

The judge predicts which version packs smallest from a few numbers of each
(``features``); ``zx_model`` trains it. Without a judge the version with the
fewest spiders and wires together is taken."""

from __future__ import annotations

import heapq
import json
import math
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyzx as zx
from pyzx.utils import EdgeType, VertexType

from . import core, models

Json = dict[str, Any]
LIMITS = (-1, 0, 2, 5, 10, 10**9)
"""How many wires one rewrite may add, a version each."""
BIG = 1500
"""Circuits of more gates get fewer versions."""
FEATURES = ("spiders", "wires", "t_spiders", "s_spiders", "width", "degree")


def merge_phases(c: zx.Circuit) -> zx.Circuit:
    """Phases on the same parity of the same values, merged into the first
    (phase folding): every qubit holds a parity of variables, and a Hadamard
    makes a new variable. The circuit itself if it has other gates."""
    c = c.to_basic_gates()
    fresh = iter(range(10**9))
    at = [(frozenset([next(fresh)]), 0) for _ in range(c.qubits)]
    out: list[tuple[str, tuple, Any]] = []
    first: dict[frozenset, tuple[int, int]] = {}
    total: dict[int, Fraction] = {}
    for g in c.gates:
        name = g.name
        if name == "CNOT":
            (a, x), (b, y) = at[g.control], at[g.target]
            at[g.target] = (a ^ b, x ^ y)
            out.append((name, (g.control, g.target), None))
        elif name == "CZ":
            out.append((name, (g.control, g.target), None))
        elif name == "HAD":
            at[g.target] = (frozenset([next(fresh)]), 0)
            out.append((name, (g.target,), None))
        elif name == "NOT" or name == "XPhase" and Fraction(g.phase) % 2 == 1:
            at[g.target] = (at[g.target][0], at[g.target][1] ^ 1)
            out.append(("NOT", (g.target,), None))
        elif name == "XPhase":
            at[g.target] = (frozenset([next(fresh)]), 0)
            out.append((name, (g.target,), Fraction(g.phase)))
        elif name in ("ZPhase", "Z", "S", "T"):
            parity, flip = at[g.target]
            if parity not in first:
                first[parity] = (len(out), flip)
                total[len(out)] = Fraction(0)
                out.append(("ZPhase", (g.target,), len(out)))
            i, flip0 = first[parity]
            total[i] += Fraction(g.phase) * (1 if flip == flip0 else -1)
        else:
            return c
    r = zx.Circuit(c.qubits)
    for name, qs, x in out:
        if name == "ZPhase":
            if total[x] % 2:
                r.add_gate(name, *qs, phase=total[x] % 2)
        elif name == "XPhase":
            r.add_gate(name, *qs, phase=x)
        else:
            r.add_gate(name, *qs)
    return r


def rewrite(g: Any, limit: int, growth: float = 2.0) -> Any | None:
    """A copy of the graph-like ``g`` with interior Clifford spiders removed
    while a removal adds at most ``limit`` wires, the cheapest first: a
    local complementation for a phase of +-pi/2, a pivot for a pair of 0 or
    pi. ``None`` once the wires pass ``growth`` times those of ``g``."""
    ends = set(g.inputs()) | set(g.outputs())
    adj = {v: set(g.neighbors(v)) for v in g.vertices()}
    k = {v: int(Fraction(g.phase(v)) * 4) % 8 for v in adj if v not in ends}
    seen = dict.fromkeys(k, 0)  # rises when a spider changes
    wires = g.num_edges()
    most = growth * wires + 50

    def sides(u: int, v: int) -> tuple[set, set, set]:
        a, b = adj[u] - {v}, adj[v] - {u}
        return a - b, b - a, a & b

    def cost(x: tuple) -> int:
        if len(x) == 1:
            near = adj[x[0]]
            n, inside = len(near), sum(len(adj[a] & near) for a in near) // 2
            return n * (n - 1) // 2 - 2 * inside - n
        a, b, c = sides(*x)
        have = sum(len(adj[y] & b) for y in a) + sum(len(adj[y] & a) + len(adj[y] & b) for y in c)
        return (len(a) * len(b) + len(a) * len(c) + len(b) * len(c) - 2 * have
                - len(adj[x[0]]) - len(adj[x[1]]) + 1)

    heap: list[tuple[int, tuple, tuple]] = []

    def offer(x: tuple) -> None:
        if (c := cost(x)) <= limit:
            heapq.heappush(heap, (c, x, tuple(seen[v] for v in x)))

    def look(v: int) -> None:
        if v not in k or adj[v] & ends:
            return
        if k[v] % 4 == 2:
            offer((v,))
        elif k[v] % 4 == 0:
            for u in adj[v]:
                if k[u] % 4 == 0 and not adj[u] & ends:
                    offer((min(u, v), max(u, v)))

    def toggle(a: int, b: int) -> None:
        adj[a] ^= {b}
        adj[b] ^= {a}

    for v in sorted(k):
        look(v)
    while heap:
        c, x, at = heapq.heappop(heap)
        if any(v not in k for v in x) or tuple(seen[v] for v in x) != at:
            continue
        if (now := cost(x)) > c:  # wires between its neighbours changed
            if now <= limit:
                heapq.heappush(heap, (now, x, at))
            continue
        wires += now
        if wires > most:
            return None
        if len(x) == 1:
            near = sorted(adj[x[0]])
            for i, a in enumerate(near):
                k[a] = (k[a] - k[x[0]]) % 8
                for b in near[i + 1:]:
                    toggle(a, b)
        else:
            u, v = x
            a, b, c3 = sides(u, v)
            near = sorted(a | b | c3)
            for p, q in ((a, b), (a, c3), (b, c3)):
                for y in p:
                    for z in q:
                        toggle(y, z)
            for y in near:
                k[y] = (k[y] + k[v] * (y not in b) + k[u] * (y not in a) + 4 * (y in c3)) % 8
        for v in x:
            for u in adj.pop(v):
                if u in adj:
                    adj[u].discard(v)
            del k[v]
        for v in near:
            seen[v] += 1
        for v in near:
            look(v)

    h, new = type(g)(), {}
    for v in sorted(adj):
        new[v] = h.add_vertex(VertexType.BOUNDARY if v in ends else VertexType.Z, qubit=g.qubit(v), row=g.row(v),
                              phase=0 if v in ends else Fraction(k[v], 4))
    for v in sorted(adj):
        for u in sorted(adj[v]):
            if u < v:
                own = g.edge_type(g.edge(u, v)) if u in ends or v in ends else EdgeType.HADAMARD
                h.add_edge((new[u], new[v]), own)
    h.set_inputs(tuple(new[b] for b in g.inputs()))
    h.set_outputs(tuple(new[b] for b in g.outputs()))
    return h


def versions(circuit: zx.Circuit) -> list[tuple[str, Json]]:
    """``(what was done, diagram)`` of every different version with a flow,
    the plain fusion one first."""
    from . import frontend

    limits = LIMITS if len(circuit.gates) <= BIG else (0, 5)
    out: list[tuple[str, Json]] = []
    seen = set()
    for source, c in (("", circuit), ("phases merged, ", merge_phases(circuit))):
        g = frontend.simplify(c, "fusion")
        for limit in (None, *limits):
            h = g if limit is None else rewrite(g, limit)
            if h is None:
                continue
            if limit is not None:
                frontend._graph_like(h)
            d = frontend.diagram_of(h)
            if d is None:
                continue
            key = json.dumps([d[x] for x in ("spiders", "wires", "inputs", "outputs")])
            if key not in seen:
                seen.add(key)
                name = ("fusion only" if limit is None else "all Clifford spiders removed" if limit == LIMITS[-1]
                        else f"Clifford spiders removed for up to {limit} wires each")
                out.append((source + name, d))
    return out


# --------------------------------------------------------------- the judge

def features(d: Json) -> list[float]:
    """What the judge reads of a version (``FEATURES``), as logs."""
    n, m = len(d["spiders"]), len(d["wires"])
    ks = [s["k"] for s in d["spiders"]]
    degree = [0] * n
    for w in d["wires"]:
        degree[w["a"]] += 1
        degree[w["b"]] += 1
    text = json.dumps(d)
    return [math.log1p(x) for x in (n, m, sum(k % 2 for k in ks), sum(k in (2, 6) for k in ks),
                                    core.order_width(text, core.greedy_order(text)),
                                    sum(x * x for x in degree) / max(1, n))]


def table(ds: list[Json]) -> np.ndarray:
    """The judge's inputs, a row per version of one circuit: each feature
    less that of the first version, and again times the circuit's size."""
    x = np.array([features(d) for d in ds])
    y = x - x[0]
    return np.hstack([y, y * x[0, 0]])


@lru_cache(maxsize=4)
def _judge(path: str, stamp: float) -> tuple[float, ...]:
    f = json.loads(Path(path).read_text())
    if f.get("kind") != "zx-judge" or tuple(f["features"]) != FEATURES:
        raise ValueError(f"{path} is not a judge for these features; retrain it (weave-zx-model)")
    return tuple(f["weights"])


def judge(path: str | None = None) -> np.ndarray | None:
    path = models.default(models.ZX, path)
    return np.array(_judge(path, Path(path).stat().st_mtime)) if path else None


def pick(ds: list[Json], weights: np.ndarray | None) -> int:
    """The version to pack."""
    if weights is None:
        return min(range(len(ds)), key=lambda i: (len(ds[i]["spiders"]) + len(ds[i]["wires"]), i))
    y = table(ds) @ weights
    return int(np.argmin(y))
