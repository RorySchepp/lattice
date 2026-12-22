"""How a circuit's ZX diagram is simplified at the ``auto`` level.

1. **Merge phases** in the circuit (``merge_phases``): fewer T.
2. **Remove Clifford spiders** (``rewrite``): local complementations and
   pivots, the one that adds the fewest wires first, as long as one adds no
   more than a limit. The limit is the setting (``SETTINGS``): a low one
   keeps wires few, a high one removes more spiders.

One setting is picked before anything is rewritten, by the network
(``zx_net``) or else ``DEFAULT``, and only that one is computed."""

from __future__ import annotations

import heapq
from fractions import Fraction
from typing import Any

import pyzx as zx
from pyzx.utils import EdgeType, VertexType

SETTINGS = (None, -1, 0, 2, 5, 10, 10**9)
"""How many wires removing a spider may add; ``None``: remove none."""
DEFAULT = SETTINGS.index(0)


def describe(setting: int) -> str:
    limit = SETTINGS[setting]
    if limit is None:
        return "Clifford spiders kept"
    if limit == SETTINGS[-1]:
        return "all Clifford spiders removed"
    return "Clifford spiders removed where that " + (
        "saves wires" if limit < 0 else "adds no wires" if limit == 0 else f"adds up to {limit} wires")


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


class Links:
    """The neighbours and phases of a graph-like diagram, and what removing
    a spider would do."""

    def __init__(self, g: Any):
        self.ends = set(g.inputs()) | set(g.outputs())
        self.adj = {v: set(g.neighbors(v)) for v in g.vertices()}
        self.k = {v: int(Fraction(g.phase(v)) * 4) % 8 for v in self.adj if v not in self.ends}

    def sides(self, u: int, v: int) -> tuple[set, set, set]:
        a, b = self.adj[u] - {v}, self.adj[v] - {u}
        return a - b, b - a, a & b

    def options(self, v: int) -> list[tuple]:
        """The removals ``v`` takes part in: alone (a local complementation,
        phase +-pi/2) or with a neighbour (a pivot, both 0 or pi)."""
        adj, k, ends = self.adj, self.k, self.ends
        if v not in k or adj[v] & ends:
            return []
        if k[v] % 4 == 2:
            return [(v,)]
        if k[v] % 4 == 0:
            return [(min(u, v), max(u, v)) for u in adj[v] if k[u] % 4 == 0 and not adj[u] & ends]
        return []

    def cost(self, x: tuple) -> int:
        """The wires removal ``x`` adds."""
        adj = self.adj
        if len(x) == 1:
            near = adj[x[0]]
            n, inside = len(near), sum(len(adj[a] & near) for a in near) // 2
            return n * (n - 1) // 2 - 2 * inside - n
        a, b, c = self.sides(*x)
        have = sum(len(adj[y] & b) for y in a) + sum(len(adj[y] & a) + len(adj[y] & b) for y in c)
        return (len(a) * len(b) + len(a) * len(c) + len(b) * len(c) - 2 * have
                - len(adj[x[0]]) - len(adj[x[1]]) + 1)


def rewrite(g: Any, limit: int, growth: float = 2.0) -> Any:
    """A copy of the graph-like ``g`` with interior Clifford spiders removed
    while a removal adds at most ``limit`` wires, the cheapest first. It
    stops before the wires pass ``growth`` times those of ``g``."""
    s = Links(g)
    adj, k, ends, cost = s.adj, s.k, s.ends, s.cost
    seen = dict.fromkeys(k, 0)  # rises when a spider changes
    wires = g.num_edges()
    most = growth * wires + 50

    heap: list[tuple[int, tuple, tuple]] = []

    def offer(x: tuple) -> None:
        if (c := cost(x)) <= limit:
            heapq.heappush(heap, (c, x, tuple(seen[v] for v in x)))

    def look(v: int) -> None:
        for x in s.options(v):
            offer(x)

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
        if wires + now > most:
            break
        wires += now
        if len(x) == 1:
            near = sorted(adj[x[0]])
            for i, a in enumerate(near):
                k[a] = (k[a] - k[x[0]]) % 8
                for b in near[i + 1:]:
                    toggle(a, b)
        else:
            u, v = x
            a, b, c3 = s.sides(u, v)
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


def start(circuit: zx.Circuit) -> Any:
    """The diagram every setting starts from, which the network reads."""
    from .frontend import simplify

    return simplify(merge_phases(circuit), "fusion")


def apply(g: Any, setting: int) -> Any:
    from .frontend import _graph_like

    if SETTINGS[setting] is None:
        return g
    h = rewrite(g, SETTINGS[setting])
    _graph_like(h)
    return h
