"""M0 front end: circuit -> graph-like ZX diagram with XY-plane gflow.

The output is a plain JSON diagram (see docs/formats.md) that the compiled
core, the checker and the visualizer read. Spider ids are assigned in the
fallback's flow order, so ``order == [0, 1, ..., n-1]``.

Three simplification levels (spec, Section "Circuit and front end"):

* ``auto``     phases merged, and Clifford spiders removed as far as a
  network picks for the circuit (``zx_rewrite``, ``zx_net``).
* ``fusion``   graph-like form, same-colour fusion only.
* ``clifford`` additionally local complementation and pivoting on interior
  Clifford spiders. If the result has no XY-plane gflow, the front end falls
  back to ``fusion`` and records why.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pyzx as zx
from pyzx.utils import EdgeType, VertexType

FORMAT = "lattice-diagram"
VERSION = 1
LEVELS = ("auto", "fusion", "clifford")


class FrontendError(Exception):
    """The circuit cannot be turned into a diagram this compiler supports."""


# ---------------------------------------------------------------- circuits


def load_circuit(path: str | Path) -> zx.Circuit:
    """Load a circuit file (OpenQASM 2, .qc or .qsim) with PyZX."""
    return zx.Circuit.load(str(path))


def circuit_from_qasm(text: str) -> zx.Circuit:
    return zx.Circuit.from_qasm(text)


def random_clifford_t(qubits: int, depth: int, seed: int) -> zx.Circuit:
    """A random Clifford+T circuit (CNOT, H and pi/4 phase gates), seeded."""
    import random

    state = random.getstate()
    random.seed(seed)
    try:
        return zx.generate.CNOT_HAD_PHASE_circuit(qubits=qubits, depth=depth, clifford=False)
    finally:
        random.setstate(state)


# ---------------------------------------------------------------- simplification


def _graph_like(g: zx.Graph) -> None:
    zx.simplify.to_graph_like(g)
    # Scalars only: Z spiders with no edges carry no wires.
    for v in list(g.vertices()):
        if g.type(v) == VertexType.Z and g.vertex_degree(v) == 0:
            g.remove_vertex(v)


def simplify(circuit: zx.Circuit, level: str) -> zx.Graph:
    if level not in LEVELS[1:]:
        raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
    g = circuit.to_graph()
    _graph_like(g)
    if level == "clifford":
        zx.simplify.interior_clifford_simp(g)
        _graph_like(g)
    return g


def _fix_qubits(g: zx.Graph) -> zx.Graph:
    """A copy of ``g`` with each qubit's boundary moved past phase-0 spiders
    that only pass it on (a boundary and one other wire): such a spider is a
    plain wire, so it goes and the boundary joins the next spider, with a
    Hadamard where exactly one of the two edges had one. A qubit line that
    only passes through ends as one spider holding both its input and its
    output, so the board can give the qubit one fixed tile. A boundary never
    moves onto a spider that already holds a boundary of its kind, or onto
    another boundary."""
    g = g.copy()
    ins, outs = set(g.inputs()), set(g.outputs())
    changed = True
    while changed:
        changed = False
        for b in list(ins | outs):
            (z,) = g.neighbors(b)
            if g.type(z) != VertexType.Z or g.phase(z) != 0 or g.vertex_degree(z) != 2:
                continue
            (w,) = [n for n in g.neighbors(z) if n != b]
            if g.type(w) != VertexType.Z:
                continue
            kind = ins if b in ins else outs
            if any(n in kind for n in g.neighbors(w)):
                continue
            had = (g.edge_type(g.edge(b, z)) == EdgeType.HADAMARD) != (g.edge_type(g.edge(z, w)) == EdgeType.HADAMARD)
            g.remove_vertex(z)
            g.add_edge((b, w), EdgeType.HADAMARD if had else EdgeType.SIMPLE)
            changed = True
    # A fixed qubit's patch stays on one tile, so it cannot turn: where its
    # input and output differ by a Hadamard, give the output its own spider
    # again (a phase-0 spider between them, joined by a Hadamard wire).
    for i, o in zip(g.inputs(), g.outputs()):
        (wi,), (wo,) = g.neighbors(i), g.neighbors(o)
        if wi != wo:
            continue
        hi = g.edge_type(g.edge(i, wi)) == EdgeType.HADAMARD
        ho = g.edge_type(g.edge(o, wo)) == EdgeType.HADAMARD
        if hi != ho:
            z = g.add_vertex(VertexType.Z, qubit=g.qubit(o), row=g.row(o) - 1)
            g.remove_edge(g.edge(o, wo))
            g.add_edge((wo, z), EdgeType.HADAMARD)
            g.add_edge((z, o), EdgeType.SIMPLE if ho else EdgeType.HADAMARD)
    return g


def _gflow(g: zx.Graph) -> tuple[dict, dict] | None:
    res = zx.gflow.gflow(g)
    if res is None:
        return None
    layers, corr = res
    return layers, corr


# ---------------------------------------------------------------- extraction


def _phase_k(phase: Any) -> int:
    p = Fraction(phase) * 4
    if p.denominator != 1:
        raise FrontendError(f"phase {phase}*pi is not a multiple of pi/4; only Clifford+T is supported")
    return int(p) % 8


def _odd(adj: list[set[int]], subset: set[int]) -> set[int]:
    count: dict[int, int] = {}
    for u in subset:
        for n in adj[u]:
            count[n] = count.get(n, 0) + 1
    return {n for n, c in count.items() if c % 2 == 1}


def _boundary_wires(g: zx.Graph, boundaries) -> list[tuple[int, Any, bool]]:
    out = []
    for q, b in enumerate(boundaries):
        ns = list(g.neighbors(b))
        if len(ns) != 1 or g.type(ns[0]) != VertexType.Z:
            raise FrontendError(f"boundary {b} is not attached to exactly one Z spider")
        et = g.edge_type(g.edge(b, ns[0]))
        out.append((q, ns[0], et == EdgeType.HADAMARD))
    return out


def extract(g: zx.Graph, flow: tuple[dict, dict]) -> dict[str, Any]:
    """Turn a graph-like PyZX graph and its gflow into the diagram dict."""
    layers, corr = flow
    spiders = [v for v in g.vertices() if g.type(v) == VertexType.Z]
    other = [v for v in g.vertices() if g.type(v) not in (VertexType.Z, VertexType.BOUNDARY)]
    if other:
        raise FrontendError(f"diagram is not graph-like: non-Z vertices {other[:5]}")
    ins = _boundary_wires(g, g.inputs())
    outs = _boundary_wires(g, g.outputs())
    spider_set = set(spiders)

    # Constraint DAG of the gflow: v before every w in corr(v) u Odd(corr(v)), w != v.
    nbrs = {v: {n for n in g.neighbors(v) if n in spider_set} for v in spiders}
    succ: dict[Any, set] = {v: set() for v in spiders}
    for v, cs in corr.items():
        cs = set(cs)
        count: dict[Any, int] = {}
        for u in cs:
            for n in nbrs[u]:
                count[n] = count.get(n, 0) + 1
        odd = {n for n, c in count.items() if c % 2 == 1}
        succ[v] |= (cs | odd) - {v}
    indeg = {v: 0 for v in spiders}
    for v in spiders:
        for w in succ[v]:
            indeg[w] += 1
    heap = [(layers.get(v, 0), v) for v in spiders if indeg[v] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _, v = heapq.heappop(heap)
        order.append(v)
        for w in sorted(succ[v]):
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, (layers.get(w, 0), w))
    if len(order) != len(spiders):
        raise FrontendError("gflow constraints contain a cycle")

    idx = {v: i for i, v in enumerate(order)}
    wires = []
    for e in g.edges():
        a, b = g.edge_st(e)
        if a in spider_set and b in spider_set:
            if g.edge_type(e) != EdgeType.HADAMARD:
                raise FrontendError("plain edge between spiders: diagram is not graph-like")
            ia, ib = sorted((idx[a], idx[b]))
            wires.append((ia, ib))
    wires.sort()

    adj: list[set[int]] = [set() for _ in order]
    for a, b in wires:
        adj[a].add(b)
        adj[b].add(a)
    corr_i = [sorted(idx[w] for w in corr.get(v, ())) for v in order]
    odd_i = [sorted(_odd(adj, set(c))) for c in corr_i]

    diagram = {
        "format": FORMAT,
        "version": VERSION,
        "spiders": [{"id": i, "k": _phase_k(g.phase(v))} for i, v in enumerate(order)],
        "wires": [{"id": j, "a": a, "b": b, "hadamard": True} for j, (a, b) in enumerate(wires)],
        "inputs": [{"qubit": q, "spider": idx[v], "hadamard": h} for q, v, h in ins],
        "outputs": [{"qubit": q, "spider": idx[v], "hadamard": h} for q, v, h in outs],
        "order": list(range(len(order))),
        "corr": corr_i,
        "odd_corr": odd_i,
    }
    return diagram


def diagram_of(g: zx.Graph) -> dict[str, Any] | None:
    """The diagram dict of a graph-like graph; ``None`` without a gflow."""
    flow = _gflow(g)
    if flow is None:
        return None
    # Fixed qubits: keep the moved boundaries only if a gflow remains.
    fixed = _fix_qubits(g)
    fixed_flow = _gflow(fixed)
    return extract(g, flow) if fixed_flow is None else extract(fixed, fixed_flow)


def circuit_to_diagram(circuit: zx.Circuit, level: str = "fusion", name: str | None = None,
                       report: Any = None) -> dict[str, Any]:
    """Simplify, compute gflow, and return the verified diagram dict.
    ``report(step, detail)``, if given, is called as the ZX simplification
    (``"zx"``) and the flow (``"flow"``) finish."""
    used, fallback = level, None
    if level == "auto":
        from . import zx_net, zx_rewrite

        g = zx_rewrite.start(circuit)
        net = zx_net.load()
        setting = net.pick(g) if net else zx_rewrite.DEFAULT
        d = diagram_of(zx_rewrite.apply(g, setting))
        if d is None:
            raise FrontendError("no XY-plane gflow at auto level")
        d["rewrites"] = zx_rewrite.describe(setting)
        if report:
            report("zx", f"{d['rewrites']} ({'the network' if net else 'the default'})")
    else:
        g = simplify(circuit, level)
        if report:
            report("zx", f"{g.num_vertices()} vertices, {g.num_edges()} edges at {level} level")
        d = diagram_of(g)
        if d is None and level == "clifford":
            fallback = "no XY-plane gflow at clifford level; fell back to fusion"
            used = "fusion"
            d = diagram_of(simplify(circuit, "fusion"))
        if d is None:
            raise FrontendError(f"no XY-plane gflow at {used} level")
    if report:
        report("flow", "XY-plane gflow found" + (f" ({fallback})" if fallback else ""))
    d["level"] = used
    d["requested_level"] = level
    d["fallback"] = fallback
    d["source"] = {
        "name": name,
        "qubits": circuit.qubits,
        "gates": len(circuit.gates),
        "t_count": circuit.tcount(),
        "qasm": circuit.to_qasm(),
    }
    d["stats"] = stats(d)
    errors = verify(d)
    if errors:
        raise FrontendError("diagram failed verification: " + "; ".join(errors[:5]))
    return d


def stats(d: dict[str, Any]) -> dict[str, int]:
    ks = [s["k"] for s in d["spiders"]]
    return {
        "spiders": len(ks),
        "wires": len(d["wires"]),
        "t_spiders": sum(k % 2 for k in ks),
        "s_spiders": sum(k in (2, 6) for k in ks),
        "inputs": len(d["inputs"]),
        "outputs": len(d["outputs"]),
    }


# ---------------------------------------------------------------- verification
# Independent of PyZX: checks the file on its own terms.


def verify(d: dict[str, Any]) -> list[str]:
    """Check structure and XY-plane gflow of a diagram dict. Returns errors."""
    errs: list[str] = []
    if d.get("format") != FORMAT or d.get("version") != VERSION:
        return [f"not a {FORMAT} v{VERSION} file"]
    n = len(d["spiders"])
    if [s["id"] for s in d["spiders"]] != list(range(n)):
        errs.append("spider ids must be 0..n-1 in order")
    for s in d["spiders"]:
        if not (isinstance(s["k"], int) and 0 <= s["k"] < 8):
            errs.append(f"spider {s['id']}: k must be an integer in 0..7")
    order = d["order"]
    if sorted(order) != list(range(n)):
        errs.append("order is not a permutation of the spiders")
        return errs
    pos = {v: i for i, v in enumerate(order)}

    adj: list[set[int]] = [set() for _ in range(n)]
    seen = set()
    for j, w in enumerate(d["wires"]):
        a, b = w["a"], w["b"]
        if w["id"] != j:
            errs.append(f"wire ids must be 0..m-1 in order (wire {j})")
        if not (0 <= a < n and 0 <= b < n) or a == b:
            errs.append(f"wire {j}: bad endpoints {a},{b}")
            continue
        key = (min(a, b), max(a, b))
        if key in seen:
            errs.append(f"wire {j}: parallel wire {key}")
        seen.add(key)
        adj[a].add(b)
        adj[b].add(a)

    def boundary(name: str) -> set[int]:
        spiders = set()
        qubits = [e["qubit"] for e in d[name]]
        if qubits != list(range(len(qubits))):
            errs.append(f"{name}: qubits must be 0..q-1 in order")
        for e in d[name]:
            if not 0 <= e["spider"] < n:
                errs.append(f"{name}: qubit {e['qubit']} has a bad spider")
            spiders.add(e["spider"])
        return spiders

    in_sp = boundary("inputs")
    out_sp = boundary("outputs")
    for v in range(n):
        if not adj[v] and v not in in_sp and v not in out_sp:
            errs.append(f"spider {v} has no wires")

    corr, odd_corr = d["corr"], d["odd_corr"]
    if len(corr) != n or len(odd_corr) != n:
        errs.append("corr and odd_corr need one entry per spider")
        return errs
    for v in range(n):
        c = set(corr[v])
        if v in out_sp:
            if c:
                errs.append(f"output spider {v} must have an empty correction set")
            if odd_corr[v]:
                errs.append(f"output spider {v} must have an empty odd_corr")
            continue
        if not c:
            errs.append(f"spider {v}: empty correction set")
        if v in c:
            errs.append(f"spider {v}: v in corr(v)")
        if c & in_sp:
            errs.append(f"spider {v}: corr(v) contains input spiders {sorted(c & in_sp)}")
        odd = _odd(adj, c)
        if sorted(odd) != list(odd_corr[v]):
            errs.append(f"spider {v}: odd_corr does not match Odd(corr)")
        if v not in odd:
            errs.append(f"spider {v}: v not in Odd(corr(v))")
        for w in (c | odd) - {v}:
            if pos[w] <= pos[v]:
                errs.append(f"spider {v}: correction target {w} is not later in the order")
    return errs


# ---------------------------------------------------------------- back to PyZX


def to_pyzx(d: dict[str, Any]) -> zx.Graph:
    """Rebuild a PyZX graph from a diagram dict (for matrix comparison)."""
    g = zx.Graph()
    sp = [g.add_vertex(VertexType.Z, phase=Fraction(s["k"], 4)) for s in d["spiders"]]
    for w in d["wires"]:
        g.add_edge((sp[w["a"]], sp[w["b"]]), EdgeType.HADAMARD if w["hadamard"] else EdgeType.SIMPLE)
    ins, outs = [], []
    for e in d["inputs"]:
        b = g.add_vertex(VertexType.BOUNDARY, qubit=e["qubit"], row=0)
        g.add_edge((b, sp[e["spider"]]), EdgeType.HADAMARD if e["hadamard"] else EdgeType.SIMPLE)
        ins.append(b)
    for e in d["outputs"]:
        b = g.add_vertex(VertexType.BOUNDARY, qubit=e["qubit"], row=1)
        g.add_edge((b, sp[e["spider"]]), EdgeType.HADAMARD if e["hadamard"] else EdgeType.SIMPLE)
        outs.append(b)
    g.set_inputs(tuple(ins))
    g.set_outputs(tuple(outs))
    return g


def matches_circuit(d: dict[str, Any], circuit: zx.Circuit) -> bool:
    """Matrix comparison up to a global scalar (practical up to ~8 qubits).
    Both are scaled to length 1 first: PyZX's own ``compare_tensors`` has
    fixed cutoffs, and a diagram's matrix can be tiny."""
    a, b = (x.to_tensor().ravel() for x in (circuit, to_pyzx(d)))
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    turn = np.vdot(b, a)
    return bool(abs(turn) > 0.5 and np.allclose(a, b * turn / abs(turn), rtol=0, atol=1e-9))


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-frontend", description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("circuit", nargs="?", help="circuit file (OpenQASM 2, .qc, .qsim)")
    src.add_argument("--random", nargs=3, type=int, metavar=("QUBITS", "DEPTH", "SEED"),
                     help="random Clifford+T circuit instead of a file")
    ap.add_argument("--level", choices=LEVELS, default="auto")
    ap.add_argument("-o", "--output", help="diagram JSON file (default: stdout)")
    ap.add_argument("--check-matrix", action="store_true", help="compare matrices with the circuit (<= 8 qubits)")
    a = ap.parse_args(argv)

    if a.random:
        q, depth, seed = a.random
        c, name = random_clifford_t(q, depth, seed), f"random-{q}q-{depth}d-s{seed}"
    else:
        c, name = load_circuit(a.circuit), Path(a.circuit).stem
    try:
        d = circuit_to_diagram(c, a.level, name=name)
    except FrontendError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.check_matrix:
        if c.qubits > 8:
            print("error: --check-matrix supports at most 8 qubits", file=sys.stderr)
            return 1
        if not matches_circuit(d, c):
            print("error: diagram does not match the circuit's matrix", file=sys.stderr)
            return 1
    text = json.dumps(d, indent=1)
    if a.output:
        Path(a.output).write_text(text + "\n")
        st = d["stats"]
        msg = f"{name}: {st['spiders']} spiders, {st['wires']} wires, {st['t_spiders']} T, level {d['level']}"
        if d["fallback"]:
            msg += f" ({d['fallback']})"
        print(msg, file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
