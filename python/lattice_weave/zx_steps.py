"""The volume as one ZX diagram per step, and the check that they compose
to the input diagram.

Step t's diagram D_t holds the blocks of layer t as ZX spiders (the
majority letter of the block's type), the pipes and wires inside the layer
as plain or Hadamard edges, the T and S states injected in step t as
one-legged Z spiders carrying the spider's phase (a T spider's on its T
state, an S spider's on its S state, a fix carries none; a phase of pi,
which needs no state, on the spider's first Z block), and the input boundaries
(step 1) or output boundaries (last step). A pipe between layer t and t+1
is cut: it becomes an "up" leg of D_t and a "down" leg of D_{t+1}, both
named by its tile.

``check_steps`` joins every up leg to the down leg of the same tile, then
proves the result equal to the input diagram, up to a global scalar:
PyZX's ``full_reduce`` of (steps composed) followed by (input)^dagger must
leave bare identity wires. When that reduction stops short, it compares the
reduced matrices if they are small enough. Before that it checks every
step on its own, so a fault is named by the first step it shows in.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Any

from .readers import Board, Diagram

Finding = dict[str, Any]


def step_diagrams(f: dict[str, Any]) -> list[dict[str, Any]]:
    """D_1 .. D_N. Nodes are keyed by cell (x, y, t), ("inj", i) or
    ("in"|"out", q); each has kind Z, X or B (boundary), an owner spider and
    a phase in units of pi. Edges are (a, b, hadamard). Legs are
    (tile, node) pairs, sorted by tile."""
    b, d = Board(f["board"]), Diagram(f["diagram"])
    n = int(f["steps"])
    orient = tuple(f.get("patches", "XZ"))
    steps = [{"step": t, "nodes": {}, "edges": [], "down": [], "up": []} for t in range(n + 2)]
    owner: dict[tuple, int] = {}
    kind: dict[tuple, str] = {}
    for v, sp in enumerate(f["spiders"]):
        ks = sp.get("kinds") or ["ZZX"] * len(sp["cells"])
        for c, k in zip(sp["cells"], ks):
            c = tuple(c)
            owner[c], kind[c] = v, k
            steps[c[2]]["nodes"][c] = {"kind": "Z" if k.count("Z") == 2 else "X", "owner": v, "phase": Fraction(0)}

    # A spider's phase sits on its T state, else its S state, else its first Z block.
    placed = set()
    for i, e in enumerate(f["injections"]):
        v, c = int(e["spider"]), tuple(e["cell"])
        ph = Fraction(0)
        if v not in placed and (e["kind"] == "T" or (e["kind"] == "S" and not d.needs_t(v))):
            ph, _ = Fraction(d.k[v], 4), placed.add(v)
        node = ("inj", i)
        steps[c[2]]["nodes"][node] = {"kind": "Z", "owner": v, "phase": ph, "inj": e["kind"]}
        steps[c[2]]["edges"].append((c, node, False))
    # A Pauli phase (pi) needs no state: it sits on the spider's first Z block.
    # A T or S phase with no state to carry it is lost, as on the hardware.
    for v, sp in enumerate(f["spiders"]):
        if v in placed or d.k[v] % 8 != 4 or not sp["cells"]:
            continue
        cells = [tuple(c) for c in sp["cells"]]
        c = next((c for c in cells if kind[c].count("Z") == 2), cells[0])
        steps[c[2]]["nodes"][c]["phase"] += Fraction(d.k[v], 4)

    def link(p, q, had):
        if p[2] == q[2]:
            steps[p[2]]["edges"].append((p, q, had))
        else:
            lo, hi = (p, q) if p[2] < q[2] else (q, p)
            tile = lo[1] * b.w + lo[0]
            steps[lo[2]]["up"].append((tile, lo))
            steps[hi[2]]["down"].append((tile, hi))

    for sp in f["spiders"]:
        for p, q in sp["pipes"]:
            link(tuple(p), tuple(q), False)
    for e in f["wires"]:
        link(tuple(e["a"]), tuple(e["b"]), bool(d.wires[int(e["wire"])][2]))
    for side, lst, tiles, t in (("in", d.inputs, b.inputs, 1), ("out", d.outputs, b.outputs, n)):
        for q, (s, hflag) in enumerate(lst):
            c = (tiles[q] % b.w, tiles[q] // b.w, t)
            k = kind.get(c, "XZX")
            steps[t]["nodes"][(side, q)] = {"kind": "B", "owner": s, "phase": Fraction(0)}
            steps[t]["edges"].append((c, (side, q), (k[0], k[1]) != orient))
    for s in steps:
        s["down"].sort()
        s["up"].sort()
    return steps[1:n + 1]


def _fuse(D: dict[str, Any]) -> dict[str, Any]:
    """One step with its lanes fused: blocks joined by plain edges in the
    step become one spider (two-legged X blocks are identities), so each
    node is a piece of one diagram spider. Returns pieces with their owners,
    phase, Hadamard edges between pieces and the legs of each piece."""
    up = {nd: nd for nd, x in D["nodes"].items() if x["kind"] != "B"}

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for a, c, had in D["edges"]:
        if not had and a in up and c in up:
            up[find(a)] = find(c)
    pieces: dict[Any, dict] = {}
    for nd in up:
        r = find(nd)
        p = pieces.setdefault(r, {"owners": set(), "phase": Fraction(0), "down": 0, "up": 0, "inj": []})
        x = D["nodes"][nd]
        p["owners"].add(x["owner"])
        p["phase"] += x["phase"]
        if "inj" in x:
            p["inj"].append(x["inj"])
    edges = []
    for a, c, had in D["edges"]:
        ra = find(a) if a in up else a
        rc = find(c) if c in up else c
        if had or ra not in pieces or rc not in pieces:
            edges.append((ra, rc, had))
    for side in ("down", "up"):
        for _, nd in D[side]:
            pieces[find(nd)][side] += 1
    return {"pieces": pieces, "edges": edges, "find": find}


def check_steps(f: dict[str, Any], tensor_limit: int = 12) -> tuple[list[Finding], str]:
    """Findings (rule "Steps"), and how equality was shown: "normal form"
    (reduced to identity wires), "matrix" (reduced matrices compared),
    "unproven" (neither applies; no finding) or "failed"."""
    out: list[Finding] = []

    def bad(msg: str, **at: Any) -> None:
        out.append({"rule": "Steps", "message": msg, "at": at})

    d = Diagram(f["diagram"])
    comp = list(range(d.n))

    def croot(x):
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x

    for a, c, had in d.wires:
        if not had:
            comp[croot(a)] = croot(c)
    steps = step_diagrams(f)

    # Each step on its own: no piece mixes spiders, and each Hadamard edge
    # between pieces is a Hadamard wire of the diagram realised in this step.
    want = defaultdict(lambda: defaultdict(int))
    for e in f["wires"]:
        a, c, had = d.wires[int(e["wire"])]
        if had:
            want[int(e["a"][2])][(min(croot(a), croot(c)), max(croot(a), croot(c)))] += 1
    for D in steps:
        t, F = D["step"], _fuse(D)
        mixed = next((p for p in F["pieces"].values() if len({croot(o) for o in p["owners"]}) > 1), None)
        if mixed:
            bad(f"step {t}: blocks of spiders {sorted(mixed['owners'])} fuse into one spider", step=t,
                spider=min(mixed["owners"]))
            return out, "failed"
        got = defaultdict(int)
        for a, c, had in F["edges"]:
            if had and a in F["pieces"] and c in F["pieces"]:
                oa = croot(next(iter(F["pieces"][a]["owners"])))
                oc = croot(next(iter(F["pieces"][c]["owners"])))
                got[(min(oa, oc), max(oa, oc))] += 1
        for key in set(got) | set(want[t]):
            if got[key] != want[t][key]:
                bad(f"step {t}: {got[key]} Hadamard edges between spiders {key[0]} and {key[1]}, "
                    f"the diagram realises {want[t][key]} here", step=t, spider=key[0])
                return out, "failed"
    for D, E in zip(steps, steps[1:]):
        if [tl for tl, _ in D["up"]] != [tl for tl, _ in E["down"]]:
            bad(f"steps {D['step']} and {E['step']}: the legs across the cut do not match", step=E["step"])
            return out, "failed"

    # All steps glued together, against the input diagram.
    import pyzx as zx
    from pyzx.utils import EdgeType, VertexType

    from .frontend import to_pyzx

    g = compose(steps, d)
    ref = to_pyzx(f["diagram"])
    m = g.copy()
    m.compose(ref.adjoint())
    zx.full_reduce(m)
    if _is_identity(m, VertexType, EdgeType):
        return out, "normal form"
    nq = len(d.inputs) + len(d.outputs)
    if nq <= tensor_limit:
        h = g.copy()
        zx.full_reduce(h)
        if zx.compare_tensors(h, ref, preserve_scalar=False):
            return out, "matrix"
        bad("the steps composed are not the input diagram (matrices differ)")
        return out, "failed"
    return out, "unproven"


def compose(steps: list[dict[str, Any]], d: Diagram):
    """Glue D_1 .. D_N into one PyZX graph: each up leg joins the down leg of
    the same tile in the next step by a plain edge."""
    import pyzx as zx
    from pyzx.utils import EdgeType, VertexType

    g = zx.Graph()
    vid: dict[tuple, int] = {}
    ins, outs = [None] * len(d.inputs), [None] * len(d.outputs)
    for D in steps:
        t = D["step"]
        for nd, x in D["nodes"].items():
            if x["kind"] == "B":
                side, q = nd
                v = g.add_vertex(VertexType.BOUNDARY, qubit=q, row=0 if side == "in" else len(steps) + 1)
                (ins if side == "in" else outs)[q] = v
            else:
                v = g.add_vertex(VertexType.Z if x["kind"] == "Z" else VertexType.X, qubit=0, row=t, phase=x["phase"])
            vid[(t, nd)] = v
        for a, c, had in D["edges"]:
            g.add_edge((vid[(t, a)], vid[(t, c)]), EdgeType.HADAMARD if had else EdgeType.SIMPLE)
    for D, E in zip(steps, steps[1:]):
        for (_, a), (_, c) in zip(D["up"], E["down"]):
            g.add_edge((vid[(D["step"], a)], vid[(E["step"], c)]), EdgeType.SIMPLE)
    g.set_inputs(tuple(ins))
    g.set_outputs(tuple(outs))
    return g


def _is_identity(g, VertexType, EdgeType) -> bool:
    ins, outs = g.inputs(), g.outputs()
    if len(ins) != len(outs) or g.num_vertices() != len(ins) + len(outs):
        return False
    for i, o in zip(ins, outs):
        if not g.connected(i, o) or g.edge_type(g.edge(i, o)) != EdgeType.SIMPLE:
            return False
    return True
