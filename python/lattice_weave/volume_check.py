"""Checker for the spider-placement compiler's schedule files
(``lattice-schedule`` version 5), on the volume they hold.

A schedule file gives, per spider, the spacetime cells it owns and
the pipes between them, one Hadamard pipe per diagram wire, and the T/S
injections. This checker shares no code with the compiler; it reuses only
the board and diagram readers (readers.py). It checks:

- Structure: cells inside the volume, on live tiles, never on a tile
  giving a state in that step (a T port tile is otherwise a lane), each
  owned once; pipes join face-adjacent cells of one spider; every spider is
  one connected region.
- Wires: exactly one pipe per diagram wire (Hadamard or plain, as the wire
  is), between spatially adjacent cells (same step) of its two spiders.
- Phases: a T spider has one T injection and one fix
  in a later step; an S spider has one S injection; others have none.
  Injection cells are the spider's own and touch the tile the state comes
  from (``from``): the T port's tile, or for an S state (and a fix's) a lane
  cell that holds only that state in its step, one state per cell.
  T factories (one state, full `period` steps after it was last taken)
  and one S state per source per step.
- Boundaries: an input spider owns its input tile at step 1, an output
  spider its output tile at the last step.
- Flow: a T is injected after every R10 predecessor's region has ended; a
  non-output spider ends no earlier than its R13 predecessors.
- Cost: the volume is (W * H + 15 * T factories) * N; in a version 4 file,
  W * H * N.

- Blocks (the block rules of lattice-surgery block diagrams): every cell
  has a type, three basis letters (X or Z) for its boundaries normal to x,
  y and t, not all equal. No link (pipe, Hadamard pipe, injection, input or
  output) leaves a cell along its odd axis (the axis whose letter differs),
  so no cell has links on all three axes. A plain pipe joins cells whose
  letters agree on the two axes across the pipe; a Hadamard pipe joins cells
  whose letters there are swapped. Qubit patches at inputs and outputs have
  the (x, y) boundary letters the file's optional ``patches`` field gives
  ("XZ", the default, or "ZX"): an input or output link is plain if
  the cell's (x, y) letters are those, Hadamard if they are swapped.
- Meaning: the volume read as a ZX diagram (each cell a spider of its
  majority letter, pipes as plain or Hadamard edges, injections as phase
  states on plain edges, inputs and outputs as boundary edges), reduced by
  removing two-legged blocks of the other colour and fusing plain-connected
  Z blocks, is the input diagram with its plain wires fused: one Z spider
  per group of diagram spiders joined by plain wires, made of exactly their
  blocks and phases, one Hadamard edge per Hadamard wire and no other, and
  the right boundary edges.

A file without block types gets a finding, and the checker reports whether
any valid assignment of types exists and where it fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from typing import Any

# Faces: (axis, direction); axes 0 = x, 1 = y, 2 = t.
PERP = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


def _third(a: int, b: int) -> int:
    return 3 - a - b


def _turn(a1: int, a2: int) -> int:
    """Parity between the frames of two links of a two-legged cell."""
    if a1 == a2:
        return 0
    n = _third(a1, a2)
    return PERP[a1].index(n) ^ PERP[a2].index(n)

from .readers import Board, Diagram

Finding = dict[str, Any]


def check_volume(f: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []

    def bad(rule: str, msg: str, **at: Any) -> None:
        if len(out) < 200:
            out.append({"rule": rule, "message": msg, "at": at})

    if f.get("format") != "lattice-schedule" or f.get("version") not in (4, 5):
        bad("Format", "not a lattice-schedule version 5 (or 4) file")
        return out
    b = Board(f["board"])
    d = Diagram(f["diagram"])
    n_steps = int(f["steps"])
    fac = len(b.t_ports) if f["version"] >= 5 else 0
    if b.free_t:
        fac = 0
    if int(f["volume"]) != (b.w * b.h + 15 * fac) * n_steps:
        bad("Cost", f"volume {f['volume']} is not ({b.w}*{b.h} + 15*{fac})*{n_steps}")
    spiders = f["spiders"]
    if len(spiders) != d.n:
        bad("Format", f"{len(spiders)} spiders listed, the diagram has {d.n}")
        return out
    # A T port tile is a lane, except in a step its state is taken; an S
    # state's lane cell holds only the state in its step.
    giving = set()
    for e in f["injections"]:
        try:
            giving.add((b.idx(e["from"]), int(e["cell"][2])))
        except (KeyError, ValueError, TypeError, IndexError):
            pass
    owner: dict[tuple[int, int, int], int] = {}
    for v, sp in enumerate(spiders):
        cells = [tuple(c) for c in sp["cells"]]
        if not cells:
            bad("Structure", f"spider {v} owns no cell", spider=v)
            continue
        for c in cells:
            x, y, t = c
            if not (0 <= x < b.w and 0 <= y < b.h and 1 <= t <= n_steps):
                bad("Structure", f"cell {c} of spider {v} is outside the volume", spider=v)
                continue
            i = y * b.w + x
            if b.tiles[i] not in "S.":
                bad("Structure", f"cell {c} of spider {v} is on a dead tile", spider=v)
            if (i, t) in giving:
                bad("Structure", f"cell {c} of spider {v} is on a tile giving a T or S state in that step", spider=v)
            if c in owner:
                bad("Structure", f"cell {c} is owned by spiders {owner[c]} and {v}", spider=v)
            owner[c] = v
        # Pipes and connectivity.
        cs = set(cells)
        adj: dict[tuple, list[tuple]] = defaultdict(list)
        for p, q in sp["pipes"]:
            p, q = tuple(p), tuple(q)
            if p not in cs or q not in cs:
                bad("Structure", f"pipe {p}-{q} of spider {v} leaves its region", spider=v)
                continue
            if sum(abs(a - c) for a, c in zip(p, q)) != 1:
                bad("Structure", f"pipe {p}-{q} of spider {v} joins cells that do not touch", spider=v)
                continue
            adj[p].append(q)
            adj[q].append(p)
        seen = {cells[0]}
        stack = [cells[0]]
        while stack:
            c = stack.pop()
            for nb in adj[c]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) != len(cs):
            bad("Structure", f"spider {v} is not one connected region ({len(cs) - len(seen)} cells cut off)", spider=v)

    end = [max((c[2] for c in sp["cells"]), default=0) for sp in spiders]

    # Wires: one Hadamard pipe each.
    count = [0] * len(d.wires)
    for e in f["wires"]:
        wi = int(e["wire"])
        if not 0 <= wi < len(d.wires):
            bad("Wires", f"unknown wire {wi}")
            continue
        count[wi] += 1
        a, bb, _ = d.wires[wi]
        ca, cb = tuple(e["a"]), tuple(e["b"])
        if owner.get(ca) != a or owner.get(cb) != bb:
            bad("Wires", f"wire {wi} ({a}-{bb}) joins cells of {owner.get(ca)} and {owner.get(cb)}", spider=a)
        if ca[2] != cb[2] or abs(ca[0] - cb[0]) + abs(ca[1] - cb[1]) != 1:
            bad("Wires", f"wire {wi}: its pipe {ca}-{cb} is not between spatial neighbours", spider=a)
    for wi, k in enumerate(count):
        if k != 1:
            bad("Wires", f"wire {wi} has {k} pipes (needs exactly 1)", spider=d.wires[wi][0])

    # Injections.
    inj: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    port_takes: dict[tuple[int, int], int] = defaultdict(int)
    done: dict[int, int | None] = {}  # free T states: when the patch off the board is done
    state_takes: dict[tuple[int, int], int] = defaultdict(int)
    for e in f["injections"]:
        v, kind, c = int(e["spider"]), e["kind"], tuple(e["cell"])
        if owner.get(c) != v:
            bad("Phases", f"{kind} injection of spider {v} at {c}, a cell it does not own", spider=v)
        try:
            tile = b.idx(e["from"])
        except (KeyError, ValueError, TypeError, IndexError):
            bad("Phases", f"{kind} injection of spider {v} at {c} has no tile it comes from", spider=v)
            continue
        if kind == "T":
            src = int(e.get("source", -1))
            if not 0 <= src < len(b.t_ports) or b.t_ports[src][0] != tile:
                bad("Phases", f"T injection of spider {v} at {c}: unknown T port {src}, or not its tile", spider=v)
                continue
            port_takes[(src, c[2])] += 1
            done[v] = e.get("done")
        else:
            if b.tiles[tile] != ".":
                bad("Phases", f"{kind} state of spider {v} at {c} is made on a tile that is not a lane", spider=v)
            state_takes[(tile, c[2])] += 1
        tx, ty = tile % b.w, tile // b.w
        if abs(tx - c[0]) + abs(ty - c[1]) != 1:
            bad("Phases", f"{kind} injection of spider {v} at {c} does not touch the tile it comes from ({tx}, {ty})", spider=v)
        inj[v][kind].append(c[2])
    for v in range(d.n):
        got = inj.get(v, {})
        want = {"T": 1 if d.needs_t(v) else 0, "S": 1 if d.needs_s(v) else 0,
                "fix": 1 if d.needs_t(v) and not b.free_t else 0}
        for kind, k in want.items():
            if len(got.get(kind, [])) != k:
                bad("Phases", f"spider {v} (k={d.k[v]}) has {len(got.get(kind, []))} {kind} injections, needs {k}", spider=v)
        if d.needs_t(v) and got.get("T") and got.get("fix"):
            if got["fix"][0] <= got["T"][0]:
                bad("Phases", f"spider {v}: fix at step {got['fix'][0]} is not after its T at step {got['T'][0]}", spider=v)
        if got.get("T"):
            tt = got["T"][0]
            if b.free_t and not (done.get(v) and tt <= done[v] <= end[v]):
                bad("Phases", f"spider {v}: its patch off the board joins in step {tt} and is done in step {done.get(v)}, "
                    f"not within the spider's steps (to {end[v]})", spider=v)
            for s in d.r10[v]:
                if end[s] >= tt:
                    bad("Flow", f"spider {v}: T at step {tt}, but R10 predecessor {s} ends at step {end[s]}", spider=v)
    for (tile, step), k in state_takes.items():
        if k > 1:
            bad("Phases", f"{k} S states made on tile {b.xy(tile)} in step {step}")
    for pi, (_, period) in enumerate(b.t_ports):
        full, timer = False, period
        for step in range(1, n_steps + 1):
            k = port_takes.get((pi, step), 0)
            if k > int(full):
                bad("Phases", f"T port {pi} gives {k} T states in step {step} with {int(full)} ready")
            if k:
                full, timer = False, period
            if not full:
                timer -= 1
                if timer == 0:
                    full = True

    # Boundaries.
    for q, (s, _) in enumerate(d.inputs):
        i = b.inputs[q]
        if owner.get((i % b.w, i // b.w, 1)) != s:
            bad("Boundary", f"input {q}: spider {s} does not own its input tile at step 1", spider=s)
    for q, (s, _) in enumerate(d.outputs):
        i = b.outputs[q]
        if owner.get((i % b.w, i // b.w, n_steps)) != s:
            bad("Boundary", f"output {q}: spider {s} does not own its output tile at step {n_steps}", spider=s)
        if b.tiles[i] != "S":
            bad("Boundary", f"output {q} is on {b.xy(i)}, not a slot", spider=s)

    # R13: a non-output spider ends no earlier than its predecessors.
    for v in range(d.n):
        for s in d.r13[v]:
            if end[v] < end[s]:
                bad("Flow", f"spider {v} ends at step {end[v]}, before its R13 predecessor {s} (step {end[s]})", spider=v)

    if not out:
        _check_blocks(f, b, d, n_steps, owner, bad)
    return out


def _legs(f, b, d, n_steps, owner, bad):
    """Every cell's links: face -> (kind, other cell or None)."""
    legs: dict[tuple, dict] = defaultdict(dict)

    def add(c, face, what):
        if face in legs[c]:
            bad("Blocks", f"cell {c} has two links on face {face}", spider=owner.get(c))
        legs[c][face] = what

    def face(c, nb):
        a = next(i for i in range(3) if c[i] != nb[i])
        return (a, nb[a] - c[a])

    for sp in f["spiders"]:
        for p, q in sp["pipes"]:
            p, q = tuple(p), tuple(q)
            add(p, face(p, q), ("plain", q))
            add(q, face(q, p), ("plain", p))
    for e in f["wires"]:
        ca, cb = tuple(e["a"]), tuple(e["b"])
        what = "h" if d.wires[int(e["wire"])][2] else "wire"
        add(ca, face(ca, cb), (what, cb))
        add(cb, face(cb, ca), (what, ca))
    for e in f["injections"]:
        c = tuple(e["cell"])
        tile = b.idx(e["from"])
        add(c, face(c, (tile % b.w, tile // b.w, c[2])), ("inj", e))
    orient = tuple(f.get("patches", "XZ"))
    if orient not in (("X", "Z"), ("Z", "X")):
        bad("Format", f"patches is {f.get('patches')!r}, not XZ or ZX")
        orient = ("X", "Z")
    for q, (s, hflag) in enumerate(d.inputs):
        i = b.inputs[q]
        add((i % b.w, i // b.w, 1), (2, -1), ("in", (q, hflag, orient)))
    for q, (s, hflag) in enumerate(d.outputs):
        i = b.outputs[q]
        add((i % b.w, i // b.w, n_steps), (2, 1), ("out", (q, hflag, orient)))
    return legs


def _check_blocks(f, b, d, n_steps, owner, bad) -> None:
    legs = _legs(f, b, d, n_steps, owner, bad)
    for c, ls in legs.items():
        axes = {a for a, _ in ls}
        if len(axes) == 3:
            bad("Blocks", f"cell {c} of spider {owner.get(c)} has links on all three axes", spider=owner.get(c))
    kinds: dict[tuple, str] = {}
    have = all("kinds" in sp for sp in f["spiders"])
    if not have:
        bad("Blocks", "the file gives no block types")
        _solve_report(legs, owner, bad)
        return
    for v, sp in enumerate(f["spiders"]):
        if len(sp["kinds"]) != len(sp["cells"]):
            bad("Blocks", f"spider {v}: {len(sp['kinds'])} block types for {len(sp['cells'])} cells", spider=v)
            return
        for c, k in zip(sp["cells"], sp["kinds"]):
            kinds[tuple(c)] = k
    for c, k in kinds.items():
        v = owner.get(c)
        if len(k) != 3 or set(k) - {"X", "Z"} or len(set(k)) == 1:
            bad("Blocks", f"cell {c} of spider {v} has an invalid type {k!r}", spider=v)
            return
    for c, ls in legs.items():
        k = kinds[c]
        odd = next(i for i in range(3) if k.count(k[i]) == 1)
        for (a, _), (what, other) in ls.items():
            if a == odd:
                bad("Blocks", f"cell {c} ({k}) of spider {owner.get(c)} has a link along its odd axis {'xyt'[a]}", spider=owner.get(c))
            p, q = PERP[a]
            if what in ("plain", "wire", "h") and other in kinds:
                ko = kinds[other]
                same = (k[p], k[q]) == (ko[p], ko[q])
                swap = k[p] != ko[p] and k[q] != ko[q]
                if what != "h" and not same:
                    bad("Blocks", f"pipe {c}-{other}: types {k} and {ko} do not match across it", spider=owner.get(c))
                if what == "h" and not swap:
                    bad("Blocks", f"Hadamard pipe {c}-{other}: types {k} and {ko} are not swapped across it", spider=owner.get(c))
    _check_meaning(f, d, legs, kinds, owner, bad)


def _solve_report(legs, owner, bad) -> None:
    """Without types: is there any valid assignment? Frame parity per link,
    solved with a parity union-find; reports where it fails."""
    parent: dict = {}
    par: dict = {}

    def find(x):
        if x not in parent:
            parent[x], par[x] = x, 0
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        root, acc = x, 0
        for y in reversed(path):
            acc ^= par[y]
            par[y], parent[y] = acc, root
        return root

    def parity(x):
        find(x)
        return par[x] if parent[x] != x else 0

    conflicts = []

    def unite(x, y, rel, where):
        rx, ry = find(x), find(y)
        px, py = parity(x), parity(y)
        if rx == ry:
            if px ^ py != rel:
                conflicts.append(where)
            return
        parent[rx], par[rx] = ry, px ^ py ^ rel

    ZERO = ("zero",)
    for c, ls in legs.items():
        faces = list(ls)
        axes = sorted({a for a, _ in faces})
        if len(axes) == 3:
            continue
        for fc in faces:
            what, other = ls[fc]
            if what in ("plain", "wire", "h"):
                of = (fc[0], -fc[1])
                unite((c, fc), (other, of), 1 if what == "h" else 0, c)
            elif what in ("in", "out"):
                unite((c, fc), ZERO, int(other[1]) ^ int(other[2] == ("Z", "X")), c)
        if len(faces) >= 3:
            n = _third(*axes)
            for fc in faces:
                unite((c, fc), ZERO, PERP[fc[0]].index(n), c)
        elif len(faces) == 2:
            f1, f2 = faces
            unite((c, f1), (c, f2), _turn(f1[0], f2[0]), c)
    if conflicts:
        spiders = sorted({owner.get(c) for c in conflicts if owner.get(c) is not None})
        bad("Blocks", f"no valid block types exist: {len(conflicts)} orientation conflicts "
            f"(spiders {spiders[:12]}{'...' if len(spiders) > 12 else ''}), e.g. at cell {conflicts[0]}",
            spider=owner.get(conflicts[0]))


def _check_meaning(f, d, legs, kinds, owner, bad) -> None:
    """Read the volume as a ZX diagram, reduce it, compare with the input
    (its spiders joined by plain wires fused into one)."""
    comp = list(range(d.n))

    def croot(x):
        while comp[x] != x:
            comp[x] = comp[comp[x]]
            x = comp[x]
        return x

    for a, b2, had in d.wires:
        if not had:
            comp[croot(a)] = croot(b2)
    cof = [croot(v) for v in range(d.n)]

    def name(r):
        members = [v for v in range(d.n) if cof[v] == r]
        return f"spider {r}" if len(members) == 1 else f"spiders {members} (joined by plain wires)"

    color = {c: ("Z" if k.count("Z") == 2 else "X") for c, k in kinds.items()}
    nodes: dict[Any, dict] = {}
    edges: list[list] = []
    adj: dict[Any, set] = defaultdict(set)

    def edge(a, b, t):
        edges.append([a, b, t, True])
        adj[a].add(len(edges) - 1)
        adj[b].add(len(edges) - 1)

    for c in kinds:
        nodes[c] = {"color": color[c], "owner": owner.get(c)}
    for c, ls in legs.items():
        for fc, (what, other) in ls.items():
            if what in ("plain", "wire") and c < other:
                edge(c, other, 0)
            elif what == "h" and c < other:
                edge(c, other, 1)
            elif what == "inj":
                node = ("inj", other["spider"], other["kind"], c)
                nodes[node] = {"color": "Z", "owner": None, "inj": other}
                edge(c, node, 0)
            elif what in ("in", "out"):
                q, hflag, orient = other
                k = kinds[c]
                ht = 0 if (k[0], k[1]) == orient else 1
                node = (what, q)
                nodes[node] = {"color": "B", "owner": None, "boundary": (what, q)}
                edge(c, node, ht)
    # Remove two-legged blocks of the other colour (identities).
    work = [n for n in nodes if nodes[n]["color"] == "X"]
    removed = set()
    while work:
        n = work.pop()
        es = [e for e in adj[n] if edges[e][3]]
        if len(es) != 2 or any(edges[e][0] == edges[e][1] for e in es):
            continue
        ends, t = [], 0
        for e in es:
            a, b2, et, _ = edges[e]
            ends.append(b2 if a == n else a)
            t ^= et
            edges[e][3] = False
            adj[a].discard(e)
            adj[b2].discard(e)
        removed.add(n)
        edge(ends[0], ends[1], t)
    for n, nd in nodes.items():
        if nd["color"] == "X" and n not in removed:
            k = len([e for e in adj[n] if edges[e][3]])
            bad("Meaning", f"cell {n} of spider {nd['owner']} is an X-type block with {k} links (not an identity)", spider=nd["owner"])
            return
    # Fuse Z blocks along plain edges.
    up = {n: n for n in nodes if nodes[n]["color"] == "Z" and n not in removed}

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for a, b2, t, alive in edges:
        if alive and t == 0 and a in up and b2 in up:
            up[find(a)] = find(b2)
    groups: dict[Any, dict] = defaultdict(lambda: {"owners": set(), "inj": []})
    for n in up:
        g = groups[find(n)]
        if nodes[n]["owner"] is not None:
            g["owners"].add(cof[nodes[n]["owner"]])
        if "inj" in nodes[n]:
            g["inj"].append(nodes[n]["inj"]["spider"])
    of = {}
    for r, g in groups.items():
        if len(g["owners"]) != 1:
            bad("Meaning", f"blocks of {', '.join(name(o) for o in sorted(g['owners']))} fuse into one spider")
            return
        (v,) = g["owners"]
        if v in of:
            bad("Meaning", f"{name(v)} falls apart into two spiders", spider=v)
            return
        of[v] = r
        for s in g["inj"]:
            if cof[s] != v:
                bad("Meaning", f"an injection for spider {s} fuses into {name(v)}", spider=v)
    for v in sorted(set(cof)):
        if v not in of:
            bad("Meaning", f"{name(v)} has no Z-type block left (it reduces to a wire)", spider=v)
            return
    gid = {r: v for v, r in of.items()}
    wires = defaultdict(int)
    bounds = {}
    for a, b2, t, alive in edges:
        if not alive:
            continue
        ga = gid.get(find(a)) if a in up else None
        gb = gid.get(find(b2)) if b2 in up else None
        if a in up and b2 in up:
            if t == 0:
                continue
            wires[(min(ga, gb), max(ga, gb))] += 1
        else:
            bnode, g = (a, gb) if a not in up else (b2, ga)
            if bnode in nodes and "boundary" in nodes[bnode]:
                bounds[nodes[bnode]["boundary"]] = (g, t)
    want = defaultdict(int)
    for a, b2, had in d.wires:
        if had:
            a, b2 = cof[a], cof[b2]
            want[(min(a, b2), max(a, b2))] += 1
    for key in set(want) | set(wires):
        if want[key] != wires[key]:
            what = f"{name(key[0])} has {wires[key]} Hadamard self-loops" if key[0] == key[1] else \
                f"{name(key[0])} and {name(key[1])}: {wires[key]} Hadamard edges"
            bad("Meaning", f"{what}, the diagram has {want[key]}", spider=key[0])
    for side, lst in (("in", d.inputs), ("out", d.outputs)):
        for q, (s, hflag) in enumerate(lst):
            got = bounds.get((side, q))
            if got is None or got[0] != cof[s] or got[1] != int(hflag):
                bad("Meaning", f"{side}put {q}: reaches spider {got and got[0]} by a {'Hadamard' if got and got[1] else 'plain'} edge; "
                    f"the diagram has spider {s}, {'Hadamard' if hflag else 'plain'}", spider=s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-check", description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    failed = 0
    for path in a.files:
        with open(path) as fh:
            f = json.load(fh)
        found = check_volume(f)
        failed += bool(found)
        if a.json:
            print(json.dumps({"file": path, "findings": found}))
        else:
            used = sum(len(s["cells"]) for s in f.get("spiders", []))
            print(f"{path}: {'ok' if not found else f'{len(found)} findings'}"
                  f" (volume {f.get('volume')}, {f.get('steps')} steps, {used} cells used)")
            for x in found[:20]:
                print(f"  {x['rule']}: {x['message']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
