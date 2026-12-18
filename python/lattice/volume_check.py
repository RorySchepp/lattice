"""Checker for the spider-placement compiler's volume files (first version).

A ``lattice-volume`` file gives, per spider, the spacetime cells it owns and
the pipes between them, one Hadamard pipe per diagram wire, and the T/S
injections. This checker shares no code with the compiler; it reuses only
the board and diagram readers of the schedule checker. It checks:

- Structure: cells inside the volume, on live tiles, never on a T port or
  S source tile, each owned once; pipes join face-adjacent cells of one spider; every spider is one
  connected region.
- Wires: exactly one Hadamard pipe per diagram wire, between spatially
  adjacent cells (same step) of its two spiders, and none elsewhere.
- Phases: a T spider has one T injection and (with reserved fixes) one fix
  from an S source in a later step; an S spider has one S injection; others
  have none. Injection cells are the spider's own and touch the source tile.
  T port stock (rate and storage) and one S state per source per step.
- Boundaries: an input spider owns its input tile at step 1, an output
  spider its output tile at the last step.
- Flow: a T is injected after every R10 predecessor's region has ended; a
  non-output spider ends no earlier than its R13 predecessors.
- Cost: the volume is W * H * N.

Not checked in this version: the physical block rules (boundary
orientations, legal turns and junctions), which the compiler does not yet
model either.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from typing import Any

from .checker import Board, Diagram

Finding = dict[str, Any]


def check_volume(f: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []

    def bad(rule: str, msg: str, **at: Any) -> None:
        if len(out) < 200:
            out.append({"rule": rule, "message": msg, "at": at})

    if f.get("format") != "lattice-volume" or f.get("version") != 1:
        bad("Format", "not a lattice-volume version 1 file")
        return out
    b = Board(f["board"])
    d = Diagram(f["diagram"])
    n_steps = int(f["steps"])
    if int(f["volume"]) != b.w * b.h * n_steps:
        bad("Cost", f"volume {f['volume']} is not {b.w}*{b.h}*{n_steps}")
    spiders = f["spiders"]
    if len(spiders) != d.n:
        bad("Format", f"{len(spiders)} spiders listed, the diagram has {d.n}")
        return out
    port_tile = {p: i for i, (p, *_) in enumerate(b.t_ports)}
    src_tile = {p: i for i, p in enumerate(b.s_sources)}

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
            if i in port_tile or i in src_tile:
                bad("Structure", f"cell {c} of spider {v} is on a T port or S source tile", spider=v)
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
            bad("Wires", f"wire {wi} has {k} Hadamard pipes (needs exactly 1)", spider=d.wires[wi][0])

    # Injections.
    fixes = f.get("fixes", "reserved") == "reserved"
    inj: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    port_takes: dict[tuple[int, int], int] = defaultdict(int)
    src_takes: dict[tuple[int, int], int] = defaultdict(int)
    for e in f["injections"]:
        v, kind, src, c = int(e["spider"]), e["kind"], int(e["source"]), tuple(e["cell"])
        if owner.get(c) != v:
            bad("Phases", f"{kind} injection of spider {v} at {c}, a cell it does not own", spider=v)
        tiles = b.t_ports if kind == "T" else None
        if kind == "T":
            if not 0 <= src < len(b.t_ports):
                bad("Phases", f"unknown T port {src}", spider=v)
                continue
            tile = tiles[src][0]
            port_takes[(src, c[2])] += 1
        else:
            if not 0 <= src < len(b.s_sources):
                bad("Phases", f"unknown S source {src}", spider=v)
                continue
            tile = b.s_sources[src]
            src_takes[(src, c[2])] += 1
        tx, ty = tile % b.w, tile // b.w
        if abs(tx - c[0]) + abs(ty - c[1]) != 1:
            bad("Phases", f"{kind} injection of spider {v} at {c} does not touch its source tile ({tx}, {ty})", spider=v)
        inj[v][kind].append(c[2])
    for v in range(d.n):
        got = inj.get(v, {})
        want = {"T": 1 if d.needs_t(v) else 0, "S": 1 if d.needs_s(v) else 0,
                "fix": 1 if d.needs_t(v) and fixes else 0}
        for kind, k in want.items():
            if len(got.get(kind, [])) != k:
                bad("Phases", f"spider {v} (k={d.k[v]}) has {len(got.get(kind, []))} {kind} injections, needs {k}", spider=v)
        if d.needs_t(v) and got.get("T") and got.get("fix") and fixes:
            if got["fix"][0] <= got["T"][0]:
                bad("Phases", f"spider {v}: fix at step {got['fix'][0]} is not after its T at step {got['T'][0]}", spider=v)
        if got.get("T"):
            tt = got["T"][0]
            for s in d.r10[v]:
                if end[s] >= tt:
                    bad("Flow", f"spider {v}: T at step {tt}, but R10 predecessor {s} ends at step {end[s]}", spider=v)
    for (src, step), k in src_takes.items():
        if k > 1:
            bad("Phases", f"S source {src} gives {k} states in step {step}")
    for pi, (_, rate, storage, init) in enumerate(b.t_ports):
        stock, timer = init, rate
        for step in range(1, n_steps + 1):
            k = port_takes.get((pi, step), 0)
            if k > stock:
                bad("Phases", f"T port {pi} gives {k} T states in step {step} with {stock} in stock")
            stock -= min(k, stock)
            timer = max(timer - 1, 0)
            if timer == 0:
                stock = min(stock + 1, storage)
                timer = rate

    # Boundaries.
    for q, (s, _) in enumerate(d.inputs):
        i = b.inputs[q]
        if owner.get((i % b.w, i // b.w, 1)) != s:
            bad("Boundary", f"input {q}: spider {s} does not own its input tile at step 1", spider=s)
    for q, (s, _) in enumerate(d.outputs):
        i = b.outputs[q]
        if owner.get((i % b.w, i // b.w, n_steps)) != s:
            bad("Boundary", f"output {q}: spider {s} does not own its output tile at step {n_steps}", spider=s)

    # R13: a non-output spider ends no earlier than its predecessors.
    for v in range(d.n):
        for s in d.r13[v]:
            if end[v] < end[s]:
                bad("Flow", f"spider {v} ends at step {end[v]}, before its R13 predecessor {s} (step {end[s]})", spider=v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lattice-check-volume", description=__doc__.split("\n\n")[0])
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
