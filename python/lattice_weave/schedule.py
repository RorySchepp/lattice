"""Schedule writer: a ``lattice-volume`` file as a step-by-step list of
lattice-surgery operations, in the LS-instruction style of liblsqecc (the
compiler behind latticesurgery.com).

Every block is read as a ZX spider of its majority letter, as the volume
checker reads it, and becomes standard operations on patches:

- a link from the step below brings its patch in; a link to the step above
  carries a patch out;
- every link inside a step (a plain or Hadamard pipe) is a Bell pair made by
  initialising two patches in |+> and measuring Z⊗Z, plus an ``HGate`` on one
  half for a Hadamard pipe;
- an injection is a ``RequestMagicState`` (T) or ``RequestYState`` (S) patch;
  the spider's phase beyond that state goes on the state's patch
  (``SGate``, ``LogicalPauli Z``); a reserved fix slot is a |+> patch (a Y
  state instead when the T measurement asks for the S correction); a phase
  of π with no injection is a ``LogicalPauli Z`` (a Pauli-frame correction);
- the spider fuses all its incoming patches into one, two at a time
  (measure P⊗P, then the second patch in the other basis), then fans out to
  its outgoing patches (initialise, measure P⊗P), or, with none, is
  measured out.

Every operation is a standard one; every measurement is meant with outcome
+1 (the Pauli-frame corrections for other outcomes are not written yet).
The replay checker (``schedule_replay.py``), which shares no code with this
file, runs the schedule and compares it with the source circuit.

The output is a ``lattice-schedule`` JSON file: the board, the diagram, the
step-by-step layout the layer viewer draws, every block, and the
instruction list (``--lli`` writes the instruction list alone as text). The
instruction list: one instruction per line, ``#`` starts a comment, plus
three lines of our own: ``Step t``, ``Input q p`` (qubit q enters as patch p)
and ``Output q p``. See ``docs/formats.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from typing import Any

Cell = tuple[int, int, int]


def write_schedule(f: dict[str, Any]) -> list[str]:
    """The schedule of a volume file, as lines."""
    if f.get("format") != "lattice-volume" or f.get("version") != 1:
        raise ValueError("not a lattice-volume version 1 file")
    b, d = f["board"], f["diagram"]
    width, steps = b["width"], f["steps"]
    orient = tuple(f.get("patches", "XZ"))
    kind: dict[Cell, str] = {}
    owner: dict[Cell, int] = {}
    for sp in f["spiders"]:
        if "kinds" not in sp:
            raise ValueError(f"spider {sp['id']} has no block types")
        for c, k in zip(sp["cells"], sp["kinds"]):
            kind[tuple(c)] = k
            owner[tuple(c)] = sp["id"]
    colour = {c: "Z" if k.count("Z") >= 2 else "X" for c, k in kind.items()}

    # Links: across steps (temporal) and within a step (spatial).
    temporal: dict[Cell, list[tuple[Cell, bool]]] = defaultdict(list)
    spatial: dict[Cell, list[tuple[Cell, bool]]] = defaultdict(list)

    def link(a: Cell, c: Cell, had: bool) -> None:
        side = temporal if a[2] != c[2] else spatial
        side[a].append((c, had))
        side[c].append((a, had))

    for sp in f["spiders"]:
        for p, q in sp["pipes"]:
            link(tuple(p), tuple(q), False)
    for w in f["wires"]:
        link(tuple(w["a"]), tuple(w["b"]), bool(d["wires"][w["wire"]]["hadamard"]))
    injections: dict[Cell, list[dict]] = defaultdict(list)
    for e in f["injections"]:
        injections[tuple(e["cell"])].append(e)

    def tile(p: Any) -> tuple[int, int]:
        return (p % width, p // width) if isinstance(p, int) else (p[0], p[1])

    def boundary(q: int, tiles: list, t: int) -> tuple[Cell, tuple[int, bool]]:
        x, y = tile(tiles[q])
        c = (x, y, t)
        return c, (q, (kind[c][0], kind[c][1]) != orient)

    inputs = dict(boundary(q, b["inputs"], 1) for q in range(len(d["inputs"])))
    outputs = dict(boundary(q, b["outputs"], steps) for q in range(len(d["outputs"])))
    phase = {s["id"]: s["k"] % 8 for s in d["spiders"]}
    phase_done: set[int] = set()

    lines: list[str] = []
    count = [0]

    def new() -> int:
        count[0] += 1
        return count[0]

    carried: dict[tuple[Cell, Cell], int] = {}  # temporal link -> its patch
    halves: dict[tuple[Cell, Cell], int] = {}  # (cell, neighbour) -> Bell half waiting for cell

    for t in range(1, steps + 1):
        lines.append(f"Step {t}")
        # Breadth-first over this step's links keeps few Bell halves waiting.
        cells = sorted(c for c in kind if c[2] == t)
        seen: set[Cell] = set()
        order: list[Cell] = []
        for start in cells:
            if start in seen:
                continue
            seen.add(start)
            todo = deque([start])
            while todo:
                c = todo.popleft()
                order.append(c)
                for n, _ in spatial[c]:
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
        for c in order:
            lines.append(f"# block {c[0]},{c[1]},{c[2]} of spider {owner[c]}")
            col = colour[c]
            other = "X" if col == "Z" else "Z"
            fresh = "+" if col == "Z" else "0"
            v = owner[c]
            ins: list[int] = []
            n_out = 0
            if c in inputs:
                q, had = inputs[c]
                p = new()
                lines.append(f"Input {q} {p}")
                if had:
                    lines.append(f"HGate {p}")
                ins.append(p)
            for n, had in temporal[c]:
                if n[2] < c[2]:
                    p = carried.pop((n, c))
                    if had:
                        lines.append(f"HGate {p}")
                    ins.append(p)
                else:
                    n_out += 1
            for n, had in spatial[c]:
                if (c, n) in halves:
                    ins.append(halves.pop((c, n)))
                    continue
                a, a2 = new(), new()
                lines += [f"Init {a} +", f"Init {a2} +", f"MultiBodyMeasure {a}:Z,{a2}:Z"]
                if had:
                    lines.append(f"HGate {a2}")
                ins.append(a)
                halves[(n, c)] = a2
            for e in injections[c]:
                p = new()
                if e["kind"] == "fix":
                    lines.append(f"Init {p} +  # fix slot of spider {v}: RequestYState instead if its T measurement asks")
                    ins.append(p)
                    continue
                if e["kind"] == "T":
                    lines.append(f"RequestMagicState {p} {p}")
                    rest = (phase[v] - 1) % 8
                else:
                    lines.append(f"RequestYState {p} {p}")
                    rest = (phase[v] - 2) % 8
                if rest % 2:
                    raise ValueError(f"spider {v} (k={phase[v]}) has a {e['kind']} injection")
                if v in phase_done:
                    raise ValueError(f"spider {v} has two phase injections")
                phase_done.add(v)
                lines.append(f"# spider {v}: phase {phase[v]}*pi/4")
                if rest & 4:
                    lines.append(f"LogicalPauli {p} Z")
                if rest & 2:
                    lines.append(f"SGate {p}")
                ins.append(p)
            if c in outputs:
                n_out += 1
            # The spider: fuse its incoming patches into one.
            if ins:
                carrier = ins[0]
            else:
                carrier = new()
                lines.append(f"Init {carrier} {fresh}")
            for p in ins[1:]:
                lines += [f"MultiBodyMeasure {carrier}:{col},{p}:{col}", f"MeasureSinglePatch {p} {other}"]
            if phase[v] == 4 and v not in phase_done:
                # A phase of pi needs no state: a Pauli-frame correction, on
                # this block (a Z spider, or a two-link X block on the
                # spider's own wire).
                phase_done.add(v)
                lines += [f"# spider {v}: phase pi", f"LogicalPauli {carrier} Z"]
            # Fan out to its outgoing patches, or measure it out.
            outs = [carrier] if n_out else []
            for _ in range(n_out - 1):
                p = new()
                lines += [f"Init {p} {fresh}", f"MultiBodyMeasure {carrier}:{col},{p}:{col}"]
                outs.append(p)
            if not n_out:
                lines.append(f"MeasureSinglePatch {carrier} {other}")
            for n, had in temporal[c]:
                if n[2] > c[2]:
                    carried[(c, n)] = outs.pop()
            if c in outputs:
                q, had = outputs[c]
                p = outs.pop()
                if had:
                    lines.append(f"HGate {p}")
                lines.append(f"Output {q} {p}")
    if halves or carried:
        raise ValueError("links left open: the volume is not closed")
    missing = [v for v, k in phase.items() if k not in (0,) and v not in phase_done]
    if missing:
        raise ValueError(f"spiders {missing[:8]} have a phase but no injection")
    return lines


def layer_view(f: dict[str, Any]) -> dict[str, Any]:
    """The step-by-step layout the layer viewer draws: patches (a spider's
    run of steps on one slot tile), per spider and step its lane region,
    contacts, wires and injections, and when each spider opens and closes."""
    b, d = f["board"], f["diagram"]
    width, steps = b["width"], f["steps"]
    tiles = "".join(b["tiles"])
    idx = lambda p: p[1] * width + p[0]  # noqa: E731
    in_q = {idx(p): q for q, p in enumerate(b["inputs"])}
    out_q = {idx(p): q for q, p in enumerate(b["outputs"])}
    owner: dict[Cell, int] = {}
    for v, sp in enumerate(f["spiders"]):
        for c in sp["cells"]:
            owner[tuple(c)] = v
    patches: list[dict] = []
    cell_patch: dict[Cell, int] = {}
    for v, sp in enumerate(f["spiders"]):
        by_tile: dict[int, list[int]] = defaultdict(list)
        for x, y, t in sp["cells"]:
            if tiles[y * width + x] == "S":
                by_tile[y * width + x].append(t)
        for tl, ts in by_tile.items():
            ts.sort()
            runs, a = [], ts[0]
            for i in range(1, len(ts) + 1):
                if i < len(ts) and ts[i] == ts[i - 1] + 1:
                    continue
                runs.append((a, ts[i - 1]))
                if i < len(ts):
                    a = ts[i]
            for a, z in runs:
                is_in = tl in in_q and a == 1 and d["inputs"][in_q[tl]]["spider"] == v
                is_out = tl in out_q and z == steps and d["outputs"][out_q[tl]]["spider"] == v
                pid = len(patches)
                patches.append({"id": pid, "kind": "input" if is_in else "output" if is_out else "holder", "spider": v,
                                "tile": [tl % width, tl // width], "created": 0 if is_in else a,
                                "removed": None if is_out else z,
                                "qubit": in_q[tl] if is_in else out_q[tl] if is_out else None})
                for t in range(a, z + 1):
                    cell_patch[(tl % width, tl // width, t)] = pid
    regions: dict[tuple[int, int], dict] = {}

    def region(v: int, t: int) -> dict:
        if (v, t) not in regions:
            regions[(v, t)] = {"step": t, "owner": v, "kind": "piece", "region": [], "contacts": [], "realises": [],
                               "t_port": None, "s_source": None}
        return regions[(v, t)]

    for v, sp in enumerate(f["spiders"]):
        for x, y, t in sp["cells"]:
            if tiles[y * width + x] != "S":
                region(v, t)["region"].append(y * width + x)
    for e in f["injections"]:
        m = region(e["spider"], e["cell"][2])
        if e["kind"] == "T":
            m["t_port"] = e["source"]
        else:
            m["s_source"] = e["source"]
        if e["kind"] == "fix":
            m["kind"] = "fix"
    for e in f["wires"]:
        region(d["wires"][e["wire"]]["a"], e["a"][2])["realises"].append({"wire": e["wire"]})

    def contact(m: dict, c: Cell, other: Cell, edge: str) -> None:
        pid = cell_patch.get(c)
        side = [other[0] - c[0], other[1] - c[1]]
        if pid is None or other[2] != c[2] or side == [0, 0]:
            return
        if any(x["patch"] == pid and x["side"] == side for x in m["contacts"]):
            return
        m["contacts"].append({"patch": pid, "effect": "touch", "edge": edge, "side": side})

    for m in list(regions.values()):
        for tl in m["region"]:
            x, y = tl % width, tl // width
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = (x + dx, y + dy, m["step"])
                if owner.get(c) == m["owner"]:
                    contact(m, c, (x, y, m["step"]), "plain")
    for e in f["wires"]:
        m = region(d["wires"][e["wire"]]["a"], e["a"][2])
        h = "plain" if e.get("hadamard") is False else "hadamard"
        contact(m, tuple(e["a"]), tuple(e["b"]), h)
        contact(m, tuple(e["b"]), tuple(e["a"]), h)
    merges = sorted((m for m in regions.values() if m["region"] or m["contacts"] or m["t_port"] is not None
                     or m["s_source"] is not None), key=lambda m: (m["step"], m["owner"]))
    out_spiders = {o["spider"] for o in d["outputs"]}
    opens, closes = [], []
    for v, sp in enumerate(f["spiders"]):
        ts = [c[2] for c in sp["cells"]]
        opens.append({"spider": v, "step": min(ts)})
        if v not in out_spiders:
            closes.append({"spider": v, "step": sp.get("end", max(ts))})
    return {"patches": patches, "merges": merges, "opens": opens, "closes": closes}


def schedule_file(f: dict[str, Any]) -> dict[str, Any]:
    """A volume as a ``lattice-schedule`` (version 2) file: the board and
    diagram, the layer view the viewer draws, every block, and the
    instruction list that ``weave-replay`` checks."""
    lines = write_schedule(f)
    blocks = [{"cell": c, "spider": sp["id"], "kind": k}
              for sp in f["spiders"] for c, k in zip(sp["cells"], sp["kinds"])]
    ops = sum(1 for ln in lines if ln and not ln.startswith(("#", "Step", "Input", "Output")))
    return {"format": "lattice-schedule", "version": 2, "placement": True, "complete": True,
            "steps": f["steps"], "volume": f["volume"], "fixes": f.get("fixes", "reserved"),
            "patches_orientation": f.get("patches", "XZ"), "operations": ops,
            "board": f["board"], "diagram": f["diagram"], **layer_view(f), "blocks": blocks,
            "instructions": lines}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-schedule", description=__doc__.split("\n\n")[0])
    ap.add_argument("volume")
    ap.add_argument("-o", "--output", help="schedule file: JSON (lattice-schedule), or with --lli the "
                    "instruction list as text (default: stdout)")
    ap.add_argument("--lli", action="store_true", help="write only the instruction list, as text")
    a = ap.parse_args(argv)
    with open(a.volume) as fh:
        f = json.load(fh)
    if a.lli:
        lines = write_schedule(f)
        text = "\n".join(lines) + "\n"
        ops = sum(1 for ln in lines if ln and not ln.startswith(("#", "Step", "Input", "Output")))
    else:
        sch = schedule_file(f)
        text = json.dumps(sch, separators=(",", ":")) + "\n"
        ops = sch["operations"]
    if a.output:
        with open(a.output, "w") as fh:
            fh.write(text)
        print(f"{a.output}: {ops} operations over {f['steps']} steps")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
