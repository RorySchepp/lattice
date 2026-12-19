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
  for an X spider (its ``colour`` in the diagram) the state is turned into
  the X basis (``HGate`` on the state's patch, a |0> fix slot, ``LogicalPauli
  X``);
- the spider fuses all its incoming patches into one, two at a time
  (measure P⊗P, then the second patch in the other basis), then fans out to
  its outgoing patches (initialise, measure P⊗P), or, with none, is
  measured out.

Every operation is a standard one; every measurement is meant with outcome
+1 (the Pauli-frame corrections for other outcomes are not written yet).
The replay checker (``schedule_replay.py``), which shares no code with this
file, runs the schedule and compares it with the source circuit.

The output is a ``lattice-schedule`` JSON file: everything the volume file
holds (board, diagram, every block and pipe, injections) and the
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
    if (f.get("format"), f.get("version")) not in (("lattice-volume", 1), ("lattice-schedule", 3)):
        raise ValueError("not a lattice-volume version 1 or lattice-schedule version 3 file")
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
    # An X spider's states and phase are the Z ones turned by a Hadamard.
    xsp = {s["id"] for s in d["spiders"] if s.get("colour", "Z") == "X"}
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
                    basis = "0" if v in xsp else "+"
                    lines.append(f"Init {p} {basis}  # fix slot of spider {v}: RequestYState instead if its T measurement asks")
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
                if v in xsp:
                    lines.append(f"HGate {p}  # spider {v} is an X spider: its state in the X basis")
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
                lines += [f"# spider {v}: phase pi", f"LogicalPauli {carrier} {'X' if v in xsp else 'Z'}"]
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


def schedule_file(f: dict[str, Any]) -> dict[str, Any]:
    """A volume as a ``lattice-schedule`` (version 3) file: everything the
    volume file holds (board, diagram, every spider's cells, block types and
    pipes, wires, injections) plus the instruction list that ``weave-replay``
    checks, and ``tqec``: the same blocks as a TQEC block graph
    (``tqec_export.block_graph``), the file TQEC is given. The schedule is
    the only file a user sees: the viewers draw it, the volume checker reads
    it, the replay runs its instructions, and TQEC reads its block graph."""
    lines = write_schedule(f)
    ops = sum(1 for ln in lines if ln and not ln.startswith(("#", "Step", "Input", "Output")))
    out = {k: v for k, v in f.items() if k not in ("format", "version", "tqec")}
    # The same blocks as a TQEC block graph: what TQEC is given.
    from .tqec_export import block_graph

    return {"format": "lattice-schedule", "version": 3, **out, "operations": ops, "instructions": lines,
            "tqec": block_graph(f)}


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
