"""Schedule writer: a packed volume (the packer's output) as a step-by-step list of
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
  (``SGate``, ``LogicalPauli Z``); a reserved fix slot is a |+> patch, made a
  Y state by an S when the results so far have turned the T around; a phase
  of π with no injection is a ``LogicalPauli Z`` (a Pauli-frame correction);
- with free T states the board only joins a |+> patch off the board. At the
  end of the step where every result it waits for is known, that patch takes
  the T state and its S fix and is measured out;
- the spider fuses all its incoming patches into one, two at a time
  (measure P⊗P, then the second patch in the other basis), then fans out to
  its outgoing patches (initialise, measure P⊗P), or, with none, is
  measured out.

Every operation is a standard one. Every measurement's result has a name,
and what undoes a result of -1 follows it at once (``corrections.py``).
The replay checker (``schedule_replay.py``), which shares no code with this
file, runs the schedule and compares it with the source circuit.

The output is a ``lattice-schedule`` JSON file: everything the volume file
holds (board, diagram, every block and pipe, injections) and the
instruction list (``--lli`` writes the instruction list alone as text). The
instruction list: one instruction per line, ``#`` starts a comment, plus
three lines of our own: ``Step t``, ``Input q p`` (qubit q enters as patch p)
and ``Output q p``, and ``If`` before an operation some results ask for.
See ``docs/formats.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from typing import Any

from .corrections import OFF, add_corrections

Cell = tuple[int, int, int]


def write_schedule(f: dict[str, Any]) -> list[str]:
    """The schedule of a volume file, as lines."""
    if (f.get("format"), f.get("version")) != ("lattice-schedule", 5):
        raise ValueError("not a lattice-schedule version 5 file")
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

    waiting: dict[int, list[tuple[int, Cell]]] = defaultdict(list)  # step -> patches off the board done in it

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
            to_port = [e for e in injections[c] if "done" in e]
            n_out += len(to_port)
            for e in injections[c]:
                if e in to_port:
                    continue
                p = new()
                if e["kind"] == "fix":
                    lines.append(f"Init {p} +  # fix slot of spider {v}")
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
            if len(ins) == 2 and not n_out:
                # Two links make a plain wire in either colour. As a Z block
                # it joins an S fix while the spider can still be corrected.
                col = "Z"
            other = "X" if col == "Z" else "Z"
            # The spider: fuse its incoming patches into one.
            if ins:
                carrier = ins[0]
            else:
                carrier = new()
                lines.append(f"Init {carrier} {fresh}")
            for p in ins[1:]:
                lines += [f"MultiBodyMeasure {carrier}:{col},{p}:{col}", f"MeasureSinglePatch {p} {other}"]
            if phase[v] == 4 and v not in phase_done and (col == "Z" or n_out):
                # A phase of pi needs no state: a Pauli-frame correction, on
                # this block if it is a Z spider, or a two-link X block on
                # the spider's own wire whose patch goes on. (On an X block
                # that is measured out, a Z just before the Z measurement
                # would be lost: the next suitable block of the spider takes
                # it, and every spider has a Z block.)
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
            for e in to_port:
                # The board's part of a free T: joined at the port, no more.
                edge, p = outs.pop(), new()
                lines += [f"Init {p} +  # {OFF}, for the T of spider {v}", f"MultiBodyMeasure {edge}:Z,{p}:Z",
                          f"MeasureSinglePatch {edge} X"]
                waiting[e["done"]].append((p, c))
                phase_done.add(v)
            for n, had in temporal[c]:
                if n[2] > c[2]:
                    carried[(c, n)] = outs.pop()
            if c in outputs:
                q, had = outputs[c]
                p = outs.pop()
                if had:
                    lines.append(f"HGate {p}")
                lines.append(f"Output {q} {p}")
        for p, c in waiting.pop(t, []):
            v = owner[c]
            state, fix = new(), new()
            lines += [f"# block {c[0]},{c[1]},{c[2]} of spider {v}", f"RequestMagicState {state} {state}  # {OFF}",
                      f"# spider {v}: phase {phase[v]}*pi/4"]
            lines += [f"LogicalPauli {state} Z"] * (phase[v] - 1 >> 2 & 1) + [f"SGate {state}"] * (phase[v] - 1 >> 1 & 1)
            lines += [f"MultiBodyMeasure {p}:Z,{state}:Z", f"MeasureSinglePatch {state} X",
                      f"Init {fix} +  # fix slot of spider {v}, {OFF}",
                      f"MultiBodyMeasure {p}:Z,{fix}:Z", f"MeasureSinglePatch {fix} X", f"MeasureSinglePatch {p} X"]
    if waiting:
        raise ValueError("a T state is never done")
    if halves or carried:
        raise ValueError("links left open: the volume is not closed")
    lost = sorted(v for v, k in phase.items() if k == 4 and v not in phase_done)
    if lost:
        raise ValueError(f"spiders {lost[:5]} have a phase of pi but no block to carry it")
    missing = [v for v, k in phase.items() if k not in (0,) and v not in phase_done]
    if missing:
        raise ValueError(f"spiders {missing[:8]} have a phase but no injection")
    return add_corrections(lines)


def schedule_file(f: dict[str, Any]) -> dict[str, Any]:
    """A volume as a ``lattice-schedule`` (version 5) file: everything the
    volume file holds (board, diagram, every spider's cells, block types and
    pipes, wires, injections) plus the instruction list that ``weave-replay``
    checks. The schedule is the only file a user sees: the viewers draw it,
    the volume checker reads it, and the replay runs its instructions."""
    lines = write_schedule(f)
    ops = sum(1 for ln in lines if ln and not ln.startswith(("#", "Step", "Input", "Output", "If")))
    out = {k: v for k, v in f.items() if k not in ("format", "version")}
    return {"format": "lattice-schedule", "version": 5, **out, "operations": ops, "instructions": lines}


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
        ops = sum(1 for ln in lines if ln and not ln.startswith(("#", "Step", "Input", "Output", "If")))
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
