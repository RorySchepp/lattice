"""``weave-verify``: is a schedule its circuit, whatever its measurements
give? Two proofs, both of any size, from the instruction list alone:

1. **Every result.** The outcome checker (``outcome_check.py``): each result
   of -1 is undone right after it, so any run ends as the one with all +1.
2. **All +1.** The instructions, read as a ZX diagram, joined to the inverse
   of the circuit, reduce to plain wires (``reduces_to_wires``).

The second may also end undecided: the rewriting is not complete, so what it
cannot reduce is not proven wrong. PyZX does the last part of it.

``--explain`` tells how the corrections run: which land on another spider,
and which results decide each S fix. The others stay on their own spider or
a wire just leaving it, and are only counted."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import defaultdict
from fractions import Fraction
from typing import Any

from .outcome_check import check_outcomes

Json = dict[str, Any]


class _Net:
    """A ZX diagram of Z spiders (an X spider has Hadamards on all legs)
    that fuses and drops identities. Phases in units of pi/4; scalars are
    dropped. Per pair of spiders: the plain and the Hadamard wires."""

    def __init__(self) -> None:
        self.k: dict[int, int] = {}
        self.at: dict[int, dict[int, list[int]]] = {}
        self.ends: set[int] = set()
        self.zero = False

    def spider(self, k: int = 0, end: bool = False) -> int:
        v = len(self.k)
        self.k[v], self.at[v] = k, {}
        if end:
            self.ends.add(v)
        return v

    def wire(self, a: int, b: int, had: int, n: int = 1) -> None:
        if a == b:  # a plain loop goes, a Hadamard one is a phase of pi
            self.k[a] = (self.k[a] + 4 * n * had) % 8
            return
        c = self.at[a].get(b)
        if c is None:
            c = self.at[a][b] = self.at[b][a] = [0, 0]
        c[had] += n
        if had and a not in self.ends and b not in self.ends:
            c[1] %= 2  # two Hadamard wires cancel
        if c == [0, 0]:
            del self.at[a][b], self.at[b][a]

    def shrink(self) -> None:
        gone = set()
        todo = list(self.k)
        while todo:
            v = todo.pop()
            if v in gone or v in self.ends:
                continue
            u = next((u for u, c in self.at[v].items() if c[0] and u not in self.ends), None)
            if u is not None:
                if len(self.at[u]) > len(self.at[v]):
                    u, v = v, u
                self.k[v] = (self.k[v] + self.k[u] + 4 * self.at[v].pop(u)[1]) % 8
                del self.at[u][v]
                for w, c in list(self.at[u].items()):
                    del self.at[w][u]
                    for had in (0, 1):
                        if c[had]:
                            self.wire(v, w, had, c[had])
                    todo.append(w)
                gone.add(u)
                todo.append(v)
            elif self.k[v] == 0 and len(self.at[v]) == 2 and all(sum(c) == 1 for c in self.at[v].values()):
                (a, c), (b, d) = self.at[v].items()
                del self.at[a][v], self.at[b][v]
                self.wire(a, b, c[1] ^ d[1])
                gone.add(v)
                todo += [a, b]
            elif not self.at[v]:
                self.zero |= self.k[v] == 4
                gone.add(v)
        for v in gone:
            del self.k[v], self.at[v]


def _net(lines: list[str]) -> tuple[_Net, list[int], list[int]]:
    """The instructions with every result +1 (no ``If`` line applies)."""
    g = _Net()
    end: dict[str, int] = {}
    turned: dict[str, int] = {}  # a Hadamard still to come on the patch's wire
    ins: dict[int, int] = {}
    outs: dict[int, str] = {}

    def new(p: str, k: int = 0, x: int = 0, boundary: bool = False) -> None:
        end[p], turned[p] = g.spider(k, boundary), x

    def on(p: str, k: int = 0, x: int = 0) -> int:
        """The next spider on the patch's wire; ``x``: of X colour."""
        v = g.spider(k)
        g.wire(end[p], v, turned[p] ^ x)
        end[p], turned[p] = v, x
        return v

    for ln in lines:
        w = ln.split("#")[0].split()
        if not w or w[0] in ("Step", "If"):
            continue
        op, p = w[0], w[1]
        if op == "Input":
            new(w[2], boundary=True)
            ins[int(p)] = end[w[2]]
        elif op == "Output":
            outs[int(p)] = w[2]
        elif op == "Init":
            new(p, x=int(w[2] == "0"))
        elif op == "RequestMagicState":
            new(p, 1)
        elif op == "RequestYState":
            new(p, 2)
        elif op == "HGate":
            turned[p] ^= 1
        elif op == "SGate":
            on(p, 2)
        elif op == "LogicalPauli":
            on(p, 4, int(w[2] == "X"))
        elif op == "MultiBodyMeasure":
            hub = g.spider()
            for q, c in (x.split(":") for x in p.split(",")):
                if c == "Y":
                    raise ValueError("a measurement of Y is not supported")
                g.wire(on(q, x=int(c == "X")), hub, 1)
        elif op == "MeasureSinglePatch":
            g.wire(end.pop(p), g.spider(), turned.pop(p) ^ int(w[2] == "Z"))
        else:
            raise ValueError(f"unknown instruction: {ln}")
    last = []
    for q in sorted(outs):
        b = g.spider(end=True)
        g.wire(end.pop(outs[q]), b, turned.pop(outs[q]))
        last.append(b)
    if end:
        raise ValueError(f"patches left over at the end: {sorted(end)[:8]}")
    return g, [ins[q] for q in sorted(ins)], last


def _graph(g: _Net, ins: list[int], outs: list[int]) -> Any:
    import pyzx as zx
    from pyzx.utils import EdgeType, VertexType
    h, new = zx.Graph(), {}
    for v, k in g.k.items():
        new[v] = h.add_vertex(VertexType.BOUNDARY if v in g.ends else VertexType.Z, phase=Fraction(k, 4))
    for v, near in g.at.items():
        for u, c in near.items():
            if v < u:
                h.add_edge((new[v], new[u]), EdgeType.HADAMARD if c[1] else EdgeType.SIMPLE)
    h.set_inputs(tuple(new[v] for v in ins))
    h.set_outputs(tuple(new[v] for v in outs))
    return h


def reduces_to_wires(lines: list[str], qasm: str) -> tuple[str, str]:
    """The schedule with all results +1 against the circuit: ``(status,
    message)``, status one of equal, differs, undecided."""
    import pyzx as zx
    from pyzx.utils import EdgeType, VertexType

    from .frontend import circuit_from_qasm
    try:
        g, ins, outs = _net(lines)
    except (KeyError, ValueError) as e:
        return "differs", f"not a schedule: {e}"
    first = len(g.k)
    g.shrink()
    circuit = circuit_from_qasm(qasm)
    if not len(ins) == len(outs) == circuit.qubits:
        return "differs", "the schedule and the circuit have different numbers of qubits"
    if g.zero:
        return "differs", "the results cannot all be +1"
    h = _graph(g, ins, outs)
    sizes = f"{first} spiders, {len(g.k)} after fusing"
    h.compose(circuit.to_graph().adjoint())
    zx.simplify.full_reduce(h, quiet=True)
    if h.scalar.is_zero:
        return "differs", "the results cannot all be +1"
    left = [v for v in h.vertices() if h.type(v) != VertexType.BOUNDARY]
    if not left and all(h.connected(a, b) and h.edge_type(h.edge(a, b)) == EdgeType.SIMPLE
                        for a, b in zip(h.inputs(), h.outputs())):
        return "equal", f"schedule and inverse circuit reduce to plain wires ({sizes})"
    if all(Fraction(h.phase(v)).denominator <= 2 for v in left):
        return "differs", f"schedule and inverse circuit reduce to something else than plain wires ({sizes})"
    return "undecided", f"{len(left)} spiders are left that the rewriting cannot reduce ({sizes})"


def _reduces(lines: list[str], qasm: str) -> tuple[str, str]:
    """``reduces_to_wires``, undecided if it stops with an error."""
    try:
        return reduces_to_wires(lines, qasm)
    except Exception as e:  # noqa: BLE001 - PyZX raises many kinds; none says the schedule is wrong
        return "undecided", f"the reduction stopped with an error ({type(e).__name__}: {e})"


def _send(pipe: Any, lines: list[str], qasm: str) -> None:
    pipe.send(_reduces(lines, qasm))


def reduces_within(lines: list[str], qasm: str, seconds: float) -> tuple[str, str]:
    """``reduces_to_wires``, undecided after so many seconds (0: no limit).
    A web page has no second process to stop, so no limit there."""
    if not seconds or sys.platform == "emscripten":
        return _reduces(lines, qasm)
    ctx = multiprocessing.get_context("spawn")
    here, there = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_send, args=(there, lines, qasm), daemon=True)
    p.start()
    there.close()
    try:
        if not here.poll(seconds):
            return "undecided", f"not done in {seconds:g} s"
        return here.recv()
    except EOFError:
        return "undecided", "the reduction stopped with an error"
    finally:
        p.kill()
        p.join()


def check(schedule: Json, seconds: float = 300) -> tuple[str, str]:
    """A schedule with all results +1 against the circuit it carries:
    ``(status, message)``, status one of equal, differs, undecided, no
    circuit. With no findings of ``check_outcomes``, equal is a proof for
    every result."""
    qasm = ((schedule.get("diagram") or {}).get("source") or {}).get("qasm")
    if not qasm:
        return "no circuit", "the file has no circuit to compare with"
    return reduces_within(schedule["instructions"], qasm, seconds)


# ---------------------------------------------------------------- explaining


def corrections(lines: list[str]) -> list[Json]:
    """Per result: its step, block and spider, the Paulis that undo it with
    the spider that holds each patch, the T it turns around if it does, and
    ``simple``: does it all stay on its own spider or a wire leaving it? Then
    per S fix (``fix`` instead of ``result``): the results that decide it."""
    out: list[Json] = []
    by: dict[str, Json] = {}
    home: dict[str, tuple[int, str]] = {}  # patch -> spider and block that last used it
    step, spider, block = 0, -1, ""
    for ln in lines:
        w = ln.split("#")[0].split()
        if ln.startswith("# block"):
            _, _, block, _, _, s = ln.split()
            spider = int(s)
        elif ln.startswith("# m") and " turns the T of spider " in ln:
            t = int(ln.split("spider ")[1].split()[0])
            r = by[ln.split()[1]]
            r["turns"].append(t)
            r["simple"] &= t == spider
        if not w:
            continue
        if w[0] == "Step":
            step = int(w[1])
        elif w[0] == "If" and w[2] == "SGate":
            ms = [by[m] for m in w[1].split("^")]
            out.append({"fix": spider, "step": step, "block": block, "by": ms,
                        "simple": all(m["spider"] == spider for m in ms)})
        elif w[0] == "If":
            m, _, given = w[1].partition("&")
            who, where = home[w[3]]
            by[m]["paulis"].append({"pauli": w[4], "patch": w[3], "spider": who, "block": where, "if": given or None})
            by[m]["simple"] &= who == spider
        else:
            for p in ([x.split(":")[0] for x in w[1].split(",")] if w[0] == "MultiBodyMeasure" else
                      [w[2]] if w[0] == "Input" else [] if w[0] == "Output" else [w[1]]):
                home[p] = (spider, block)
            if "->" in w:
                by[w[-1]] = {"result": w[-1], "step": step, "block": block, "spider": spider, "paulis": [],
                             "turns": [], "simple": True, "measured": " ".join(w[1:w.index("->")])}
                out.append(by[w[-1]])
    return out


def explain(lines: list[str]) -> str:
    """The corrections that leave their spider, step by step."""
    rows = corrections(lines)
    results = [r for r in rows if "result" in r]
    fixes = [r for r in rows if "fix" in r]
    plain = sum(r["simple"] for r in results)
    out = [f"{len(results)} results. {plain} of them, if -1, are undone on their own spider or a wire leaving it; "
           f"the other {len(results) - plain}:"]
    steps: dict[int, list[Json]] = defaultdict(list)
    for r in rows:
        steps[r["step"]].append(r)
    for step, rs in sorted(steps.items()):
        hard = [r for r in rs if not r["simple"]]
        if not hard:
            continue
        out.append(f"\nStep {step}")
        for r in hard:
            if "fix" in r:
                by = ", ".join(f"{m['result']} (spider {m['spider']}, step {m['step']})" for m in r["by"])
                out.append(f"  S fix of spider {r['fix']}: an S if an odd number of these are -1: {by}")
                continue
            out.append(f"  {r['result']} of spider {r['spider']} at {r['block']}, if -1:")
            on: dict[tuple[int, str | None], list[str]] = defaultdict(list)
            for p in r["paulis"]:
                on[p["spider"], p["if"]].append(f"{p['pauli']} at {p['block']}")
            for (v, given), ps in on.items():
                out.append(f"    spider {v}: {', '.join(ps)}" + (f", if its S was used ({given})" if given else ""))
            for t in r["turns"]:
                out.append(f"    spider {t}: its T is turned around, for its S fix")
    out.append(f"\n{len(fixes)} S fixes depend on results; {sum(f['simple'] for f in fixes)} only on their own spider's.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-verify", description=__doc__.split("\n\n")[0])
    ap.add_argument("schedule", help="a lattice-schedule JSON file")
    ap.add_argument("--explain", action="store_true", help="tell how the corrections that leave their spider run")
    ap.add_argument("--time-limit", type=float, default=300, metavar="S",
                    help="seconds for the ZX reduction (default 300; 0: no limit)")
    a = ap.parse_args(argv)
    with open(a.schedule) as fh:
        f = json.load(fh)
    if f.get("format") != "lattice-schedule" or "instructions" not in f:
        print(f"{a.schedule}: not a schedule with instructions", file=sys.stderr)
        return 2
    lines = f["instructions"]
    if a.explain:
        print(explain(lines) + "\n")
    found = check_outcomes(lines)
    n = sum(" -> m" in ln for ln in lines)
    print(f"every result: {f'each of the {n} results is undone at once if it is -1' if not found else f'{len(found)} findings'}")
    for x in found[:20]:
        print(f"  step {x['at']['step']}: {x['message']}")
    status, message = check(f, a.time_limit)
    print(f"all +1: {status}: {message}")
    ok = not found and status == "equal"
    wrong = bool(found) or status == "differs"
    print("VERIFIED: the schedule is its circuit, whatever the results" if ok else "WRONG" if wrong else "NOT VERIFIED")
    return 0 if ok else 1 if wrong else 2


if __name__ == "__main__":
    sys.exit(main())
