"""The viewer's Steps tab: what it draws is a ZX diagram with the measurement
results as variables. For any values of them it equals the circuit, and with
a correction left out it does not. The model is the viewer's own
``buildSteps``, run with node."""

import json
import random
import re
import shutil
import subprocess
from collections import defaultdict
from fractions import Fraction

import pytest

from lattice_weave.frontend import circuit_from_qasm
from lattice_weave.schedule import write_schedule

from conftest import ROOT

zx = pytest.importorskip("pyzx")
from pyzx.utils import EdgeType, VertexType  # noqa: E402

RUN = """
let text = ""; process.stdin.on("data", (d) => text += d).on("end", () => {
  const out = {}; for (const [k, s] of Object.entries(JSON.parse(text))) out[k] = buildSteps(s);
  process.stdout.write(JSON.stringify(out)); });
"""


@pytest.fixture(scope="module")
def drawings(volumes, random_boards):
    if not shutil.which("node"):
        pytest.skip("needs node")
    page = (ROOT / "python/lattice_weave/viz/viz.html").read_text()
    model = "".join(re.search(rf"^function {f}\(.*?^}}\n", page, re.S | re.M).group() for f in ("atEnd", "buildSteps"))
    files = {k: {**f, "instructions": write_schedule(f)} for k, f in {**volumes, **{f"{n}, any board": f for n, f in random_boards.items()}}.items()}
    run = subprocess.run(["node", "-e", model + RUN], input=json.dumps(files), capture_output=True, text=True, check=True)
    return {k: (files[k], d) for k, d in json.loads(run.stdout).items()}


def graph(d: dict, val: dict[str, int]):
    """The drawing with a value for each result, spider by spider."""
    g, simple, had = zx.Graph(), EdgeType.SIMPLE, EdgeType.HADAMARD
    z = lambda phase=0: g.add_vertex(VertexType.Z, phase=Fraction(phase))  # noqa: E731
    term = lambda m: int(all(val[i] for i in m))  # noqa: E731
    nodes, near, fixes = [z() for _ in d["nodes"]], defaultdict(list), defaultdict(list)
    for x in d["vars"]:
        if x["on"] is None:
            g.add_edge((nodes[x["node"]], z(val[x["id"]])))
        for kind, i in x["on"] or []:
            near[kind, i, x["node"] if kind == "blue" else None].append((VertexType.X, val[x["id"]]))
    for x in d["to"]:
        fixes[tuple(x["e"])].append((VertexType.X if x["pauli"] == "X" else VertexType.Z, term(x["m"])))

    def wire(a, b, on, last=simple):
        for kind, phase in on:
            v = g.add_vertex(kind, phase=Fraction(phase))
            g.add_edge((a, v))
            a = v
        g.add_edge((a, b), last)

    for i, e in enumerate(d["black"]):
        wire(nodes[e["a"]], nodes[e["b"]], near["out", i, None] + fixes["black", i] + near["in", i, None])
    for i, e in enumerate(d["blue"]):
        if e:
            a, b = z(), z()
            g.add_edge((a, b), had)
            wire(nodes[e["a"]], a, near["blue", i, e["a"]])
            wire(nodes[e["b"]], b, near["blue", i, e["b"]])
    for i, s in enumerate(d["states"]):
        on = 1 if s["by"] is None else sum(map(term, s["by"])) % 2
        wire(nodes[s["n"]], z(Fraction(s["k"] * on, 4)), near["state", i, None])
    ends = {"ins": {}, "outs": {}}
    for i, x in enumerate(d["ins"]):
        ends["ins"][x["q"]], a = g.add_vertex(VertexType.BOUNDARY), z()
        g.add_edge((ends["ins"][x["q"]], a), had if x["had"] else simple)
        wire(a, nodes[x["n"]], near["input", i, None])
    for i, x in enumerate(d["outs"]):
        ends["outs"][x["q"]], a, b = g.add_vertex(VertexType.BOUNDARY), z(), z()
        wire(nodes[x["n"]], a, near["output", i, None])
        g.add_edge((a, b), had if x["had"] else simple)
        wire(b, ends["outs"][x["q"]], fixes["output", i])
    g.set_inputs(tuple(v for _, v in sorted(ends["ins"].items())))
    g.set_outputs(tuple(v for _, v in sorted(ends["outs"].items())))
    return g


def equal(f: dict, d: dict, val: dict[str, int]) -> bool:
    g = graph(d, val)
    g.compose(circuit_from_qasm(f["diagram"]["source"]["qasm"]).to_graph().adjoint())
    zx.full_reduce(g)
    return g.num_vertices() == 2 * len(d["ins"]) and all(
        g.connected(a, b) and g.edge_type(g.edge(a, b)) == EdgeType.SIMPLE for a, b in zip(g.inputs(), g.outputs()))


def test_the_drawing_is_the_circuit_for_all_results(drawings):
    rng = random.Random(0)
    for name, (f, d) in drawings.items():
        ids = [x["id"] for x in d["vars"]]
        for val in [dict.fromkeys(ids, 0), dict.fromkeys(ids, 1)] + [{i: rng.randrange(2) for i in ids} for _ in range(3)]:
            assert equal(f, d, val), (name, val)


def test_a_correction_left_out_shows(drawings):
    for name, (f, d) in drawings.items():
        x = next(x for x in d["vars"] if any(x["id"] in c["m"] for c in d["to"]))
        less = {**d, "to": [c for c in d["to"] if x["id"] not in c["m"]]}
        assert not equal(f, less, {y["id"]: int(y is x) for y in d["vars"]}), name


def test_every_spider_is_drawn_in_its_steps(drawings):
    for name, (f, d) in drawings.items():
        cells = {(s["id"], c[2]) for s in f["spiders"] for c in s["cells"]}
        drawn = {(n["v"], n["t"]) for n in d["nodes"]}
        assert {v for v, _ in drawn} == {v for v, _ in cells} and drawn <= cells, name
        wires = sorted(tuple(sorted((d["nodes"][e["a"]]["v"], d["nodes"][e["b"]]["v"]))) for e in d["blue"] if e)
        want = sorted(tuple(sorted((w["a"], w["b"]))) for w in f["diagram"]["wires"] if w["hadamard"])
        assert wires == want, name


def test_every_piece_that_ends_shows_its_measurement(drawings):
    for name, (f, d) in drawings.items():
        on = {e["a"] for e in d["black"]} | {x["n"] for x in d["outs"]}
        assert set(range(len(d["nodes"]))) - on <= {x["node"] for x in d["vars"] if x["on"] is None}, name
        for n in sorted(set(range(len(d["nodes"]))) - on)[:3]:  # and its corrections, in that step, are needed
            x = next(x for x in d["vars"] if x["node"] == n and x["on"] is None)
            assert {c["t"] for c in d["to"] if x["id"] in c["m"]} <= {x["t"]}, (name, x["id"])
            less = {**d, "to": [c for c in d["to"] if c["m"] != [x["id"]]]}
            assert not equal(f, less, {y["id"]: int(y is x) for y in d["vars"]}), (name, x["id"])
