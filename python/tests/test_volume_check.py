"""Every pack passes the volume
checker, and the checker catches each kind of broken volume.

Volumes are made by the Rust core (``lattice_weave._core``); the tests are
skipped if it has not been built (``pip install -e .``).
"""

import copy
import json
import importlib.util
from pathlib import Path

import pytest

from lattice_weave.readers import Diagram
from lattice_weave.volume_check import check_volume

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
HAS_CORE = importlib.util.find_spec("lattice_weave._core") is not None

pytestmark = pytest.mark.skipif(not HAS_CORE, reason="build the Rust core first: pip install -e .")


def test_every_placement_passes(volumes):
    for name, f in volumes.items():
        assert check_volume(f) == [], name


def cost(f):
    b = f["board"]
    return f["steps"] * b["width"] * b["height"]


def test_older_files(volumes):
    """A version 5 file made with free T states still passes; one made with T
    factories says so."""
    f, _ = pick(volumes, lambda f, d: f["board"]["t_ports"])
    f["version"], f["board"]["version"], f["board"]["free_t"] = 5, 4, True
    for t in f["board"]["t_ports"]:
        t["period"] = 1
    assert check_volume(f) == []
    f["board"]["free_t"] = False
    assert "T factories" in check_volume(f)[0]["message"]


def test_placement_beats_nothing_silly(volumes):
    for name, f in volumes.items():
        assert f["volume"] == cost(f)
        assert f["cells_used"] <= f["volume"]


def rules(f) -> set[str]:
    return {x["rule"] for x in check_volume(f)}


def pick(volumes, pred):
    for name in sorted(volumes):
        f = volumes[name]
        d = Diagram(f["diagram"])
        if pred(f, d):
            return copy.deepcopy(f), d
    pytest.skip("no fixture fits this mutation")


def test_cell_owned_twice(volumes):
    f, _ = pick(volumes, lambda f, d: True)
    f["spiders"][1]["cells"].append(f["spiders"][0]["cells"][0])
    assert "Structure" in rules(f)


def test_region_cut_in_two(volumes):
    def has_middle(f, d):
        return any(len(s["cells"]) >= 3 for s in f["spiders"])
    f, _ = pick(volumes, has_middle)
    s = next(s for s in f["spiders"] if len(s["cells"]) >= 3)
    # Drop every pipe of one cell that has two or more: the region falls apart.
    deg = {}
    for p, q in s["pipes"]:
        deg[tuple(p)] = deg.get(tuple(p), 0) + 1
        deg[tuple(q)] = deg.get(tuple(q), 0) + 1
    c = max(deg, key=deg.get)
    s["pipes"] = [pq for pq in s["pipes"] if tuple(pq[0]) != c and tuple(pq[1]) != c]
    assert "Structure" in rules(f)


def test_pipe_between_far_cells(volumes):
    f, _ = pick(volumes, lambda f, d: any(len(s["cells"]) >= 3 for s in f["spiders"]))
    s = next(s for s in f["spiders"] if len(s["cells"]) >= 3)
    a, b = s["cells"][0], s["cells"][-1]
    if sum(abs(x - y) for x, y in zip(a, b)) == 1:
        pytest.skip("cells touch")
    s["pipes"].append([a, b])
    assert "Structure" in rules(f)


def test_missing_and_doubled_wire(volumes):
    f, _ = pick(volumes, lambda f, d: len(f["wires"]) >= 2)
    g = copy.deepcopy(f)
    f["wires"].pop()
    assert "Wires" in rules(f)
    g["wires"].append(g["wires"][0])
    assert "Wires" in rules(g)


def test_wire_between_wrong_cells(volumes):
    f, _ = pick(volumes, lambda f, d: len(f["wires"]) >= 1)
    e = f["wires"][0]
    e["a"], e["b"] = e["b"], e["a"]
    assert "Wires" in rules(f)


def test_t_injected_too_early(volumes):
    def ok(f, d):
        return any(e["kind"] == "T" and d.r10[e["spider"]] for e in f["injections"])
    f, d = pick(volumes, ok)
    e = next(e for e in f["injections"] if e["kind"] == "T" and d.r10[e["spider"]])
    # Pretend a predecessor runs on past the T: give it a cell at the T's step.
    s = min(d.r10[e["spider"]])
    t = e["cell"][2]
    sp = f["spiders"][s]
    last = max(sp["cells"], key=lambda c: c[2])
    for z in range(last[2] + 1, t + 1):
        new = [last[0], last[1], z]
        sp["cells"].append(new)
        sp["pipes"].append([[last[0], last[1], z - 1], new])
    assert "Flow" in rules(f)


def test_missing_phase_and_fix_on_the_board(volumes):
    f, _ = pick(volumes, lambda f, d: any(e["kind"] == "T" for e in f["injections"]))
    g = copy.deepcopy(f)
    f["injections"] = [e for e in f["injections"] if e["kind"] != "T"]
    assert "Phases" in rules(f)
    t = next(e for e in g["injections"] if e["kind"] == "T")
    g["injections"].append({**t, "kind": "fix"})
    assert "Phases" in rules(g)


def test_a_port_is_empty_in_step_1():
    """A T port has its first state in step 2."""
    from lattice_weave import core
    from lattice_weave.board_model import inputs
    d = json.loads((FIXTURES / "fusion-q2-s0.json").read_text())
    f = core.pack(d, inputs.place(d, core.board_family(c=4, r=4, inputs=2)), core.greedy_order(d), instructions=False)
    assert check_volume(f) == []
    first = min(e["cell"][2] for e in f["injections"] if e["kind"] == "T")
    for e in f["injections"]:
        if e["kind"] == "T" and e["cell"][2] == first:
            e["cell"][2] = 1
    assert any("from the second on" in x["message"] for x in check_volume(f))


def test_port_used_twice_in_a_step(volumes):
    def ok(f, d):
        return sum(e["kind"] == "T" for e in f["injections"]) >= 2
    f, _ = pick(volumes, ok)
    ts = [e for e in f["injections"] if e["kind"] == "T"]
    ts[1]["source"] = ts[0]["source"]
    ts[1]["cell"] = ts[0]["cell"]
    assert "Phases" in rules(f)


def test_boundaries_and_cost(volumes):
    f, _ = pick(volumes, lambda f, d: len(d.outputs) >= 1)
    g = copy.deepcopy(f)
    f["steps"] += 1
    f["volume"] = cost(f)
    assert "Boundary" in rules(f)
    g["volume"] += 1
    assert "Cost" in rules(g)


def test_r13_order(volumes):
    def ok(f, d):
        return any(d.r13[v] for v in range(d.n))
    f, d = pick(volumes, ok)
    v = next(v for v in range(d.n) if d.r13[v])
    s = max(d.r13[v], key=lambda s: max(c[2] for c in f["spiders"][s]["cells"]))
    # Stretch the predecessor past v's end.
    end_v = max(c[2] for c in f["spiders"][v]["cells"])
    sp = f["spiders"][s]
    last = max(sp["cells"], key=lambda c: c[2])
    for z in range(last[2] + 1, end_v + 2):
        sp["cells"].append([last[0], last[1], z])
        sp["pipes"].append([[last[0], last[1], z - 1], [last[0], last[1], z]])
    assert "Flow" in rules(f)


# Block rules and meaning.

def test_every_cell_has_a_block_type(volumes):
    for name, f in volumes.items():
        for s in f["spiders"]:
            assert len(s["kinds"]) == len(s["cells"]), name


def test_missing_block_types(volumes):
    f, _ = pick(volumes, lambda f, d: True)
    for s in f["spiders"]:
        del s["kinds"]
    msgs = [x["message"] for x in check_volume(f)]
    assert any("no block types" in m for m in msgs)


def test_invalid_block_type(volumes):
    f, _ = pick(volumes, lambda f, d: True)
    f["spiders"][0]["kinds"][0] = "XXX"
    assert "Blocks" in rules(f)


def _cells_with_pipe_axis(f, axis):
    for s in f["spiders"]:
        for p, q in s["pipes"]:
            if p[axis] != q[axis]:
                yield s, p


def test_link_along_odd_axis(volumes):
    f, _ = pick(volumes, lambda f, d: any(True for _ in _cells_with_pipe_axis(f, 2)))
    s, c = next(_cells_with_pipe_axis(f, 2))
    i = s["cells"].index(c)
    s["kinds"][i] = "ZZX"  # odd axis t, but the cell has a t pipe
    msgs = [x["message"] for x in check_volume(f)]
    assert any("odd axis" in m for m in msgs)


def test_pipe_letters_must_match(volumes):
    f, _ = pick(volumes, lambda f, d: any(s["pipes"] for s in f["spiders"]))
    s = next(s for s in f["spiders"] if s["pipes"])
    i = s["cells"].index(s["pipes"][0][0])
    s["kinds"][i] = "".join("Z" if x == "X" else "X" for x in s["kinds"][i])
    assert "Blocks" in rules(f)


def test_colour_swap_is_not_the_diagram(volumes):
    # Every block's letters swapped: the block rules still hold, but every
    # spider becomes an X spider and the boundaries turn.
    f, _ = pick(volumes, lambda f, d: True)
    for s in f["spiders"]:
        s["kinds"] = ["".join("Z" if x == "X" else "X" for x in k) for k in s["kinds"]]
    assert rules(f) == {"Meaning"}


def test_input_orientation(volumes):
    f, _ = pick(volumes, lambda f, d: len(d.inputs) > 0)
    f["diagram"]["inputs"][0]["hadamard"] = not f["diagram"]["inputs"][0]["hadamard"]
    assert "Meaning" in rules(f)


def test_wire_type(volumes):
    f, _ = pick(volumes, lambda f, d: len(d.wires) > 0)
    w = f["diagram"]["wires"][f["wires"][0]["wire"]]
    w["hadamard"] = not w["hadamard"]
    assert "Blocks" in rules(f)
