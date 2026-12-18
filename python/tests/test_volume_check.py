"""Spider placement (first version): every placement passes the volume
checker, and the checker catches each kind of broken volume.

Volumes are made with the Rust tool (`target/release/lattice place`); the
tests are skipped if it has not been built (`cargo build --release`).
"""

import copy
import json
import subprocess
from pathlib import Path

import pytest

from lattice.checker import Diagram
from lattice.volume_check import check_volume

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "target/release/lattice"
FIXTURES = ROOT / "crates/lattice-core/tests/fixtures/diagrams"

pytestmark = pytest.mark.skipif(not TOOL.exists(), reason="build the Rust tool first: cargo build --release")


@pytest.fixture(scope="module")
def volumes(tmp_path_factory) -> dict[str, dict]:
    tmp = tmp_path_factory.mktemp("volumes")
    out = {}
    for d in sorted(FIXTURES.glob("*.json")):
        if d.stem.startswith("bench"):
            continue
        p = tmp / f"{d.stem}.vol.json"
        subprocess.run([str(TOOL), "place", str(d), "-o", str(p)], check=True, capture_output=True)
        out[d.stem] = json.loads(p.read_text())
    ext = tmp / "ext.vol.json"
    subprocess.run([str(TOOL), "place", str(FIXTURES / "clifford-q5-s1.json"), "--external-fixes", "-o", str(ext)],
                   check=True, capture_output=True)
    out["clifford-q5-s1-ext"] = json.loads(ext.read_text())
    return out


def test_every_placement_passes(volumes):
    for name, f in volumes.items():
        assert check_volume(f) == [], name


def test_placement_beats_nothing_silly(volumes):
    for name, f in volumes.items():
        assert f["volume"] == f["steps"] * f["board"]["width"] * f["board"]["height"]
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


def test_missing_phase_and_fix_before_t(volumes):
    f, _ = pick(volumes, lambda f, d: any(e["kind"] == "fix" for e in f["injections"]))
    g = copy.deepcopy(f)
    f["injections"] = [e for e in f["injections"] if e["kind"] != "T"]
    assert "Phases" in rules(f)
    fix = next(e for e in g["injections"] if e["kind"] == "fix")
    t = next(e for e in g["injections"] if e["kind"] == "T" and e["spider"] == fix["spider"])
    fix["cell"], t["cell"] = t["cell"], fix["cell"]
    assert "Phases" in rules(g)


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
    f["volume"] = f["steps"] * f["board"]["width"] * f["board"]["height"]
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
