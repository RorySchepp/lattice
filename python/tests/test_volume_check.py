"""Spider placement (first version): every placement passes the volume
checker, and the checker catches each kind of broken volume.

Volumes are made with the Rust tool (`target/release/weave place`); the
tests are skipped if it has not been built (`cargo build --release`).
"""

import copy
import json
import subprocess
from pathlib import Path

import pytest

from lattice_weave.readers import Diagram
from lattice_weave.volume_check import check_volume

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "target/release/weave"
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"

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


def test_hadamard_pipes_touch_no_block_with_equal_x_and_y_letters(volumes):
    """With recolouring and boxes (the default), most wires are plain and
    no Hadamard pipe touches a block whose x and y letters agree (the
    blocks TQEC cannot put a Hadamard pipe on)."""
    had = total = 0
    for name, f in volumes.items():
        kind = {tuple(c): k for sp in f["spiders"] for c, k in zip(sp["cells"], sp["kinds"])}
        for w in f["wires"]:
            total += 1
            if w["hadamard"]:
                had += 1
                for c in (w["a"], w["b"]):
                    k = kind[tuple(c)]
                    assert k[0] != k[1], (name, c, k)
                assert "box" in w, name
    assert had < total / 4


def test_wrong_spider_colour_is_caught(volumes):
    f, _ = pick(volumes, lambda f, d: any(c == "X" for c in d.colour))
    s = next(s for s in f["diagram"]["spiders"] if s["colour"] == "X")
    s["colour"] = "Z"
    assert "Meaning" in rules(f)


def test_without_recolouring_or_boxes_the_volume_still_checks(tmp_path):
    for name in ("clifford-q4-s1", "fusion-q3-s1"):
        p = tmp_path / f"{name}.json"
        subprocess.run([str(TOOL), "place", str(FIXTURES / f"{name}.json"), "--no-recolour", "--no-boxes",
                        "-o", str(p)], check=True, capture_output=True)
        f = json.loads(p.read_text())
        assert check_volume(f) == []
        assert all(s["colour"] == "Z" for s in f["diagram"]["spiders"])


def test_a_recoloured_diagram_packs_again(volumes, tmp_path):
    """The diagram inside a volume (recoloured) is read back by the packer
    as the same diagram."""
    f, _ = pick(volumes, lambda f, d: any(c == "X" for c in d.colour))
    d = tmp_path / "d.json"
    d.write_text(json.dumps(f["diagram"]))
    p = tmp_path / "again.json"
    subprocess.run([str(TOOL), "place", str(d), "-o", str(p)], check=True, capture_output=True)
    g = json.loads(p.read_text())
    assert check_volume(g) == []
    assert [s["colour"] for s in g["diagram"]["spiders"]] == [s["colour"] for s in f["diagram"]["spiders"]]
