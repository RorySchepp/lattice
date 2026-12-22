"""The Rust core through its bindings, the ``weave`` command, and the
factory timing rule in the volume checker."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
pytestmark = pytest.mark.skipif(importlib.util.find_spec("lattice_weave._core") is None,
                                reason="build the Rust core first: pip install -e .")


def diagram(name="clifford-q3-s1") -> str:
    return (FIXTURES / f"{name}.json").read_text()


def test_family_board_is_valid_and_has_edge_ports():
    from lattice_weave import core
    b = core.board_family(cols="single", rows="paired", c=3, r=4, inputs=3, t_factories=3)
    assert core.board_check(b) == []
    w, h = b["width"], b["height"]
    assert len(b["t_ports"]) == 3 and all(t["period"] == 10 for t in b["t_ports"])
    assert all(x in (0, w - 1) or y in (0, h - 1) for x, y in (t["pos"] for t in b["t_ports"]))
    bad = copy.deepcopy(b)
    bad["t_ports"][0]["pos"] = [1, 1]
    assert any(p.startswith("B2") for p in core.board_check(bad))


def board(d: dict, c: int = 6, r: int = 6, **spec):
    from lattice_weave import core
    return core.board_family(c=c, r=r, inputs=len(d["inputs"]), **{"t_factories": 2, **spec})


def test_pack_says_why_it_fails():
    from lattice_weave import core
    d = json.loads(diagram())
    b, order = board(d), core.greedy_order(d)
    with pytest.raises(ValueError, match="over the limit"):
        core.pack(d, b, order, max_steps=1)
    with pytest.raises(ValueError, match="board is invalid: B3"):
        core.pack(d, {**b, "inputs": [[1, 1]] * len(b["inputs"])}, order)


def test_factory_period_is_used_and_checked():
    """Two T states from one factory closer than its period are refused."""
    from lattice_weave import core
    from lattice_weave.volume_check import check_volume
    d = json.loads(diagram())
    sch = core.pack(d, board(d, t_factories=1, period=4), core.greedy_order(d), instructions=False)
    assert sch["board"]["t_ports"][0]["period"] == 4 and check_volume(sch) == []
    assert sum(e["kind"] == "T" for e in sch["injections"]) >= 2
    sch["board"]["t_ports"][0]["period"] = sch["steps"] + 5
    assert any(f["rule"] == "Phases" for f in check_volume(sch))


def test_cli_place_and_viz(tmp_path, capsys):
    from lattice_weave.cli import main
    d = str(FIXTURES / "fusion-q3-s1.json")
    s, v, lay = tmp_path / "s.json", tmp_path / "v.html", tmp_path / "l.html"
    assert main(["place", d, "-o", str(s), "--check"]) == 0
    sch = json.loads(s.read_text())
    assert (sch["format"], sch["version"]) == ("lattice-schedule", 5) and sch["instructions"]
    assert main(["viz", str(s), "-o", str(v)]) == 0 and "lattice-data" in v.read_text()
    assert main(["viz", str(s), str(s), "-o", str(lay)]) == 0
    capsys.readouterr()
    assert main(["place", d, "--order", "greedy-random", "--seed", "3", "--check", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["findings"] == [] and out["replay"][0] == "equal" and out["summary"]["order"].endswith("(seed 3)")
    assert main(["place", d, "--model", str(tmp_path / "none.npz")]) == 1
    assert "none.npz" in capsys.readouterr().err


def test_bench_reports_every_diagram(tmp_path, capsys):
    from lattice_weave.cli import main
    out = tmp_path / "r.json"
    assert main(["bench", "--only", "fusion-q2", "-o", str(out)]) == 0
    rows = json.loads(out.read_text())["results"]
    assert len(rows) >= 2 and all(x["findings"] == 0 and x["replay"] == "equal" for x in rows)
    assert "0 failed" in capsys.readouterr().out


def test_a_qubit_that_only_passes_through():
    """One spider holding both its input and its output packs and checks."""
    from lattice_weave import frontend, models, single
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    qasm = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[6];\n'
            "h q[0]; h q[2]; h q[3]; x q[5]; h q[5];\n"
            "cx q[0], q[5]; cx q[2], q[5]; cx q[3], q[5];\n"
            "h q[0]; h q[2]; h q[3];\n")
    d = frontend.circuit_to_diagram(frontend.circuit_from_qasm(qasm), "fusion", "bv6")
    assert sum(i["spider"] == o["spider"] for i, o in zip(d["inputs"], d["outputs"])) >= 4
    sch = single.compile_safe(d, single.load_scorer(models.default()))["schedule"]
    assert check_volume(sch) == [] and replay(sch)[0] == "equal"


def test_diagram_features():
    from lattice_weave.board_model import features, spiders
    d = json.loads(diagram("clifford-q4-s1"))
    f = features.diagram_features(d)
    assert list(f) == features.DIAGRAM_FEATURES
    assert (f["spiders"], f["wires"], f["t_spiders"]) == (9, 14, 5)
    assert (f["inputs"], f["outputs"], f["clifford"]) == (4, 4, 1)
    # Every wire crosses at least one cut; none crosses more than all wires.
    assert 1 <= f["cut_max"] <= f["wires"]
    # A chain of the gflow dependencies is at least two spiders long here
    # (spider 0 corrects 2, 5 and 7), and T depth is within it.
    assert 2 <= f["flow_depth"] <= f["spiders"] and 0 < f["t_depth"] <= f["flow_depth"]
    g = spiders.graph(d)
    assert len(g.x) == 9 and all(len(row) == len(spiders.SPIDER_FEATURES) for row in g.x)
    assert len(g.wires) == 14 and all(a < b for a, b in g.flow)  # gflow dependencies point later in the order
    col = spiders.SPIDER_FEATURES.index("input")
    assert {v for v, row in enumerate(g.x) if row[col] == 1.0} == {x["spider"] for x in d["inputs"]}
