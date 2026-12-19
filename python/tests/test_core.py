"""The Rust core through its bindings, the ``weave`` CLI, and the factory
timing rule in the volume checker."""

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
    b = core.board_family(cols="single", rows="paired", c=3, r=4, inputs=3, outputs=3, t_factories=3)
    assert core.board_check(b) == []
    w, h = b["width"], b["height"]
    assert len(b["t_ports"]) == 3 and all(t["period"] == 10 for t in b["t_ports"])
    assert all(x in (0, w - 1) or y in (0, h - 1) for x, y in (t["pos"] for t in b["t_ports"]))
    bad = copy.deepcopy(b)
    bad["t_ports"][0]["pos"] = [1, 1]
    assert any(p.startswith("B2") for p in core.board_check(bad))


def test_given_order_and_failures():
    from lattice_weave import core
    d = diagram()
    b = core.search(d, instructions=False)["board"]
    n = len(json.loads(d)["spiders"])
    a = core.place(d, b, given=list(range(n)), instructions=False)
    i = core.place(d, b, order="index", instructions=False)
    assert (a["steps"], a["volume"]) == (i["steps"], i["volume"]) and a["order"] == "given"
    with pytest.raises(ValueError):
        core.place(d, b, order="greedy", max_steps=1)
    assert set(core.portfolio()) >= {"greedy", "frontier", "index"}


def test_search_uses_the_given_t_factories_and_checks():
    from lattice_weave import core
    from lattice_weave.schedule_replay import check
    from lattice_weave.volume_check import check_volume
    r = core.search(diagram(), t_factories=3, period=4)
    sch = r["schedule"]
    assert len(sch["board"]["t_ports"]) == 3
    assert all(t["period"] == 4 for t in sch["board"]["t_ports"])
    assert check_volume(sch) == []
    assert check(sch)[0] == "equal"


def test_factory_period_is_checked():
    """Two T states from one factory closer than its period are refused."""
    from lattice_weave import core
    from lattice_weave.volume_check import check_volume
    sch = core.search(diagram(), instructions=False)["schedule"]
    ts = [e for e in sch["injections"] if e["kind"] == "T"]
    assert len(ts) >= 2
    sch["board"]["t_ports"][ts[0]["source"]]["period"] = sch["steps"] + 5
    assert any(f["rule"] == "Phases" for f in check_volume(sch))


def test_cli_place_and_viz(tmp_path):
    from lattice_weave.cli import main
    s, b, v, lay = tmp_path / "s.json", tmp_path / "b.json", tmp_path / "v.html", tmp_path / "l.html"
    assert main(["place", str(FIXTURES / "fusion-q3-s1.json"), "-o", str(s), "--board-out", str(b), "--check"]) == 0
    sch = json.loads(s.read_text())
    assert (sch["format"], sch["version"]) == ("lattice-schedule", 4) and sch["instructions"]
    assert main(["board", "check", str(b)]) == 0
    assert main(["place", str(FIXTURES / "fusion-q3-s1.json"), "--board", str(b), "--order", "greedy", "-o", str(s)]) == 0
    assert main(["viz", str(s), "-o", str(v)]) == 0 and "lattice-data" in v.read_text()
    assert main(["viz", str(s), str(s), "-o", str(lay)]) == 0


@pytest.mark.parametrize("name", ["fusion-q4-s1", "clifford-q4-s2"])
def test_weighted_routing_passes_both_checks(name):
    from lattice_weave import core
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    d = diagram(name)
    for w in (0.0, 1.0):
        sch = core.search(d, height_weight=w)["schedule"]
        assert check_volume(sch) == [], (name, w)
        assert replay(sch)[0] != "differs", (name, w)
    with pytest.raises(ValueError, match="height_weight"):
        core.search(d, instructions=False, height_weight=-1.0)
