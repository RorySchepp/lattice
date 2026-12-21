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
    assert (sch["format"], sch["version"]) == ("lattice-schedule", 5) and sch["instructions"]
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
        costs = [w] + [0.0] * (len(core.route_features()) - 1)
        sch = core.search(d, route_costs=costs)["schedule"]
        assert check_volume(sch) == [], (name, w)
        assert replay(sch)[0] != "differs", (name, w)
    with pytest.raises(ValueError, match="unknown search option"):
        core.search(d, instructions=False, height_weight=1.0)


def test_auto_t_factories_keeps_the_smallest_volume():
    from lattice_weave import core
    from lattice_weave.volume_check import check_volume
    d = diagram("fusion-q4-s1")
    # One thread: with several, their timing can change which boards are finalists.
    r = core.search(d, t_factories="auto", threads=1)
    auto = r["summary"]["auto_t"]
    for t, v in auto["volumes"].items():
        assert core.search(d, instructions=False, t_factories=int(t), threads=1)["summary"]["volume"] == v
    assert r["summary"]["volume"] == min(auto["volumes"].values())
    assert len(r["board"]["t_ports"]) == auto["t_factories"]
    assert check_volume(r["schedule"]) == []
    b = core.board_auto(d, cols="paired", rows="single", c=6, r=4, inputs=4, outputs=4, period=10)
    assert core.board_check(b) == [] and 1 <= len(b["t_ports"]) <= 16


def test_auto_walk_stops_when_the_volume_stops_dropping():
    from lattice_weave import core
    v = {1: 9, 2: 5, 3: 2, 4: 3, 6: 7, 8: 4, 16: 6}
    got = core._walk_counts(v.get)
    assert got == {8: 4, 4: 3, 2: 5, 16: 6, 3: 2, 6: 7} and core._best_count(got) == 3
    only = core._walk_counts({2: 7}.get)
    assert set(only) == {1, 2, 3, 4, 8, 16} and core._best_count(only) == 2
    assert core._best_count({8: None}) is None


@pytest.mark.parametrize("kind", ["search", "family"])
def test_gui_auto_t_factories(kind):
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    d = app.fixture({"name": "fusion-q3-s1"})
    board = {"kind": kind, "t_factories": "auto", "period": 10, "cols": "paired", "rows": "single", "c": 6, "r": 4}
    if kind == "search":
        board = {k: board[k] for k in ("kind", "t_factories", "period")}
    r = app.run({"diagram": d["id"], "board": board, "order": "all"})
    shown = app.board({"diagram": d["id"], "board": board})
    assert r["t_factories"] == len(shown["board"]["t_ports"]) > 0


def test_auto_with_a_picker_that_cannot_choose():
    from lattice_weave import core
    from lattice_weave.board_model.picker import BuiltinPicker, search_with
    d = diagram("fusion-q3-s1")
    want = core.search(d, instructions=False, t_factories="auto")["summary"]
    got = search_with(d, BuiltinPicker(), instructions=False, t_factories="auto")
    assert got["summary"]["volume"] == want["volume"]
    assert got["picker"]["t_factories"] == want["auto_t"]["t_factories"]


def test_fixed_qubits_get_one_tile_and_pass_both_checks():
    from lattice_weave import core, frontend
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    qasm = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[6];\n'
            "h q[0]; h q[2]; h q[3]; x q[5]; h q[5];\n"
            "cx q[0], q[5]; cx q[2], q[5]; cx q[3], q[5];\n"
            "h q[0]; h q[2]; h q[3];\n")
    c = frontend.circuit_from_qasm(qasm)
    d = frontend.circuit_to_diagram(c, "fusion", "bv6")
    fixed = core.fixed_qubits(d)
    assert sum(fixed) >= 4
    r = core.compile(d, t_factories=2, threads=1)
    b, sch = r["board"], r["schedule"]
    if r["summary"]["candidates"][r["summary"]["best"]]["fixed"]:
        assert all(b["inputs"][q] == b["outputs"][q] for q in range(6) if fixed[q])
    assert core.board_check(b) == []
    assert check_volume(sch) == []
    assert replay(sch)[0] == "equal"
    # The family board takes the same list.
    fb = core.board_family(cols="single", rows="single", c=4, r=4, inputs=6, outputs=6, fixed=fixed, t_factories=0)
    assert core.board_check(fb) == [] and fb["outputs"][1] == fb["inputs"][1]


def test_gui_lists_model_files(tmp_path):
    """The files in each use's folder, and the defaults picked from them."""
    from lattice_weave import serve
    for f in ("board/a.pt", "board/b.pt", "board/notes.txt", "order/order.pt", "order/z.pt",
              "step/s.json", "route/r.json", "loose.pt"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_text("")
    folder = tmp_path.resolve()
    app = serve.App(None, model="b.pt", models=tmp_path)
    s = app.state({})
    names = {k: [p.rsplit("/", 1)[-1] for p in v] for k, v in s["model_files"].items()}
    assert names == {"board": ["a.pt", "b.pt"], "order": ["order.pt", "z.pt"],
                     "step": ["s.json"], "route": ["r.json"]}
    assert s["model"] == str(folder / "board/b.pt")   # a bare name is looked up in the folder
    assert s["order_model"] == str(folder / "order/order.pt")
    assert s["step_weights"] == str(folder / "step/s.json")   # no step.json: the first
    (tmp_path / "board/c.pt").write_text("")   # a new file shows without a restart
    assert str(folder / "board/c.pt") in app.state({})["model_files"]["board"]
    assert serve.App(None, models=tmp_path / "none").model is None


def test_gui_finds_the_repository_models():
    from lattice_weave import serve
    s = serve.App(None).state({})
    assert all(s["model_files"].values())
    assert all(s[k] for k in ("model", "order_model", "step_weights", "route_costs"))


@pytest.mark.parametrize("source,board,order", [
    ({"kind": "random", "random": [3, 20, 5], "level": "fusion"}, {"kind": "search", "t_factories": "auto"}, "all"),
    ({"kind": "qasm", "qasm": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\nt q[1];\n',
      "name": "bell-t", "level": "clifford"}, {"kind": "search", "t_factories": 2, "finalists": 1}, "greedy"),
    ({"kind": "fixture", "name": "fusion-q4-s1"},
     {"kind": "family", "cols": "single", "rows": "single", "c": 6, "r": 3, "t_factories": 2}, "shuffled-7"),
    ({"kind": "qasm", "qasm": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\nt q[0];\ncx q[0],q[1];\nt q[1];\n',
      "name": "walk", "level": "fusion"}, {"kind": "safe", "t_factories": "auto"}, "all"),
    ({"kind": "fixture", "name": "fusion-q4-s1"}, {"kind": "safe", "t_factories": 2}, [3, 0, 1]),
])
def test_gui_compile_job_reports_every_step(source, board, order):
    import time

    from lattice_weave import serve
    app = serve.App(FIXTURES)
    j = app.start({"source": source, "board": board, "order": order, "check": True})["job"]
    for _ in range(1200):
        v = app.progress({"job": j})
        if v["finished"]:
            break
        time.sleep(0.05)
    assert v["finished"] and v["error"] is None, v["error"]
    states = {s["key"]: s for s in v["steps"]}
    assert list(states) == [k for k, _ in serve.STEPS]
    for k, s in states.items():
        assert s["state"] == "done", (k, s)
        assert s["detail"], k
    assert v["run"]["check"]["findings"] == 0
    assert v["run"]["replay"]["status"] in ("equal", "too large")
    assert v["board"] and v["diagram"]


def test_gui_safe_mode_runs_the_safe_pass():
    """The GUI's safe mode packs as ``weave place --safe`` does: no board
    search, the same volume, and the run says it was the safe pass."""
    from lattice_weave import core, serve
    app = serve.App(FIXTURES)
    d = app.fixture({"name": "fusion-q4-s1"})
    r = app.run({"diagram": d["id"], "board": {"kind": "safe", "t_factories": 2}, "order": "all"})
    want = core.safe_compile(json.loads((FIXTURES / "fusion-q4-s1.json").read_text()), t_factories=2)
    assert r["volume"] == want["schedule"]["volume"]
    assert "safe pass" in r["name"]
    b = app.board({"diagram": d["id"], "board": {"kind": "safe", "t_factories": 2}, "order": "all"})
    assert b["label"].startswith("safe pass") and not b["problems"]


def test_gui_compile_job_error_marks_the_step():
    import time

    from lattice_weave import serve
    app = serve.App(FIXTURES)
    j = app.start({"source": {"kind": "qasm", "qasm": "not qasm", "level": "fusion"},
                   "board": {"kind": "search"}, "order": "all"})["job"]
    for _ in range(400):
        v = app.progress({"job": j})
        if v["finished"]:
            break
        time.sleep(0.05)
    assert v["error"]
    assert any(s["state"] == "error" for s in v["steps"])
    with pytest.raises(serve.ApiError):
        app.start({"source": {"kind": "bad"}})
