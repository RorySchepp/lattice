"""The compile (``single``) with the installed board network and the GUI
that runs it (``serve``)."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("lattice_weave._core") is None,
                                reason="the Rust core is not built")

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
PICKER = ROOT / "models/board/board-net.npz"


def diagram(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def wait(app, job: int) -> dict:
    for _ in range(2400):
        v = app.progress({"job": job})
        if v["finished"]:
            return v
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


@pytest.mark.parametrize("name", ["fusion-q2-s0", "clifford-q4-s1", "fusion-q5-s2", "bench20-clifford"])
def test_safe_single_pass_finishes_on_a_safe_board(name):
    from lattice_weave import core, single
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    d = diagram(name)
    r = single.compile_safe(d, single.load_scorer(PICKER))
    sm, b = r["summary"], r["board"]
    slots = sum(row.count("S") for row in b["tiles"])
    assert sm["need"] <= slots <= single.MAX_SIZE * sm["need"]
    assert core.board_check(b) == []
    assert check_volume(r["schedule"]) == []
    # The board leaves the outputs free; the schedule says where each ended.
    outs = r["schedule"]["board"]["outputs"]
    assert b["outputs"] == [] and len({tuple(p) for p in outs}) == len(outs) == len(d["outputs"])
    assert all(b["tiles"][y][x] == "S" for x, y in outs)
    assert replay(r["schedule"])[0] in ("equal", "too large")
    again = single.compile_safe(d, single.load_scorer(PICKER), instructions=False)
    assert again["schedule"]["volume"] == r["schedule"]["volume"]


def test_safe_keys_are_valid_and_in_range():
    from lattice_weave import core, single
    from lattice_weave.board_model import space
    d = diagram("fusion-q4-s1")
    _, need = single.need_slots(d, core.greedy_order(json.dumps(d)))
    keys = single.safe_keys(d, need, [2, 4])
    assert keys and {k["t_factories"] for k in keys} == {2, 4}
    for k in keys[::7]:
        assert need <= k["c"] * k["r"] <= 3 * need
        b = space.board(d, k, k["t_factories"], 10)
        assert b is not None and b["outputs"] == []


def test_gui_lists_network_files(tmp_path):
    from lattice_weave import serve
    for f in ("board/a.npz", "board/b.npz", "board/old.pt", "board/notes.txt"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_text("")
    folder = tmp_path.resolve()
    app = serve.App(None, model="b.npz", models=tmp_path)
    s = app.state({})
    assert [p.rsplit("/", 1)[-1] for p in s["model_files"]] == ["a.npz", "b.npz"]
    assert s["model"] == str(folder / "board/b.npz")
    assert serve.App(None, models=tmp_path).model == str(folder / "board/a.npz")
    assert serve.App(None, models=tmp_path / "none").model is None
    (tmp_path / "board/board-net.npz").write_text("")
    assert serve.App(None, models=tmp_path).model == str(folder / "board/board-net.npz")


@pytest.mark.parametrize("source", [
    {"kind": "fixture", "name": "fusion-q4-s1"},
    {"kind": "random", "random": [3, 20, 5], "level": "fusion"},
    {"kind": "qasm", "qasm": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\nt q[1];\n',
     "name": "bell-t", "level": "clifford"},
])
def test_gui_compile_job_reports_every_step(source):
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    v = wait(app, app.start({"source": source, "check": True})["job"])
    assert v["error"] is None, v["error"]
    states = {s["key"]: s for s in v["steps"]}
    assert list(states) == [k for k, _ in serve.STEPS]
    for k, s in states.items():
        assert s["state"] == "done", (k, s)
        assert s["detail"], k
    assert v["run"]["check"]["findings"] == 0
    assert v["run"]["replay"]["status"] in ("equal", "too large")
    assert v["board"] and v["diagram"]


def test_gui_runs_the_safe_single_pass():
    from lattice_weave import serve, single
    app = serve.App(FIXTURES, model=str(PICKER))
    d = app.fixture({"name": "clifford-q5-s1"})
    r = app.run({"diagram": d["id"]})
    want = single.compile_safe(diagram("clifford-q5-s1"), single.load_scorer(PICKER), instructions=False)
    assert r["volume"] == want["schedule"]["volume"]
    assert r["board"] == want["summary"]["label"]
    with pytest.raises(serve.ApiError, match="no board network"):
        app.run({"diagram": d["id"], "model": "/no/such/picker.npz"})


def test_gui_free_t_states():
    """The page starts with free T states: S fixes off the board, the volume
    the board's alone; the factories are a choice away."""
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    s = app.state({})
    free = next(p for p in s["model_files"] if p in s["free_files"])
    assert s["t_states"] == "free" and s["model"] not in s["free_files"]
    assert serve.App(FIXTURES, model=str(PICKER)).state({})["t_states"] == "factories"
    source = {"kind": "fixture", "name": "fusion-q4-s1"}
    v = wait(app, app.start({"source": source, "check": True, "model": free, "t_states": "free"})["job"])
    r = v["run"]
    assert v["error"] is None and r["free_t"] and r["volume"] == r["width"] * r["height"] * r["steps"]
    assert r["check"]["findings"] == 0 and r["replay"]["status"] == "equal"
    assert {e["kind"] for e in app.runs[-1]["file"]["injections"]} <= {"T", "S"}
    v = wait(app, app.start({"source": source, "model": s["model"], "t_states": "factories"})["job"])
    assert v["error"] is None and not v["run"]["free_t"] and v["run"]["t_factories"]
    v = wait(app, app.start({"source": source, "model": s["model"], "t_states": "free"})["job"])
    assert "not trained for free T states" in v["error"]


def test_gui_compile_job_error_marks_the_step():
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    v = wait(app, app.start({"source": {"kind": "qasm", "qasm": "not qasm", "level": "fusion"}})["job"])
    assert v["error"]
    assert any(s["state"] == "error" for s in v["steps"])
    with pytest.raises(serve.ApiError):
        app.start({"source": {"kind": "bad"}})


@pytest.mark.parametrize("kind", ["greedy", "greedy-random"])
def test_every_order_finishes_on_its_safe_board(kind):
    from lattice_weave import single
    from lattice_weave.volume_check import check_volume
    d = diagram("clifford-q4-s2")
    o = single.order_for(d, kind, seed=3)
    assert sorted(o) == list(range(len(d["spiders"])))
    ins = sorted({b["spider"] for b in d["inputs"]})
    assert o[:len(ins)] == ins
    r = single.compile_safe(d, single.load_scorer(PICKER), order=kind, seed=3)
    assert check_volume(r["schedule"]) == []
    with pytest.raises(ValueError, match="unknown"):
        single.order_for(d, "step")


def test_gui_order_choices():
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    d = app.fixture({"name": "fusion-q4-s1"})
    assert app.run({"diagram": d["id"]})["name"] == "fusion-q4-s1"
    r = app.run({"diagram": d["id"], "order": "greedy-random", "seed": 7})
    assert r["name"] == "fusion-q4-s1 · greedy with random ties (seed 7)"
    with pytest.raises(serve.ApiError, match="spider order is one of"):
        app.run({"diagram": d["id"], "order": "step"})


def test_every_candidate_board_has_a_route_for_everything():
    from lattice_weave import core, single
    from lattice_weave.board_model import space
    d = diagram("fusion-q4-s1")
    _, need = single.need_slots(d, core.greedy_order(d))
    for k in single.safe_keys(d, need, [1, 4])[::5]:
        b = space.board(d, k, k["t_factories"], 10)
        assert sum(row.count("S") for row in b["tiles"]) >= need and b["t_ports"]
        core.fresh_needs(b)  # raises if a connection has none


def test_inputs_are_spread_over_the_slots():
    from lattice_weave import core
    from lattice_weave.board_model import inputs
    d = diagram("fusion-q4-s1")
    b = core.board_family(c=5, r=5, inputs=4, t_factories=2)
    x = inputs.place(d, b)
    assert core.board_check(x) == [] and x["tiles"] == b["tiles"]
    at = x["inputs"]
    apart = [abs(p[0] - q[0]) + abs(p[1] - q[1]) for i, p in enumerate(at) for q in at[:i]]
    assert len(at) == 4 and min(apart) >= 8
    with pytest.raises(ValueError, match="slots"):
        inputs.place(d, core.board_family(c=1, r=3, inputs=3, t_factories=1))
