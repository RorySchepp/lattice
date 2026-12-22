"""The safe single pass (``single``), its torch-free board picker
(``board_model.npgraph``) and the GUI that runs it (``serve``)."""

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
PICKER = ROOT / "models/board/board-graph.npz"


def diagram(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def wait(app, job: int) -> dict:
    for _ in range(2400):
        v = app.progress({"job": job})
        if v["finished"]:
            return v
        time.sleep(0.05)
    raise AssertionError("the job did not finish")


def test_numpy_picker_matches_pytorch():
    """The shipped .npz is the shipped .pt, and both give the same scores."""
    pytest.importorskip("torch")
    from lattice_weave import core, single
    from lattice_weave.board_model import graph_model
    net = graph_model.load(ROOT / "models/board/board-graph.pt")
    sc = single.load_scorer(PICKER)
    for name in ("fusion-q4-s1", "clifford-q6-s2", "bench20-fusion"):
        d = diagram(name)
        _, need = single.need_slots(d, core.greedy_order(json.dumps(d)))
        keys = single.safe_keys(d, need, [1, 2, 8])
        mine = sc.predict(d, keys)
        theirs, _ = graph_model.predict(net, d, keys, 0, 10, [k["t_factories"] for k in keys])
        assert max(abs(a - b) for a, b in zip(mine, theirs)) < 1e-4
        assert min(range(len(mine)), key=mine.__getitem__) == min(range(len(theirs)), key=theirs.__getitem__)


def test_save_writes_the_numpy_picker(tmp_path):
    pytest.importorskip("torch")
    from lattice_weave.board_model import graph_model, npgraph
    net = graph_model.BoardGraphNet(hidden=8, layers=1, heads=2)
    graph_model.save(net, tmp_path / "g.pt", meta={"t_factories_seen": [2, 4]})
    sc = npgraph.Scorer(tmp_path / "g.npz")
    assert sc.t_counts() == [2, 4]
    d = diagram("fusion-q3-s0")
    key = {"cols": "single", "rows": "single", "c": 4, "r": 4, "width": 8, "height": 9, "t_factories": 2}
    got = sc.predict(d, [key])
    want, _ = graph_model.predict(net, d, [key], 0, 10, [2])
    assert abs(got[0] - want[0]) < 1e-4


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
        b = space.board(d, k, k["t_factories"], 10, free_outputs=True)
        assert b is not None and b["outputs"] == []


def test_gui_lists_picker_files(tmp_path):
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
    assert serve.App(None).model == str(PICKER)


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
    app = serve.App(FIXTURES)
    d = app.fixture({"name": "clifford-q5-s1"})
    r = app.run({"diagram": d["id"]})
    # The learned picker and router weights are the defaults; the greedy order,
    # as this picker does not judge orders.
    want = single.compile_safe(diagram("clifford-q5-s1"), single.load_scorer(PICKER), instructions=False)
    assert r["volume"] == want["schedule"]["volume"]
    assert r["board"] == want["summary"]["label"]
    with pytest.raises(serve.ApiError, match="no board picker"):
        app.run({"diagram": d["id"], "model": "/no/such/picker.npz"})


def test_gui_compile_job_error_marks_the_step():
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    v = wait(app, app.start({"source": {"kind": "qasm", "qasm": "not qasm", "level": "fusion"}})["job"])
    assert v["error"]
    assert any(s["state"] == "error" for s in v["steps"])
    with pytest.raises(serve.ApiError):
        app.start({"source": {"kind": "bad"}})


@pytest.mark.parametrize("kind", ["greedy", "greedy-random", "frontier", "flow", "learned", "given"])
def test_every_order_finishes_on_its_safe_board(kind):
    from lattice_weave import single
    from lattice_weave.volume_check import check_volume
    d = diagram("clifford-q4-s2")
    om = single.load_order_model(ROOT / "models/order/order.npz")
    o = single.order_for(d, kind, seed=3, given=[7, 5], model=om)
    assert sorted(o) == list(range(len(d["spiders"])))
    ins = sorted({b["spider"] for b in d["inputs"]})
    assert o[:len(ins)] == ins
    r = single.compile_safe(d, single.load_scorer(PICKER), order=kind, seed=3, given=[7, 5], order_model=om)
    assert check_volume(r["schedule"]) == []
    if kind == "given":
        assert o[len(ins):len(ins) + 2] == [x for x in (7, 5) if x not in ins][:2]


def test_order_choices_refuse_bad_input():
    from lattice_weave import single
    d = diagram("fusion-q2-s0")
    with pytest.raises(ValueError, match="no spider"):
        single.order_for(d, "given", given=[999])
    with pytest.raises(ValueError, match="order model"):
        single.order_for(d, "learned")
    with pytest.raises(ValueError, match="unknown"):
        single.order_for(d, "step")


def test_numpy_order_model_matches_pytorch(tmp_path):
    torch = pytest.importorskip("torch")
    from lattice_weave.order_model import features, nporder, policy
    net = policy.load(ROOT / "models/order/order.pt")
    m = nporder.OrderModel(ROOT / "models/order/order.npz")
    for name in ("fusion-q4-s1", "bench20-clifford"):
        d = diagram(name)
        g = features.graph(d, None, 0, 10)
        with torch.no_grad():
            want = net(policy.Batch([g])).numpy()
        assert abs(want - m.scores(d)).max() < 1e-4
    # Saving a model writes the .npz too.
    small = policy.OrderNet(len(g.x[0]), hidden=8, layers=1)
    policy.save(small, tmp_path / "o.pt")
    assert nporder.OrderModel(tmp_path / "o.npz").order(diagram("fusion-q3-s0"))


def test_gui_order_choices():
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    s = app.state({})
    assert s["order_model"].endswith("order.npz") and set(s["orders"]) >= {"greedy", "learned", "given"}
    d = app.fixture({"name": "fusion-q4-s1"})
    r = app.run({"diagram": d["id"], "order": "frontier"})
    assert "frontier" in r["name"]
    r = app.run({"diagram": d["id"], "order": "learned"})
    assert "learned" in r["name"]
    r = app.run({"diagram": d["id"]})
    assert r["name"] == "fusion-q4-s1"
    with pytest.raises(serve.ApiError, match="spider order is one of"):
        app.run({"diagram": d["id"], "order": "step"})
    with pytest.raises(serve.ApiError, match="no order model"):
        app.run({"diagram": d["id"], "order": "learned", "order_model": "/no/such.npz"})
    with pytest.raises(serve.ApiError, match="no spider"):
        app.run({"diagram": d["id"], "order": "given", "given": [999]})


def test_every_picker_board_meets_the_safety_criterion():
    from lattice_weave import core, single
    from lattice_weave.board_model import space
    d = diagram("fusion-q4-s1")
    _, need = single.need_slots(d, core.greedy_order(json.dumps(d)))
    for k in single.safe_keys(d, need, [1, 4]):
        assert single.safety(d, space.board(d, k, k["t_factories"], 10, free_outputs=True), need) == []


def test_user_boards_safe_and_not():
    from lattice_weave import core, single
    from lattice_weave.volume_check import check_volume
    d = diagram("fusion-q4-s1")
    big = single.user_board(d, {"kind": "size", "c": 8, "r": 8, "t_factories": 2})
    r = single.compile_safe(d, None, board=big)
    assert r["summary"]["unsafe"] == [] and check_volume(r["schedule"]) == []
    # The same board from a file; its output tiles are not used.
    f = core.board_family(cols="single", rows="single", c=8, r=8, inputs=4, outputs=4, t_factories=2)
    assert single.user_board(d, {"kind": "file", "text": json.dumps(f)})["outputs"] == []
    notes = {}
    tight = single.user_board(d, {"kind": "size", "c": 2, "r": 3, "t_factories": 2})
    om = single.load_order_model(ROOT / "models/order/order.npz")
    r = single.compile_safe(d, None, board=tight, order="learned", order_model=om,
                            report=lambda k, detail, note="": notes.update({k: note}))
    assert "6 slots" in r["summary"]["unsafe"][0] and "Not a safe board" in notes["board"]
    assert check_volume(r["schedule"]) == []
    # Slots packed solid: no lanes beside the middle one.
    solid = {**big, "tiles": [row for row in big["tiles"]]}
    solid["tiles"][1] = "S" * big["width"]
    assert any("without a lane" in x for x in single.safety(d, solid, 8))
    with pytest.raises(ValueError, match="input"):
        single.user_board(d, {"kind": "size", "c": 1, "r": 1})
    with pytest.raises(ValueError, match="board file"):
        single.user_board(d, {"kind": "file", "text": "nope"})


def test_gui_router_weights():
    from lattice_weave import core, serve
    app = serve.App(FIXTURES)
    n = len(core.route_features())
    learned, name = app.routing({})
    assert name == "learned weights" and learned == app.state({})["route_weights"] and len(learned) == n
    assert app.routing({"routing": "constant"})[0] == [0.0] * n
    assert app.routing({"routing": "set", "route_costs": list(range(n))})[0] == [float(x) for x in range(n)]
    for bad in ([1, 2], ["x"] * n, [float("nan")] * n):
        with pytest.raises(serve.ApiError, match="numbers"):
            app.routing({"routing": "set", "route_costs": bad})
    d = app.fixture({"name": "fusion-q4-s1"})
    r = app.run({"diagram": d["id"], "routing": "constant", "board": {"kind": "size", "c": 5, "r": 5, "t_factories": 2}})
    assert r["name"] == "fusion-q4-s1 · your board · constant weight"


def test_input_layouts():
    from lattice_weave import core, single
    from lattice_weave.board_model import inputs
    from lattice_weave.volume_check import check_volume
    d = diagram("fusion-q4-s1")
    b = single.user_board(d, {"kind": "size", "c": 5, "r": 5, "t_factories": 2})
    assert inputs.place(d, b, "left")["inputs"] == b["inputs"]
    vols = {}
    for name in inputs.LAYOUTS:
        x = inputs.place(d, b, name)
        assert core.board_check(x) == [] and len({tuple(p) for p in x["inputs"]}) == 4
        r = single.compile_safe(d, None, board=b, inputs=name)
        assert r["board"]["inputs"] == x["inputs"] and r["summary"]["inputs"] == name
        assert check_volume(r["schedule"]) == []
        vols[name] = r["summary"]["volume"]
    best = single.compile_safe(d, None, board=b, inputs="best")["summary"]
    assert best["volume"] == min(vols.values()) == vols[best["inputs"]]
    own = {**b, "inputs": [[8, 8], [0, 0], [4, 4], [0, 8]]}
    assert single.compile_safe(d, None, board=own, inputs="board")["board"]["inputs"] == own["inputs"]
    with pytest.raises(ValueError, match="input tiles"):
        single.compile_safe(d, None, board={**b, "inputs": [[0, 0]]}, inputs="board")
    with pytest.raises(ValueError, match="unknown input layout"):
        single.compile_safe(d, None, board=b, inputs="nowhere")


def test_every_layout_finishes_on_the_pickers_board():
    from lattice_weave import single
    sc = single.load_scorer(PICKER)
    for p in sorted(FIXTURES.glob("[cf]*.json"))[::3]:
        d = json.loads(p.read_text())
        for name in single.INPUTS:
            single.compile_safe(d, sc, inputs=name, instructions=False)
