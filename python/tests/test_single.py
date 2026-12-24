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
PICKER = ROOT / "python/lattice_weave/networks/board/free-t.npz"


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
    keys = single.safe_keys(d, need)
    assert keys and all(k["t_ports"] for k in keys)
    # One board a layout.
    assert len({(k["cols"], k["rows"], k["c"], k["r"]) for k in keys}) == len(keys)
    for k in keys[::7]:
        assert need <= k["c"] * k["r"] <= 3 * need
        b = space.board(d, k, True)
        assert b is not None and b["outputs"] == []


def test_gui_lists_network_files(tmp_path):
    from lattice_weave import serve
    (tmp_path / "board").mkdir()
    for f in ("a.npz", "b.npz", "notes.txt"):
        (tmp_path / "board" / f).write_text("")
    folder = tmp_path.resolve()
    app = serve.App(None, model="b.npz", models=tmp_path)
    s = app.state({})
    assert [p.rsplit("/", 1)[-1] for p in s["model_files"]] == ["a.npz", "b.npz"]
    assert s["model"] == str(folder / "board/b.npz")
    assert serve.App(None, models=tmp_path).model == str(folder / "board/a.npz")
    assert serve.App(None, models=tmp_path / "none").model is None
    (tmp_path / "board/free-t.npz").write_text("")
    assert serve.App(None, models=tmp_path).model == str(folder / "board/free-t.npz")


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
    assert v["run"]["circuit"]["status"] == "equal"
    assert v["board"] and v["diagram"]


def test_gui_runs_the_safe_single_pass():
    from lattice_weave import serve, single
    app = serve.App(FIXTURES)
    d = app.fixture({"name": "clifford-q5-s1"})
    r = app.run({"diagram": d["id"]})
    want = single.compile_safe(diagram("clifford-q5-s1"), single.load_scorer(app.model), instructions=False)
    assert r["volume"] == want["schedule"]["volume"]
    assert r["board"] == want["summary"]["label"]
    with pytest.raises(serve.ApiError, match="no board network"):
        app.run({"diagram": d["id"], "model": "/no/such/picker.npz"})


def test_gui_free_t_states(tmp_path):
    """T states are free: S fixes off the board, the volume the board's alone."""
    import numpy as np
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    source = {"kind": "fixture", "name": "fusion-q4-s1"}
    v = wait(app, app.start({"source": source, "check": True})["job"])
    r = v["run"]
    assert v["error"] is None and r["volume"] == r["width"] * r["height"] * r["steps"]
    assert r["check"]["findings"] == 0 and r["circuit"]["status"] == "equal"
    assert {e["kind"] for e in app.runs[-1]["file"]["injections"]} <= {"T", "S"}
    # A network from when boards could have T factories is refused.
    with np.load(PICKER) as z:
        old = {k: z[k] for k in z.files}
    head = json.loads(str(old["__meta__"]))
    head["meta"]["free_t"] = False
    np.savez(tmp_path / "old.npz", **{**old, "__meta__": np.array(json.dumps(head))})
    v = wait(app, app.start({"source": source, "model": str(tmp_path / "old.npz")})["job"])
    assert "trained for T factories" in v["error"]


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
    for k in single.safe_keys(d, need)[::5]:
        b = space.board(d, k, True)
        assert sum(row.count("S") for row in b["tiles"]) >= need and b["t_ports"]
        core.fresh_needs(b)  # raises if a connection has none


def test_inputs_are_spread_over_the_slots():
    from lattice_weave import core
    from lattice_weave.board_model import inputs
    d = diagram("fusion-q4-s1")
    b = core.board_family(c=5, r=5, inputs=4)
    x = inputs.place(d, b)
    assert core.board_check(x) == [] and x["tiles"] == b["tiles"]
    at = x["inputs"]
    apart = [abs(p[0] - q[0]) + abs(p[1] - q[1]) for i, p in enumerate(at) for q in at[:i]]
    assert len(at) == 4 and min(apart) >= 8
    with pytest.raises(ValueError, match="slots"):
        inputs.place(d, core.board_family(c=1, r=3, inputs=3))


@pytest.mark.parametrize("change,status,state", [
    (lambda f, s: f["instructions"].remove(next(x for x in f["instructions"] if x.startswith("HGate"))), "differs", "error"),
    (lambda f, s: s.setattr("lattice_weave.serve.PROOF_SECONDS", 1e-6), "undecided", "done"),
    (lambda f, s: f["diagram"]["source"].pop("qasm"), "no circuit", "done"),
])
def test_gui_check_says_if_it_is_the_circuit(change, status, state, monkeypatch):
    """A schedule that is not its circuit fails; one not proven is not said to
    be equal."""
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    plain = app.add_run

    def changed(name, file, info):
        change(file, monkeypatch)
        return plain(name, file, info)

    app.add_run = changed
    v = wait(app, app.start({"source": {"kind": "fixture", "name": "clifford-q2-s0"}, "check": True})["job"])
    assert v["error"] is None and v["run"]["circuit"]["status"] == status
    step = next(s for s in v["steps"] if s["key"] == "check")
    assert step["state"] == state and "proven equal" not in step["detail"]


def test_gui_verifies_only_when_asked(monkeypatch):
    from lattice_weave import serve, verify
    app = serve.App(FIXTURES)
    with monkeypatch.context() as m:
        m.setattr(verify, "check", lambda *a: pytest.fail("verified"))
        v = wait(app, app.start({"source": {"kind": "fixture", "name": "clifford-q2-s0"}, "check": True,
                                 "verify": False})["job"])
    assert v["error"] is None and v["run"]["check"]["findings"] == 0 and v["run"]["circuit"] is None
    assert "not verified" in v["steps"][-1]["detail"] and v["steps"][-1]["state"] == "done"
    run = {"run": v["run"]["id"]}
    assert app.check(run)["circuit"]["status"] == "equal"
    assert app.check({**run, "verify": False})["circuit"]["status"] == "equal"  # not forgotten


def test_gui_saves_the_diagram_and_the_viewer():
    from lattice_weave import serve
    app = serve.App(FIXTURES)
    r = app.run({"diagram": app.fixture({"name": "fusion-q3-s1"})["id"]})
    name, text, _ = app.download(f"{r['id']}.zx")
    assert name.endswith(".json") and json.loads(text) == diagram("fusion-q3-s1")
    again = app.diagram({"name": "again", "text": text})  # the GUI opens it
    assert app.run({"diagram": again["id"]})["volume"] == r["volume"]
    name, text, mime = app.download(f"{r['id']}.html")
    assert name.endswith(".html") and mime.startswith("text/html")
    data = text.split('<script id="lattice-data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(data)["runs"][0]["schedule"] == app.runs[-1]["file"]
    with pytest.raises(serve.ApiError):
        app.download(f"{r['id']}.exe")


def test_gui_answers_only_its_own_page():
    import http.client
    import threading

    from lattice_weave import serve
    srv = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.handler(serve.App(FIXTURES)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_port

    def ask(method, path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, "{}" if method == "POST" else None, headers)
        return c.getresponse().status

    try:
        for name in ("127.0.0.1", "localhost"):
            me = f"{name}:{port}"
            assert ask("GET", "/", Host=me) == 200
            assert ask("POST", "/api/state", Host=me, Origin=f"http://{me}") == 200
        assert ask("POST", "/api/state") == 200  # a script, not a browser
        for origin in ("http://evil.example", "null", f"http://localhost:{port + 1}"):
            assert ask("POST", "/api/state", Host=f"localhost:{port}", Origin=origin) == 403
        for path in ("/", "/api/state"):
            assert ask("GET", path, Host=f"evil.example:{port}") == 403
    finally:
        srv.shutdown()
        srv.server_close()
