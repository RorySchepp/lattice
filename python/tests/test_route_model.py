"""Learned router costs: the option, its checks, and the tuning tools."""

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("lattice_weave._core") is None,
                                reason="the Rust core is not built")

from lattice_weave import core  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[2] / "crates/lattice-weave/tests/fixtures/diagrams"


def diagram(name):
    return (FIXTURES / f"{name}.json").read_text()


@pytest.mark.parametrize("name", ["fusion-q4-s1", "clifford-q4-s2"])
def test_route_costs_pass_both_checks(name):
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume

    n = len(core.route_features())
    d = diagram(name)
    for theta in ([0.0] * n, [1.0, -0.5, 0.5, -2.0, 0.3, 0.8, -0.4]):
        sch = core.search(d, route_costs=theta)["schedule"]
        assert check_volume(sch) == [], (name, theta)
        assert replay(sch)[0] != "differs", (name, theta)


def test_route_costs_are_checked():
    d = diagram("fusion-q4-s1")
    b = core.search(d, instructions=False, threads=1)["board"]
    n = len(core.route_features())
    with pytest.raises(ValueError, match="needs"):
        core.place(d, b, route_costs=[1.0])
    with pytest.raises(ValueError, match="finite"):
        core.place(d, b, route_costs=[float("nan")] * n)


def test_cmaes_finds_a_quadratic_minimum():
    from lattice_weave.route_model.cmaes import CMAES

    target = [1.0, -2.0, 0.5]
    es = CMAES([0.0, 0.0, 0.0], sigma=1.0, seed=1)
    for _ in range(80):
        xs = es.ask()
        es.tell(xs, [sum((x - t) ** 2 for x, t in zip(xi, target)) for xi in xs])
    assert all(abs(m - t) < 1e-2 for m, t in zip(es.mean, target))


def test_tune_and_eval_run(tmp_path, capsys):
    from lattice_weave.route_model import costs, evaluate, tune

    out = tmp_path / "route.json"
    assert tune.main(["-o", str(out), "--set", "fixtures", "--limit", "6", "--generations", "2",
                      "--batch", "3", "--popsize", "4", "--eval-every", "1", "--val", "0.4",
                      "--workers", "2"]) == 0
    theta = costs.load(out)
    assert len(theta) == len(core.route_features())
    meta = costs.meta(out)
    assert len(meta["history"]) == 2 and meta["held_out"]
    f = json.loads(out.read_text())
    f["features"] = list(reversed(f["features"]))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(f))
    with pytest.raises(ValueError, match="features"):
        costs.load(bad)
    capsys.readouterr()
    assert evaluate.main([str(out), "--set", "fixtures", "--workers", "2"]) == 0
    text = capsys.readouterr().out
    assert "tuned" in text and "breadth-first" in text


@pytest.mark.parametrize("kind", ["search", "family"])
def test_gui_learned_routing(tmp_path, kind):
    from lattice_weave import core, serve
    from lattice_weave.route_model import costs
    from lattice_weave.volume_check import check_volume
    theta = [2.0, 3.0, 0.5, 1.0, 1.0, -2.0, 6.0]
    costs.save(tmp_path / "r.json", theta)
    app = serve.App(serve.REPO_FIXTURES, route_costs=str(tmp_path / "r.json"))
    d = app.fixture({"name": "fusion-q4-s1"})
    board = {"kind": kind, "t_factories": 3, "period": 10}
    if kind == "family":
        board.update(cols="paired", rows="single", c=6, r=4)
    args = {"diagram": d["id"], "board": board, "routing": "learned"}
    r = app.run(args)
    text = app.diagrams[0]["text"]
    want = (core.search(text, t_factories=3, period=10, route_costs=theta)["schedule"] if kind == "search"
            else core.place(text, app.fixed_board(args), route_costs=theta))
    assert r["volume"] == want["volume"] and r["routing"] == "learned"
    assert check_volume(app.get_run(r["id"])["file"]) == []
    assert app.run({**args, "routing": "shortest"})["routing"] is None
    with pytest.raises(serve.ApiError, match="no router weights"):
        app.run({**args, "route_costs": str(tmp_path / "none.json")})


def test_tuning_keeps_the_best_weights_and_stops_in_time(tmp_path):
    from lattice_weave.route_model import costs, tune

    out = tmp_path / "route.json"
    args = ["-o", str(out), "--set", "fixtures", "--limit", "12", "--batch", "3", "--popsize", "4",
            "--eval-every", "1", "--val", "0.5", "--max-eval", "2", "--workers", "2"]
    assert tune.main([*args, "--generations", "3"]) == 0
    m = costs.meta(out)
    best = min(m["reports"], key=lambda r: r["tuned_ratio"])
    assert next(r for r in m["reports"] if r["generation"] == m["generation"])["tuned_ratio"] == best["tuned_ratio"]
    assert len(m["chosen_on"]) == 2 and set(m["chosen_on"]) < set(m["held_out"])
    assert tune.main([*args, "--generations", "50", "--hours", "0.0001"]) == 0
    assert len(costs.meta(out)["history"]) == 1


def test_cutting_orders_short_keeps_the_best_volume():
    from lattice_weave.route_model import costs, tune

    items = costs.items([], ["scale"], 8, 10, 4)
    tune._init(items)
    for i, it in enumerate(items):
        full = []
        for o in core.portfolio():
            # One order can get stuck on a recorded board (the safe pass is
            # the one that always finishes); the cut keeps the best of the rest.
            try:
                full.append(core.place(it["diagram"], it["board"], order=o, instructions=False)["volume"])
            except ValueError:
                pass
        assert tune.pack((i, None, core.portfolio(), it["cap_steps"]))[0] == min(full)

def test_learned_step_order_passes_both_checks():
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    d = diagram("clifford-q4-s2")
    b = core.search(d, instructions=False, threads=1)["board"]
    n = len(core.step_features())
    w = [1.0, -0.2] + [0.0] * (n - 2)
    sch = core.place(d, b, "learned", step_weights=w)
    assert sch["order"] == "learned"
    assert check_volume(sch) == []
    assert replay(sch)[0] != "differs"
    r = core.pack(d, [b], ["greedy", {"step_weights": w}], instructions=False)
    assert [j["order"] for j in r["jobs"]] == ["greedy", "learned"]
    with pytest.raises(ValueError, match="needs 13"):
        core.place(d, b, "learned", step_weights=[1.0])
    with pytest.raises(ValueError, match="needs step_weights"):
        core.place(d, b, "learned")


def test_step_tuning_writes_step_weights(tmp_path):
    from lattice_weave.route_model import costs, tune
    out = tmp_path / "step.json"
    assert tune.main(["--what", "step", "-o", str(out), "--set", "fixtures", "--generations", "1",
                      "--batch", "4", "--eval-every", "1", "--max-eval", "4", "--workers", "2"]) == 0
    assert len(costs.load(out, "step")) == len(core.step_features())
    with pytest.raises(ValueError, match="weighs features"):
        costs.load(out)


def test_gui_given_and_step_by_step_orders(tmp_path):
    from lattice_weave import serve
    from lattice_weave.route_model import costs
    from lattice_weave.volume_check import check_volume
    n = len(core.step_features())
    w = [1.0, -0.2] + [0.0] * (n - 2)
    costs.save(tmp_path / "s.json", w, what="step")
    app = serve.App(serve.REPO_FIXTURES)
    d = app.fixture({"name": "fusion-q4-s1"})
    board = {"kind": "search", "t_factories": 3, "period": 10, "finalists": 1, "threads": 1}
    text = app.diagrams[0]["text"]
    b = core.search(text, t_factories=3, period=10, finalists=1, threads=1)["board"]
    r = app.run({"diagram": d["id"], "board": board, "order": "learned", "step_weights": str(tmp_path / "s.json")})
    assert r["volume"] == core.place(text, b, "learned", step_weights=w)["volume"]
    assert check_volume(app.get_run(r["id"])["file"]) == []
    # The given order reaches the packer as is: the same volume, or the same
    # failure (this board is smaller than the order's width needs).
    try:
        want = core.place(text, b, given=[3, 0, 1])["volume"]
    except ValueError as e:
        with pytest.raises(serve.ApiError, match="stuck"):
            app.run({"diagram": d["id"], "board": board, "order": [3, 0, 1]})
        assert "stuck" in str(e)
    else:
        r = app.run({"diagram": d["id"], "board": board, "order": [3, 0, 1]})
        assert r["volume"] == want and "given order" in r["name"]
    with pytest.raises(serve.ApiError, match="no step-order weights"):
        app.run({"diagram": d["id"], "board": board, "order": "learned", "step_weights": str(tmp_path / "x.json")})
    c = app.compile({"qasm": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\ncx q[0],q[1];\n',
                     "check_matrix": True})
    assert "fixed qubit" in c["message"]
