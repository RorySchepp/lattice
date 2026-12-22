"""Learned router costs: the option, its checks, and the tuning tools."""

import importlib.util
import json
import os
from concurrent.futures import ThreadPoolExecutor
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

    def volume(it, o):
        # One order can get stuck on a recorded board (only the one-pass
        # packer always finishes); the cut keeps the best of the rest.
        try:
            return core.place(it["diagram"], it["board"], order=o, instructions=False)["volume"]
        except ValueError:
            return None

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        full = [[pool.submit(volume, it, o) for o in core.portfolio()] for it in items]
        cut = [pool.submit(tune.pack, (i, None, core.portfolio(), it["cap_steps"]))
               for i, it in enumerate(items)]
        for f, c in zip(full, cut):
            assert c.result()[0] == min(v for v in (x.result() for x in f) if v is not None)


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
