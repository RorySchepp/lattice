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


def test_zero_costs_match_height_weight_zero():
    d = diagram("clifford-q4-s2")
    b = core.search(d, instructions=False, threads=1)["board"]
    a = core.place(d, b, order="greedy", instructions=False, height_weight=0.0)
    z = core.place(d, b, order="greedy", instructions=False, route_costs=[0.0] * len(core.route_features()))
    a.pop("orders"), z.pop("orders")
    assert a == z


def test_route_costs_are_checked():
    d = diagram("fusion-q4-s1")
    b = core.search(d, instructions=False, threads=1)["board"]
    n = len(core.route_features())
    with pytest.raises(ValueError, match="needs"):
        core.place(d, b, route_costs=[1.0])
    with pytest.raises(ValueError, match="finite"):
        core.place(d, b, route_costs=[float("nan")] * n)
    with pytest.raises(ValueError, match="not both"):
        core.place(d, b, route_costs=[0.0] * n, height_weight=1.0)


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
