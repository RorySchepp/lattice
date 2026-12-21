import json
from pathlib import Path

import pytest

from lattice_weave import core
from lattice_weave.volume_check import check_volume

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"


def _case(name="fusion-q4-s1"):
    d = json.loads((FIXTURES / f"{name}.json").read_text())
    return d, core.search(d, instructions=False)["board"]


def test_trace_records_each_choice():
    d, b = _case()
    t = core.trace(d, b, "greedy")
    assert t["volume"] == core.place(d, b, order="greedy", instructions=False)["volume"]
    n = len(core.step_features())
    for s in t["trace"]:
        assert 1 <= len(s["c"]) <= 32 and len(s["f"]) == len(s["c"])
        assert all(len(f) == n for f in s["f"])
    with pytest.raises(ValueError, match="net_weights"):
        core.trace(d, b, {"net_weights": [0.0]})


def test_untrained_step_net_is_the_linear_order_and_its_draws_check():
    pytest.importorskip("torch")
    from lattice_weave.step_model import net

    w = json.loads((ROOT / "models/step/step.json").read_text())["theta"]
    for name in ("fusion-q4-s1", "clifford-q4-s2"):
        d, b = _case(name)
        m = net.StepNet(len(net.features.SPIDER_FEATURES) + len(net.features.GLOBAL_FEATURES), 8, 1, w)
        os = net.orders(m, d, b, 2, 10, samples=3)
        r = core.pack(d, [b], os + [{"step_weights": w}], prune=False)
        vols = [j["volume"] for j in r["jobs"]]
        assert vols[0] == vols[-1]
        for o in os:
            try:
                s = core.pack(d, [b], [o])["schedule"]
            except ValueError:
                continue
            assert check_volume(s) == []


def test_step_training_round_trip(tmp_path):
    pytest.importorskip("torch")
    import random

    from lattice_weave.step_model import net, train

    d, b = _case()
    it = {"name": "x", "diagram": d, "board": b, "t_factories": 2, "period": 10, "cap_steps": 0,
          "best": None, "greedy": None}
    vol, order = train.best_pack(it, core.portfolio())
    c = train.choices(it, order, random.Random(0))
    assert c is not None and c["volume"] == vol
    m = net.StepNet(len(net.features.SPIDER_FEATURES) + len(net.features.GLOBAL_FEATURES), 8, 1)
    data = [train.Data(it, c)]
    before = train.loss(m, data).item()
    after = train.fit(m, data, 30, 1e-2, 4, random.Random(0))
    assert after < before
    net.save(m, tmp_path / "s.pt", meta={"held_out": []})
    assert len(net.weights(net.load(tmp_path / "s.pt"), d, b)) == len(d["spiders"]) * net.STRIDE


def test_graph_board_picker(tmp_path):
    pytest.importorskip("torch")
    from lattice_weave.board_model import graph_model
    from lattice_weave.board_model.picker import ModelPicker, pack_top

    m = graph_model.BoardGraphNet(8, 1, 2)
    graph_model.save(m, tmp_path / "g.pt", meta={"held_out": [], "t_factories_seen": [2, 4],
                                                 "factory_tiles": 15})
    d, _ = _case()
    p = ModelPicker(tmp_path / "g.pt", top_k=2)
    assert p.graph and len(p.propose(d, 2, 10)) == 2
    assert p.scores_over(d, [2, 4], 10)
    r = pack_top(d, p, 2, instructions=True, t_factories=2, period=10)
    assert check_volume(r["schedule"]) == []
    assert not graph_model.is_graph(ROOT / "models/board/board-cost.pt")
    with pytest.raises(ValueError):
        graph_model.load(ROOT / "models/board/board-cost.pt")


def test_shipped_step_net_and_graph_picker_compile_and_check():
    pytest.importorskip("torch")
    from lattice_weave.board_model.picker import ModelPicker
    from lattice_weave.order_model.order import load_policy
    from lattice_weave.step_model.net import NetPolicy

    p = load_policy(ROOT / "models/order/step-net.pt", samples=2)
    assert isinstance(p, NetPolicy)
    d, _ = _case("fusion-q6-s1")
    r = core.compile(d, None, policy=p, picker=ModelPicker(ROOT / "models/board/board-graph.pt"),
                     t_factories=2, period=10)
    assert check_volume(r["schedule"]) == []
