"""The ordering-model pipeline: features, the placed sequence and its
replay, the data set, and (with PyTorch) the Plackett-Luce maths, the
policy and ``place_with``."""

import importlib.util
import itertools
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
pytestmark = pytest.mark.skipif(importlib.util.find_spec("lattice_weave._core") is None,
                                reason="build the Rust core first: pip install -e .")


def diagram(name="fusion-q4-s1"):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def test_spider_features():
    from lattice_weave import core
    from lattice_weave.order_model import features
    d = diagram()
    b = core.search(d, instructions=False)["board"]
    g = features.graph(d, b)
    assert g.n == len(d["spiders"])
    assert all(len(row) == len(features.SPIDER_FEATURES) + len(features.GLOBAL_FEATURES) for row in g.x)
    assert len(g.wires) == len(d["wires"]) and g.inputs == {x["spider"] for x in d["inputs"]}
    assert all(a < b for a, b in g.flow)  # gflow dependencies point later in the order
    col = features.SPIDER_FEATURES.index("input")
    assert {v for v in range(g.n) if g.x[v][col] == 1.0} == g.inputs


def test_placed_sequence_replays():
    from lattice_weave import core
    from lattice_weave.order_model import features
    d = diagram()
    b = core.search(d, instructions=False)["board"]
    s = core.place(d, b, order="greedy", instructions=False)
    seq = features.placed_sequence(s)
    n = len(d["spiders"])
    assert len(seq) == len(set(seq)) and not set(seq) & {x["spider"] for x in d["inputs"]}
    full = features.full_order(seq, n)
    assert sorted(full) == list(range(n)) and full[: len(seq)] == seq
    assert core.place(d, b, given=full, instructions=False)["volume"] == s["volume"]


def test_order_data_set(tmp_path):
    from lattice_weave.order_model import data
    out = tmp_path / "o.jsonl"
    assert data.main(["-o", str(out), "--circuits", "2", "--qubits", "2-3", "--depth", "10-30",
                      "--shuffles", "1", "--workers", "1"]) == 0
    recs = data.load(out)
    assert len(recs) == 2
    for r in recs:
        assert len(r["packs"]) == 7  # the six portfolio orders and one shuffle
        assert r["best"] == min(p["volume"] for p in r["packs"] if p["volume"])
        assert all(p["volume"] == r["best"] for p in r["packs"] if p.get("sequence") in data.best_sequences(r))


def test_plackett_luce_is_a_distribution():
    torch = pytest.importorskip("torch")
    from lattice_weave.order_model import policy
    scores = torch.tensor([0.3, -1.2, 2.0, 0.5])
    among = torch.arange(4)
    total = sum(math.exp(policy.log_prob(scores, torch.tensor(p)).item())
                for p in itertools.permutations(range(4)))
    assert total == pytest.approx(1.0, abs=1e-5)
    assert policy.greedy(scores, among).tolist() == [2, 3, 0, 1]
    gen = torch.Generator().manual_seed(0)
    firsts = [policy.sample(scores, among, gen)[0].item() for _ in range(4000)]
    p2 = math.exp(2.0) / sum(math.exp(x) for x in scores.tolist())
    assert firsts.count(2) / 4000 == pytest.approx(p2, abs=0.03)


def test_policy_orders_and_place_with(tmp_path):
    torch = pytest.importorskip("torch")
    from lattice_weave import core
    from lattice_weave.order_model import features, policy
    from lattice_weave.order_model.order import ModelOrder, place_with
    d = diagram()
    b = core.search(d, instructions=False)["board"]
    g = features.graph(d, b)
    net = policy.OrderNet(len(g.x[0]), hidden=8, layers=1)
    net.set_scaling(torch.tensor(g.x))
    # Batching two graphs gives each the scores it gets alone.
    one = net(policy.Batch([g]))
    two = policy.Batch([g, g])
    a, c = two.split(net(two))
    assert torch.allclose(a, one, atol=1e-5) and torch.allclose(c, one, atol=1e-5)
    policy.save(net, tmp_path / "o.pt", meta={"held_out": []})
    pol = ModelOrder(tmp_path / "o.pt", samples=2)
    orders = pol.orders(d, b, 2, 10)
    assert len(orders) == 3 and all(sorted(o) == list(range(g.n)) for o in orders)
    s = place_with(d, b, pol, instructions=False)
    assert s["volume"] > 0 and s["policy"]["tried"] == 3


def test_gui_learned_order(tmp_path):
    torch = pytest.importorskip("torch")
    from lattice_weave import serve
    from lattice_weave.order_model import features, policy
    from lattice_weave.schedule_replay import check as replay
    from lattice_weave.volume_check import check_volume
    d = diagram()
    g = features.graph(d)
    net = policy.OrderNet(len(g.x[0]), hidden=8, layers=1)
    net.set_scaling(torch.tensor(g.x))
    policy.save(net, tmp_path / "o.pt")
    app = serve.App(FIXTURES, order_model=str(tmp_path / "o.pt"))
    assert app.state({})["order_model"] == str(tmp_path / "o.pt")
    e = app.fixture({"name": "fusion-q4-s1"})
    board = {"kind": "search", "t_factories": 2, "period": 10}
    run = app.run({"diagram": e["id"], "board": board, "order": "model", "samples": 2})
    assert run["order"].startswith("learned (its order") and "of 3" in run["order"]
    sch = app.get_run(run["id"])["file"]
    assert check_volume(sch) == [] and replay(sch)[0] != "differs"
    with pytest.raises(serve.ApiError, match="no order model"):
        app.run({"diagram": e["id"], "board": board, "order": "model", "order_model": str(tmp_path / "x.pt")})
