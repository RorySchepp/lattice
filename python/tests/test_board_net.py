"""The board network: what it reads, its circuits, numpy against PyTorch,
and a tiny run of the whole command."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("lattice_weave._core") is None,
                                reason="the Rust core is not built")

from lattice_weave import core, single  # noqa: E402
from lattice_weave.board_model import space  # noqa: E402
from lattice_weave.board_net import circuits, data, features  # noqa: E402
from lattice_weave.volume_check import check_volume  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIAGRAMS = sorted((ROOT / "crates/lattice-weave/tests/fixtures/diagrams").glob("[cf]*.json"))
needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs PyTorch")


@pytest.mark.parametrize("kind", ["greedy", "greedy-random", "by id"])
def test_the_open_curve_peaks_at_the_width(kind):
    for p in DIAGRAMS:
        d = json.loads(p.read_text())
        order = list(range(len(d["spiders"]))) if kind == "by id" else single.order_for(d, kind)
        c = features.case(d, order)
        assert c.need == core.order_width(json.dumps(d), order) + core.SAFE_SPARE, p.stem
        assert np.isfinite(c.x).all() and np.isfinite(c.side).all()
        assert c.x.shape[1] == len(features.NODE_FEATURES) and len(c.side) == len(features.CIRCUIT_FEATURES)


def test_plans_are_stable_and_never_share_a_test_circuit():
    train, test = circuits.plan(200, 0, False), circuits.plan(50, 0, True)
    assert circuits.plan(60, 0, False) == train[:60]
    assert not {j["name"] for j in train} & {j["name"] for j in test}
    assert {circuits.split(j["name"]) for j in test} == {"test"}
    assert {circuits.split(j["name"]) for j in train} == {"train", "val"}


def test_the_adder_adds():
    c = circuits.structured("adder", 6, 0)
    m = c.to_matrix()
    # Qubit 0 the carry in, then b0 a0 b1 a1, then the carry out.
    for a in range(4):
        for b in range(4):
            bits = lambda a, b, z: [0, b & 1, a & 1, b >> 1, a >> 1, z]  # noqa: E731
            at = lambda x: int("".join(map(str, x)), 2)  # noqa: E731
            assert abs(m[at(bits(a, (a + b) % 4, (a + b) >> 2)), at(bits(a, b, 0))]) > 0.99


@pytest.mark.parametrize("kind", circuits.STRUCTURED)
@pytest.mark.parametrize("q", [4, 7])
def test_structured_circuits_become_diagrams(kind, q):
    d = circuits.diagram({"name": "x", "kind": kind, "qubits": q, "level": "clifford", "seed": 1})
    assert len(d["inputs"]) == q


def test_a_stopped_line_is_dropped_and_rounds_merge(tmp_path):
    f = tmp_path / "data.jsonl"
    b = lambda v: {"volume": v, "cut": False}  # noqa: E731
    f.write_text(json.dumps({"name": "a", "round": 0, "boards": [b(1)]}) + "\n"
                 + json.dumps({"name": "a", "round": 1, "boards": [b(2)]}) + '\n{"name": "b", "ro')
    r = data.merged(data.read(f))
    assert len(r) == 1 and [x["volume"] for x in r[0]["boards"]] == [1, 2]


@needs_torch
def test_numpy_gives_the_pytorch_numbers_and_the_compile_takes_it(tmp_path):
    import torch

    from lattice_weave.board_net import net, scorer

    torch.manual_seed(1)
    m = net.BoardNet(hidden=16, layers=2, heads=2).eval()
    f = tmp_path / "n.npz"
    scorer.save(f, m.config, [m.weights()], {"t_factories": [2, 4]})
    s = single.load_scorer(f)
    items, want = [], []
    for p in (DIAGRAMS[0], DIAGRAMS[-1]):
        d = json.loads(p.read_text())
        order = single.order_for(d, "greedy")
        keys = data.safe(d, order, 10)[:: 1 + len(items)][:40 + 9 * len(items)]
        c = features.case(d, order)
        b, base = features.boards(c, keys, 10)
        items.append((c, b))
        want.append((base, s.predict(d, keys, 10, order)))
    with torch.no_grad():
        got = m(net.Batch(items)).numpy()  # padded together, as in training
    for y, (base, w) in zip(got, want):
        assert np.allclose(y[:len(w)] + base, w, atol=1e-4)
    d = json.loads(DIAGRAMS[0].read_text())
    r = single.compile_safe(d, s, instructions=False)
    assert r["summary"]["t_factories"] in (0, 2, 4)


def test_free_t_leaves_the_factories_out():
    d = json.loads(next(p for p in DIAGRAMS if core.needs_t(json.loads(p.read_text()))).read_text())
    order = core.greedy_order(d)
    keys = data.safe(d, order, 1, True)
    # One board a layout, with every port its edge has room for.
    assert len({(k["cols"], k["rows"], k["c"], k["r"]) for k in keys}) == len(keys)
    b = space.board(d, keys[0], 0, 1)
    assert b["free_t"] and len(b["t_ports"]) == keys[0]["t_factories"]
    keys = keys[::10]
    paid, free = (data.pack_all(d, order, keys, {"period": 1, "free_t": f}, None) for f in (False, True))
    both = [(a, b) for a, b in zip(paid, free) if not a["cut"] and not b["cut"]]
    assert both and all(b["volume"] < a["volume"] and b["volume"] % (b["width"] * b["height"]) == 0 for a, b in both)
    c = features.case(d, order)
    base = features.boards(c, keys, 1, True)[1]
    assert np.allclose(base, np.log([k["width"] * k["height"] * len(d["spiders"]) for k in keys]))


@needs_torch
def test_a_free_t_run(tmp_path):
    from lattice_weave.board_net import run

    assert run.main(["run", "-o", str(tmp_path), "--quick", "--free-t", "--workers", "2"]) == 0
    assert "problems in 0 circuits. Circuits that failed: 0." in (tmp_path / "test.md").read_text()
    s = single.load_scorer(tmp_path / "board-net.npz")
    assert s.free_t and s.meta["args"]["period"] == 1
    d = json.loads(next(p for p in DIAGRAMS if core.needs_t(json.loads(p.read_text()))).read_text())
    r = single.compile_safe(d, s, instructions=False)
    b, x = r["board"], r["summary"]
    assert {t["period"] for t in b["t_ports"]} == {1} and x["t_factories"] == len(b["t_ports"])
    assert x["volume"] == b["width"] * b["height"] * x["steps"] and check_volume(r["schedule"]) == []


@needs_torch
def test_the_whole_command_runs_and_carries_on(tmp_path, capsys):
    from lattice_weave.board_net import run

    args = ["run", "-o", str(tmp_path), "--quick", "--workers", "2"]
    assert run.main(args) == 0
    text = (tmp_path / "test.md").read_text()
    assert "**all**" in text and "problems in 0 circuits. Circuits that failed: 0." in text
    size = (tmp_path / "data.jsonl").stat().st_size
    (tmp_path / "board-net.npz").unlink()
    assert run.main(args) == 0
    assert (tmp_path / "data.jsonl").stat().st_size == size
    with pytest.raises(SystemExit, match="other settings"):
        run.main([*args, "--seed", "5"])
