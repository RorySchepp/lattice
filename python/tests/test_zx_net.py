"""Every ZX setting gives the same circuit; the network that picks one trains,
computes the same in numpy, and only its pick is rewritten."""

import json
import random

import numpy as np
import pytest

pytest.importorskip("lattice_weave._core")
zx = pytest.importorskip("pyzx")

from lattice_weave import frontend, zx_net, zx_rewrite  # noqa: E402
from lattice_weave.board_net import circuits  # noqa: E402


def some():
    for s in range(12):
        rng = random.Random(s)
        yield frontend.random_clifford_t(rng.randint(2, 5), rng.randint(5, 120), s)
    for kind in circuits.STRUCTURED:
        yield circuits.structured(kind, 6, 3)


@pytest.mark.parametrize("c", list(some()), ids=lambda c: f"{c.qubits}q{len(c.gates)}g")
def test_every_setting_is_the_circuit(c):
    merged = zx_rewrite.merge_phases(c)
    assert merged.tcount() <= c.tcount() and zx.compare_tensors(c.to_tensor(), merged.to_tensor())
    g = zx_rewrite.start(c)
    for s in range(len(zx_rewrite.SETTINGS)):
        d = frontend.diagram_of(zx_rewrite.apply(g, s))
        assert frontend.verify(d) == [] and frontend.matches_circuit(d, c), zx_rewrite.describe(s)


def test_phases_merge_across_flips_and_other_phases_survive():
    c = zx.Circuit(2)
    c.add_gate("T", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("NOT", 0)
    c.add_gate("T", 0)  # on the flipped value: takes the first T back
    c.add_gate("XPhase", 1, phase=zx.utils.Fraction(1, 4))
    c.add_gate("T", 1)
    m = zx_rewrite.merge_phases(c)
    assert m.tcount() == 2 and zx.compare_tensors(c.to_tensor(), m.to_tensor())


def test_the_limits_on_wires_hold():
    g = frontend.simplify(frontend.random_clifford_t(6, 300, 1), "fusion")
    h = zx_rewrite.rewrite(g, 0)
    assert h.num_edges() <= g.num_edges() and h.num_vertices() < g.num_vertices()
    assert zx_rewrite.rewrite(g, 10**9, growth=1.1).num_edges() <= 1.1 * g.num_edges() + 50


def test_the_network_trains_carries_on_and_picks_the_one_setting_used(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from lattice_weave import zx_train

    m = zx_train.network(16, 2)
    m.eval()
    gs = [zx_net.read(zx_rewrite.start(frontend.random_clifford_t(q, 60, q))) for q in (2, 5)]
    with torch.no_grad():
        want = m(gs).numpy()
    for g, y in zip(gs, want):
        got = zx_net.forward(m.weights(), 2, g)
        np.testing.assert_allclose(got - got[zx_rewrite.DEFAULT], y, atol=1e-5)

    args = ["run", "-o", str(tmp_path), "--quick", "--workers", "2", "--device", "cpu"]
    assert zx_train.main(args) == 0
    f = tmp_path / "zx-net.npz"
    before = f.read_bytes()
    assert zx_train.main(args) == 0 and f.read_bytes() == before
    assert "Packs with problems: 0. Circuits that failed: 0." in (tmp_path / "test.md").read_text()
    with pytest.raises(SystemExit, match="other settings"):
        zx_train.main([*args, "--seed", "4"])

    net = zx_net.ZxNet(f)
    monkeypatch.setattr(zx_net, "load", lambda path=None: net)
    monkeypatch.setattr(net, "predict", lambda g: np.eye(len(zx_rewrite.SETTINGS))[3] * -99)
    done, real = [], zx_rewrite.rewrite
    monkeypatch.setattr(zx_rewrite, "rewrite", lambda g, limit: done.append(limit) or real(g, limit))
    c = frontend.random_clifford_t(4, 60, 2)
    d = frontend.circuit_to_diagram(c, "auto")
    assert done == [zx_rewrite.SETTINGS[3]] and d["rewrites"] == zx_rewrite.describe(3)
    assert json.dumps(d) and frontend.matches_circuit(d, c)
