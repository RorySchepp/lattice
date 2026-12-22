"""Every ZX version is the same circuit, and the judge's trainer runs."""

import random

import pytest

pytest.importorskip("lattice_weave._core")
zx = pytest.importorskip("pyzx")

from lattice_weave import frontend, zx_model, zx_versions  # noqa: E402
from lattice_weave.board_net import circuits  # noqa: E402


def some():
    for s in range(12):
        rng = random.Random(s)
        yield frontend.random_clifford_t(rng.randint(2, 5), rng.randint(5, 120), s)
    for kind in circuits.STRUCTURED:
        yield circuits.structured(kind, 6, 3)


@pytest.mark.parametrize("c", list(some()), ids=lambda c: f"{c.qubits}q{len(c.gates)}g")
def test_every_version_is_the_circuit(c):
    merged = zx_versions.merge_phases(c)
    assert merged.tcount() <= c.tcount() and zx.compare_tensors(c.to_tensor(), merged.to_tensor())
    vs = zx_versions.versions(c)
    for name, d in vs:
        assert frontend.verify(d) == [] and frontend.matches_circuit(d, c), name
    best = frontend.circuit_to_diagram(c, "auto")
    size = lambda d: len(d["spiders"]) + len(d["wires"])  # noqa: E731
    if zx_versions.judge() is None:
        assert size(best) == min(size(d) for _, d in vs)


def test_phases_merge_across_flips_and_other_phases_survive():
    c = zx.Circuit(2)
    c.add_gate("T", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("NOT", 0)
    c.add_gate("T", 0)  # on the flipped value: takes the first T back
    c.add_gate("XPhase", 1, phase=zx.utils.Fraction(1, 4))
    c.add_gate("T", 1)
    m = zx_versions.merge_phases(c)
    assert m.tcount() == 2 and zx.compare_tensors(c.to_tensor(), m.to_tensor())


def test_a_low_limit_adds_no_wires():
    g = frontend.simplify(frontend.random_clifford_t(6, 200, 1), "fusion")
    h = zx_versions.rewrite(g, 0)
    assert h.num_edges() <= g.num_edges() and h.num_vertices() < g.num_vertices()


def test_the_judge_trains_carries_on_and_is_used(tmp_path, monkeypatch):
    args = ["run", "-o", str(tmp_path), "--quick", "--workers", "2"]
    assert zx_model.main(args) == 0
    judge = tmp_path / "judge.json"
    before = judge.read_text()
    assert zx_model.main(args) == 0 and judge.read_text() == before
    assert "Packs with problems: 0." in (tmp_path / "test.md").read_text()
    c = frontend.random_clifford_t(4, 60, 2)
    ds = [d for _, d in zx_versions.versions(c)]
    assert 0 <= zx_versions.pick(ds, zx_versions.judge(str(judge))) < len(ds)
    with pytest.raises(SystemExit, match="other settings"):
        zx_model.main([*args, "--seed", "4"])
