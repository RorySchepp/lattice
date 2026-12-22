"""The ``partial-clifford`` ZX diagram is the same circuit, with no more T and no more wires."""

import random

import pytest

zx = pytest.importorskip("pyzx")

from lattice_weave import frontend, zx_rewrite  # noqa: E402
from lattice_weave.board_net import circuits  # noqa: E402


def some():
    for s in range(12):
        rng = random.Random(s)
        yield frontend.random_clifford_t(rng.randint(2, 5), rng.randint(5, 120), s)
    for kind in circuits.STRUCTURED:
        yield circuits.structured(kind, 6, 3)


@pytest.mark.parametrize("c", list(some()), ids=lambda c: f"{c.qubits}q{len(c.gates)}g")
def test_it_is_the_circuit_with_no_more_t_or_wires(c):
    merged = zx_rewrite.merge_phases(c)
    assert merged.tcount() <= c.tcount() and zx.compare_tensors(c.to_tensor(), merged.to_tensor())
    g = frontend.simplify(merged, "fusion")
    h = zx_rewrite.remove_cliffords(g)
    assert h.num_edges() <= g.num_edges() and h.num_vertices() <= g.num_vertices()
    d = frontend.circuit_to_diagram(c, "partial-clifford")
    assert d["level"] == "partial-clifford" and frontend.verify(d) == [] and frontend.matches_circuit(d, c)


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
