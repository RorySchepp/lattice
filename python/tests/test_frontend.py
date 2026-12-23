import copy
import json
import time

import pytest

from lattice_weave import frontend as f

LEVELS = ["fusion", "clifford"]
SMALL = [(q, depth, seed) for q in (2, 3, 5, 8) for depth, seed in ((10, 1), (30, 2), (60, 3))]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("q,depth,seed", SMALL)
def test_random_circuits_match_matrix_and_verify(level, q, depth, seed):
    c = f.random_clifford_t(q, depth, seed)
    d = f.circuit_to_diagram(c, level)
    assert f.verify(d) == []
    assert f.matches_circuit(d, c)
    assert d["level"] == level
    assert len(d["inputs"]) == len(d["outputs"]) == q


@pytest.mark.parametrize("level", LEVELS)
def test_json_round_trip(level, tmp_path):
    c = f.random_clifford_t(4, 30, 7)
    d = f.circuit_to_diagram(c, level)
    p = tmp_path / "d.json"
    p.write_text(json.dumps(d))
    d2 = json.loads(p.read_text())
    assert d2 == d
    assert f.verify(d2) == []
    assert f.matches_circuit(d2, c)


def test_identity_wires_get_a_spider():
    # Qubit 1 has no gates: input connects straight to output before graph-like form.
    c = f.circuit_from_qasm('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\nh q[0];\nt q[2];\n')
    for level in LEVELS:
        d = f.circuit_to_diagram(c, level)
        assert f.verify(d) == []
        assert f.matches_circuit(d, c)
        # every boundary wire lands on a spider, and no spider has two inputs
        assert len({e["spider"] for e in d["inputs"]}) == 3
        assert len({e["spider"] for e in d["outputs"]}) == 3


def test_single_qubit():
    c = f.circuit_from_qasm('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0];\nt q[0];\nh q[0];\ns q[0];\n')
    for level in LEVELS:
        d = f.circuit_to_diagram(c, level)
        assert f.verify(d) == []
        assert f.matches_circuit(d, c)


def test_empty_circuit():
    c = f.circuit_from_qasm('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n')
    d = f.circuit_to_diagram(c, "fusion")
    assert f.verify(d) == []
    assert f.matches_circuit(d, c)


def test_qasm_clifford_t_gates():
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0]; cx q[0],q[1]; t q[1]; s q[2]; cx q[1],q[2]; tdg q[2]; sdg q[0]; z q[1]; x q[0]; cz q[0],q[2];
"""
    c = f.circuit_from_qasm(qasm)
    for level in LEVELS:
        d = f.circuit_to_diagram(c, level)
        assert f.matches_circuit(d, c)
        assert d["stats"]["t_spiders"] == 2


def test_non_clifford_t_phase_rejected():
    c = f.circuit_from_qasm('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nrz(pi/8) q[0];\n')
    with pytest.raises(f.FrontendError, match="multiple of pi/4"):
        f.circuit_to_diagram(c, "fusion")


def test_order_is_identity_and_corrections_point_forward():
    d = f.circuit_to_diagram(f.random_clifford_t(6, 50, 11), "clifford")
    n = len(d["spiders"])
    assert d["order"] == list(range(n))
    outs = {e["spider"] for e in d["outputs"]}
    for v in range(n):
        if v in outs:
            assert d["corr"][v] == []
        else:
            assert all(w > v for w in set(d["corr"][v]) | set(d["odd_corr"][v]) - {v})


@pytest.mark.parametrize("level", f.LEVELS)
def test_a_diagram_without_gflow_is_an_error(monkeypatch, level):
    monkeypatch.setattr(f, "_gflow", lambda g: None)
    with pytest.raises(f.FrontendError, match=f"no XY-plane gflow at {level} level"):
        f.circuit_to_diagram(f.random_clifford_t(3, 20, 5), level)


# ------------------------------------------------- the checks must catch errors


def _diagram():
    return f.circuit_to_diagram(f.random_clifford_t(4, 40, 3), "fusion")


def test_matrix_check_catches_a_wrong_phase():
    c = f.random_clifford_t(4, 40, 3)
    d = f.circuit_to_diagram(c, "fusion")
    bad = copy.deepcopy(d)
    s = next(s for s in bad["spiders"] if s["k"] % 2 == 1)
    s["k"] = (s["k"] + 2) % 8
    assert not f.matches_circuit(bad, c)


def test_matrix_check_catches_a_flipped_boundary_hadamard():
    c = f.random_clifford_t(4, 40, 3)
    d = f.circuit_to_diagram(c, "fusion")
    bad = copy.deepcopy(d)
    bad["inputs"][0]["hadamard"] = not bad["inputs"][0]["hadamard"]
    assert not f.matches_circuit(bad, c)


@pytest.mark.parametrize(
    "mutate,expect",
    [
        (lambda d: d["corr"][0].append(0), "v in corr(v)"),
        (lambda d: d.__setitem__("order", list(reversed(d["order"]))), "not later in the order"),
        (lambda d: d["odd_corr"][0].append(10**6), "odd_corr does not match"),
        (lambda d: d["corr"].__setitem__(0, []), "empty correction set"),
        (lambda d: d["wires"].append({"id": len(d["wires"]), "a": d["wires"][0]["a"], "b": d["wires"][0]["b"], "hadamard": True}),
         "parallel wire"),
        (lambda d: d["spiders"][0].__setitem__("k", 9), "k must be"),
        (lambda d: d.__setitem__("version", 99), "not a lattice-diagram"),
    ],
)
def test_verify_catches_mutations(mutate, expect):
    d = copy.deepcopy(_diagram())
    mutate(d)
    errs = f.verify(d)
    assert any(expect in e for e in errs), errs


def test_verify_catches_correction_onto_input():
    d = copy.deepcopy(_diagram())
    ins = {e["spider"] for e in d["inputs"]}
    outs = {e["spider"] for e in d["outputs"]}
    v = next(v for v in range(len(d["spiders"])) if v not in outs)
    i = next(iter(ins - {v}))
    d["corr"][v] = sorted(set(d["corr"][v]) | {i})
    assert any("input spiders" in e for e in f.verify(d))


def test_cli_writes_diagram(tmp_path):
    out = tmp_path / "d.json"
    assert f.main(["--random", "3", "20", "1", "--level", "clifford", "-o", str(out), "--check-matrix"]) == 0
    d = json.loads(out.read_text())
    assert f.verify(d) == []


@pytest.mark.parametrize("level", LEVELS)
def test_forty_qubits_thousand_gates_is_fast(level):
    c = f.random_clifford_t(40, 1000, 1)
    t = time.perf_counter()
    d = f.circuit_to_diagram(c, level)
    assert time.perf_counter() - t < 30
    assert f.verify(d) == []


def test_fixed_qubits_hold_input_and_output_on_one_spider():
    # Qubits 1 and 3 only pass through (two Hadamards); qubit 0 drives the target.
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
h q[0]; h q[1]; h q[3];
x q[2]; h q[2];
cx q[0], q[2];
h q[0]; h q[1]; h q[3];
"""
    c = f.circuit_from_qasm(qasm)
    for level in ("fusion", "clifford"):
        d = f.circuit_to_diagram(c, level, "bv4")
        fixed = [i["spider"] == o["spider"] for i, o in zip(d["inputs"], d["outputs"])]
        assert fixed[1] and fixed[3], (level, fixed)
        assert f.verify(d) == []
        assert f.matches_circuit(d, c)


def test_the_matrix_check_ignores_scale_and_sees_a_wrong_phase():
    # This diagram's matrix is tiny: PyZX's comparison calls it wrong.
    c = f.random_clifford_t(6, 132, 354843295)
    d = f.circuit_to_diagram(c, "partial-clifford")
    assert f.matches_circuit(d, c)
    for s in d["spiders"][::7]:
        wrong = {**d, "spiders": [{**x, "k": (x["k"] + (x is s)) % 8} for x in d["spiders"]]}
        assert not f.matches_circuit(wrong, c)


def test_spiders_have_a_place_to_be_drawn():
    """Each spider keeps the place PyZX has it in: on a qubit's line, none on another."""
    for level in f.LEVELS:
        d = f.circuit_to_diagram(f.random_clifford_t(4, 60, 3), level)
        at = [(s["row"], s["qubit"]) for s in d["spiders"]]
        assert len(set(at)) == len(at) and all(0 <= q <= 3 for _, q in at)
