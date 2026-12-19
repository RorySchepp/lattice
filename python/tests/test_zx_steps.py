"""Per-step ZX diagrams: every packing's steps compose to its input
diagram, and broken volumes are caught (by step where they show in one)."""

import copy
import importlib.util
from pathlib import Path

import pytest

from lattice_weave.zx_steps import check_steps, step_diagrams

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
HAS_CORE = importlib.util.find_spec("lattice_weave._core") is not None

pytestmark = pytest.mark.skipif(not HAS_CORE, reason="build the Rust core first: pip install -e .")


@pytest.fixture(scope="module")
def volumes() -> dict[str, dict]:
    from lattice_weave import core
    names = ["clifford-q3-s1", "fusion-q4-s2", "clifford-q6-s0", "fusion-q5-s0"]
    out = {n: core.search((FIXTURES / f"{n}.json").read_text(), instructions=False)["schedule"] for n in names}
    out["ext"] = core.search((FIXTURES / "clifford-q5-s1.json").read_text(), instructions=False,
                             external_fixes=True)["schedule"]
    return out


def test_steps_compose_to_the_diagram(volumes):
    for name, f in volumes.items():
        findings, how = check_steps(f)
        assert findings == [] and how == "normal form", (name, findings, how)


def test_matrix_fallback_agrees(volumes):
    f = volumes["clifford-q3-s1"]
    import pyzx as zx
    from lattice_weave.frontend import to_pyzx
    from lattice_weave.readers import Diagram
    from lattice_weave.zx_steps import compose
    g = compose(step_diagrams(f), Diagram(f["diagram"]))
    zx.full_reduce(g)
    assert zx.compare_tensors(g, to_pyzx(f["diagram"]), preserve_scalar=False)


def test_every_cell_in_one_step_and_legs_match(volumes):
    f = volumes["fusion-q4-s2"]
    steps = step_diagrams(f)
    assert len(steps) == f["steps"]
    cells = sum(len(sp["cells"]) for sp in f["spiders"])
    assert sum(sum(1 for k in D["nodes"] if len(k) == 3) for D in steps) == cells
    for D, E in zip(steps, steps[1:]):
        assert [t for t, _ in D["up"]] == [t for t, _ in E["down"]]


def test_swapped_outputs_are_caught(volumes):
    f = copy.deepcopy(volumes["clifford-q6-s0"])
    outs = f["board"]["outputs"]
    outs[0], outs[1] = outs[1], outs[0]
    findings, how = check_steps(f)
    assert how == "failed" and findings


def test_flipped_patches_are_caught(volumes):
    f = copy.deepcopy(volumes["clifford-q3-s1"])
    f["patches"] = "ZX" if f.get("patches", "XZ") == "XZ" else "XZ"
    assert check_steps(f)[1] == "failed"


def test_a_wrong_phase_is_caught(volumes):
    f = copy.deepcopy(volumes["fusion-q5-s0"])
    v = next(i for i, s in enumerate(f["diagram"]["spiders"]) if s["k"] % 2 == 1)
    for inj in f["injections"]:
        if inj["spider"] == v and inj["kind"] == "T":
            inj["kind"] = "S"  # its phase now lands on nothing
    findings, how = check_steps(f)
    assert how == "failed" and findings


def test_a_wire_in_the_wrong_step_is_named(volumes):
    f = copy.deepcopy(volumes["clifford-q6-s0"])
    d = f["diagram"]
    i = next(i for i, e in enumerate(f["wires"]) if d["wires"][e["wire"]]["hadamard"])
    j = next(j for j, e in enumerate(f["wires"]) if d["wires"][e["wire"]]["hadamard"]
             and e["a"][2] != f["wires"][i]["a"][2])
    f["wires"][i]["wire"], f["wires"][j]["wire"] = f["wires"][j]["wire"], f["wires"][i]["wire"]
    findings, how = check_steps(f)
    assert how == "failed" and findings and "step" in findings[0]["at"]
