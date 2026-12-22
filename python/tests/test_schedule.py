"""Schedules: every placement's schedule, replayed by the separate replay
checker, is the source circuit; the replay notices broken schedules.

Volumes are made by the Rust core (``lattice_weave._core``); those tests
are skipped if it has not been built (``pip install -e .``).
"""

import copy
import json
import os
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pytest

from lattice_weave.schedule import write_schedule
from lattice_weave.schedule_replay import overlap, qasm_unitary, replay

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"
HAS_CORE = importlib.util.find_spec("lattice_weave._core") is not None
MAX_PATCHES = 22  # state vectors of 2^22 amplitudes: a second or two each
needs_tool = pytest.mark.skipif(not HAS_CORE, reason="build the Rust core first: pip install -e .")


@pytest.fixture(scope="module")
def volumes() -> dict[str, dict]:
    """The board search's packing of every fixture, as a schedule without
    its instructions (the packer's own output)."""
    from lattice_weave import core
    out = {}
    for d in sorted(FIXTURES.glob("*.json")):
        if d.stem.startswith("bench"):
            continue
        out[d.stem] = core.search(d.read_text(), instructions=False)["schedule"]
    return out


def matches(lines: list[str], qasm: str) -> bool:
    m, _ = replay(lines, MAX_PATCHES)
    return overlap(qasm_unitary(qasm), m) > 1 - 1e-9


def replay_overlap(f: dict) -> float | None:
    """How closely a schedule's replay matches its circuit (None: too large)."""
    try:
        m, _ = replay(write_schedule(f), MAX_PATCHES)
    except MemoryError:
        return None
    return overlap(qasm_unitary(f["diagram"]["source"]["qasm"]), m)


@needs_tool
def test_every_schedule_is_its_circuit(volumes):
    replayed, too_big = [], []
    # One process per core (spawned: the packer has run threads here).
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), get_context("spawn")) as pool:
        for name, o in zip(volumes, pool.map(replay_overlap, volumes.values())):
            if o is None:
                too_big.append(name)
                continue
            assert o > 1 - 1e-9, name
            replayed.append(name)
    # The 2- to 4-qubit fixtures always fit; larger ones may need more patches.
    assert len(replayed) >= 22, (replayed, too_big)


def small(volumes, pred=lambda lines: True):
    for name in sorted(volumes):
        f = volumes[name]
        if f["diagram"]["stats"]["inputs"] <= 3:
            lines = write_schedule(f)
            if pred(lines):
                return f, lines
    pytest.skip("no fixture fits this mutation")


@needs_tool
def test_dropped_hadamard_is_caught(volumes):
    f, lines = small(volumes, lambda ls: any(ln.startswith("HGate") for ln in ls))
    i = next(i for i, ln in enumerate(lines) if ln.startswith("HGate"))
    assert not matches(lines[:i] + lines[i + 1:], f["diagram"]["source"]["qasm"])


@needs_tool
def test_wrong_magic_state_is_caught(volumes):
    f, lines = small(volumes, lambda ls: any(ln.startswith("RequestMagicState") for ln in ls))
    i = next(i for i, ln in enumerate(lines) if ln.startswith("RequestMagicState"))
    bad = lines.copy()
    bad[i] = f"Init {lines[i].split()[1]} +"
    assert not matches(bad, f["diagram"]["source"]["qasm"])


@needs_tool
def test_wrong_measurement_basis_is_caught(volumes):
    f, lines = small(volumes, lambda ls: any(ln.startswith("MultiBodyMeasure") and ":X" in ln for ln in ls))
    i = next(i for i, ln in enumerate(lines) if ln.startswith("MultiBodyMeasure") and ":X" in ln)
    bad = lines.copy()
    bad[i] = lines[i].replace(":X", ":Z")
    try:
        assert not matches(bad, f["diagram"]["source"]["qasm"])
    except ValueError:
        pass  # the +1 outcomes became impossible: also caught


@needs_tool
def test_fix_slot_must_be_a_plus_state(volumes):
    """Leaving an unused fix slot as |0> instead of |+> changes the result."""
    f, lines = small(volumes, lambda ls: any("fix slot" in ln for ln in ls))
    bad = [ln.replace(" +  # fix slot", " 0  # fix slot") for ln in lines]
    try:
        assert not matches(bad, f["diagram"]["source"]["qasm"])
    except ValueError:
        pass


@needs_tool
def test_broken_volume_gives_a_wrong_schedule(volumes):
    """A volume whose Hadamard wire was made plain (letters left alone)
    yields a schedule the replay rejects: the replay does not trust the
    volume."""
    f, _ = small(volumes, lambda ls: True)
    g = copy.deepcopy(f)
    wi = next(i for i, w in enumerate(g["diagram"]["wires"]) if w["hadamard"])
    g["diagram"]["wires"][wi]["hadamard"] = False
    assert not matches(write_schedule(g), f["diagram"]["source"]["qasm"])


def test_replay_by_hand():
    t_gate = ["Input 0 1", "RequestMagicState 2 2", "MultiBodyMeasure 1:Z,2:Z", "MeasureSinglePatch 2 X", "Output 0 1"]
    m, peak = replay(t_gate)
    assert overlap(np.diag([1, np.exp(1j * np.pi / 4)]), m) > 1 - 1e-9 and peak == 3
    # CNOT by lattice surgery: ancilla |+>, measure Z_c Z_a, X_a X_t, then Z on the ancilla.
    cnot = ["Input 0 1", "Input 1 2", "Init 3 +", "MultiBodyMeasure 1:Z,3:Z", "MultiBodyMeasure 3:X,2:X",
            "MeasureSinglePatch 3 Z", "Output 0 1", "Output 1 2"]
    m, _ = replay(cnot)
    assert overlap(qasm_unitary("qreg q[2];\ncx q[0], q[1];"), m) > 1 - 1e-9
    with pytest.raises(ValueError):
        replay(["Input 0 1", "Init 2 0", "Output 0 1"])  # patch 2 left over
    with pytest.raises(ValueError):
        replay(["Input 0 1", "Init 2 0", "MeasureSinglePatch 2 X", "MeasureSinglePatch 2 X", "Output 0 1"])


@needs_tool
def test_schedule_file_is_self_contained(volumes, tmp_path):
    """The schedule file holds the whole volume and the instructions: the
    volume checker passes it, the replay reads it alone (its own circuit
    included), and both notice a broken one."""
    from lattice_weave.schedule import schedule_file
    from lattice_weave.schedule_replay import main as replay_main
    from lattice_weave.volume_check import check_volume
    f = volumes["clifford-q3-s1"]
    sch = schedule_file(f)
    assert (sch["format"], sch["version"]) == ("lattice-schedule", 5)
    for k in ("board", "diagram", "spiders", "wires", "injections", "steps", "volume", "instructions"):
        assert k in sch, k
    assert sch["operations"] > 0 and sch["instructions"][0] == "Step 1"
    assert any(ln.startswith("# block ") for ln in sch["instructions"])
    assert check_volume(sch) == []
    assert write_schedule(sch) == sch["instructions"]
    p = tmp_path / "s.json"
    p.write_text(json.dumps(sch))
    assert replay_main([str(p)]) == 0
    bad = copy.deepcopy(sch)
    bad["spiders"][0]["kinds"][0] = "ZZZ"
    assert check_volume(bad)
    i = next(i for i, ln in enumerate(sch["instructions"]) if ln.startswith("RequestMagicState"))
    sch["instructions"][i] = "Init " + sch["instructions"][i].split()[1] + " +"
    p.write_text(json.dumps(sch))
    assert replay_main([str(p)]) == 1


def test_too_large_is_refused_before_running():
    from lattice_weave.schedule_replay import peak_patches
    lines = ["Input 0 1"] + [f"Init {i} +" for i in range(2, 40)]
    assert peak_patches(lines) == 40
    with pytest.raises(MemoryError):
        replay(lines, 22)
