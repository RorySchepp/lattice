"""The one-pass packer's volumes, judged by the checker and the replay: with
routes searched, and with every route taken from the proof."""

import json
import random
from pathlib import Path

import pytest

pytest.importorskip("lattice_weave._core")

from lattice_weave import core, frontend, single
from lattice_weave.board_model import space
from lattice_weave.outcome_check import check_outcomes
from lattice_weave.schedule import write_schedule
from lattice_weave.verify import reduces_to_wires
from lattice_weave.volume_check import check_volume

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = sorted((ROOT / "crates/lattice-weave/tests/fixtures/diagrams").glob("[cf]*.json"))


def boards(d, slots, n_t):
    """Per slot pattern pair, the near-square board with the fewest slots, at least ``slots``."""
    out = {}
    for k in single.safe_keys(d, slots, [n_t]):
        rank = (k["c"] * k["r"], abs(k["width"] - k["height"]))
        at = (k["cols"], k["rows"])
        if at not in out or rank < out[at][0]:
            out[at] = (rank, k)
    return [space.board(d, k, n_t, 10) for _, k in out.values()]


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_every_volume_is_right(path):
    d = json.loads(path.read_text())
    shuffled = list(range(len(d["spiders"])))
    random.Random(4).shuffle(shuffled)
    for order in (core.greedy_order(d), shuffled):
        need = core.order_width(d, order) + core.SAFE_SPARE
        for i, b in enumerate(boards(d, need, 2 if core.needs_t(d) else 0)):
            for proof in (False, True):
                s = core.pack(d, b, order, instructions=False, proof_only=proof)
                assert check_volume(s) == [], (i, proof)
                # Every result can be corrected in time, S fixes included.
                assert check_outcomes(write_schedule(s)) == [], (i, proof)


def test_too_few_slots_is_said():
    d = json.loads(FIXTURES[-1].read_text())
    order = core.greedy_order(d)
    small = core.board_family(c=1, r=len(d["inputs"]), inputs=len(d["inputs"]), t_factories=2)
    with pytest.raises(ValueError, match="too few slots"):
        core.pack(d, small, order)


def hub_circuit(hub, n=16):
    h = [f"h q[{i}];" for i in range(n - 1)]
    cx = [f"cx q[{i}],q[{n - 1}];" for i in range(n - 1)]
    # The X keeps the hub apart from its qubit's input: the last spider.
    x = [f"x q[{n - 1}];"] if hub == "last" else []
    text = "\n".join(["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];", *h, *x, f"h q[{n - 1}];", *cx, *h])
    return frontend.circuit_to_diagram(frontend.circuit_from_qasm(text), "partial-clifford")


@pytest.mark.parametrize("hub", ["last", "input"])
def test_a_hub_takes_its_wires_together(hub):
    """A spider with a wire to every qubit spreads out, whatever its number:
    it does not take them one a step at its column."""
    d = hub_circuit(hub)
    ends = [v for w in d["wires"] for v in (w["a"], w["b"])]
    v = max(ends, key=ends.count)
    assert ends.count(v) == len(d["wires"]) and (v == len(d["spiders"]) - 1) == (hub == "last")
    order = core.greedy_order(d)
    found = [core.pack(d, b, order, instructions=False) for b in boards(d, core.order_width(d, order) + 1, 0)]
    assert all(check_volume(s) == [] for s in found)
    assert min(s["steps"] for s in found) <= 4


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_boards_without_a_slot_to_spare(path):
    """With the fewest slots, spiders start on a lane; all is still right."""
    d = json.loads(path.read_text())
    order = core.greedy_order(d)
    need = core.order_slots(d, order)
    assert need <= core.order_width(d, order) + core.SAFE_SPARE
    ran = 0
    for free in (False, True):
        for b in boards(d, need, core.EVERY_PORT if free else 2 if core.needs_t(d) else 0):
            if not core.has_lane_spot(b):
                continue
            ran += 1
            for proof in (False, True):
                s = core.pack(d, b, order, instructions=False, proof_only=proof)
                lines = write_schedule(s)
                assert check_volume(s) == [] and check_outcomes(lines) == [], (free, proof)
                assert reduces_to_wires(lines, d["source"]["qasm"])[0] == "equal", (free, proof)
    assert ran


def test_a_hub_needs_no_slot_of_its_own():
    """Deutsch-Jozsa on 16 qubits: 16 slots, 7 x 7 tiles, two steps."""
    d = hub_circuit("last")
    order = core.greedy_order(d)
    assert core.order_slots(d, order) == 16
    b = next(space.board(d, k, 0, 10) for k in single.safe_keys(d, 16, [0]) if (k["width"], k["height"]) == (7, 7))
    s = core.pack(d, b, order, instructions=False)
    assert check_volume(s) == [] and s["steps"] == 2
