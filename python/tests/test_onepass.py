"""The one-pass packer's volumes, judged by the checker and the replay: with
routes searched, and with every route taken from the proof."""

import json
import random
from pathlib import Path

import pytest

pytest.importorskip("lattice_weave._core")

from lattice_weave import core, single
from lattice_weave.board_model import space
from lattice_weave.outcome_check import check_outcomes
from lattice_weave.schedule import write_schedule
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
