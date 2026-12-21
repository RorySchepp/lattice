"""The one-pass packer's volumes, judged by the checker and the replay: with
routes searched, and with every route taken from the proof."""

import json
import random
from pathlib import Path

import pytest

pytest.importorskip("lattice_weave._core")

from lattice_weave import core
from lattice_weave.volume_check import check_volume

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = sorted((ROOT / "crates/lattice-weave/tests/fixtures/diagrams").glob("[cf]*.json"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_every_volume_is_right(path):
    d = json.loads(path.read_text())
    shuffled = list(range(len(d["spiders"])))
    random.Random(4).shuffle(shuffled)
    for order in (core.greedy_order(d), shuffled):
        need = core.order_width(d, order) + core.SAFE_SPARE
        boards = core.safe_boards(d, need, 2 if core.needs_t(d) else 0)
        for i, b in enumerate(boards):
            for proof in (False, True):
                for costs in (None, [0.0] * 7) if not proof else (None,):
                    s = core.pack(d, [b], [order], instructions=False, one_pass=True, proof_only=proof,
                                  route_costs=costs)["schedule"]
                    assert check_volume(s) == [], (i, proof, costs)


def test_too_few_slots_is_said():
    d = json.loads(FIXTURES[-1].read_text())
    order = core.greedy_order(d)
    small = core.safe_boards(d, len(d["inputs"]), 2)[0]
    with pytest.raises(ValueError, match="too few slots"):
        core.pack(d, [small], [order], one_pass=True)
