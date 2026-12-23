import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/lattice-weave/tests/fixtures/diagrams"


@pytest.fixture(scope="session")
def volumes() -> dict[str, dict]:
    """Every small fixture compiled, as a schedule without its instructions
    (the packer's own output)."""
    pytest.importorskip("lattice_weave._core")
    from lattice_weave import models, single
    picker = single.load_scorer(models.default())
    return {p.stem: single.compile_safe(json.loads(p.read_text()), picker, instructions=False)["schedule"]
            for p in sorted(FIXTURES.glob("[cf]*.json"))}


@pytest.fixture(scope="session")
def free_volumes() -> dict[str, dict]:
    """Every small fixture with a T packed with free T states, on a board
    drawn at random."""
    pytest.importorskip("lattice_weave._core")
    from lattice_weave import core, single
    from lattice_weave.board_model import inputs, space
    out = {}
    for p in sorted(FIXTURES.glob("[cf]*.json")):
        d = json.loads(p.read_text())
        if core.needs_t(d):
            order = single.order_for(d)
            key = random.Random(p.stem).choice(single.safe_keys(d, single.need_slots(d, order)[1], [core.EVERY_PORT], 1))
            out[f"{p.stem}, T free"] = core.pack(d, inputs.place(d, space.board(d, key, 0, 1)), order, instructions=False)
    return out
