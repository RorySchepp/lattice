import json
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
    picker = single.load_scorer(models.default(models.BOARD))
    return {p.stem: single.compile_safe(json.loads(p.read_text()), picker, instructions=False)["schedule"]
            for p in sorted(FIXTURES.glob("[cf]*.json"))}
