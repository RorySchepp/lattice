"""The boards the network chooses among: family boards (``generate.rs``) by
slot patterns and slot counts."""

from __future__ import annotations

import math
from typing import Any

from .. import core

Json = dict[str, Any]
PATTERNS = ("single", "paired")


def step(pattern: str) -> int:
    """Slot lines come in ones (single) or pairs (paired)."""
    return 2 if pattern == "paired" else 1


def board(d: Json, key: Json, t_factories: int, period: int) -> Json | None:
    """The family board for ``key`` (cols, rows, c, r), or None if the
    family cannot make it or it fails the board checks. A key for free T
    states (``free_t``) has every port, whatever ``t_factories`` says."""
    try:
        b = core.board_family(cols=key["cols"], rows=key["rows"], c=key["c"], r=key["r"],
                              inputs=len(d["inputs"]), t_factories=core.EVERY_PORT if key.get("free_t") else t_factories, period=period)
    except ValueError:
        return None
    return b if not core.board_check(b) else None


def side_limit(d: Json) -> int:
    """The most slot lines along one side to consider: generous
    around the near-square board that holds the inputs and outputs."""
    io = len(d["inputs"]) + len(d["outputs"])
    return min(32, 2 * math.ceil(math.sqrt(io + len(d["spiders"]) / 4)) + 4)
