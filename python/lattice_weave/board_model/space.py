"""The boards a picker may propose for a diagram: family boards (see
``generate.rs``) by slot patterns and slot counts, valid for the diagram's
inputs, outputs and T factories."""

from __future__ import annotations

import math
from typing import Any

from .. import core

Json = dict[str, Any]
PATTERNS = ("single", "paired")


def step(pattern: str) -> int:
    """Slot lines come in ones (single) or pairs (paired)."""
    return 2 if pattern == "paired" else 1


def board(d: Json, key: Json, t_factories: int, period: int, free_outputs: bool = False) -> Json | None:
    """The family board for ``key`` (cols, rows, c, r), or None if the
    family cannot make it or it fails the board checks. With
    ``free_outputs`` it lists no output tiles: outputs end on any slot."""
    try:
        b = core.board_family(cols=key["cols"], rows=key["rows"], c=key["c"], r=key["r"],
                              inputs=len(d["inputs"]), outputs=0 if free_outputs else len(d["outputs"]),
                              fixed=[] if free_outputs else core.fixed_qubits(d),
                              t_factories=t_factories, period=period)
    except ValueError:
        return None
    return b if not core.board_check(b) else None


def side_limit(d: Json) -> int:
    """The most slot lines along one side a proposal may use: generous
    around the near-square board that holds the inputs and outputs."""
    io = len(d["inputs"]) + len(d["outputs"])
    return min(32, 2 * math.ceil(math.sqrt(io + len(d["spiders"]) / 4)) + 4)


def candidates(d: Json, t_factories: int, period: int, limit: int | None = None) -> list[Json]:
    """Every valid board key up to ``limit`` slot lines a side:
    ``{cols, rows, c, r, width, height}`` each."""
    limit = limit or side_limit(d)
    out = []
    for cols in PATTERNS:
        for rows in PATTERNS:
            for c in range(step(cols), limit + 1, step(cols)):
                for r in range(step(rows), limit + 1, step(rows)):
                    key = {"cols": cols, "rows": rows, "c": c, "r": r}
                    b = board(d, key, t_factories, period)
                    if b is not None:
                        out.append({**key, "width": b["width"], "height": b["height"]})
    return out


def around(d: Json, centre: Json, radius: int, t_factories: int, period: int) -> list[Json]:
    """Valid keys within ``radius`` slot-line steps of ``centre``'s c and r,
    for every pattern pair (c and r rounded to each pattern's step)."""
    out, seen = [], set()
    for cols in PATTERNS:
        for rows in PATTERNS:
            sc, sr = step(cols), step(rows)
            c0 = max(sc, round(centre["c"] / sc) * sc)
            r0 = max(sr, round(centre["r"] / sr) * sr)
            for dc in range(-radius, radius + 1):
                for dr in range(-radius, radius + 1):
                    key = {"cols": cols, "rows": rows, "c": c0 + dc * sc, "r": r0 + dr * sr}
                    t = tuple(key.values())
                    if key["c"] < sc or key["r"] < sr or t in seen:
                        continue
                    seen.add(t)
                    b = board(d, key, t_factories, period)
                    if b is not None:
                        out.append({**key, "width": b["width"], "height": b["height"], "board": b})
    return out
