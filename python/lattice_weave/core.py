"""The Rust core (``lattice_weave._core``) with Python values: boards,
diagrams and schedules as dicts, as in their files (docs/formats.md).

    from lattice_weave import core
    r = core.search(diagram)                # the board search
    sch = core.place(diagram, r["board"])   # pack on a given board
    sch = core.place(diagram, board, given=[3, 0, 1, 2])   # a chosen order

``place`` and ``search`` return the schedule (``lattice-schedule`` version
5, instructions included): the one file the CLI and GUI write. With
``instructions=False`` they skip the schedule writer (faster, for loops that
only want the volume).
"""

from __future__ import annotations

import json
from typing import Any

from . import _core
from .schedule import schedule_file

Json = dict[str, Any]


def _text(x: Json | str) -> str:
    return x if isinstance(x, str) else json.dumps(x)


def board_check(board: Json | str) -> list[str]:
    """The board checks (B1--B3): one line per problem."""
    return _core.board_check(_text(board))


def board_render(board: Json | str) -> str:
    return _core.board_render(_text(board))


def board_family(**spec: Any) -> Json:
    """A board of the family: cols, rows ("single" or "paired"), c, r,
    inputs, outputs, t_factories, period (steps per T state)."""
    return json.loads(_core.board_family(json.dumps(spec)))


def portfolio() -> list[str]:
    return _core.portfolio()


def place(diagram: Json | str, board: Json | str, order: str = "all", given: list[int] | None = None,
          external_fixes: bool = False, max_steps: int = 0, instructions: bool = True,
          height_weight: float | None = None, route_costs: list[float] | None = None) -> Json:
    """Pack a diagram on a board. ``order``: all (the portfolio, the best
    wins), greedy, frontier, index or shuffled-SEED; ``given`` (spider ids,
    first tried first) overrides it. ``height_weight`` (None: breadth-first
    routing) prices each cell ``1 + w·height`` above the oldest layer the
    router sees, and new layers above any route through built ones.
    ``route_costs`` (one weight per ``route_features()``, in place of
    ``height_weight``) prices each cell ``max(0.05, 1 + Σ θ·features)``
    instead; see ``route_model``. Raises ValueError when no order fits;
    the result's ``orders`` lists each order's volume or error."""
    r = json.loads(_core.place(_text(diagram), _text(board), order, given, external_fixes, max_steps,
                               height_weight, None if route_costs is None else [float(x) for x in route_costs]))
    if r["volume"] is None:
        why = "; ".join(f"{o['order']}: {o['error']}" for o in r["log"] if o["error"])
        raise ValueError(f"no order found room on this board ({why})")
    sch = schedule_file(r["volume"]) if instructions else r["volume"]
    sch["orders"] = r["log"]
    return sch


def route_features() -> list[str]:
    """The cell features ``route_costs`` weighs, in order (each 0..1)."""
    return _core.route_features()


def search(diagram: Json | str, instructions: bool = True, **options: Any) -> Json:
    """The board search. Options: t_factories, period,
    external_fixes, max_width, max_height, finalists, threads, height_weight
    and route_costs (as for ``place``), seeds (boards
    to start the walk from, ``[{"cols", "rows", "c", "r"}, ...]``, in place
    of the built-in ones; see ``board_model.picker``).
    Returns {"board", "schedule", "summary"}."""
    r = json.loads(_core.search(_text(diagram), json.dumps(options)))
    sch = schedule_file(r["volume"]) if instructions else r["volume"]
    sch["orders"] = r["log"]
    return {"board": r["board"], "schedule": sch, "summary": r["summary"]}
