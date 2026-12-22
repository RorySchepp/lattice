"""The Rust core (``lattice_weave._core``) with Python values: boards,
diagrams and schedules as dicts, as in their files (docs/formats.md).

``single.compile_safe`` is the whole compile; ``pack`` here is its last
step, one spider order on one board (or several of each, the smallest
volume kept)."""

from __future__ import annotations

import json
from typing import Any

from . import _core
from .schedule import schedule_file

Json = dict[str, Any]

T_CHOICES = (1, 2, 4, 8, 16)
"""The T factory counts a board picker chooses among."""

SAFE_SPARE = 1
"""Slots a board needs beyond the order's width."""


def _text(x: Json | str) -> str:
    return x if isinstance(x, str) else json.dumps(x)


def board_check(board: Json | str) -> list[str]:
    """The board checks (B1--B3): one line per problem."""
    return _core.board_check(_text(board))


def board_render(board: Json | str) -> str:
    return _core.board_render(_text(board))


def board_family(**spec: Any) -> Json:
    """A board of the family: cols, rows ("single" or "paired"), c, r,
    inputs, t_factories, period (steps per T state). Its outputs are free:
    each ends on any slot."""
    return json.loads(_core.board_family(json.dumps(spec)))


def pack(diagram: Json | str, boards: list[Json | str], orders: list[list[int]],
         instructions: bool = True, max_steps: int = 0, route_costs: list[float] | None = None,
         threads: int = 0, prune: bool = True, proof_only: bool = False) -> Json:
    """Pack the diagram on every board with every order (spider ids;
    any left out come last), in parallel threads (0: one per core), and keep the smallest
    volume (ties: fewer steps, fewer cells, then the earlier board and
    order). A pack always finishes on a board with ``SAFE_SPARE`` slots more
    than the order's width.

    ``route_costs``: the router's cell costs, one weight per
    ``route_features()`` (None: the built-in learned ones), then a price
    network's weights if there is one (``route_costs.load``). ``max_steps``:
    give up above that many steps. ``prune``: a pack stops once it cannot
    beat the best so far. ``proof_only``: only the routes of the proof
    (``fresh_needs``), a test of the guarantee. ``instructions=False`` skips
    the schedule writer (faster, for loops that only want the volume).

    Returns ``{"board": index, "schedule", "jobs"}``: ``jobs`` lists each
    pack's board index, volume, steps and error. Raises ValueError when
    nothing packs."""
    r = json.loads(_core.pack(_text(diagram), [_text(b) for b in boards], orders, max_steps,
                              None if route_costs is None else [float(x) for x in route_costs],
                              threads, prune, proof_only))
    if r["volume"] is None:
        why = "; ".join(sorted({j["error"] for j in r["jobs"] if j["error"]})[:3])
        raise ValueError(f"packing failed ({why})")
    sch = schedule_file(r["volume"]) if instructions else r["volume"]
    return {"board": r["best"] // len(orders), "schedule": sch, "jobs": r["jobs"]}


def route_features() -> list[str]:
    """The cell features ``route_costs`` weighs, in order (each 0..1)."""
    return _core.route_features()


def price_net_shape() -> tuple[list[str], int]:
    """The cell features a price network reads, and its hidden width."""
    return _core.price_net_shape()


def greedy_order(diagram: Json | str, seed: int | None = None) -> list[int]:
    """The greedy spider order, fixed before packing: inputs first, then the spider that adds the fewest open spiders (``seed``: ties
    broken at random)."""
    return _core.greedy_order(_text(diagram), seed)


def order_width(diagram: Json | str, order: list[int]) -> int:
    """The most spiders an order holds open at one placement, each on a
    slot of its own (inputs and outputs included)."""
    return _core.order_width(_text(diagram), [int(x) for x in order])


def fresh_needs(board: Json | str, most: int = 6) -> Json:
    """The route proof for one board: with a column on every slot, the empty
    layers each kind of connection (``plain`` and ``hadamard`` wires, ``t``
    and ``s`` states, an output's ``turn``) needs in the worst case. Raises
    ValueError naming a case that has no route in ``most`` layers."""
    return json.loads(_core.fresh_needs(_text(board), int(most)))


def fresh_route(board: Json | str, start: tuple[int, int], frame: int, goal: Json, layers: int) -> Json | None:
    """One route of that proof, from the column on slot ``start`` with
    orientation ``frame``. ``goal``: ``{"kind": "wire", "to": [x, y],
    "frame", "hadamard"}``, ``{"kind": "t"}``, ``{"kind": "s"}`` or
    ``{"kind": "turn", "frame"}``."""
    g = dict(goal)
    if "to" in g:
        g["to"] = {"x": g["to"][0], "y": g["to"][1]}
    return json.loads(_core.fresh_route(_text(board), tuple(start), int(frame), json.dumps(g), int(layers)))


def needs_t(diagram: Json | str) -> bool:
    """Does the diagram have a spider that takes a T state?"""
    from .board_model.features import needs_t as f
    return f(json.loads(diagram) if isinstance(diagram, str) else diagram)
