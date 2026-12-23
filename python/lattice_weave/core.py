"""The Rust core (``lattice_weave._core``) with Python values: boards,
diagrams and schedules as dicts, as in their files (docs/formats.md).

``single.compile_safe`` is the whole compile; ``pack`` here is its last
step, one spider order on one board."""

from __future__ import annotations

import json
from typing import Any

from . import _core
from .schedule import schedule_file

Json = dict[str, Any]

T_CHOICES = (1, 2, 4, 8, 16)
"""The T factory counts the board network chooses among."""

EVERY_PORT = "every"
"""Instead of a T factory count: a port at every lane tile of the board's
edge, for free T states."""

SAFE_SPARE = 1
"""Slots a board needs beyond the order's width."""


def _text(x: Json | str) -> str:
    return x if isinstance(x, str) else json.dumps(x)


def board_check(board: Json | str) -> list[str]:
    """The board checks (B1--B3): one line per problem."""
    return _core.board_check(_text(board))


def board_family(**spec: Any) -> Json:
    """A board of the family: cols, rows ("single" or "paired"), c, r,
    inputs, t_factories (or ``EVERY_PORT``), period (steps per T state). Its outputs are free:
    each ends on any slot."""
    return json.loads(_core.board_family(json.dumps(spec)))


def pack(diagram: Json | str, board: Json | str, order: list[int], instructions: bool = True,
         max_steps: int = 0, proof_only: bool = False) -> Json:
    """The schedule of the diagram packed on the board in the order (spider
    ids; any left out come last). A pack always finishes on a board with
    ``SAFE_SPARE`` slots more than the order's width, or with ``order_slots``
    slots and a lane spot (``has_lane_spot``); otherwise ValueError
    says why not.

    ``max_steps``: give up above that many steps. ``proof_only``: only the
    routes of the proof (``fresh_needs``), a test of the guarantee.
    ``instructions=False`` skips the schedule writer (faster, for loops that
    only want the volume)."""
    volume = json.loads(_core.pack(_text(diagram), _text(board), [int(x) for x in order], max_steps, proof_only))
    return schedule_file(volume) if instructions else volume


def greedy_order(diagram: Json | str, seed: int | None = None) -> list[int]:
    """The greedy spider order, fixed before packing: inputs first, then
    the spider that adds the fewest open spiders (``seed``: ties broken at
    random)."""
    return _core.greedy_order(_text(diagram), seed)


def order_width(diagram: Json | str, order: list[int]) -> int:
    """The most spiders an order holds open at one placement, each on a
    slot of its own (inputs and outputs included)."""
    return _core.order_width(_text(diagram), [int(x) for x in order])


def order_slots(diagram: Json | str, order: list[int]) -> int:
    """The slots a board with a lane spot needs for an order: at most
    ``order_width`` + ``SAFE_SPARE``, and fewer if the spiders placed when it
    is fullest can each do all they have to at once, from a lane."""
    return _core.order_slots(_text(diagram), [int(x) for x in order])


def has_lane_spot(board: Json | str) -> bool:
    """Has the board a lane tile from which a spider reaches every slot, a T
    port and an S state, whatever the slots hold?"""
    return _core.has_lane_spot(_text(board))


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
