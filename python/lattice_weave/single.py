"""The compile after ZX and flow: one order, one board, one pack, and
nothing that can fail. The GUI, ``weave place`` and ``weave bench`` run it.

1. **Order.** Greedy, fixed from the graph: inputs first, then the spider
   that adds the fewest open spiders (``ORDERS``).
2. **Width.** The most spiders that order holds open at once
   (``core.order_width``) sets the slots a board needs: about that width
   (``core.order_slots``). Outputs have no tiles of their own: each ends on
   any slot, and the schedule's board says which.
3. **Board.** Every family board with between that many and three times
   that many slots, for each T factory count, is a safe board: the
   packer always finishes on it. The board network predicts each one's
   volume and the smallest is taken. The inputs go on slots spread over it.
4. **Pack.** That board is packed once, in that order (``onepass/``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from . import core
from .board_model import inputs, space

Json = dict[str, Any]

MAX_SIZE = 3.0
"""Safe boards have up to this many times the slots the order needs."""

ORDERS = {
    "greedy": "Greedy: the spider that adds the fewest open spiders",
    "greedy-random": "Greedy with random ties (seeded)",
}
"""The spider orders: each depends only on the graph, never on a board."""


def order_for(d: Json, kind: str = "greedy", seed: int = 1) -> list[int]:
    """A spider order fixed from the graph alone (``ORDERS``). Input
    spiders come first (they start as columns)."""
    if kind not in ORDERS:
        raise ValueError(f"unknown spider order {kind!r}")
    return core.greedy_order(d, seed if kind == "greedy-random" else None)


def need_slots(d: Json, order: list[int]) -> tuple[int, int]:
    """The order's width (``core.order_width``) and the slots a safe board
    needs for it (``core.order_slots``)."""
    return core.order_width(d, order), core.order_slots(d, order)


def safe_keys(d: Json, need: int, t_counts: list[int | str], period: int = 10) -> list[Json]:
    """Every valid family board with ``need`` to ``MAX_SIZE * need`` slots,
    for each T factory count: ``{cols, rows, c, r, width, height,
    t_factories}`` each. Slot lines a side are capped (``space.side_limit``),
    or wider when the slots need it."""
    top = math.floor(MAX_SIZE * need)
    side = max(space.side_limit(d), 2 * math.isqrt(top) + 4)
    out = []
    for t in t_counts:
        for cols in space.PATTERNS:
            for rows in space.PATTERNS:
                for c in range(space.step(cols), side + 1, space.step(cols)):
                    for r in range(space.step(rows), side + 1, space.step(rows)):
                        if not need <= c * r <= top:
                            continue
                        key = {"cols": cols, "rows": rows, "c": c, "r": r}
                        if t == core.EVERY_PORT:
                            key["free_t"] = True
                        b = space.board(d, key, t, period)
                        # Up to width + ``SAFE_SPARE`` slots (at most ``need`` + 2)
                        # a spider may have to start on a lane.
                        if b is not None and (c * r >= need + 2 or core.has_lane_spot(b)):
                            out.append({**key, "width": b["width"], "height": b["height"],
                                        "t_factories": len(b["t_ports"])})
    return out


def load_scorer(path: str | Path) -> Any:
    """The board network in an exported ``.npz`` file."""
    from .board_net.scorer import NetScorer

    return NetScorer(path)


def pick_board(d: Json, scorer: Any, need: int, period: int, order: list[int]) -> tuple[Json, float, int]:
    """The safe board the network predicts the smallest volume for: its key,
    its predicted log volume and how many it chose among."""
    if core.needs_t(d):
        free = getattr(scorer, "free_t", False)
        seen = scorer.t_counts() or list(core.T_CHOICES)
        t_counts = [t for t in core.T_CHOICES if t in seen] or list(core.T_CHOICES)
        if free:  # nothing to choose: only the layout matters
            t_counts = [core.EVERY_PORT]
    else:
        t_counts = [0]
    keys = safe_keys(d, need, t_counts, period)
    if not keys:
        raise ValueError("no family board holds this diagram's inputs")
    pred = scorer.predict(d, keys, period, order)
    best = min(range(len(keys)), key=lambda i: (pred[i], keys[i]["width"] * keys[i]["height"], i))
    return keys[best], pred[best], len(keys)


def compile_safe(diagram: Json | str, scorer: Any, period: int = 10, instructions: bool = True,
                 report: Callable[[str, str], None] | None = None, order: str = "greedy", seed: int = 1) -> Json:
    """Order, board, pack. ``scorer`` is the board network
    (``load_scorer``); ``order`` is one of ``ORDERS`` (``seed`` for random
    ties). ``report(step, detail)`` hears each step finish (order, width,
    board). A network trained for free T states (``--free-t``) gets a T state
    per port every step, whatever the ``period``. Returns ``{"board", "schedule", "summary"}``."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    free = getattr(scorer, "free_t", False)
    if free:
        period = 1
    say = report or (lambda step, detail: None)

    seq = order_for(d, order, seed)
    name = "greedy" if order == "greedy" else f"greedy with random ties (seed {seed})"
    say("order", f"{name}, {len(seq)} spiders")

    w, need = need_slots(d, seq)
    say("width", f"at most {w} open at once: {need}+ slots")

    key, pred, n_boards = pick_board(d, scorer, need, period, seq)
    n_t = key["t_factories"]
    board = inputs.place(d, space.board(d, key, n_t, period))
    ports = f"T states free at {n_t} ports" if key.get("free_t") else f"{n_t} T factor{'y' if n_t == 1 else 'ies'}"
    label = (f"{key['cols']}/{key['rows']} {key['c']}x{key['r']} slots, {ports} "
             f"({board['width']}x{board['height']} tiles)")
    say("board", f"{label}, best of {n_boards} safe boards")

    sch = core.pack(d, board, seq, instructions=instructions)
    summary = {"label": label, "volume": sch["volume"], "steps": sch["steps"], "order": name,
               "width": w, "need": need, "boards": n_boards, "board": key,
               "predicted": math.exp(pred), "t_factories": n_t}
    return {"board": board, "schedule": sch, "summary": summary}
