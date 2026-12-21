"""The safe single pass: the GUI's compile, one pass with nothing thrown
away and nothing that can fail.

1. **Order.** One spider order, fixed from the graph before any board
   (``core.greedy_order``: inputs first, then the spider that adds the
   fewest open spiders). A learned order takes this place later.
2. **Width.** The most spiders that order holds open at once
   (``core.order_width``) sets the slots a board needs: that width, plus a
   slot per output, plus ``core.SAFE_SPARE``.
3. **Board.** Every family board with between that many and three times
   that many slots, for each T factory count, is a safe board: the safe
   rules always finish on it. The learned board picker (``npgraph``, no
   PyTorch) predicts each one's volume and the smallest is taken.
4. **Pack.** That one board is packed once, in that one order, with the
   safe rules (``PlaceOptions::safe``, T and S states last) and the
   weighted router.

There is no search, no second board and no fallback: the board is big
enough for the order by construction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from . import core
from .board_model import space

Json = dict[str, Any]

MAX_SIZE = 3.0
"""Safe boards have up to this many times the slots the order needs."""


def need_slots(d: Json, order: list[int]) -> tuple[Json, int]:
    """The order's width (``core.order_width``) and the slots a safe board
    needs for it: width + one per output spider + ``core.SAFE_SPARE``."""
    w = core.order_width(json.dumps(d), order)
    outs = len({o["spider"] for o in d["outputs"]})
    return w, w["slots"] + outs + core.SAFE_SPARE


def safe_keys(d: Json, need: int, t_counts: list[int], period: int = 10) -> list[Json]:
    """Every valid family board with ``need`` to ``MAX_SIZE * need`` slots,
    for each T factory count: ``{cols, rows, c, r, width, height,
    t_factories}`` each. Slot lines a side are capped as the picker's
    candidates are (``space.side_limit``), or wider when the slots need it."""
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
                        b = space.board(d, key, t, period)
                        if b is not None:
                            out.append({**key, "width": b["width"], "height": b["height"], "t_factories": t})
    return out


def load_scorer(path: str | Path) -> Any:
    """The board picker in an exported ``.npz`` file (``npgraph``)."""
    from .board_model.npgraph import Scorer

    return Scorer(path)


def compile_safe(diagram: Json | str, scorer: Any, period: int = 10, route_costs: list[float] | None = None,
                 progress: Any = None, instructions: bool = True,
                 report: Callable[[str, str], None] | None = None) -> Json:
    """Run the safe single pass. ``scorer`` is the board picker
    (``load_scorer``); ``report(step, detail)`` hears each step finish
    (order, width, board). Returns ``{"board", "schedule", "summary"}``."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    text = json.dumps(d)
    say = report or (lambda step, detail: None)

    order = core.greedy_order(text)
    say("order", f"greedy, fixed from the graph: {len(order)} spiders")

    w, need = need_slots(d, order)
    outs = len({o["spider"] for o in d["outputs"]})
    say("width", f"at most {w['slots']} spiders open at once: a board needs {need}+ slots "
                 f"({w['slots']} + {outs} output{'s' if outs != 1 else ''} + {core.SAFE_SPARE} spare)")

    if core.needs_t(d):
        seen = scorer.t_counts() or list(core.T_CHOICES)
        t_counts = [t for t in core.T_CHOICES if t in seen] or list(core.T_CHOICES)
    else:
        t_counts = [0]
    keys = safe_keys(d, need, t_counts, period)
    if not keys:
        raise ValueError("no family board holds this diagram's inputs and outputs")
    pred = scorer.predict(d, keys, period)
    best = min(range(len(keys)), key=lambda i: (pred[i], keys[i]["width"] * keys[i]["height"], i))
    key = keys[best]
    board = space.board(d, key, key["t_factories"], period)
    n_t = key["t_factories"]
    label = (f"{key['cols']}/{key['rows']} {key['c']}x{key['r']} slots, {n_t} T factor{'y' if n_t == 1 else 'ies'} "
             f"({board['width']}x{board['height']} tiles)")
    say("board", f"the picker's choice of {len(keys)} safe boards: {label}, "
                 f"predicted volume {round(math.exp(pred[best]))}")

    r = core.pack(text, [board], [order], instructions=instructions, route_costs=route_costs,
                  threads=1, progress=progress, safe=True, t_last=True)
    sch = r["schedule"]
    summary = {"label": label, "volume": sch["volume"], "steps": sch["steps"], "order": "greedy (fixed)",
               "width": w, "need": need, "boards": len(keys), "board": key,
               "predicted": math.exp(pred[best]), "t_factories": n_t}
    return {"board": board, "schedule": sch, "summary": summary}
