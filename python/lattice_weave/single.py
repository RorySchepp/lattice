"""The safe single pass: the GUI's compile, one pass with nothing thrown
away and nothing that can fail.

1. **Order.** One spider order, fixed from the graph before any board
   (``ORDERS``: greedy by default, inputs first, then the spider that
   adds the fewest open spiders; or greedy with random ties, frontier,
   the flow order, a priority list or the learned order model). The
   step-by-step orders choose as they pack, from the board's state, so
   they cannot come before the board.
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


ORDERS = {
    "greedy": "Greedy: the spider that adds the fewest open spiders",
    "greedy-random": "Greedy with random ties (seeded)",
    "frontier": "Frontier: the spider with the most placed neighbours",
    "flow": "Flow order: the spiders' gflow order (by id)",
    "given": "Priority list (spider ids)",
    "learned": "Learned order (order model, reads the diagram only)",
}
"""The spider orders the pass can fix before any board: each depends only on
the graph and the spiders already placed, never on a board."""


def order_for(d: Json, kind: str = "greedy", seed: int = 1, given: list[int] | None = None,
              model: Any = None) -> list[int]:
    """A spider order fixed from the graph alone (``ORDERS``). Input
    spiders come first in every order (they start as columns). ``model``:
    the order model for ``"learned"`` (``load_order_model``)."""
    text = json.dumps(d)
    if kind == "greedy":
        return core.greedy_order(text)
    if kind == "learned":
        if model is None:
            raise ValueError("the learned order needs an order model file")
        return model.order(d)
    n = len(d["spiders"])
    ins = sorted({b["spider"] for b in d["inputs"]})
    if kind == "flow":
        return ins + [v for v in range(n) if v not in set(ins)]
    if kind == "given":
        if not given:
            raise ValueError("a priority list is spider ids, comma-separated")
        bad = [v for v in given if not 0 <= int(v) < n]
        if bad:
            raise ValueError(f"no spider {bad[0]} (this diagram has spiders 0 to {n - 1})")
        seen: set[int] = set()
        out = []
        for v in ins + [int(x) for x in given] + list(range(n)):
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out
    if kind not in ("frontier", "greedy-random"):
        raise ValueError(f"unknown spider order {kind!r}")
    import random
    rng = random.Random(seed)
    nb: list[list[int]] = [[] for _ in range(n)]
    for w in d["wires"]:
        nb[w["a"]].append(w["b"])
        nb[w["b"]].append(w["a"])
    outs = {b["spider"] for b in d["outputs"]}
    placed = [False] * n
    left = [len(x) for x in nb]
    order: list[int] = []

    def put(v: int) -> None:
        placed[v] = True
        order.append(v)
        for u in nb[v]:
            left[u] -= 1

    for v in ins:
        put(v)
    while len(order) < n:
        best = None
        for v in range(n):
            if placed[v]:
                continue
            np_ = sum(placed[u] for u in nb[v])
            if kind == "frontier":
                key = (-(2 * np_ - len(nb[v])), v)
            else:
                closes = sum(1 for u in nb[v] if placed[u] and left[u] == 1 and u not in outs)
                stays = np_ < len(nb[v]) or v in outs
                key = (int(stays) - closes, -np_, rng.random(), v)
            if best is None or key < best:
                best = key
        put(best[-1])
    return order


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


def load_order_model(path: str | Path) -> Any:
    """The order model in an exported ``.npz`` file (``nporder``)."""
    from .order_model.nporder import OrderModel

    return OrderModel(path)


def compile_safe(diagram: Json | str, scorer: Any, period: int = 10, route_costs: list[float] | None = None,
                 progress: Any = None, instructions: bool = True,
                 report: Callable[[str, str], None] | None = None,
                 order: str = "greedy", seed: int = 1, given: list[int] | None = None,
                 order_model: Any = None) -> Json:
    """Run the safe single pass. ``scorer`` is the board picker
    (``load_scorer``); ``order`` is one of ``ORDERS`` (``seed`` for random
    ties, ``given`` for a priority list, ``order_model`` for the learned
    order); ``report(step, detail)`` hears each step finish (order, width,
    board). Returns ``{"board", "schedule", "summary"}``."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    text = json.dumps(d)
    say = report or (lambda step, detail: None)

    kind = order
    order = order_for(d, kind, seed, given, order_model)
    name = {"greedy": "greedy", "greedy-random": f"greedy with random ties (seed {seed})", "frontier": "frontier",
            "flow": "flow order", "given": "your priority list", "learned": "the learned order"}[kind]
    say("order", f"{name}, fixed from the graph: {len(order)} spiders")

    w, need = need_slots(d, order)
    outs = len({o["spider"] for o in d["outputs"]})
    say("width", f"at most {w['slots']} spiders other than outputs open at once: a board needs {need}+ slots "
                 f"({w['slots']} + {outs} output tile{'s' if outs != 1 else ''}, held from the first step, "
                 f"+ {core.SAFE_SPARE} spare)")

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
    summary = {"label": label, "volume": sch["volume"], "steps": sch["steps"], "order": f"{name} (fixed)",
               "width": w, "need": need, "boards": len(keys), "board": key,
               "predicted": math.exp(pred[best]), "t_factories": n_t}
    return {"board": board, "schedule": sch, "summary": summary}
