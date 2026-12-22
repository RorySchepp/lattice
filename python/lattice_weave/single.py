"""The safe single pass: the GUI's compile, one pass with nothing thrown
away and nothing that can fail.

1. **Order.** One spider order, fixed from the graph before any board
   (``ORDERS``: "auto" lets a board network choose it together with the
   board, ``score_pairs``; greedy, inputs first, then the spider that
   adds the fewest open spiders; or greedy with random ties, frontier,
   the flow order, a priority list or the learned order model). The
   step-by-step orders choose as they pack, from the board's state, so
   they cannot come before the board.
2. **Width.** The most spiders that order holds open at once
   (``core.order_width``) sets the slots a board needs: that width plus
   ``core.SAFE_SPARE``. Outputs have no tiles of their own: each ends on
   any slot, and the schedule's board says which.
3. **Board.** Every family board with between that many and three times
   that many slots, for each T factory count, is a safe board: the
   packer always finishes on it. The learned board picker (``npgraph``, no
   PyTorch) predicts each one's volume and the smallest is taken. Its
   inputs then go on the slots a layout picks (``INPUTS``).
4. **Pack.** That one board is packed once, in that one order, by the
   one-pass packer (``onepass.rs``) with the weighted router.

There is no search, no second board and no fallback: the board is big
enough for the order by construction. Only the input layout ``best`` packs
more than once: the same board with every layout, keeping the smallest."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from . import core
from .board_model import inputs as input_layouts
from .board_model import space

Json = dict[str, Any]

INPUTS = {**input_layouts.LAYOUTS, "best": "Best of all (packs each)"}
"""Where the inputs go on the chosen board."""

ORDERS_TRIED = 16
"""Spider orders a board network chooses among: greedy and random ties."""

SHORTLIST = 200
"""Boards each further order is scored on."""

MAX_SIZE = 3.0
"""Safe boards have up to this many times the slots the order needs."""


ORDERS = {
    "auto": "Chosen with the board by the board network (greedy without one)",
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
    if kind == "greedy-random":
        return core.greedy_order(text, seed)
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
    if kind != "frontier":
        raise ValueError(f"unknown spider order {kind!r}")
    nb: list[list[int]] = [[] for _ in range(n)]
    for w in d["wires"]:
        nb[w["a"]].append(w["b"])
        nb[w["b"]].append(w["a"])
    placed = [False] * n
    order: list[int] = []

    def put(v: int) -> None:
        placed[v] = True
        order.append(v)

    for v in ins:
        put(v)
    while len(order) < n:
        best = None
        for v in range(n):
            if placed[v]:
                continue
            np_ = sum(placed[u] for u in nb[v])
            key = (-(2 * np_ - len(nb[v])), v)
            if best is None or key < best:
                best = key
        put(best[-1])
    return order


def need_slots(d: Json, order: list[int]) -> tuple[int, int]:
    """The order's width (``core.order_width``) and the slots a safe board
    needs for it: width + ``core.SAFE_SPARE``."""
    w = core.order_width(json.dumps(d), order)
    return w, w + core.SAFE_SPARE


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
                        b = space.board(d, key, t, period, free_outputs=True)
                        if b is not None:
                            out.append({**key, "width": b["width"], "height": b["height"], "t_factories": t})
    return out


def load_scorer(path: str | Path) -> Any:
    """The board picker in an exported ``.npz`` file: a board network
    (``board_net``) or a graph scorer (``npgraph``)."""
    import numpy as np

    from .board_model.npgraph import Scorer
    from .board_net.scorer import KIND, NetScorer

    with np.load(path, allow_pickle=False) as z:
        kind = json.loads(str(z["__meta__"])).get("kind") if "__meta__" in z.files else None
    return NetScorer(path) if kind == KIND else Scorer(path)


def load_order_model(path: str | Path) -> Any:
    """The order model in an exported ``.npz`` file (``nporder``)."""
    from .order_model.nporder import OrderModel

    return OrderModel(path)


def user_board(d: Json, spec: Json, period: int = 10) -> Json:
    """A board the user chose, its outputs free: ``{"kind": "size", "cols",
    "rows", "c", "r", "t_factories"}`` (a family board) or ``{"kind":
    "file", "text"}`` (a ``lattice-board`` file). Raises ``ValueError`` when
    it is not a board at all or has too few slots for the inputs."""
    if spec.get("kind") == "file":
        try:
            b = json.loads(spec["text"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("choose a board file (lattice-board JSON)") from None
        if not isinstance(b, dict) or b.get("format") != "lattice-board":
            raise ValueError("not a board (lattice-board) file")
        b = {**b, "outputs": []}
    else:
        t = int(spec.get("t_factories", 4)) if core.needs_t(d) else 0
        b = core.board_family(cols=spec.get("cols", "single"), rows=spec.get("rows", "single"),
                              c=int(spec["c"]), r=int(spec["r"]), inputs=len(d["inputs"]), outputs=0,
                              t_factories=t, period=period)
    bad = core.board_check(b)
    if bad:
        raise ValueError(f"the board is not valid: {bad[0]}")
    input_layouts.tiles(b, len(d["inputs"]), "left")
    return b


def safety(d: Json, board: Json, need: int) -> list[str]:
    """Why ``board`` misses the safety criterion for an order that needs
    ``need`` slots; empty when it is safe. A safe board has enough slots,
    lanes on both axes of every slot (so a path can reach it with either
    orientation) and, for a diagram with T spiders, a T factory."""
    tiles, w, h = board["tiles"], board["width"], board["height"]
    slots = [(x, y) for y in range(h) for x in range(w) if tiles[y][x] == "S"]
    lane = lambda x, y: 0 <= x < w and 0 <= y < h and tiles[y][x] == "."  # noqa: E731
    out = []
    if len(slots) < need:
        out.append(f"{len(slots)} slots, needs {need}")
    shut = sum(not ((lane(x - 1, y) or lane(x + 1, y)) and (lane(x, y - 1) or lane(x, y + 1))) for x, y in slots)
    if shut:
        out.append(f"{shut} slot{'s' if shut != 1 else ''} without a lane on both axes")
    if core.needs_t(d) and not board["t_ports"]:
        out.append("no T factory")
    return out


def _pick(d: Json, scorer: Any, need: int, period: int, order: list[int]) -> tuple[Json, float, int]:
    """The safe board the picker predicts the smallest volume for: its key,
    its predicted log volume and how many it chose among."""
    if core.needs_t(d):
        seen = scorer.t_counts() or list(core.T_CHOICES)
        t_counts = [t for t in core.T_CHOICES if t in seen] or list(core.T_CHOICES)
    else:
        t_counts = [0]
    keys = safe_keys(d, need, t_counts, period)
    if not keys:
        raise ValueError("no family board holds this diagram's inputs")
    if getattr(scorer, "reads_order", False):
        pred = scorer.predict(d, keys, period, order)
    else:
        pred = scorer.predict(d, keys, period)
    best = min(range(len(keys)), key=lambda i: (pred[i], keys[i]["width"] * keys[i]["height"], i))
    return keys[best], pred[best], len(keys)


def greedy_orders(d: Json, count: int = ORDERS_TRIED) -> list[list[int]]:
    """Greedy, then greedy with random ties, each order once."""
    text = json.dumps(d)
    out = [core.greedy_order(text)]
    for seed in range(1, count):
        o = core.greedy_order(text, seed)
        if o not in out:
            out.append(o)
    return out


def score_pairs(d: Json, scorer: Any, orders: list[list[int]], period: int = 10,
                t_counts: list[int] | None = None) -> list[tuple[float, int, Json]]:
    """``(predicted log volume, index of the order, board key)`` of every
    pair of an order and a safe board for it worth a look, smallest first.
    The first order scores all its boards; the others its ``SHORTLIST`` best
    and those too small for the first, where they fit."""
    if t_counts is None:
        t_counts = (scorer.t_counts() or list(core.T_CHOICES)) if core.needs_t(d) else [0]
    needs = [need_slots(d, o)[1] for o in orders]
    keys = safe_keys(d, needs[0], t_counts, period)
    y = scorer.predict(d, keys, period, orders[0])
    rank = sorted(range(len(keys)), key=lambda i: y[i])
    pairs = [(y[i], 0, keys[i]) for i in rank]
    look = [keys[i] for i in rank[:SHORTLIST]]
    if min(needs) < needs[0]:
        look += [k for k in safe_keys(d, min(needs), t_counts, period) if k["c"] * k["r"] < needs[0]]
    for j, (o, need) in enumerate(zip(orders, needs)):
        ks = [k for k in look if need <= k["c"] * k["r"] <= MAX_SIZE * need]
        if j and ks:
            pairs += [(v, j, k) for v, k in zip(scorer.predict(d, ks, period, o), ks)]
    return sorted(pairs, key=lambda p: (p[0], p[1], p[2]["width"] * p[2]["height"]))


def choose_pair(d: Json, scorer: Any, orders: list[list[int]], period: int = 10) -> tuple[float, int, Json]:
    """The pair to pack: the best predicted, or the first (greedy) order's
    best when the other is not better by the margin the network's
    validation set (``board_net.train.margin``)."""
    pairs = score_pairs(d, scorer, orders, period)
    if not pairs:
        raise ValueError("no family board holds this diagram's inputs")
    first = next((p for p in pairs if p[1] == 0), pairs[0])
    return pairs[0] if pairs[0][0] < first[0] - scorer.meta["margin"] else first


def compile_safe(diagram: Json | str, scorer: Any, period: int = 10, route_costs: list[float] | None = None,
                 progress: Any = None, instructions: bool = True,
                 report: Callable[..., None] | None = None,
                 order: str = "greedy", seed: int = 1, given: list[int] | None = None,
                 order_model: Any = None, board: Json | None = None, inputs: str = "spread") -> Json:
    """Run the safe single pass. ``scorer`` is the board picker
    (``load_scorer``); ``order`` is one of ``ORDERS`` (``seed`` for random
    ties, ``given`` for a priority list, ``order_model`` for the learned
    order; "auto": the network chooses order and board together); ``route_costs`` the router's cell weights (the built-in learned
    ones by default). ``board`` (``user_board``) is packed in place of the
    picker's choice, ``scorer`` then unused; if it is not safe
    (``safety``), ``summary["unsafe"]`` says why and it is packed with the
    ordinary rules, which cope better with a tight board but may fail.
    ``inputs``: a layout (``INPUTS``), or "board" for the board's own
    input tiles.
    ``report(step, detail, note)`` hears each step finish (order, width,
    board). Returns ``{"board", "schedule", "summary"}``."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    text = json.dumps(d)
    say = report or (lambda step, detail, note="": None)

    kind, pair = order, None
    if kind == "auto" and board is None and getattr(scorer, "judges_orders", False):
        orders = greedy_orders(d)
        pair = choose_pair(d, scorer, orders, period)
        order, n_orders = orders[pair[1]], len(orders)
    else:
        kind = "greedy" if kind == "auto" else kind
        order = order_for(d, kind, seed, given, order_model)
    name = {"auto": "network's order" + (", greedy" if pair and pair[1] == 0 else ""),
            "greedy": "greedy", "greedy-random": f"greedy with random ties (seed {seed})", "frontier": "frontier",
            "flow": "flow order", "given": "your priority list", "learned": "learned order"}[kind]
    say("order", f"{name}, {len(order)} spiders" + (f", best of {n_orders} orders" if pair else ""))

    w, need = need_slots(d, order)
    say("width", f"at most {w} open at once: {need}+ slots")

    if board is not None:
        unsafe, pred = safety(d, board, need), None
        n_slots = sum(row.count("S") for row in board["tiles"])
        key = {"width": board["width"], "height": board["height"], "t_factories": len(board["t_ports"])}
        n_boards, head = 1, f"your board, {n_slots} slots"
    else:
        unsafe = []
        if pair:
            pred, _, key = pair
            n_boards = len(safe_keys(d, need, scorer.t_counts() or list(core.T_CHOICES) if core.needs_t(d) else [0], period))
        else:
            key, pred, n_boards = _pick(d, scorer, need, period, order)
        board = space.board(d, key, key["t_factories"], period, free_outputs=True)
        head = f"{key['cols']}/{key['rows']} {key['c']}x{key['r']} slots"
    n_t = key["t_factories"]
    label = f"{head}, {n_t} T factor{'y' if n_t == 1 else 'ies'} ({board['width']}x{board['height']} tiles)"
    n_in = len(d["inputs"])
    if inputs == "board":
        if len(board["inputs"]) < n_in:
            raise ValueError(f"the board has {len(board['inputs'])} input tiles, the circuit needs {n_in}")
        names = ["board"]
        boards = [board]
    else:
        if inputs not in INPUTS:
            raise ValueError(f"unknown input layout {inputs!r}")
        names = list(input_layouts.LAYOUTS) if inputs == "best" else [inputs]
        boards = [input_layouts.place(d, board, x) for x in names]
    note = f"Not a safe board, so packing may fail: {'; '.join(unsafe)}." if unsafe else ""
    say("board", label if pred is None else f"{label}, best of {n_boards} safe boards", note)

    try:
        r = core.pack(text, boards, [order], instructions=instructions, route_costs=route_costs,
                      threads=0 if len(boards) > 1 else 1, progress=progress, one_pass=not unsafe)
    except ValueError as e:
        if unsafe:
            raise ValueError(f"packing failed on your board, which is not safe for this order "
                             f"({'; '.join(unsafe)})") from e
        raise
    sch, board, layout = r["schedule"], boards[r["board"]], names[r["board"]]
    summary = {"label": label, "volume": sch["volume"], "steps": sch["steps"], "order": f"{name} (fixed)",
               "width": w, "need": need, "boards": n_boards, "board": key,
               "predicted": None if pred is None else math.exp(pred), "t_factories": n_t, "unsafe": unsafe,
               "inputs": layout}
    return {"board": board, "schedule": sch, "summary": summary}
