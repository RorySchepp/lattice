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
import math
from typing import Any

from . import _core
from .schedule import schedule_file

Json = dict[str, Any]

# The T factory counts ``t_factories="auto"`` tries first, and where it starts.
T_CHOICES = (1, 2, 4, 8, 16)
T_START = 8


def _text(x: Json | str) -> str:
    return x if isinstance(x, str) else json.dumps(x)


def board_check(board: Json | str) -> list[str]:
    """The board checks (B1--B3): one line per problem."""
    return _core.board_check(_text(board))


def board_render(board: Json | str) -> str:
    return _core.board_render(_text(board))


def board_family(**spec: Any) -> Json:
    """A board of the family: cols, rows ("single" or "paired"), c, r,
    inputs, outputs, fixed (per qubit, whether its output shares its input
    tile; see ``fixed_qubits``), t_factories, period (steps per T state)."""
    return json.loads(_core.board_family(json.dumps(spec)))


def fixed_qubits(diagram: Json | str) -> list[bool]:
    """Per qubit: does one spider hold both its input and its output? Such a
    qubit gets one fixed tile for both on the family's boards."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    return [i["spider"] == o["spider"] for i, o in zip(d["inputs"], d["outputs"])]


def portfolio() -> list[str]:
    return _core.portfolio()


def place(diagram: Json | str, board: Json | str, order: str = "all", given: list[int] | None = None,
          max_steps: int = 0, instructions: bool = True,
          route_costs: list[float] | None = None, step_weights: list[float] | None = None) -> Json:
    """Pack a diagram on a board. ``order``: all (the portfolio, the best
    wins), greedy, frontier, index or shuffled-SEED; ``given`` (spider ids,
    first tried first) overrides it. ``route_costs`` (one weight per
    ``route_features()``; None: breadth-first routing) prices each cell
    ``max(0.05, 1 + Σ θ·features)``, and new layers above any route through
    built ones; see ``route_model``. ``order="learned"`` with
    ``step_weights`` (one per ``step_features()``) is the learned
    step-by-step order; see ``step_model``. Raises ValueError when no order fits;
    the result's ``orders`` lists each order's volume or error."""
    r = json.loads(_core.place(_text(diagram), _text(board), order, given, max_steps,
                               None if route_costs is None else [float(x) for x in route_costs],
                               None if step_weights is None else [float(x) for x in step_weights]))
    if r["volume"] is None:
        why = "; ".join(f"{o['order']}: {o['error']}" for o in r["log"] if o["error"])
        raise ValueError(f"no order found room on this board ({why})")
    sch = schedule_file(r["volume"]) if instructions else r["volume"]
    sch["orders"] = r["log"]
    return sch


def pack(diagram: Json | str, boards: list[Json | str], orders: list[str | list[int]] | None = None,
         instructions: bool = True, max_steps: int = 0, route_costs: list[float] | None = None,
         threads: int = 0, prune: bool = True, progress: Any = None, safe: bool = False,
         t_last: bool = False, one_pass: bool = False, proof_only: bool = False) -> Json:
    """Pack the diagram on every board with every order (default: the
    portfolio), in parallel threads (0: one per core), and keep the
    smallest volume (ties: fewer steps, fewer cells, then the earlier board
    and order). An order is a name, as for ``place``, a spider priority
    list, or ``{"step_weights": [...]}``, a learned step-by-step order. With ``prune``, a pack stops once it cannot beat the best so far.

    ``one_pass``: the packer that always finishes and undoes nothing
    (``onepass.rs``), for priority lists on boards with free outputs and a
    slot more than the order's width (``proof_only``: it takes only the
    routes of the proof, ``fresh_needs``, a test of the guarantee).
    ``safe`` and ``t_last`` are the older safe rules.

    Returns ``{"board": index, "schedule", "jobs"}``: ``jobs`` lists each
    pack's board index, order, volume and error. Raises ValueError when
    nothing packs."""
    orders = portfolio() if orders is None else orders
    r = json.loads(_core.pack(_text(diagram), [_text(b) for b in boards], json.dumps(orders), max_steps,
                              None if route_costs is None else [float(x) for x in route_costs],
                              threads, prune, progress, safe, t_last, one_pass, proof_only))
    if r["volume"] is None:
        why = "; ".join(sorted({j["error"] for j in r["jobs"] if j["error"]})[:3])
        raise ValueError(f"no board and order fit ({why})")
    sch = schedule_file(r["volume"]) if instructions else r["volume"]
    return {"board": r["best"] // max(1, len(orders)), "job": r["best"], "schedule": sch, "jobs": r["jobs"]}


def compile(diagram: Json | str, board: Json | None = None, order: str | list[int] = "all", *,
            picker: Any = None, policy: Any = None, t_choices: list[int] | None = None,
            instructions: bool = True, **options: Any) -> Json:
    """One compile, as the CLI, the GUI and the benchmark run it: the board
    (``board``, or the board search, started from a learned ``picker``'s
    boards if one is given), then the packing order: "all" (the
    portfolio), an order name ("learned" with ``step_weights``, the
    step-by-step order), a spider priority list, or a learned ``policy``
    (``order_model``), which overrides ``order``. Options as
    for ``search`` (t_factories, period, max_width, max_height, finalists,
    threads, route_costs); with a given board only route_costs,
    step_weights and period count. Returns ``{"board", "schedule"}``, plus the search's
    ``summary`` and the picker's report (``picker``) when they ran."""
    out: Json = {}
    if board is None:
        whole = order == "all" and policy is None
        try:
            if picker is not None:
                from .board_model.picker import search_with
                r = search_with(diagram, picker, instructions=instructions and whole, t_choices=t_choices,
                                **options)
            else:
                r = search(diagram, instructions=instructions and whole, **options)
        except ValueError as e:
            if not nothing_fits(e):
                raise
            # The board search found nothing: the pass that always finishes.
            safe = {k: options[k] for k in ("t_factories", "period", "threads", "route_costs") if k in options}
            r = safe_compile(diagram, instructions=instructions and whole, **safe)
            r["summary"]["fell_back"] = str(e)
        board = r["board"]
        out = {"summary": r["summary"], **({"picker": r["picker"]} if "picker" in r else {})}
        if whole:
            return {"board": board, "schedule": r["schedule"], **out}
    route = {k: options[k] for k in ("route_costs", "step_weights") if options.get(k) is not None}
    if policy is not None:
        from .order_model.order import place_with
        prog = {"progress": options["progress"]} if options.get("progress") is not None else {}
        sch = place_with(diagram, board, policy, len(board["t_ports"]), options.get("period", 10),
                         instructions, **route, **prog)
    elif isinstance(order, list):
        sch = place(diagram, board, given=order, instructions=instructions, **route)
    else:
        sch = place(diagram, board, order, instructions=instructions, **route)
    return {"board": board, "schedule": sch, **out}


def trace(diagram: Json | str, board: Json | str, order: str | list[int] | Json, max_steps: int = 0,
          route_costs: list[float] | None = None) -> Json:
    """Pack once with one order (as in ``pack``'s list) and record each
    choice of the next spider: ``{"volume", "steps", "error", "trace":
    [{"c": spider ids, the placed one first, "f": their step features}]}``."""
    return json.loads(_core.trace(_text(diagram), _text(board), json.dumps(order), max_steps,
                                  None if route_costs is None else [float(x) for x in route_costs]))


def step_features() -> list[str]:
    """The waiting-spider features a learned step-by-step order weighs, in order."""
    return _core.step_features()


def route_features() -> list[str]:
    """The cell features ``route_costs`` weighs, in order (each 0..1)."""
    return _core.route_features()


SAFE_SPARE = 1
"""Slots a board for the safe pass has beyond the order's width."""

SAFE_SIZES = (1.0, 1.5, 2.0, 3.0)
"""Board sizes the safe pass packs, as multiples of the slots its order
needs (every one of them is big enough)."""

SAFE_T_CHOICES = (1, 2, 4, 8)
"""T factory counts the safe pass tries when the count is "auto"."""


def greedy_order(diagram: Json | str) -> list[int]:
    """The fixed spider order of the pass that always finishes: inputs
    first, then the spider that adds the fewest open spiders."""
    return _core.greedy_order(_text(diagram))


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


def safe_boards(diagram: Json | str, slots: int, t_factories: int, period: int = 10) -> list[Json]:
    """Per slot pattern pair, the near-square family board with the fewest
    slots that has at least ``slots`` slots (and holds the inputs); its
    outputs are free."""
    from .board_model import space

    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    out = []
    for cols in space.PATTERNS:
        for rows in space.PATTERNS:
            sc, sr = space.step(cols), space.step(rows)
            for m in range(max(1, slots), 4 * slots + len(d["spiders"]) + 64):
                c = max(sc, math.ceil(math.ceil(math.sqrt(m)) / sc) * sc)
                r = max(sr, math.ceil(math.ceil(m / c) / sr) * sr)
                b = space.board(d, {"cols": cols, "rows": rows, "c": c, "r": r}, t_factories, period, free_outputs=True)
                if b is not None and sum(row.count("S") for row in b["tiles"]) >= slots:
                    out.append(b)
                    break
    return out


def safe_compile(diagram: Json | str, t_factories: int | str = "auto", period: int = 10,
                 order: list[int] | None = None, threads: int = 0,
                 route_costs: list[float] | None = None, instructions: bool = True,
                 sizes: tuple[float, ...] = SAFE_SIZES, progress: Any = None) -> Json:
    """The pass that always finishes: one spider order fixed first
    (``greedy_order`` unless given), boards just big enough for its width
    (``order_width`` plus ``SAFE_SPARE``), one per slot pattern
    pair, each packed once in that order by the one-pass packer
    (``onepass.rs``); the smallest volume is kept.
    ``progress``: a ``_core.Progress``, for live counts of the packs.

    Returns ``{"board", "schedule", "summary"}``; the summary holds the
    order's width and the boards tried."""
    text = _text(diagram)
    d = json.loads(text)
    name = "greedy" if order is None else "given"
    order = greedy_order(text) if order is None else [int(x) for x in order]
    w = order_width(text, order)
    if not needs_t(d):
        counts = [0]
    elif t_factories == "auto":
        counts = list(SAFE_T_CHOICES)
    else:
        counts = [int(t_factories)]
    need = w + SAFE_SPARE
    boards, seen = [], set()
    for t in counts:
        for f in sizes:
            for b in safe_boards(d, max(need, math.ceil(f * need)), t, period):
                k = json.dumps([b["tiles"], b["t_ports"]])
                if k not in seen:
                    seen.add(k)
                    boards.append(b)
    if not boards:
        raise ValueError("no family board holds this diagram's inputs")
    r = pack(text, boards, [order], instructions=instructions, route_costs=route_costs,
             threads=threads, progress=progress, one_pass=True)
    b = boards[r["board"]]
    sch = r["schedule"]
    sch["order"] = name
    sch["orders"] = [{"order": name, "volume": j["volume"], "error": j["error"]} for j in r["jobs"]]
    summary = {"label": f"safe pass, width {w}, {len(boards)} boards", "volume": sch["volume"],
               "steps": sch["steps"], "order": f"{name} (fixed)", "width": w,
               "t_factories": len(b["t_ports"]), "boards": [{"width": x["width"], "height": x["height"],
                                             "volume": j["volume"], "error": j["error"]}
                                            for x, j in zip(boards, r["jobs"])]}
    return {"board": b, "schedule": sch, "summary": summary}


def search(diagram: Json | str, instructions: bool = True, **options: Any) -> Json:
    """The board search. Options: t_factories (a count, or "auto": the count
    with the smallest volume, see ``_search_auto``), period,
    max_width, max_height, finalists, threads, route_costs (as for
    ``place``), seeds (boards
    to start the walk from, ``[{"cols", "rows", "c", "r"}, ...]``, in place
    of the built-in ones; see ``board_model.picker``), progress (a
    ``_core.Progress``, for live counts).
    Returns {"board", "schedule", "summary"}."""
    text = _text(diagram)
    options = dict(options)
    progress = options.pop("progress", None)
    if options.get("t_factories") == "auto":
        r = _search_auto(text, options, progress)
    else:
        r = json.loads(_core.search(text, json.dumps(options), progress))
    sch = schedule_file(r["volume"]) if instructions else r["volume"]
    sch["orders"] = r["log"]
    return {"board": r["board"], "schedule": sch, "summary": r["summary"]}


def _walk_counts(volume_at: Any) -> dict[int, int | None]:
    """Volumes by T factory count (None: nothing packed): ``T_START``, then
    fewer and more factories, each way for as long as the volume drops.
    Where nothing packed there is no volume to compare, so the walk goes on.
    Last, the counts halfway from the best one to its neighbours."""
    got = {T_START: volume_at(T_START)}
    i = T_CHOICES.index(T_START)
    for way in (reversed(T_CHOICES[:i]), T_CHOICES[i + 1:]):
        last = got[T_START]
        for t in way:
            got[t] = volume_at(t)
            if last is not None and (got[t] is None or got[t] >= last):
                break
            last = got[t]
    best = _best_count(got)
    if best is not None:
        i = T_CHOICES.index(best)
        for t in T_CHOICES[max(0, i - 1):i + 2]:
            mid = (t + best) // 2
            if mid not in got:
                got[mid] = volume_at(mid)
    return got


def _best_count(got: dict[int, int | None]) -> int | None:
    """The count with the smallest volume (ties: fewer factories)."""
    ok = [(v, t) for t, v in got.items() if v is not None]
    return min(ok)[1] if ok else None


def nothing_fits(e: ValueError) -> bool:
    """Did a search fail for want of a board (not for a bad input)?"""
    return any(x in str(e) for x in ("no board could be packed", "fits no board of the family",
                                     "no finalist board could be packed"))


def _search_auto(text: str, options: Json, progress: Any = None) -> Json:
    """The board search at several T factory counts (``_walk_counts``), the
    smallest volume kept. The summary's ``auto_t`` holds each count's volume.
    A diagram with no T is searched once, with no factories."""
    runs: dict[int, Json] = {}
    errors: list[ValueError] = []

    def volume_at(t: int) -> int | None:
        try:
            runs[t] = json.loads(_core.search(text, json.dumps({**options, "t_factories": t}), progress))
        except ValueError as e:
            if not nothing_fits(e):
                raise
            errors.append(e)
            return None
        return runs[t]["summary"]["volume"]

    if not needs_t(text):
        return json.loads(_core.search(text, json.dumps({**options, "t_factories": 0}), progress))
    got = _walk_counts(volume_at)
    best = _best_count(got)
    if best is None:
        raise errors[0]
    r = runs[best]
    r["summary"]["auto_t"] = {"t_factories": best, "volumes": {str(t): got[t] for t in sorted(got)}}
    return r


def needs_t(diagram: Json | str) -> bool:
    """Does the diagram have a spider that takes a T state?"""
    from .board_model.features import needs_t as f
    return f(json.loads(diagram) if isinstance(diagram, str) else diagram)


def board_auto(diagram: Json | str, route_costs: list[float] | None = None, **spec: Any) -> Json:
    """``board_family`` with the T factory count chosen for a diagram: the
    count (``_walk_counts``) whose board packs smallest with the greedy
    order. If it packs with none, the board with the fewest factories."""
    if not needs_t(diagram):
        return board_family(**{**spec, "t_factories": 0})
    text = _text(diagram)
    boards: dict[int, Json] = {}

    def volume_at(t: int) -> int | None:
        try:
            b = board_family(**{**spec, "t_factories": t})
            if board_check(b):
                return None
            boards[t] = b
            return place(text, b, order="greedy", route_costs=route_costs, instructions=False)["volume"]
        except ValueError:
            return None

    best = _best_count(_walk_counts(volume_at))
    if best is None and not boards:
        return board_family(**{**spec, "t_factories": T_CHOICES[0]})
    return boards[min(boards) if best is None else best]
