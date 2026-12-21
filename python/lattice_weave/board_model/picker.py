"""Board pickers: what the board search starts its walk from.

A picker looks at the diagram and returns a short list of board keys
(``{cols, rows, c, r}``); ``search_with`` hands them to the search as
``seeds``. The search packs them, walks to neighbours while the volume
drops and packs the best boards with every order, as it does from its own
seeds. ``pack_top`` skips the walk: it packs only the model's best
boards, each with every order. The framework (the search and the packer)
owns every rule, so a picker can only make the search slower or its
result larger, never wrong.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from .. import core
from . import features, space

Json = dict[str, Any]


class BoardPicker(Protocol):
    def propose(self, diagram: Json, t_factories: int, period: int) -> list[Json]:
        """Board keys to start from, best first. An empty list means the
        search's built-in seeds."""
        ...


class BuiltinPicker:
    """The search as it is: its own seeds (the baseline)."""

    def propose(self, diagram: Json, t_factories: int, period: int) -> list[Json]:
        return []


class ModelPicker:
    """Scores every candidate board (``space.candidates``) with a trained
    ``model.BoardScorer`` or ``graph_model.BoardGraphNet`` (which reads the
    whole diagram) and proposes the ``top_k`` with the smallest predicted
    volume, boards it expects to fail last. Needs PyTorch."""

    def __init__(self, path: str | Path, top_k: int = 3, device: str = "cpu"):
        from . import graph_model, model

        self.graph = graph_model.is_graph(path)
        self.model = graph_model.load(path) if self.graph else model.load(path, device=device)
        self.top_k = top_k
        self.path = str(path)
        self.meta = model.checkpoint(path).get("meta", {})

    def _predict(self, diagram: Json, keys: list[Json], ts: list[int], period: int) -> tuple[list[float], list[float]]:
        """Predicted log volumes and chances of failing; ``ts`` per key."""
        from . import graph_model, model

        if self.graph:
            return graph_model.predict(self.model, diagram, keys, 0, period, ts)
        df = features.diagram_features(diagram)
        xs = [features.vector(df, features.board_features(k, t, period)) for k, t in zip(keys, ts)]
        return model.predict(self.model, xs), model.predict_fail(self.model, xs)

    def scores(self, diagram: Json, t_factories: int, period: int) -> list[tuple[float, Json]]:
        """Every candidate with its predicted log volume, best first
        (``model.ranking``)."""
        from . import model

        cands = space.candidates(diagram, t_factories, period)
        pred, fail = self._predict(diagram, cands, [t_factories] * len(cands), period)
        order = model.ranking(pred, fail)
        return [(pred[i], cands[i]) for i in order]

    def propose(self, diagram: Json, t_factories: int, period: int) -> list[Json]:
        best = self.scores(diagram, t_factories, period)[: self.top_k]
        return [{k: key[k] for k in ("cols", "rows", "c", "r")} for _, key in best]

    def scores_over(self, diagram: Json, t_choices: list[int], period: int) -> list[tuple[float, Json]]:
        """Like ``scores``, over the boards of every T factory count in
        ``t_choices`` together (each key also holds its ``t_factories``):
        the model's volume already counts the factories' tiles, so boards
        with different counts compare directly. A diagram with no T gets
        boards with none."""
        from . import model

        ts = sorted(set(t_choices)) if features.needs_t(diagram) else [0]
        self._check_seen(ts)
        cands = [{**k, "t_factories": t} for t in ts for k in space.candidates(diagram, t, period)]
        if not cands:
            return []
        pred, fail = self._predict(diagram, cands, [k["t_factories"] for k in cands], period)
        order = model.ranking(pred, fail)
        return [(pred[i], cands[i]) for i in order]

    def choose_t(self, diagram: Json, t_choices: list[int], period: int) -> int:
        """The T factory count of the model's best board over ``t_choices``."""
        ranked = self.scores_over(diagram, t_choices, period)
        return ranked[0][1]["t_factories"] if ranked else (min(t_choices) if features.needs_t(diagram) else 0)

    def _check_seen(self, ts: list[int]) -> None:
        """Warn about factory counts the model never saw in training (when its
        checkpoint records them): its volumes there are guesses."""
        import warnings

        from ..readers import FACTORY_TILES
        if len(ts) > 1 and self.meta.get("factory_tiles") != FACTORY_TILES:
            warnings.warn(f"{self.path} was trained on volumes without the T factories' tiles: "
                          "it favours too many factories; retrain it", stacklevel=3)
        seen = self.meta.get("t_factories_seen")
        if seen is None:
            return
        new = [t for t in ts if t and t not in seen]
        if new:
            warnings.warn(f"{self.path} was trained on T factory counts {seen}, not {new}: "
                          "its choice among them is a guess", stacklevel=3)


def search_with(diagram: Json | str, picker: BoardPicker, instructions: bool = True,
                t_choices: list[int] | None = None, **options: Any) -> Json:
    """``core.search`` started from the picker's boards. Options as for
    ``core.search`` (t_factories, period, finalists, threads, ...).

    ``t_choices`` (a ``ModelPicker`` only) lets the model choose the T
    factory count too: the count of its best board over all of them, the
    search then running with that count (``picker.t_factories`` in the
    result) in place of ``t_factories``. ``t_factories="auto"`` does that over
    ``core.T_CHOICES``; a picker that cannot choose a count (no
    ``scores_over``, or a checkpoint whose volumes left out the factories'
    tiles) gets the count the built-in search finds best."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    period = options.get("period", 10)
    chosen = None
    auto = options.get("t_factories") == "auto"
    if auto:
        options = {k: v for k, v in options.items() if k != "t_factories"}
        t_choices = t_choices or _auto_choices(picker)
        if not t_choices and features.needs_t(d):
            r = core.search(d, instructions=False, **options, t_factories="auto")
            chosen = r["summary"]["auto_t"]["t_factories"]
            options["t_factories"] = chosen
    if t_choices and features.needs_t(d) and hasattr(picker, "scores_over"):
        ranked = picker.scores_over(d, t_choices, period)
        if ranked:
            chosen = ranked[0][1]["t_factories"]
            options = {**options, "t_factories": chosen}
    t = options.get("t_factories", 2) if features.needs_t(d) else 0
    seeds = picker.propose(d, t, period)
    extra = {} if chosen is None else {"t_factories": chosen}
    if seeds:
        try:
            r = core.search(d, instructions=instructions, **{**options, "seeds": seeds})
            r["picker"] = {"proposed": seeds, "fell_back": _fell_back(r, seeds), **extra}
            return r
        except ValueError as e:
            # No proposed board could be packed: the built-in seeds instead.
            if "no board could be packed" not in str(e):
                raise
    try:
        r = core.search(d, instructions=instructions, **options)
    except ValueError as e:
        if not auto or not core.nothing_fits(e):
            raise
        # Nothing packs with the model's count: look at the others.
        r = core.search(d, instructions=instructions, **{**options, "t_factories": "auto"})
        extra = {"t_factories": len(r["board"]["t_ports"])}
    r["picker"] = {"proposed": seeds, "fell_back": bool(seeds), **extra}
    return r


def _auto_choices(picker: BoardPicker) -> list[int]:
    """The counts of ``core.T_CHOICES`` the picker can choose among: those it
    was trained on, none if it never learned what a factory costs."""
    from ..readers import FACTORY_TILES

    meta = getattr(picker, "meta", {})
    if not hasattr(picker, "scores_over") or meta.get("factory_tiles") != FACTORY_TILES:
        return []
    seen = meta.get("t_factories_seen")
    return [t for t in core.T_CHOICES if seen is None or t in seen]


def pack_top(diagram: Json | str, picker: "ModelPicker", k: int, instructions: bool = True,
             t_choices: list[int] | None = None, **options: Any) -> Json:
    """The picker in place of the walk: pack only its ``k`` best boards,
    each with every order of the portfolio (in parallel threads), and keep
    the smallest volume (ties: fewer steps, fewer cells, then the
    better-ranked board and the earlier order; see ``core.pack``). If none of them packs, the full built-in
    search instead (``picker.fell_back``). Options as for ``core.search``;
    ``threads`` (0: one per core) sets the threads here too.
    ``t_choices``: the k best boards over all these T factory counts
    (``scores_over``), so the k boards may have different counts; the
    fallback search uses the count of the best one.

    Returns ``{"board", "schedule", "summary", "picker"}`` like
    ``search_with``; the summary holds ``volume``, ``steps``, ``order`` and
    per board (``candidates``) its key and best volume."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    if options.get("t_factories") == "auto":
        # As for search_with: the model chooses the count among those it knows.
        options = {x: v for x, v in options.items() if x != "t_factories"}
        t_choices = t_choices or _auto_choices(picker) or [core.T_START]
    t = options.get("t_factories", 2) if features.needs_t(d) else 0
    period = options.get("period", 10)
    if t_choices:
        keys = [key for _, key in picker.scores_over(d, t_choices, period)[:k]]
        if keys and features.needs_t(d):
            options = {**options, "t_factories": keys[0]["t_factories"]}
    else:
        keys = [{**key, "t_factories": t} for _, key in picker.scores(d, t, period)[:k]]
    proposed = [{x: key[x] for x in ("cols", "rows", "c", "r", "t_factories")} for key in keys]
    boards = [space.board(d, key, key["t_factories"], period) for key in keys]
    valid = [i for i, b in enumerate(boards) if b is not None]
    orders = core.portfolio()
    route = {x: options[x] for x in ("route_costs", "progress") if options.get(x) is not None}
    try:
        r = core.pack(d, [boards[i] for i in valid], orders, instructions=instructions,
                      threads=options.get("threads", 0), **route)
    except ValueError:
        # None of the model's boards packs: the full built-in search.
        rest = {x: v for x, v in options.items() if x not in ("seeds",)}
        r = core.search(d, instructions=instructions, **rest)
        r["picker"] = {"proposed": proposed, "fell_back": True, "packed": len(valid) * len(orders)}
        return r
    bi = valid[r["board"]]
    best = r["jobs"][r["job"]]
    sch = r["schedule"]
    sch["orders"] = [{**j, "board": valid[j["board"]]} for j in r["jobs"]]
    # Per board, as the board search lists its candidates: every board was
    # a finalist (packed with every order); its best order's volume.
    per_board = []
    for i, key in enumerate(proposed):
        mine = [j for j in sch["orders"] if j["board"] == i and j["volume"] is not None]
        top = min(mine, key=lambda j: (j["volume"], j["steps"]), default=None)
        b = boards[i]
        per_board.append({**key, "index": i, "width": b["width"] if b else None, "height": b["height"] if b else None,
                          "volume": top and top["volume"], "steps": top and top["steps"],
                          "order": top and top["order"], "screen_volume": top and top["volume"],
                          "screen_steps": top and top["steps"], "finalist": b is not None})
    kb, bb = proposed[bi], boards[bi]
    n_t = kb["t_factories"]
    label = (f"{kb['cols']}/{kb['rows']} {kb['c']}x{kb['r']} slots, {n_t} T factor{'y' if n_t == 1 else 'ies'} "
             f"({bb['width']}x{bb['height']} tiles), the model's board {bi + 1} of {len(proposed)}")
    return {"board": boards[bi], "schedule": sch,
            "summary": {"volume": best["volume"], "steps": best["steps"], "order": best["order"],
                        "board_index": bi, "best": bi, "label": label, "t_factories": n_t,
                        "candidates": per_board},
            "picker": {"proposed": proposed, "fell_back": False, "packed": len(valid) * len(orders)}}


def _fell_back(r: Json, seeds: list[Json]) -> bool:
    """Did the search start from its built-in seeds (no proposal made a
    valid board)? The walk packs its start boards first."""
    want = {(s["cols"], s["rows"], s["c"], s["r"]) for s in seeds}
    first = r["summary"]["candidates"][0]
    return (first["cols"], first["rows"], first["c"], first["r"]) not in want
