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
from ..schedule import schedule_file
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
    ``model.BoardScorer`` and proposes the ``top_k`` with the smallest
    predicted volume, boards it expects to fail last. Needs PyTorch."""

    def __init__(self, path: str | Path, top_k: int = 3, device: str = "cpu"):
        from . import model

        self.model = model.load(path, device=device)
        self.top_k = top_k
        self.path = str(path)
        self.meta = model.checkpoint(path).get("meta", {})

    def scores(self, diagram: Json, t_factories: int, period: int) -> list[tuple[float, Json]]:
        """Every candidate with its predicted log volume, best first
        (``model.ranking``)."""
        from . import model

        cands = space.candidates(diagram, t_factories, period)
        df = features.diagram_features(diagram)
        xs = [features.vector(df, features.board_features(k, t_factories, period)) for k in cands]
        pred = model.predict(self.model, xs)
        order = model.ranking(pred, model.predict_fail(self.model, xs))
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
        df = features.diagram_features(diagram)
        cands, xs = [], []
        for t in ts:
            for k in space.candidates(diagram, t, period):
                cands.append({**k, "t_factories": t})
                xs.append(features.vector(df, features.board_features(k, t, period)))
        if not cands:
            return []
        pred = model.predict(self.model, xs)
        order = model.ranking(pred, model.predict_fail(self.model, xs))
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
    the smallest volume (ties: fewer steps, then the better-ranked board,
    then the earlier order). If none of them packs, the full built-in
    search instead (``picker.fell_back``). Options as for ``core.search``;
    ``threads`` (0: one per core) sets the threads here too.
    ``t_choices``: the k best boards over all these T factory counts
    (``scores_over``), so the k boards may have different counts; the
    fallback search uses the count of the best one.

    Returns ``{"board", "schedule", "summary", "picker"}`` like
    ``search_with``; the summary holds ``volume``, ``steps``, ``order`` and
    per board (``candidates``) its key and best volume."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    t = options.get("t_factories", 2) if features.needs_t(d) else 0
    period = options.get("period", 10)
    if t_choices:
        keys = [key for _, key in picker.scores_over(d, t_choices, period)[:k]]
        if keys and features.needs_t(d):
            options = {**options, "t_factories": keys[0]["t_factories"]}
    else:
        keys = [{**key, "t_factories": t} for _, key in picker.scores(d, t, period)[:k]]
    boards = [space.board(d, key, key["t_factories"], period) for key in keys]
    route = {x: options[x] for x in ("height_weight", "route_costs") if options.get(x) is not None}
    orders = core.portfolio()
    jobs = [(bi, j) for bi in range(len(boards)) for j in range(len(orders)) if boards[bi] is not None]

    def run(job):
        bi, j = job
        try:
            return bi, j, core.place(d, boards[bi], order=orders[j], instructions=False,
                                     external_fixes=options.get("external_fixes", False), **route)
        except ValueError:
            return bi, j, None

    threads = options.get("threads") or os.cpu_count() or 1
    with ThreadPoolExecutor(max_workers=max(1, min(threads, len(jobs) or 1))) as ex:
        done = list(ex.map(run, jobs))
    proposed = [{x: key[x] for x in ("cols", "rows", "c", "r", "t_factories")} for key in keys]
    ok = [(s["volume"], s["steps"], bi, j, s) for bi, j, s in done if s is not None]
    if not ok:
        rest = {x: v for x, v in options.items() if x not in ("seeds",)}
        r = core.search(d, instructions=instructions, **rest)
        r["picker"] = {"proposed": proposed, "fell_back": True, "packed": len(jobs)}
        return r
    vol, steps, bi, j, best = min(ok, key=lambda x: x[:4])
    best.pop("orders", None)
    per_board = []
    for i, key in enumerate(proposed):
        vs = [x[0] for x in ok if x[2] == i]
        per_board.append({**key, "volume": min(vs) if vs else None})
    sch = schedule_file(best) if instructions else best
    sch["orders"] = [{"order": orders[jj], "board": ii, "volume": s["volume"] if s else None}
                     for ii, jj, s in done]
    return {"board": boards[bi], "schedule": sch,
            "summary": {"volume": vol, "steps": steps, "order": orders[j], "board_index": bi,
                        "t_factories": keys[bi]["t_factories"], "candidates": per_board},
            "picker": {"proposed": proposed, "fell_back": False, "packed": len(jobs)}}


def _fell_back(r: Json, seeds: list[Json]) -> bool:
    """Did the search start from its built-in seeds (no proposal made a
    valid board)? The walk packs its start boards first."""
    want = {(s["cols"], s["rows"], s["c"], s["r"]) for s in seeds}
    first = r["summary"]["candidates"][0]
    return (first["cols"], first["rows"], first["c"], first["r"]) not in want
