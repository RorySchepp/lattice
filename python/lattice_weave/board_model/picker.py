"""Board pickers: what the board search starts its walk from.

A picker looks at the diagram and returns a short list of board keys
(``{cols, rows, c, r}``); ``search_with`` hands them to the search as
``seeds``. The search packs them, walks to neighbours while the volume
drops and packs the best boards with every order, as it does from its own
seeds. The framework (the search and the packer) owns every rule, so a
picker can only make the search slower or its result larger, never wrong.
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
    ``model.BoardScorer`` and proposes the ``top_k`` with the smallest
    predicted volume, boards it expects to fail last. Needs PyTorch."""

    def __init__(self, path: str | Path, top_k: int = 3, device: str = "cpu"):
        from . import model

        self.model = model.load(path, device=device)
        self.top_k = top_k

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


def search_with(diagram: Json | str, picker: BoardPicker, instructions: bool = True,
                **options: Any) -> Json:
    """``core.search`` started from the picker's boards. Options as for
    ``core.search`` (t_factories, period, finalists, threads, ...)."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    t = options.get("t_factories", 2) if features.needs_t(d) else 0
    seeds = picker.propose(d, t, options.get("period", 10))
    if seeds:
        try:
            r = core.search(d, instructions=instructions, **{**options, "seeds": seeds})
            r["picker"] = {"proposed": seeds, "fell_back": _fell_back(r, seeds)}
            return r
        except ValueError as e:
            # No proposed board could be packed: the built-in seeds instead.
            if "no board could be packed" not in str(e):
                raise
    r = core.search(d, instructions=instructions, **options)
    r["picker"] = {"proposed": seeds, "fell_back": bool(seeds)}
    return r


def _fell_back(r: Json, seeds: list[Json]) -> bool:
    """Did the search start from its built-in seeds (no proposal made a
    valid board)? The walk packs its start boards first."""
    want = {(s["cols"], s["rows"], s["c"], s["r"]) for s in seeds}
    first = r["summary"]["candidates"][0]
    return (first["cols"], first["rows"], first["c"], first["r"]) not in want
