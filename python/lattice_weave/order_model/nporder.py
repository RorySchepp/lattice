"""The learned spider order, run with numpy alone: a graph network that
reads the diagram with no board (the board is chosen after the order) and
gives its most likely order. It was trained with PyTorch on an earlier
packer; the training code is in the git history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..board_model.npgraph import embed
from . import features

Json = dict[str, Any]


class OrderModel:
    """An exported order model: ``order(d)`` is its most likely order."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"]))
            self.w = {k: z[k] for k in z.files if k != "__meta__"}
        if meta.get("kind") != "order":
            raise ValueError(f"{path}: not an exported order model")
        if (meta["spider_features"], meta["global_features"]) != (features.SPIDER_FEATURES,
                                                                   features.GLOBAL_FEATURES):
            raise ValueError(f"{path}: trained on other features than this version computes; retrain")
        self.config = meta["config"]
        self.path = str(path)

    def scores(self, d: Json, period: int = 10) -> np.ndarray:
        """One score per spider (higher: placed earlier), with no board."""
        g = features.graph(d, None, 0, period)
        h = embed(self.w, self.config["layers"], g)
        z = np.maximum(h @ self.w["out.0.weight"].T + self.w["out.0.bias"], 0)
        return (z @ self.w["out.2.weight"].T + self.w["out.2.bias"])[:, 0]

    def order(self, d: Json, period: int = 10) -> list[int]:
        """Its most likely order: the inputs, then the other spiders by
        score, highest first (ties: the lower id)."""
        s = self.scores(d, period)
        ins = sorted({b["spider"] for b in d["inputs"]})
        rest = [v for v in range(len(s)) if v not in set(ins)]
        rest.sort(key=lambda v: (-float(s[v]), v))
        return ins + rest
