"""The order model (``policy.OrderNet``) run with numpy alone, so the safe
single pass can take a learned order without PyTorch.

Training still uses PyTorch (``weave-order-train``); ``policy.save`` also
writes the weights to a ``.npz`` beside the checkpoint (``export``). Here
the model reads the diagram with no board (the board is chosen after the
order) and gives its most likely order."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..board_model.npgraph import embed
from . import features

Json = dict[str, Any]


def export(pt_path: str | Path, npz_path: str | Path | None = None) -> Path:
    """Write an order model checkpoint's weights as ``.npz`` (needs
    PyTorch). Returns the path written."""
    import torch

    ck = torch.load(pt_path, map_location="cpu", weights_only=True)
    if ck.get("kind") == "step-net":
        raise ValueError(f"{pt_path}: a step network chooses as it packs, so it needs the board")
    out = Path(npz_path) if npz_path else Path(pt_path).with_suffix(".npz")
    meta = {"kind": "order", "config": ck["config"], "spider_features": ck["spider_features"],
            "global_features": ck["global_features"]}
    arrays = {k: v.detach().float().numpy() for k, v in ck["state"].items()}
    np.savez(out, __meta__=np.array(json.dumps(meta, default=str)), **arrays)
    return out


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
