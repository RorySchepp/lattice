"""The graph board scorer (``graph_model.BoardGraphNet``) run with numpy
alone, so picking a board needs no PyTorch.

Training still uses PyTorch (``weave-board-graph-train``). Its checkpoint
is exported once to a ``.npz`` beside it (``export``, which
``graph_model.save`` also calls): the weights, the network's size and the
feature lists it was trained on. ``load`` and ``predict`` here read that
file and compute the same outputs as the PyTorch network (to float
rounding; ``tests/test_board_model.py`` compares them)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..order_model import features as gfeat
from . import features

Json = dict[str, Any]


def export(pt_path: str | Path, npz_path: str | Path | None = None) -> Path:
    """Write a graph scorer checkpoint's weights as ``.npz`` (needs
    PyTorch). Returns the path written: ``npz_path``, or the checkpoint's
    with the suffix ``.npz``."""
    import torch

    ck = torch.load(pt_path, map_location="cpu", weights_only=True)
    if ck.get("kind") != "board-graph":
        raise ValueError(f"{pt_path}: not a graph board scorer")
    out = Path(npz_path) if npz_path else Path(pt_path).with_suffix(".npz")
    meta = {"kind": "board-graph", "config": ck["config"], "meta": ck.get("meta", {}),
            "spider_features": ck["spider_features"], "global_features": ck["global_features"],
            "diagram_features": ck["diagram_features"], "board_features": ck["board_features"]}
    arrays = {k: v.detach().float().numpy() for k, v in ck["state"].items()}
    np.savez(out, __meta__=np.array(json.dumps(meta, default=str)), **arrays)
    return out


class Scorer:
    """An exported graph board scorer: ``predict`` gives each board's
    predicted log volume."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            self.meta = json.loads(str(z["__meta__"]))
            self.w = {k: z[k] for k in z.files if k != "__meta__"}
        m = self.meta
        if m.get("kind") != "board-graph":
            raise ValueError(f"{path}: not an exported graph board scorer")
        if (m["spider_features"], m["global_features"], m["diagram_features"], m["board_features"]) != (
                gfeat.SPIDER_FEATURES, gfeat.GLOBAL_FEATURES, features.DIAGRAM_FEATURES,
                features.BOARD_FEATURES):
            raise ValueError(f"{path}: trained on other features than this version computes; retrain")
        self.config = m["config"]
        self.path = str(path)

    def t_counts(self) -> list[int] | None:
        """The T factory counts it was trained on, if recorded."""
        seen = self.meta.get("meta", {}).get("t_factories_seen")
        if isinstance(seen, str):
            seen = json.loads(seen)
        return [int(t) for t in seen] if seen else None

    # The network, layer by layer, as graph_model.BoardGraphNet.
    def _lin(self, name: str, x: np.ndarray) -> np.ndarray:
        y = x @ self.w[name + ".weight"].T
        b = self.w.get(name + ".bias")
        return y + b if b is not None else y

    def _embed(self, g: gfeat.Graph) -> np.ndarray:
        return embed(self.w, self.config["layers"], g, "node_mean", "node_std")

    def predict(self, d: Json, keys: list[Json], period: int = 10) -> list[float]:
        """Predicted log volume of each board ``key`` (cols, rows, c, r,
        width, height, t_factories) for diagram ``d``."""
        if not keys:
            return []
        h = self._embed(gfeat.graph(d, None, 0, period))
        diag = np.asarray(side(d), np.float32)
        boards = np.asarray([board_vec(k, k["t_factories"], period) for k in keys], np.float32)
        dz = (diag - self.w["diag_mean"]) / self.w["diag_std"]
        bz = (boards - self.w["board_mean"]) / self.w["board_std"]
        n_b, heads = len(bz), self.config["heads"]
        q = self._lin("query.0", np.concatenate([bz, np.repeat(dz[None], n_b, 0)], 1))
        q = self._lin("query.2", np.maximum(q, 0)).reshape(n_b * heads, -1)
        k = self._lin("key", h)
        a = (q @ k.T) / np.float32(math.sqrt(k.shape[1]))
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        pooled = (a @ h).reshape(n_b, -1)
        glob = np.repeat(np.concatenate([h.mean(0), h.max(0)])[None], n_b, 0)
        z = np.concatenate([glob, pooled, np.repeat(dz[None], n_b, 0), bz], 1)
        z = np.maximum(self._lin("out.0", z), 0)
        z = np.maximum(self._lin("out.2", z), 0)
        return [float(x) for x in self._lin("out.4", z)[:, 0]]


def embed(w: dict, layers: int, g: gfeat.Graph, mean: str = "mean", std: str = "std") -> np.ndarray:
    """The spiders' states after the message-passing layers that the board
    scorer, the order model and the step network share
    (``order_model.policy.Layer``), from weights ``w``."""
    def lin(name: str, x: np.ndarray) -> np.ndarray:
        y = x @ w[name + ".weight"].T
        b = w.get(name + ".bias")
        return y + b if b is not None else y

    x = np.asarray(g.x, np.float32)
    n = len(x)
    wires = np.asarray(g.wires, np.int64).reshape(-1, 2)
    flow = np.asarray(g.flow, np.int64).reshape(-1, 2)
    ws = np.concatenate([wires[:, 0], wires[:, 1]])
    wd = np.concatenate([wires[:, 1], wires[:, 0]])
    h = np.maximum(lin("inp", (x - w[mean]) / w[std]), 0)
    for i in range(layers):
        p = f"layers.{i}."
        m = (lin(p + "self_", h) + lin(p + "wire", _mean(h, ws, wd, n))
             + lin(p + "pred", _mean(h, flow[:, 0], flow[:, 1], n))
             + lin(p + "succ", _mean(h, flow[:, 1], flow[:, 0], n)))
        mu = m.mean(-1, keepdims=True)
        var = m.var(-1, keepdims=True)
        m = (m - mu) / np.sqrt(var + 1e-5) * w[p + "norm.weight"] + w[p + "norm.bias"]
        h = h + np.maximum(m, 0)
    return h


def _mean(h: np.ndarray, src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    """Per node, the mean of ``h`` over the edges ``src -> dst`` into it."""
    out = np.zeros((n, h.shape[1]), np.float32)
    if len(src):
        o = np.argsort(dst, kind="stable")
        s, t = src[o], dst[o]
        starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
        out[t[starts]] = np.add.reduceat(h[s], starts, axis=0)
        out /= np.maximum(np.bincount(dst, minlength=n), 1).astype(np.float32)[:, None]
    return out


def side(d: Json) -> list[float]:
    """The diagram's summary numbers, as ``graph_model.side``."""
    df = features.diagram_features(d)
    return [math.log1p(float(df[f])) for f in features.DIAGRAM_FEATURES]


def board_vec(key: Json, t_factories: int, period: int) -> list[float]:
    """A board's numbers, as ``graph_model.board_vec``."""
    bf = features.board_features(key, t_factories, period)
    return [math.log1p(float(bf[f])) for f in features.BOARD_FEATURES]
