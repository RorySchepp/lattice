"""The trained board network with numpy alone: what the compile uses.

A ``.npz`` file holds one or more networks trained from different random
starts; their predictions are averaged. ``tests/test_board_net.py`` checks
that this gives the PyTorch network's (``net``) numbers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import features

Json = dict[str, Any]
KIND = "board-net"


def save(path: str | Path, config: Json, members: list[dict[str, np.ndarray]], meta: Json) -> None:
    head = {"kind": KIND, "config": config, "members": len(members), "features": features.LISTS, "meta": meta}
    tmp = Path(path).with_suffix(".tmp.npz")
    np.savez(tmp, __meta__=np.array(json.dumps(head)),
             **{f"{i}/{k}": v for i, w in enumerate(members) for k, v in w.items()})
    tmp.replace(path)


class NetScorer:
    """``predict(d, keys, period, order)``: each board's log volume."""

    reads_order = True

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            m = json.loads(str(z["__meta__"]))
            if m.get("kind") != KIND:
                raise ValueError(f"{path}: not a board network")
            if m["features"] != features.LISTS:
                raise ValueError(f"{path}: trained on other features than this version computes; retrain")
            self.members: list[dict[str, np.ndarray]] = [{} for _ in range(m["members"])]
            for k in z.files:
                if k != "__meta__":
                    i, name = k.split("/", 1)
                    self.members[int(i)][name] = z[k]
        self.config, self.meta, self.path = m["config"], m["meta"], str(path)

    def t_counts(self) -> list[int] | None:
        return self.meta.get("t_factories") or None

    def predict(self, d: Json, keys: list[Json], period: int = 10,
                order: list[int] | None = None) -> list[float]:
        if order is None:
            raise ValueError("the board network reads the spider order: pass it")
        if not keys:
            return []
        c = features.case(d, order)
        b, base = features.boards(c, keys, period)
        y = sum(forward(w, self.config, c, b) for w in self.members) / len(self.members)
        return [float(v) for v in base + y]


def _mean(h: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    out = np.zeros_like(h)
    if len(src):
        o = np.argsort(dst, kind="stable")
        t = dst[o]
        starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])
        out[t[starts]] = np.add.reduceat(h[src[o]], starts, axis=0)
        out /= np.maximum(np.bincount(dst, minlength=len(h)), 1).astype(h.dtype)[:, None]
    return out


def forward(w: dict[str, np.ndarray], config: Json, c: features.Case, boards: np.ndarray,
            chunk: int = 512) -> np.ndarray:
    """``net.BoardNet`` for one case."""
    def lin(name: str, x: np.ndarray) -> np.ndarray:
        y = x @ w[name + ".weight"].T
        b = w.get(name + ".bias")
        return y if b is None else y + b

    h = np.maximum(lin("inp", (c.x - w["node_mean"]) / w["node_std"]), 0)
    prev, nxt = c.seq[:-1], c.seq[1:]
    for i in range(config["layers"]):
        p = f"layers.{i}."
        m = (lin(p + "self_", h) + lin(p + "wire", _mean(h, *c.wires)) + lin(p + "pred", _mean(h, *c.flow))
             + lin(p + "succ", _mean(h, *c.flow[::-1])) + lin(p + "before", _mean(h, prev, nxt))
             + lin(p + "after", _mean(h, nxt, prev)))
        m = (m - m.mean(-1, keepdims=True)) / np.sqrt(m.var(-1, keepdims=True) + 1e-5)
        h = h + np.maximum(m * w[p + "norm.weight"] + w[p + "norm.bias"], 0)
    k = lin("key", h).T / np.float32(math.sqrt(h.shape[1]))
    s = (c.side - w["circuit_mean"]) / w["circuit_std"]
    whole = np.concatenate([s, h.mean(0), h.max(0)])
    out = []
    for i in range(0, len(boards), chunk):
        b = (boards[i:i + chunk] - w["board_mean"]) / w["board_std"]
        sb = np.concatenate([b, np.repeat(s[None], len(b), 0)], 1)
        q = lin("query.2", np.maximum(lin("query.0", sb), 0)).reshape(len(b) * config["heads"], -1)
        a = q @ k
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        z = np.concatenate([b, np.repeat(whole[None], len(b), 0), (a @ h).reshape(len(b), -1)], 1)
        z = np.maximum(lin("out.0", z), 0)
        z = np.maximum(lin("out.2", z), 0)
        out.append(lin("out.4", z)[:, 0])
    return np.concatenate(out)
