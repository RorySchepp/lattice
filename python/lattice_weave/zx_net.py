"""The network that picks how far to simplify a circuit's ZX diagram: what
it reads, and the trained one with numpy alone. ``zx_train`` trains it.

It reads the diagram once, before any rewriting (``zx_rewrite.start``):
every spider's phase, wires and what removing it would add. Spiders hear
from their neighbours for a few rounds, and the whole gives one number per
setting: its log volume against the default setting's."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import models
from .zx_rewrite import DEFAULT, SETTINGS, Links

Json = dict[str, Any]
KIND = "zx-net"
STEPS = (-1, 0, 2, 5, 10)
NODE = ["t", "s", "pi", "wires", "input", "output", "removable", "adds",
        *(f"adds<={x}" for x in STEPS), "options"]
WHOLE = ["spiders", "wires", "t", "s", "removable", *(f"adds<={x}" for x in STEPS), "degree", "qubits", "t_share",
         "removable_share"]


class Graph:
    """What the network reads: ``x`` (spiders, ``NODE``), ``whole``
    (``WHOLE``), ``wires`` (2, both ways)."""

    def __init__(self, x: Any, whole: Any, wires: Any):
        self.x, self.whole = np.asarray(x, np.float32), np.asarray(whole, np.float32)
        self.wires = np.asarray(wires, np.int64).reshape(2, -1)

    def json(self) -> Json:
        return {"x": np.round(self.x, 4).tolist(), "whole": np.round(self.whole, 5).tolist(),
                "wires": self.wires.tolist()}


def read(g: Any) -> Graph:
    s = Links(g)
    vs = sorted(s.k)
    at = {v: i for i, v in enumerate(vs)}
    ins, outs = set(g.inputs()), set(g.outputs())
    x = []
    for v in vs:
        k, near = s.k[v], s.adj[v]
        costs = [s.cost(o) for o in s.options(v)]
        low = min(costs, default=None)
        x.append([k % 2, k in (2, 6), k == 4, math.log1p(len(near - s.ends)), bool(near & ins), bool(near & outs),
                  low is not None, 0 if low is None else math.copysign(math.log1p(abs(low)), low),
                  *(low is not None and low <= t for t in STEPS), math.log1p(len(costs))])
    x = np.array(x, float).reshape(-1, len(NODE))
    wires = [(at[u], at[v]) for v in vs for u in sorted(s.adj[v] - s.ends)]
    n, m = max(1, len(vs)), len(wires) / 2
    col = lambda name: float(x[:, NODE.index(name)].sum())  # noqa: E731
    logs = [n, m, col("t"), col("s"), col("removable"), *(col(f"adds<={t}") for t in STEPS),
            sum(len(s.adj[v]) ** 2 for v in vs) / n, len(ins)]
    return Graph(x, [*map(math.log1p, logs), col("t") / n, col("removable") / n],
                 np.array(wires, np.int64).reshape(-1, 2).T)


def forward(w: dict[str, np.ndarray], layers: int, g: Graph) -> np.ndarray:
    """``zx_train.Net`` for one diagram."""
    def lin(name: str, x: np.ndarray) -> np.ndarray:
        return x @ w[name + ".weight"].T + w[name + ".bias"]

    h = np.maximum(lin("inp", (g.x - w["node_mean"]) / w["node_std"]), 0)
    src, dst = g.wires
    count = np.maximum(np.bincount(dst, minlength=len(h)), 1)[:, None]
    for i in range(layers):
        near = np.zeros_like(h)
        np.add.at(near, dst, h[src])
        m = lin(f"layers.{i}.own", h) + lin(f"layers.{i}.mean", near / count) + lin(f"layers.{i}.sum", near / 8)
        m = (m - m.mean(-1, keepdims=True)) / np.sqrt(m.var(-1, keepdims=True) + 1e-5)
        h = h + np.maximum(m * w[f"layers.{i}.norm.weight"] + w[f"layers.{i}.norm.bias"], 0)
    z = np.concatenate([(g.whole - w["whole_mean"]) / w["whole_std"], h.mean(0), h.max(0)])
    return lin("out.2", np.maximum(lin("out.0", z), 0))


def save(path: Path, layers: int, members: list[dict[str, np.ndarray]], margin: float, meta: Json) -> None:
    head = {"kind": KIND, "layers": layers, "members": len(members), "node": NODE, "whole": WHOLE,
            "settings": SETTINGS, "default": DEFAULT, "margin": margin, "meta": meta}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, __meta__=np.array(json.dumps(head)),
             **{f"{i}/{k}": v for i, w in enumerate(members) for k, v in w.items()})
    tmp.replace(path)


class ZxNet:
    """The trained network in a ``.npz`` file; several networks trained from
    different random starts are averaged."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as z:
            m = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
            if m.get("kind") != KIND:
                raise ValueError(f"{path}: not a ZX network")
            if (m["node"], m["whole"], m["settings"], m["default"]) != (NODE, WHOLE, list(SETTINGS), DEFAULT):
                raise ValueError(f"{path}: trained for other features or settings than this version's; retrain")
            self.members = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}/")}
                            for i in range(m["members"])]
        self.layers, self.margin = m["layers"], m["margin"]

    def predict(self, g: Graph) -> np.ndarray:
        """Each setting's log volume, the default's being 0."""
        y = sum(forward(w, self.layers, g) for w in self.members) / len(self.members)
        return y - y[DEFAULT]

    def pick(self, g: Any) -> int:
        """The setting to use for a diagram (``zx_rewrite.start``)."""
        return choose(self.predict(read(g)), self.margin)


def choose(y: np.ndarray, margin: float) -> int:
    """The best predicted setting; the default unless it is better by the
    margin the validation circuits set."""
    i = int(np.argmin(y))
    return i if y[i] < y[DEFAULT] - margin else DEFAULT


@lru_cache(maxsize=2)
def _load(path: str, stamp: float) -> ZxNet:
    return ZxNet(path)


def load(path: str | None = None) -> ZxNet | None:
    """The network in ``models/zx`` (or at ``path``), if there is one."""
    path = models.default(models.ZX, path)
    return _load(path, Path(path).stat().st_mtime) if path else None
