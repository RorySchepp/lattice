"""The graph board scorer: a graph network that reads the whole diagram
(every spider, its wires and its gflow dependencies, as the order model
does) and, for each candidate board, predicts the log of the board's greedy
volume and the chance that the board fails.

The diagram is read once; each board then pools the spiders' states with
attention steered by the board's features (which spiders matter depends on
the board), next to their mean and maximum, the diagram's summary numbers
(``features.DIAGRAM_FEATURES``) and the board's (``BOARD_FEATURES``). A
small network turns that into the two outputs. Lower predicted volume is a
better board; ``model.ranking`` puts the boards it expects to fail last.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..order_model import features as gfeat
from ..order_model.policy import Batch, Layer
from . import features

Json = dict[str, Any]
N_NODE = len(gfeat.SPIDER_FEATURES) + len(gfeat.GLOBAL_FEATURES)
N_DIAGRAM = len(features.DIAGRAM_FEATURES)
N_BOARD = len(features.BOARD_FEATURES)


def node_graph(d: Json, t_factories: int, period: int) -> gfeat.Graph:
    """The spiders' features with no board (the board comes in later)."""
    return gfeat.graph(d, None, t_factories, period)


def side(d: Json) -> list[float]:
    import math

    df = features.diagram_features(d)
    return [math.log1p(float(df[f])) for f in features.DIAGRAM_FEATURES]


def board_vec(key: Json, t_factories: int, period: int) -> list[float]:
    import math

    bf = features.board_features(key, t_factories, period)
    return [math.log1p(float(bf[f])) for f in features.BOARD_FEATURES]


class BoardGraphNet(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 3, heads: int = 4):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "heads": heads}
        for name, n in (("node", N_NODE), ("diag", N_DIAGRAM), ("board", N_BOARD)):
            self.register_buffer(f"{name}_mean", torch.zeros(n))
            self.register_buffer(f"{name}_std", torch.ones(n))
        self.inp = nn.Linear(N_NODE, hidden)
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.key = nn.Linear(hidden, hidden)
        self.query = nn.Sequential(nn.Linear(N_BOARD + N_DIAGRAM, hidden), nn.ReLU(),
                                   nn.Linear(hidden, heads * hidden))
        self.heads = heads
        width = 2 * hidden + heads * hidden + N_DIAGRAM + N_BOARD
        self.out = nn.Sequential(nn.Linear(width, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, 2))

    def set_scaling(self, nodes: torch.Tensor, diags: torch.Tensor, boards: torch.Tensor) -> None:
        for name, x in (("node", nodes), ("diag", diags), ("board", boards)):
            getattr(self, f"{name}_mean").copy_(x.mean(0))
            std = x.std(0) if len(x) > 1 else torch.ones(x.shape[1])
            std[std < 1e-3] = 1.0
            getattr(self, f"{name}_std").copy_(std)

    def embed(self, b: Batch) -> list[torch.Tensor]:
        """Each diagram's spider states."""
        h = torch.relu(self.inp((b.x - self.node_mean) / self.node_std))
        for layer in self.layers:
            h = layer(h, b)
        return b.split(h)

    def score(self, h: torch.Tensor, diag: torch.Tensor, boards: torch.Tensor) -> torch.Tensor:
        """For one diagram's spider states ``h`` (n, hidden), its summary
        ``diag`` and ``boards`` (B, N_BOARD) raw log features: (B, 2), the
        predicted log volume and the logit of failing."""
        dz = (diag - self.diag_mean) / self.diag_std
        bz = (boards - self.board_mean) / self.board_std
        B = len(bz)
        q = self.query(torch.cat([bz, dz.expand(B, -1)], 1)).view(B, self.heads, -1)  # B,H,D
        k = self.key(h)                                                               # n,D
        att = torch.softmax(torch.einsum("bhd,nd->bhn", q, k) / k.shape[1] ** 0.5, -1)
        pooled = torch.einsum("bhn,nd->bhd", att, h).reshape(B, -1)
        glob = torch.cat([h.mean(0), h.max(0).values]).expand(B, -1)
        return self.out(torch.cat([glob, pooled, dz.expand(B, -1), bz], 1))


def save(m: BoardGraphNet, path: str | Path, meta: Json | None = None) -> None:
    torch.save({"kind": "board-graph", "config": m.config, "state": m.state_dict(),
                "spider_features": gfeat.SPIDER_FEATURES, "global_features": gfeat.GLOBAL_FEATURES,
                "diagram_features": features.DIAGRAM_FEATURES, "board_features": features.BOARD_FEATURES,
                "meta": meta or {}}, path)
    # The same weights for picking without PyTorch (the GUI's safe single pass).
    from .npgraph import export
    export(path)


def is_graph(path: str | Path) -> bool:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return ck.get("kind") == "board-graph"


def load(path: str | Path) -> BoardGraphNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("kind") != "board-graph":
        raise ValueError(f"{path}: not a graph board scorer")
    if (ck["spider_features"], ck["global_features"], ck["diagram_features"], ck["board_features"]) != (
            gfeat.SPIDER_FEATURES, gfeat.GLOBAL_FEATURES, features.DIAGRAM_FEATURES, features.BOARD_FEATURES):
        raise ValueError(f"{path}: trained on other features than this version computes; retrain")
    m = BoardGraphNet(**ck["config"])
    m.load_state_dict(ck["state"])
    return m.eval()


@torch.no_grad()
def predict(m: BoardGraphNet, d: Json, keys: list[Json], t_factories: int, period: int,
            ts: list[int] | None = None) -> tuple[list[float], list[float]]:
    """Predicted log volumes and chances of failing for board ``keys`` of
    diagram ``d`` (``ts``: each key's own T factory count)."""
    if not keys:
        return [], []
    h = m.embed(Batch([node_graph(d, 0, period)]))[0]
    bs = torch.tensor([board_vec(k, (ts[i] if ts else t_factories), period) for i, k in enumerate(keys)])
    y = m.score(h, torch.tensor(side(d)), bs)
    return y[:, 0].tolist(), torch.sigmoid(y[:, 1]).tolist()
