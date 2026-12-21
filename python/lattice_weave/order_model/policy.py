"""The ordering policy: a graph network that scores every spider.

Sorting the scores (highest first) gives the priority list for the packer.
The scores also define a Plackett-Luce distribution over orders: the first
spider is drawn with probability softmax(scores), the next from the rest,
and so on. That gives the log-probability of an order (``log_prob``, for
imitation and REINFORCE) and a way to draw orders (``sample``: sort scores
plus Gumbel noise).

The network: spider features (``features.SPIDER_FEATURES`` and
``GLOBAL_FEATURES``), scaled to the training set, then ``layers`` rounds of
message passing that mix each spider with the mean of its wire neighbours,
its gflow predecessors and its gflow successors, each with its own weights.
Plain PyTorch, no graph library.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import features

Json = dict[str, Any]


class Batch:
    """One or more ``features.Graph`` stacked into one disjoint graph."""

    def __init__(self, graphs: list[features.Graph], device: str | torch.device = "cpu"):
        xs, wires, flow, self.sizes = [], [], [], []
        off = 0
        for g in graphs:
            xs.extend(g.x)
            wires.extend((a + off, b + off) for a, b in g.wires)
            wires.extend((b + off, a + off) for a, b in g.wires)
            flow.extend((a + off, b + off) for a, b in g.flow)
            self.sizes.append(g.n)
            off += g.n
        self.x = torch.tensor(xs, dtype=torch.float32, device=device)
        self.wires = torch.tensor(wires, dtype=torch.long, device=device).reshape(-1, 2).T
        self.flow = torch.tensor(flow, dtype=torch.long, device=device).reshape(-1, 2).T
        self.n = off

    def split(self, scores: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(scores, self.sizes))


def _mean(h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """Per node, the mean of ``h`` over the edges ``src -> dst`` into it."""
    out = torch.zeros(n, h.shape[1], device=h.device, dtype=h.dtype)
    if src.numel():
        out.index_add_(0, dst, h[src])
        deg = torch.zeros(n, device=h.device, dtype=h.dtype).index_add_(
            0, dst, torch.ones_like(dst, dtype=h.dtype))
        out = out / deg.clamp_min(1).unsqueeze(1)
    return out


class Layer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_ = nn.Linear(hidden, hidden)
        self.wire = nn.Linear(hidden, hidden, bias=False)
        self.pred = nn.Linear(hidden, hidden, bias=False)
        self.succ = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, b: Batch) -> torch.Tensor:
        m = (self.self_(h) + self.wire(_mean(h, b.wires[0], b.wires[1], b.n))
             + self.pred(_mean(h, b.flow[0], b.flow[1], b.n))
             + self.succ(_mean(h, b.flow[1], b.flow[0], b.n)))
        return h + torch.relu(self.norm(m))


class OrderNet(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.config = {"n_in": n_in, "hidden": hidden, "layers": layers}
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        self.inp = nn.Linear(n_in, hidden)
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def set_scaling(self, x: torch.Tensor) -> None:
        self.mean.copy_(x.mean(0))
        if len(x) > 1:
            std = x.std(0)
            std[std < 1e-3] = 1.0  # constant in training: centred, not scaled
            self.std.copy_(std)

    def forward(self, b: Batch) -> torch.Tensor:
        """One score per spider of the batch (higher: placed earlier)."""
        h = torch.relu(self.inp((b.x - self.mean) / self.std))
        for layer in self.layers:
            h = layer(h, b)
        return self.out(h).squeeze(-1)


def log_prob(scores: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
    """Plackett-Luce log-probability of placing ``seq`` (spider indices) in
    that order, among the spiders of ``seq``."""
    s = scores[seq]
    return (s - torch.logcumsumexp(s.flip(0), 0).flip(0)).sum()


def sample(scores: torch.Tensor, among: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """An order of the spiders ``among`` drawn from the Plackett-Luce
    distribution (scores plus Gumbel noise, sorted)."""
    s = scores.detach()[among]
    u = torch.rand(s.shape, generator=gen, device=s.device).clamp(1e-9, 1 - 1e-9)
    return among[torch.argsort(s - torch.log(-torch.log(u)), descending=True)]


def greedy(scores: torch.Tensor, among: torch.Tensor) -> torch.Tensor:
    """The most likely order: ``among`` by score, highest first."""
    return among[torch.argsort(scores.detach()[among], descending=True, stable=True)]


def candidates(g: features.Graph, device: str | torch.device = "cpu") -> torch.Tensor:
    """The spiders an order ranks: all but the inputs (placed at the start)."""
    return torch.tensor([v for v in range(g.n) if v not in g.inputs], dtype=torch.long, device=device)


def save(m: OrderNet, path: str | Path, meta: Json | None = None) -> None:
    torch.save({"config": m.config, "state": m.state_dict(),
                "spider_features": features.SPIDER_FEATURES,
                "global_features": features.GLOBAL_FEATURES, "meta": meta or {}}, path)
    # The same weights for the safe single pass without PyTorch.
    from .nporder import export
    export(path)


def checkpoint(path: str | Path) -> Json:
    return torch.load(path, map_location="cpu", weights_only=True)


def load(path: str | Path, device: str = "cpu") -> OrderNet:
    ck = checkpoint(path)
    if (ck["spider_features"], ck["global_features"]) != (features.SPIDER_FEATURES,
                                                          features.GLOBAL_FEATURES):
        raise ValueError(f"{path}: trained on other features than this version computes; retrain")
    m = OrderNet(**ck["config"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval()
