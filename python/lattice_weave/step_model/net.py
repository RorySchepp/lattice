"""``StepNet``: per-spider weights of a step-by-step order from the whole
diagram. See the package docstring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .. import core
from ..order_model import features
from ..order_model.policy import Batch, Layer

Json = dict[str, Any]
STRIDE = len(core.step_features()) + 1


class StepNet(nn.Module):
    """Spider features, ``layers`` rounds of message passing, then per
    spider ``base + head(h)``: step-feature weights and a bias. The head
    starts at zero, so an untrained network is the linear step order
    ``base`` (``models/step/step.json``'s weights when given)."""

    def __init__(self, n_in: int, hidden: int = 64, layers: int = 3, base: list[float] | None = None):
        super().__init__()
        self.config = {"n_in": n_in, "hidden": hidden, "layers": layers}
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        self.inp = nn.Linear(n_in, hidden)
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, STRIDE))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        b = torch.zeros(STRIDE)
        if base is not None:
            b[: len(base)] = torch.tensor(base, dtype=torch.float32)
        self.base = nn.Parameter(b)

    def set_scaling(self, x: torch.Tensor) -> None:
        self.mean.copy_(x.mean(0))
        if len(x) > 1:
            std = x.std(0)
            std[std < 1e-3] = 1.0
            self.std.copy_(std)

    def forward(self, b: Batch) -> torch.Tensor:
        """Per spider of the batch, ``STRIDE`` weights (step features, then the bias)."""
        h = torch.relu(self.inp((b.x - self.mean) / self.std))
        for layer in self.layers:
            h = layer(h, b)
        return self.base + self.head(h)


def graph(d: Json, board: Json, t_factories: int, period: int) -> features.Graph:
    return features.graph(d, board, t_factories, period)


@torch.no_grad()
def weights(m: StepNet, d: Json, board: Json, t_factories: int = 2, period: int = 10) -> list[float]:
    """The flat per-spider weights for a ``{"net_weights": ...}`` order."""
    w = m(Batch([graph(d, board, t_factories, period)]))
    return [float(x) for x in w.reshape(-1).tolist()]


def orders(m: StepNet, d: Json, board: Json, t_factories: int = 2, period: int = 10,
           samples: int = 0, temp: float = 1.0, seed: int = 0) -> list[Json]:
    """The network's orders for ``core.pack``: its best guess, then
    ``samples`` drawn at temperature ``temp``."""
    w = weights(m, d, board, t_factories, period)
    return [{"net_weights": w}] + [{"net_weights": w, "temp": temp, "seed": seed + i + 1}
                                   for i in range(samples)]


class NetPolicy:
    """A trained step network as an order policy (``order_model.order``):
    its best guess and ``samples`` orders drawn from it."""

    def __init__(self, path: str | Path, samples: int = 0, temp: float = 1.0, seed: int = 0):
        self.net = load(path)
        self.samples, self.temp, self.seed = samples, temp, seed

    def orders(self, diagram: Json, board: Json, t_factories: int, period: int) -> list[Json]:
        return orders(self.net, diagram, board, t_factories, period, self.samples, self.temp, self.seed)


def save(m: StepNet, path: str | Path, meta: Json | None = None) -> None:
    torch.save({"kind": "step-net", "config": m.config, "state": m.state_dict(),
                "spider_features": features.SPIDER_FEATURES,
                "global_features": features.GLOBAL_FEATURES,
                "step_features": core.step_features(), "meta": meta or {}}, path)


def checkpoint(path: str | Path) -> Json:
    return torch.load(path, map_location="cpu", weights_only=True)


def load(path: str | Path) -> StepNet:
    ck = checkpoint(path)
    if ck.get("kind") != "step-net":
        raise ValueError(f"{path}: not a step network checkpoint")
    if (ck["spider_features"], ck["global_features"], ck["step_features"]) != (
            features.SPIDER_FEATURES, features.GLOBAL_FEATURES, core.step_features()):
        raise ValueError(f"{path}: trained on other features than this version computes; retrain")
    m = StepNet(**ck["config"])
    m.load_state_dict(ck["state"])
    return m.eval()
