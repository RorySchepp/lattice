"""The board scorer: a small PyTorch network that predicts the log of a
board's greedy volume from the diagram's and the board's features
(``features.vector``). The picker proposes the boards it scores lowest.
With ``fail_head`` it also predicts whether the board fails (the greedy
order does not pack it); the picker puts those boards last.

A checkpoint holds the weights, the feature lists it was trained on (a
mismatch is refused on load), the input scaling and the training run's
settings, including which records it held out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import features

Json = dict[str, Any]


class BoardScorer(nn.Module):
    def __init__(self, n_in: int, hidden: int = 64, layers: int = 3, dropout: float = 0.0,
                 fail_head: bool = False):
        super().__init__()
        self.config = {"n_in": n_in, "hidden": hidden, "layers": layers, "dropout": dropout,
                       "fail_head": fail_head}
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))
        mods: list[nn.Module] = []
        width = n_in
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), nn.ReLU()]
            if dropout:
                mods.append(nn.Dropout(dropout))
            width = hidden
        mods.append(nn.Linear(width, 2 if fail_head else 1))
        self.net = nn.Sequential(*mods)

    def set_scaling(self, x: torch.Tensor) -> None:
        """Scale inputs to the training set's mean and spread."""
        self.mean.copy_(x.mean(0))
        if len(x) > 1:
            std = x.std(0)
            # A feature that never varied in training (the factory period,
            # say) is centred but not scaled, so another value at use time
            # stays in range.
            std[std < 1e-3] = 1.0
            self.std.copy_(std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predicted log volumes."""
        return self.net((x - self.mean) / self.std)[..., 0]

    def both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted log volumes and the logits of failing (``fail_head``)."""
        y = self.net((x - self.mean) / self.std)
        return y[..., 0], y[..., 1]


def save(m: BoardScorer, path: str | Path, meta: Json | None = None) -> None:
    torch.save({
        "config": m.config,
        "state": m.state_dict(),
        "diagram_features": features.DIAGRAM_FEATURES,
        "board_features": features.BOARD_FEATURES,
        "meta": meta or {},
    }, path)


def checkpoint(path: str | Path) -> Json:
    return torch.load(path, map_location="cpu", weights_only=True)


def load(path: str | Path, device: str = "cpu") -> BoardScorer:
    ck = checkpoint(path)
    if (ck["diagram_features"], ck["board_features"]) != (features.DIAGRAM_FEATURES,
                                                         features.BOARD_FEATURES):
        raise ValueError(f"{path}: trained on other features than this version computes; retrain")
    m = BoardScorer(**ck["config"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval()


@torch.no_grad()
def predict(m: BoardScorer, xs: list[list[float]]) -> list[float]:
    """Predicted log volumes for model inputs (``features.vector``)."""
    if not xs:
        return []
    dev = next(m.parameters()).device
    return m(torch.tensor(xs, dtype=torch.float32, device=dev)).tolist()


@torch.no_grad()
def predict_fail(m: BoardScorer, xs: list[list[float]]) -> list[float]:
    """Predicted chance that each board fails (0 for a model trained
    without failures)."""
    if not xs or not m.config["fail_head"]:
        return [0.0] * len(xs)
    dev = next(m.parameters()).device
    return torch.sigmoid(m.both(torch.tensor(xs, dtype=torch.float32, device=dev))[1]).tolist()


def ranking(volumes: list[float], fails: list[float]) -> list[int]:
    """Indices best first: the boards expected to pack by predicted volume,
    then the others by their chance of failing."""
    return sorted(range(len(volumes)),
                  key=lambda i: (1, fails[i]) if fails[i] > 0.5 else (0, volumes[i]))
