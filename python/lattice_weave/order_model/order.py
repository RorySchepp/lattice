"""Placement orders for the packer: the ``OrderPolicy`` interface, the
trained policy and ``place_with``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from .. import core
from . import features

Json = dict[str, Any]


class OrderPolicy(Protocol):
    def orders(self, diagram: Json, board: Json, t_factories: int, period: int) -> list[list[int]]:
        """Priority lists to pack with (spider ids, first tried first), the
        policy's best guess first."""
        ...


class ModelOrder:
    """A trained ``policy.OrderNet``: its most likely order, and with
    ``samples`` that many more drawn from it. Needs PyTorch."""

    def __init__(self, path: str | Path, samples: int = 0, seed: int = 0, device: str = "cpu"):
        from . import policy

        self.net = policy.load(path, device=device)
        self.samples, self.seed, self.device = samples, seed, device

    def orders(self, diagram: Json, board: Json, t_factories: int, period: int) -> list[list[int]]:
        import torch

        from . import policy

        g = features.graph(diagram, board, t_factories, period)
        with torch.no_grad():
            scores = self.net(policy.Batch([g], self.device))
        among = policy.candidates(g, self.device)
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        picks = [policy.greedy(scores, among)] + [policy.sample(scores, among, gen)
                                                  for _ in range(self.samples)]
        return [features.full_order(p.tolist(), g.n) for p in picks]


def place_with(diagram: Json | str, board: Json, policy: OrderPolicy, t_factories: int = 2,
               period: int = 10, instructions: bool = True, **options: Any) -> Json:
    """Pack ``diagram`` on ``board`` with each of the policy's orders and
    keep the smallest volume. Raises ValueError if none fits. Options as
    for ``core.place`` (max_steps, height_weight, ...)."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    best, errors = None, []
    orders = policy.orders(d, board, t_factories, period)
    for i, order in enumerate(orders):
        try:
            s = core.place(d, board, given=order, instructions=False, **options)
        except ValueError as e:
            errors.append(str(e))
            continue
        if best is None or s["volume"] < best[1]["volume"]:
            best = (order, s, i)
    if best is None:
        raise ValueError("no order of the policy fits this board: " + "; ".join(errors[:3]))
    order, s, i = best
    if instructions:
        s = core.place(d, board, given=order, instructions=True, **options)
    # Which of the policy's orders won (0: its most likely one), of how many.
    s["policy"] = {"tried": len(orders), "failed": len(errors), "chosen": i}
    return s
