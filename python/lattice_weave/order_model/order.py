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


def load_policy(path: str | Path, samples: int = 0) -> OrderPolicy:
    """The order policy in a checkpoint: an order model (``weave-order-train``)
    or a step network (``weave-step-train``), each giving its best guess and
    ``samples`` more drawn from it. Needs PyTorch."""
    import torch

    if torch.load(path, map_location="cpu", weights_only=True).get("kind") == "step-net":
        from ..step_model.net import NetPolicy

        return NetPolicy(path, samples=samples)
    return ModelOrder(path, samples=samples)


def place_with(diagram: Json | str, board: Json, policy: OrderPolicy, t_factories: int = 2,
               period: int = 10, instructions: bool = True, **options: Any) -> Json:
    """Pack ``diagram`` on ``board`` with each of the policy's orders, in
    parallel, and keep the smallest volume (ties as for ``core.pack``).
    Raises ValueError if none fits. Options as for ``core.pack``
    (max_steps, route_costs, threads)."""
    d = json.loads(diagram) if isinstance(diagram, str) else diagram
    orders = policy.orders(d, board, t_factories, period)
    try:
        r = core.pack(d, [board], orders, instructions=instructions, **options)
    except ValueError as e:
        raise ValueError(f"no order of the policy fits this board: {e}") from None
    s = r["schedule"]
    # Which of the policy's orders won (0: its most likely one), of how many;
    # an order stopped because it could no longer win did not fail.
    failed = sum(j["error"] is not None and not j["error"].startswith("over the volume to beat")
                 for j in r["jobs"])
    s["policy"] = {"tried": len(orders), "failed": failed, "chosen": r["job"]}
    return s
