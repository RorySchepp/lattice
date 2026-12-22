"""The board network in PyTorch.

Every spider starts from its own numbers and hears from its neighbours for
a few rounds: along wires, along the gflow dependencies both ways, and from
the spiders placed just before and just after it. Each board then looks at
the spiders with attention (which ones matter depends on the board), and a
small network turns that, the circuit's numbers and the board's into one
number: the log of the steps the board takes per spider."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from . import features

Json = dict[str, Any]


def _mean(h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(h).index_add_(0, dst, h[src])
    n = torch.zeros(len(h), device=h.device).index_add_(0, dst, torch.ones(len(dst), device=h.device))
    return out / n.clamp_min(1)[:, None]


class Layer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_ = nn.Linear(hidden, hidden)
        for name in ("wire", "pred", "succ", "before", "after"):
            setattr(self, name, nn.Linear(hidden, hidden, bias=False))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, b: "Batch") -> torch.Tensor:
        m = (self.self_(h) + self.wire(_mean(h, *b.wires)) + self.pred(_mean(h, *b.flow))
             + self.succ(_mean(h, *b.flow.flip(0))) + self.before(_mean(h, *b.seq))
             + self.after(_mean(h, *b.seq.flip(0))))
        return h + torch.relu(self.norm(m))


class Batch:
    """Several cases with their boards, as padded tensors."""

    def __init__(self, items: list[tuple[features.Case, np.ndarray]], device: Any = "cpu"):
        off = np.cumsum([0] + [len(c.x) for c, _ in items])

        def edges(get: Any) -> torch.Tensor:
            return torch.from_numpy(np.concatenate([get(c) + o for (c, _), o in zip(items, off)], 1)).to(device)

        self.x = torch.from_numpy(np.concatenate([c.x for c, _ in items])).to(device)
        self.wires, self.flow = edges(lambda c: c.wires), edges(lambda c: c.flow)
        self.seq = edges(lambda c: np.stack([c.seq[:-1], c.seq[1:]]))
        self.side = torch.from_numpy(np.stack([c.side for c, _ in items])).to(device)
        n, b = max(len(c.x) for c, _ in items), max(len(k) for _, k in items)
        node, boards = np.zeros((len(items), n), bool), np.zeros((len(items), b, len(features.BOARD_FEATURES)))
        for i, (c, k) in enumerate(items):
            node[i, :len(c.x)] = True
            boards[i, :len(k)] = k
        self.node = torch.from_numpy(node).to(device)
        self.boards = torch.from_numpy(boards.astype(np.float32)).to(device)


class BoardNet(nn.Module):
    def __init__(self, hidden: int = 96, layers: int = 4, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "heads": heads}
        for name, cols in features.LISTS.items():
            self.register_buffer(f"{name}_mean", torch.zeros(len(cols)))
            self.register_buffer(f"{name}_std", torch.ones(len(cols)))
        n_node, n_side, n_board = (len(features.LISTS[k]) for k in ("node", "circuit", "board"))
        self.inp = nn.Linear(n_node, hidden)
        self.layers = nn.ModuleList(Layer(hidden) for _ in range(layers))
        self.key = nn.Linear(hidden, hidden)
        self.query = nn.Sequential(nn.Linear(n_board + n_side, hidden), nn.ReLU(), nn.Linear(hidden, heads * hidden))
        self.out = nn.Sequential(nn.Linear(n_board + n_side + (2 + heads) * hidden, 2 * hidden), nn.ReLU(),
                                 nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(dropout)

    def set_scaling(self, name: str, x: np.ndarray) -> None:
        std = x.std(0)
        std[std < 1e-3] = 1.0
        getattr(self, f"{name}_mean").copy_(torch.from_numpy(x.mean(0)))
        getattr(self, f"{name}_std").copy_(torch.from_numpy(std))

    def forward(self, b: Batch) -> torch.Tensor:
        """(cases, boards): add ``features.boards``' second part for the
        log volume."""
        h = torch.relu(self.inp((b.x - self.node_mean) / self.node_std))
        for layer in self.layers:
            h = layer(h, b)
        G, N = b.node.shape
        H = h.new_zeros(G, N, h.shape[1])
        H[b.node] = h
        s = (b.side - self.circuit_mean) / self.circuit_std
        z = (b.boards - self.board_mean) / self.board_std
        B = z.shape[1]
        sb = torch.cat([z, s[:, None].expand(-1, B, -1)], -1)
        q = self.query(sb).view(G, -1, h.shape[1])
        a = torch.einsum("gqd,gnd->gqn", q, self.key(H)) / h.shape[1] ** 0.5
        a = torch.softmax(a.masked_fill(~b.node[:, None], -torch.inf), -1)
        pooled = torch.einsum("gqn,gnd->gqd", a, H).reshape(G, B, -1)
        mean = H.sum(1) / b.node.sum(1, keepdim=True)
        top = H.masked_fill(~b.node[:, :, None], -torch.inf).amax(1)
        whole = torch.cat([mean, top], -1)[:, None].expand(-1, B, -1)
        return self.out(self.drop(torch.cat([sb, whole, pooled], -1)))[..., 0]

    def weights(self) -> dict[str, np.ndarray]:
        return {k: v.detach().cpu().float().numpy().copy() for k, v in self.state_dict().items()}
