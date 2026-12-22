"""Fit the board network to the packs.

The loss is about choosing, not about guessing volumes: among the boards of
one order, and among all pairs of an order and a board of one circuit. For
each it has the extra volume expected if one is drawn with the network's
preferences (what we want small) and the match between the network's ranking
and the true one; a little of the plain volume error keeps the scale right.
The network kept is the one whose chosen pairs have the least extra volume
on the validation circuits."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import core
from . import circuits, features, scorer
from .net import Batch, BoardNet

Json = dict[str, Any]
TEMP = 0.03
"""Volumes this far apart (in log, about 3%) clearly differ."""


class Group:
    """One circuit in one order, with the boards packed."""

    def __init__(self, d: Json, g: Json, period: int, shared: features.Circuit):
        self.case = features.case(d, g["order"], shared)
        self.boards, self.base = features.boards(self.case, g["boards"], period)
        self.y = np.log([b["volume"] for b in g["boards"]]).astype(np.float32)
        self.cut = np.array([b["cut"] for b in g["boards"]])


Circuit = list[Group]
"""A circuit's orders."""


def choice(p: torch.Tensor, y: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The choosing loss of each row, and the extra volume of its pick."""
    hide = lambda a: a.masked_fill(~real, -torch.inf)  # noqa: E731
    extra = torch.expm1(y - y.masked_fill(~real, torch.inf).amin(1, keepdim=True)).masked_fill(~real, 0)
    logp = torch.log_softmax(hide(-p / TEMP), 1).masked_fill(~real, 0)
    want = torch.softmax(hide(-y / TEMP), 1)
    regret = (logp.exp() * real * extra).sum(1).mean()
    rank = -(want * logp).sum(1).mean()
    return 5 * regret + 0.2 * rank, extra.gather(1, hide(-p).argmax(1, keepdim=True))[:, 0]


def loss(m: BoardNet, cs: list[Circuit], device: Any) -> tuple[torch.Tensor, list[float]]:
    """The loss, and the extra volume of the pair chosen for each circuit."""
    groups = [g for c in cs for g in c]
    n = max(len(g.y) for g in groups)
    y, base, cut, real = (np.zeros((len(groups), n), t) for t in (np.float32, np.float32, bool, bool))
    for i, g in enumerate(groups):
        k = len(g.y)
        y[i, :k], base[i, :k], cut[i, :k], real[i, :k] = g.y, g.base, g.cut, True
    # Each circuit's rows side by side: all its pairs.
    rows = np.zeros((len(cs), max(len(c) for c in cs)), np.int64)
    has = np.zeros(rows.shape, bool)
    at = 0
    for i, c in enumerate(cs):
        rows[i, :len(c)], has[i, :len(c)] = range(at, at + len(c)), True
        at += len(c)
    y, base, cut, real, rows, has = (torch.from_numpy(a).to(device) for a in (y, base, cut, real, rows, has))
    p = m(Batch([(g.case, g.boards) for g in groups], device)) + base
    boards, _ = choice(p, y, real)
    pairs, extra = choice(p[rows].flatten(1), y[rows].flatten(1), (real[rows] & has[..., None]).flatten(1))
    # A stopped board is at least this large: predicting more is no error.
    err = torch.where(cut, (y - p).clamp_min(0), p - y) * real
    square = torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction="sum", delta=0.5) / real.sum()
    return boards / 2 + pairs / 2 + square, extra.tolist()


def fit(train: list[Circuit], val: list[Circuit], a: Any, seed: int, device: Any) -> tuple[dict, Json]:
    """Train one network; its best weights and how it went."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    m = BoardNet(a.hidden, a.layers)
    every = [g for c in train for g in c]
    m.set_scaling("node", np.concatenate([g.case.x for g in every]))
    m.set_scaling("circuit", np.stack([g.case.side for g in every]))
    m.set_scaling("board", np.concatenate([g.boards for g in every]))
    with torch.no_grad():
        m.out[-1].bias.fill_(float(np.mean(np.concatenate([(g.y - g.base)[~g.cut] for g in every]))))
    m.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-3)
    train = sorted(train, key=lambda c: len(c[0].case.x))  # like sizes together: less padding
    steps = a.epochs * math.ceil(len(train) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    best, kept, history, t0 = math.inf, None, [], time.time()
    for ep in range(1, a.epochs + 1):
        m.train()
        shift = rng.randrange(a.batch)
        at = [0, *range(shift, len(train), a.batch), len(train)] if shift else [*range(0, len(train), a.batch), len(train)]
        groups = [train[i:j] for i, j in zip(at, at[1:]) if j > i]
        rng.shuffle(groups)
        total = 0.0
        for g in groups:
            opt.zero_grad()
            x, _ = loss(m, g, device)
            x.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            total += x.item()
        m.eval()
        with torch.no_grad():
            extra = [e for i in range(0, len(val), a.batch) for e in loss(m, val[i:i + a.batch], device)[1]]
        row = {"epoch": ep, "loss": round(total / len(groups), 4), "val_extra": float(np.mean(extra))}
        history.append(row)
        if row["val_extra"] < best:
            best, kept = row["val_extra"], copy.deepcopy(m.weights())
        left = (time.time() - t0) / ep * (a.epochs - ep)
        print(f"  seed {seed} epoch {ep}/{a.epochs}: loss {row['loss']:.3f}, validation picks "
              f"{100 * row['val_extra']:.2f}% above the best packed (kept {100 * best:.2f}%), "
              f"about {left / 60:.0f} min left", file=sys.stderr, flush=True)
    return kept, {"seed": seed, "val_extra": best, "history": history}


def circuits_of(records: list[Json], period: int) -> tuple[list[Circuit], list[Circuit]]:
    """Training and validation circuits; an order needs two boards packed
    through."""
    out: dict[str, list[Circuit]] = {"train": [], "val": []}
    for r in records:
        shared = features.Circuit(r["diagram"])
        gs = [Group(r["diagram"], g, period, shared) for g in r["groups"] if sum(not b["cut"] for b in g["boards"]) > 1]
        if gs:
            out[circuits.split(r["name"])].append(gs)
    return out["train"], out["val"]


MARGINS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 9.0)


def margin(val: list[Circuit], members: list[dict], config: Json) -> tuple[float, dict[str, float]]:
    """How much smaller than greedy's an order's volume must be predicted
    before it is taken: the margin whose picks have the least extra volume
    on the validation circuits (9: always greedy)."""
    picks = []
    for c in val:
        best = []
        for g in c:
            p = g.base + sum(scorer.forward(w, config, g.case, g.boards) for w in members) / len(members)
            i = int(p.argmin())
            best.append((float(p[i]), float(g.y[i])))
        c[0].case.circuit._links = None  # large, and only wanted here
        picks.append((best[0], min(best), min(float(g.y.min()) for g in c)))
    cost = {m: float(np.mean([math.expm1((x if x[0] < g[0] - m else g)[1] - low) for g, x, low in picks]))
            for m in MARGINS}
    # On a tie the larger margin: closer to greedy.
    return min(MARGINS, key=lambda m: (cost[m], -m)), {str(m): c for m, c in cost.items()}


def train(records: list[Json], path: Path, a: Any, seeds: int) -> None:
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = circuits_of(records, a.period)
    if not tr or not va:
        raise SystemExit("too few circuits: no training or no validation data")
    print(f"  {len(tr)} training and {len(va)} validation circuits, {sum(len(c) for c in tr + va)} orders, "
          f"{sum(len(g.y) for c in tr + va for g in c)} packs, on {device}", file=sys.stderr, flush=True)
    fits = [fit(tr, va, a, a.seed + s, device) for s in range(seeds)]
    config = BoardNet(a.hidden, a.layers).config
    keep, costs = margin(va, [w for w, _ in fits], config)
    print("  another order than greedy is taken when predicted "
          + (f"{100 * keep:g}% smaller" if keep < 1 else "never: the network cannot judge orders yet"),
          file=sys.stderr, flush=True)
    scorer.save(path, config, [w for w, _ in fits],
                {"t_factories": list(core.T_CHOICES), "margin": keep, "margins": costs, "fits": [f for _, f in fits],
                 "args": json.loads(json.dumps(vars(a), default=str))})
