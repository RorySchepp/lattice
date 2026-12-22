"""Fit the board network to the packs.

The loss is about choosing, not about guessing volumes. For each circuit
and order it has three parts: the extra volume expected if a board is drawn
with the network's preferences (what we want small), the match between the
network's ranking of the boards and the true one, and a little of the plain
volume error to keep the scale right. The network kept is the one with the
least extra volume on the validation circuits."""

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

    def __init__(self, d: Json, g: Json, period: int):
        self.case = features.case(d, g["order"])
        self.boards, self.base = features.boards(self.case, g["boards"], period)
        self.y = np.log([b["volume"] for b in g["boards"]]).astype(np.float32)
        self.cut = np.array([b["cut"] for b in g["boards"]])


def loss(m: BoardNet, groups: list[Group], device: Any) -> tuple[torch.Tensor, list[float]]:
    """The loss, and the extra volume of each group's first choice."""
    n = max(len(g.y) for g in groups)
    y, base, cut, real = (np.zeros((len(groups), n), t) for t in (np.float32, np.float32, bool, bool))
    for i, g in enumerate(groups):
        k = len(g.y)
        y[i, :k], base[i, :k], cut[i, :k], real[i, :k] = g.y, g.base, g.cut, True
    y, base, cut, real = (torch.from_numpy(a).to(device) for a in (y, base, cut, real))
    p = m(Batch([(g.case, g.boards) for g in groups], device)) + base
    hide = lambda a: a.masked_fill(~real, -torch.inf)  # noqa: E731
    extra = torch.expm1(y - y.masked_fill(~real, torch.inf).amin(1, keepdim=True)).masked_fill(~real, 0)
    logp = torch.log_softmax(hide(-p / TEMP), 1).masked_fill(~real, 0)
    want = torch.softmax(hide(-y / TEMP), 1)
    regret = (logp.exp() * real * extra).sum(1).mean()
    rank = -(want * logp).sum(1).mean()
    # A stopped board is at least this large: predicting more is no error.
    err = torch.where(cut, (y - p).clamp_min(0), p - y) * real
    square = torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction="sum", delta=0.5) / real.sum()
    pick = hide(-p).argmax(1, keepdim=True)
    return 5 * regret + 0.2 * rank + square, extra.gather(1, pick)[:, 0].tolist()


def fit(train: list[Group], val: list[Group], a: Any, seed: int, device: Any) -> tuple[dict, Json]:
    """Train one network; its best weights and how it went."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    m = BoardNet(a.hidden, a.layers)
    m.set_scaling("node", np.concatenate([g.case.x for g in train]))
    m.set_scaling("circuit", np.stack([g.case.side for g in train]))
    m.set_scaling("board", np.concatenate([g.boards for g in train]))
    with torch.no_grad():
        m.out[-1].bias.fill_(float(np.mean(np.concatenate([(g.y - g.base)[~g.cut] for g in train]))))
    m.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-3)
    train = sorted(train, key=lambda g: len(g.case.x))  # like sizes together: less padding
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
        print(f"  seed {seed} epoch {ep}/{a.epochs}: loss {row['loss']:.3f}, validation boards "
              f"{100 * row['val_extra']:.2f}% above the best packed (kept {100 * best:.2f}%), "
              f"about {left / 60:.0f} min left", file=sys.stderr, flush=True)
    return kept, {"seed": seed, "val_extra": best, "history": history}


def groups_of(records: list[Json], period: int) -> tuple[list[Group], list[Group]]:
    """Training and validation groups (two boards or more)."""
    out: dict[str, list[Group]] = {"train": [], "val": []}
    for r in records:
        for g in r["groups"]:
            if sum(not b["cut"] for b in g["boards"]) > 1:
                out[circuits.split(r["name"])].append(Group(r["diagram"], g, period))
    return out["train"], out["val"]


def train(records: list[Json], path: Path, a: Any, seeds: int) -> None:
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = groups_of(records, a.period)
    if not tr or not va:
        raise SystemExit("too few circuits: no training or no validation data")
    print(f"  {len(tr)} training and {len(va)} validation cases, "
          f"{sum(len(g.y) for g in tr + va)} packs, on {device}", file=sys.stderr, flush=True)
    fits = [fit(tr, va, a, a.seed + s, device) for s in range(seeds)]
    scorer.save(path, BoardNet(a.hidden, a.layers).config, [w for w, _ in fits],
                {"t_factories": list(core.T_CHOICES), "fits": [f for _, f in fits],
                 "args": json.loads(json.dumps(vars(a), default=str))})
