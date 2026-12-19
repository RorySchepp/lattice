"""``weave-board-train``: fit the board scorer on a data set from
``weave-board-data``.

Every board of a record with a greedy volume (the grid, and the boards the
search packed) is one example: input ``features.vector``, target the log
of its greedy volume. Boards no order fitted are left out. Records are
split into training and held-out sets by diagram, so held-out diagrams are
never seen in training; the checkpoint lists them for ``weave-board-eval``.

Reported on the held-out diagrams, choosing among each diagram's recorded
boards: how often the model's first choice is the best board, how often
the best is in its top 3, and the mean extra volume of its first choice.

    weave-board-train data/boards.jsonl -o models/board.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def examples(rec: Json) -> list[tuple[Json, float]]:
    """(board key, log greedy volume) per board of a record, each board
    once (the smallest greedy volume recorded for it)."""
    best: dict[tuple, tuple[Json, int]] = {}

    def add(key: Json, vol: int | None) -> None:
        if vol is None:
            return
        t = (key["cols"], key["rows"], key["c"], key["r"])
        if t not in best or vol < best[t][1]:
            best[t] = (key, vol)

    for g in rec["grid"]:
        add(g, g["volume"])
    for c in rec["search"]["candidates"]:
        add(c, c["screen_volume"])
    return [(k, math.log(v)) for k, v in best.values()]


def split(names: list[str], frac: float, seed: int) -> tuple[set[str], set[str]]:
    names = sorted(names)
    random.Random(seed).shuffle(names)
    n_val = max(1, round(frac * len(names))) if len(names) > 1 else 0
    return set(names[n_val:]), set(names[:n_val])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-board-train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="JSONL files from weave-board-data")
    ap.add_argument("-o", "--out", required=True, help="checkpoint to write (.pt)")
    ap.add_argument("--val", type=float, default=0.2, help="held-out fraction of diagrams")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
    a = ap.parse_args(argv)

    import torch

    from . import data, features, model

    torch.manual_seed(a.seed)
    dev = a.device or ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    recs = [r for p in a.data for r in data.load(p)]
    if not recs:
        print("no records", file=sys.stderr)
        return 1
    train_names, val_names = split([r["name"] for r in recs], a.val, a.seed)

    def tensors(rs: list[Json]) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for r in rs:
            df = features.diagram_features(r["diagram"])
            for key, y in examples(r):
                xs.append(features.vector(df, features.board_features(key, r["t_factories"], r["period"])))
                ys.append(y)
        return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)

    train_recs = [r for r in recs if r["name"] in train_names]
    val_recs = [r for r in recs if r["name"] in val_names]
    xt, yt = tensors(train_recs)
    xv, yv = tensors(val_recs) if val_recs else (xt[:0], yt[:0])
    print(f"{len(train_recs)} training diagrams ({len(yt)} boards), "
          f"{len(val_recs)} held out ({len(yv)} boards), on {dev}", file=sys.stderr)

    m = model.BoardScorer(xt.shape[1], a.hidden, a.layers, a.dropout)
    m.set_scaling(xt)
    with torch.no_grad():  # start at the mean log volume, not at 0
        m.net[-1].bias.fill_(yt.mean().item())
    m.to(dev)
    xt, yt, xv, yv = xt.to(dev), yt.to(dev), xv.to(dev), yv.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    loss_fn = torch.nn.MSELoss()
    for epoch in range(1, a.epochs + 1):
        m.train()
        perm = torch.randperm(len(yt), device=dev)
        total = 0.0
        for i in range(0, len(yt), a.batch):
            idx = perm[i:i + a.batch]
            opt.zero_grad()
            loss = loss_fn(m(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if epoch % max(1, a.epochs // 20) == 0 or epoch == a.epochs:
            m.eval()
            with torch.no_grad():
                vl = loss_fn(m(xv), yv).item() if len(yv) else float("nan")
            print(f"epoch {epoch:4d}  train mse {total / len(yt):.4f}  held-out mse {vl:.4f}",
                  file=sys.stderr)

    m.eval().cpu()
    report = choice_report(m, val_recs)
    print(json.dumps(report, indent=2))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(m, out, meta={"args": {k: v for k, v in vars(a).items()},
                             "held_out": sorted(val_names), "report": report})
    print(f"wrote {out}", file=sys.stderr)
    return 0


def choice_report(m: Any, recs: list[Json]) -> Json:
    """How well the model ranks each held-out diagram's recorded boards."""
    from . import features, model

    top1 = top3 = 0
    extra = []
    for r in recs:
        ex = examples(r)
        if not ex:
            continue
        df = features.diagram_features(r["diagram"])
        xs = [features.vector(df, features.board_features(k, r["t_factories"], r["period"])) for k, _ in ex]
        pred = model.predict(m, xs)
        true = [y for _, y in ex]
        rank = sorted(range(len(ex)), key=lambda i: pred[i])
        best = min(range(len(ex)), key=lambda i: true[i])
        top1 += rank[0] == best
        top3 += best in rank[:3]
        extra.append(math.exp(true[rank[0]] - true[best]) - 1)
    n = len(extra)
    return {
        "held_out_diagrams": n,
        "first_choice_is_best": top1 / n if n else None,
        "best_in_top3": top3 / n if n else None,
        "mean_extra_volume_of_first_choice": sum(extra) / n if n else None,
    }


if __name__ == "__main__":
    sys.exit(main())
