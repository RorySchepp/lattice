"""``weave-board-train``: fit the board scorer on a data set from
``weave-board-data``.

Every board of a record with a greedy volume (the grid, and the boards the
search packed) is one example: input ``features.vector``, target the log
of its greedy volume. Boards the greedy order failed to pack have no
volume; they teach a second output, the chance that a board fails, which
the picker uses to avoid them (``--no-failures`` leaves them out). Records are
split into training and held-out sets by diagram, so held-out diagrams are
never seen in training; the checkpoint lists them for ``weave-board-eval``.

Reported on the held-out diagrams, choosing among each diagram's recorded
boards: how often the model's first choice is the best board, how often
the best is in its top 3, the mean extra volume of its first choice (when
it packs), and how often its first choice, or all of its first three, fail.

    weave-board-train data/boards.jsonl -o models/board/board.pt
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


def failures(rec: Json) -> list[Json]:
    """The boards of a record the greedy order failed to pack."""
    ok = {(k["cols"], k["rows"], k["c"], k["r"]) for k, _ in examples(rec)}
    return [g for g in rec["grid"]
            if g["volume"] is None and (g["cols"], g["rows"], g["c"], g["r"]) not in ok]


def split(names: list[str], frac: float, seed: int) -> tuple[set[str], set[str]]:
    """Training and held-out names. A name counts once however many records
    it has (one circuit at several T factory counts), so no circuit is in
    both."""
    names = sorted(set(names))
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
    ap.add_argument("--no-failures", action="store_true", help="do not learn which boards fail")
    ap.add_argument("--fail-weight", type=float, default=5.0,
                    help="weight of a failed board against a packed one (failures are rare)")
    ap.add_argument("--fail-loss", type=float, default=0.1,
                    help="weight of the failure loss against the volume loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
    a = ap.parse_args(argv)

    import torch

    from ..readers import FACTORY_TILES
    from . import data, features, model

    torch.manual_seed(a.seed)
    dev = a.device or ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    recs = [r for p in a.data for r in data.load(p)]
    if not recs:
        print("no records", file=sys.stderr)
        return 1
    train_names, val_names = split([r["name"] for r in recs], a.val, a.seed)

    def tensors(rs: list[Json]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inputs, log volumes (0 for a failed board) and 1 for failed."""
        xs, ys, fs = [], [], []
        for r in rs:
            df = features.diagram_features(r["diagram"])
            for key, y in examples(r):
                xs.append(features.vector(df, features.board_features(key, r["t_factories"], r["period"])))
                ys.append(y)
                fs.append(0.0)
            for key in [] if a.no_failures else failures(r):
                xs.append(features.vector(df, features.board_features(key, r["t_factories"], r["period"])))
                ys.append(0.0)
                fs.append(1.0)
        return tuple(torch.tensor(v, dtype=torch.float32) for v in (xs, ys, fs))

    train_recs = [r for r in recs if r["name"] in train_names]
    val_recs = [r for r in recs if r["name"] in val_names]
    xt, yt, ft = tensors(train_recs)
    xv, yv, fv = tensors(val_recs) if val_recs else (xt[:0], yt[:0], ft[:0])
    print(f"{len(train_recs)} training diagrams ({len(yt)} boards, {int(ft.sum())} failed), "
          f"{len(val_recs)} held out ({len(yv)} boards, {int(fv.sum())} failed), on {dev}", file=sys.stderr)

    m = model.BoardScorer(xt.shape[1], a.hidden, a.layers, a.dropout, fail_head=not a.no_failures)
    m.set_scaling(xt)
    with torch.no_grad():  # start at the mean log volume, not at 0
        m.net[-1].bias[0] = yt[ft == 0].mean()
    m.to(dev)
    xt, yt, ft, xv, yv, fv = (v.to(dev) for v in (xt, yt, ft, xv, yv, fv))
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))

    def losses(x: torch.Tensor, y: torch.Tensor, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Squared error of the log volume over the packed boards, and the
        cross entropy of failing over all of them."""
        if a.no_failures:
            return torch.nn.functional.mse_loss(m(x), y), torch.zeros((), device=dev)
        vol, logit = m.both(x)
        ok = 1 - f
        mse = ((vol - y) ** 2 * ok).sum() / ok.sum().clamp(min=1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logit, f, pos_weight=torch.tensor(a.fail_weight, device=dev))
        return mse, bce

    for epoch in range(1, a.epochs + 1):
        m.train()
        perm = torch.randperm(len(yt), device=dev)
        total = 0.0
        for i in range(0, len(yt), a.batch):
            idx = perm[i:i + a.batch]
            opt.zero_grad()
            mse, bce = losses(xt[idx], yt[idx], ft[idx])
            (mse + a.fail_loss * bce).backward()
            opt.step()
            total += mse.item() * len(idx)
        sched.step()
        if epoch % max(1, a.epochs // 20) == 0 or epoch == a.epochs:
            m.eval()
            with torch.no_grad():
                vl, vf = (v.item() for v in losses(xv, yv, fv)) if len(yv) else (float("nan"),) * 2
            print(f"epoch {epoch:4d}  train mse {total / len(yt):.4f}  held-out mse {vl:.4f}  "
                  f"held-out failure loss {vf:.4f}",
                  file=sys.stderr)

    m.eval().cpu()
    report = choice_report(m, val_recs)
    print(json.dumps(report, indent=2))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(m, out, meta={"args": {k: v for k, v in vars(a).items()},
                             "held_out": sorted(val_names), "report": report,
                             "factory_tiles": FACTORY_TILES,
                             "t_factories_seen": sorted({r["t_factories"] for r in train_recs})})
    print(f"wrote {out}", file=sys.stderr)
    return 0


def choice_report(m: Any, recs: list[Json]) -> Json:
    """How well the model ranks each held-out diagram's recorded boards."""
    from . import features, model

    top1 = top3 = fail1 = fail3 = caught = failed = wrong = packed = 0
    n = 0
    extra = []
    for r in recs:
        ex = examples(r)
        if not ex:
            continue
        df = features.diagram_features(r["diagram"])
        keys = [k for k, _ in ex] + failures(r)
        xs = [features.vector(df, features.board_features(k, r["t_factories"], r["period"])) for k in keys]
        pf = model.predict_fail(m, xs)
        rank = model.ranking(model.predict(m, xs), pf)
        true = [y for _, y in ex]
        best = min(range(len(ex)), key=lambda i: true[i])
        n += 1
        top1 += rank[0] == best
        top3 += best in rank[:3]
        if rank[0] < len(ex):
            extra.append(math.exp(true[rank[0]] - true[best]) - 1)
        fail1 += rank[0] >= len(ex)
        fail3 += all(i >= len(ex) for i in rank[:3])
        failed += len(keys) - len(ex)
        packed += len(ex)
        caught += sum(p > 0.5 for p in pf[len(ex):])
        wrong += sum(p > 0.5 for p in pf[:len(ex)])
    return {
        "held_out_diagrams": n,
        "first_choice_is_best": top1 / n if n else None,
        "best_in_top3": top3 / n if n else None,
        "mean_extra_volume_of_first_choice": sum(extra) / len(extra) if extra else None,
        "first_choice_fails": fail1 / n if n else None,
        "first_three_fail": fail3 / n if n else None,
        "failed_boards_caught": caught / failed if failed else None,
        "packed_boards_rejected": wrong / packed if packed else None,
    }


if __name__ == "__main__":
    sys.exit(main())
