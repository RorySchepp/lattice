"""``weave-board-graph-train``: fit the graph board scorer
(``graph_model.BoardGraphNet``) on ``weave-board-data`` files.

Each record's boards are examples as for ``weave-board-train``: the
packed ones teach the log volume, the failed ones the chance of failing.
The held-out diagrams can be copied from another checkpoint
(``--held-out-from``), so the two models are compared on the same ones;
the report ranks each held-out diagram's recorded boards as
``weave-board-train`` does, for this model and, with ``--compare``, for
another (the current picker), on all held-out diagrams and on the dense
ones (600 gates or more).

    weave-board-graph-train data/boards*.jsonl -o models/board/board-graph.pt \\
        --held-out-from models/board/board-cost.pt --compare models/board/board-cost.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

Json = dict[str, Any]


class Rec:
    """One record as tensors: the diagram graph (shared between records of
    one diagram), its summary, and its boards' features and targets."""

    def __init__(self, r: Json, cache: dict):
        import torch

        from . import graph_model as gm
        from .train import examples, failures

        key = (r["name"], r["period"])
        if key not in cache:
            g = gm.node_graph(r["diagram"], 0, r["period"])
            w = torch.tensor(g.wires, dtype=torch.long).reshape(-1, 2)
            cache[key] = (torch.tensor(g.x, dtype=torch.float32), torch.cat([w, w.flip(1)]),
                          torch.tensor(g.flow, dtype=torch.long).reshape(-1, 2))
        self.x, self.wires, self.flow = cache[key]
        self.name = r["name"]
        self.dense = dense(r)
        self.side = torch.tensor(gm.side(r["diagram"]))
        ex = examples(r)
        fails = failures(r)
        keys = [k for k, _ in ex] + fails
        self.keys = keys
        self.boards = torch.tensor([gm.board_vec(k, r["t_factories"], r["period"]) for k in keys])
        self.y = torch.tensor([y for _, y in ex] + [0.0] * len(fails))
        self.f = torch.tensor([0.0] * len(ex) + [1.0] * len(fails))
        self.rec = r


class _B:
    """A ``policy.Batch`` built from tensors."""

    def __init__(self, recs: list[Rec]):
        import torch

        xs, ws, fs, self.sizes, off = [], [], [], [], 0
        for r in recs:
            xs.append(r.x)
            ws.append(r.wires + off)
            fs.append(r.flow + off)
            self.sizes.append(len(r.x))
            off += len(r.x)
        self.x = torch.cat(xs)
        self.wires = torch.cat(ws).T
        self.flow = torch.cat(fs).T
        self.n = off

    def split(self, h):
        import torch

        return list(torch.split(h, self.sizes))


def dense(r: Json) -> bool:
    """A circuit of 600 gates or more."""
    return (r.get("job") or {}).get("depth", 0) >= 600


def losses(m: Any, recs: list[Rec], fail_weight: float, rank_temp: float = 0.05) -> tuple[Any, Any, Any]:
    """Squared error of the log volume (packed boards), cross entropy of
    failing (all boards), and a ranking loss: within each diagram, the
    cross entropy between softmax(-log volume / rank_temp) of the true
    volumes and of the predicted ones, which only cares which board is
    smaller, as the picker does."""
    import torch
    import torch.nn.functional as F

    hs = m.embed(_B(recs))
    mse = bce = rank = 0.0
    nok = nall = nrank = 0
    for r, h in zip(recs, hs):
        y = m.score(h, r.side, r.boards)
        ok = 1 - r.f
        mse = mse + ((y[:, 0] - r.y) ** 2 * ok).sum()
        bce = bce + F.binary_cross_entropy_with_logits(
            y[:, 1], r.f, pos_weight=torch.tensor(fail_weight), reduction="sum")
        nok += int(ok.sum())
        nall += len(r.f)
        sel = r.f == 0
        if int(sel.sum()) > 1:
            target = torch.softmax(-r.y[sel] / rank_temp, 0)
            rank = rank - (target * torch.log_softmax(-y[sel, 0] / rank_temp, 0)).sum()
            nrank += 1
    return mse / max(1, nok), bce / max(1, nall), rank / max(1, nrank)


def scorer_for(path: str) -> Any:
    """``(record) -> (log volumes, chances of failing)`` for its boards, for
    either kind of checkpoint."""
    from . import features, graph_model, model

    if graph_model.is_graph(path):
        m = graph_model.load(path)
        return lambda r: graph_model.predict(m, r["diagram"], r["_keys"], r["t_factories"], r["period"])
    m = model.load(path)

    def f(r):
        df = features.diagram_features(r["diagram"])
        xs = [features.vector(df, features.board_features(k, r["t_factories"], r["period"])) for k in r["_keys"]]
        return model.predict(m, xs), model.predict_fail(m, xs)
    return f


def report(score: Any, recs: list[Json]) -> Json:
    """``train.choice_report``'s numbers, for any scorer."""
    from . import model
    from .train import examples, failures

    top1 = top3 = fail1 = fail3 = caught = failed = wrong = packed = n = 0
    extra = []
    for r in recs:
        ex = examples(r)
        if not ex:
            continue
        r["_keys"] = [k for k, _ in ex] + failures(r)
        pv, pf = score(r)
        rank = model.ranking(pv, pf)
        true = [y for _, y in ex]
        best = min(range(len(ex)), key=lambda i: true[i])
        n += 1
        top1 += rank[0] == best
        top3 += best in rank[:3]
        if rank[0] < len(ex):
            extra.append(math.exp(true[rank[0]] - true[best]) - 1)
        fail1 += rank[0] >= len(ex)
        fail3 += all(i >= len(ex) for i in rank[:3])
        failed += len(r["_keys"]) - len(ex)
        packed += len(ex)
        caught += sum(p > 0.5 for p in pf[len(ex):])
        wrong += sum(p > 0.5 for p in pf[:len(ex)])
    return {
        "diagrams": n,
        "first_choice_is_best": top1 / n if n else None,
        "best_in_top3": top3 / n if n else None,
        "mean_extra_volume_of_first_choice": sum(extra) / len(extra) if extra else None,
        "first_choice_fails": fail1 / n if n else None,
        "first_three_fail": fail3 / n if n else None,
        "failed_boards": failed,
        "failed_boards_caught": caught / failed if failed else None,
        "packed_boards_rejected": wrong / packed if packed else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-board-graph-train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--held-out-from", help="hold out the diagrams this checkpoint held out")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--compare", help="another checkpoint to report on the same held-out diagrams")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16, help="diagrams per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--fail-weight", type=float, default=5.0)
    ap.add_argument("--fail-loss", type=float, default=0.1)
    ap.add_argument("--rank-loss", type=float, default=0.0,
                    help="weight of the ranking loss within each diagram")
    ap.add_argument("--rank-temp", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch

    from ..readers import FACTORY_TILES
    from . import data, graph_model, model
    from .train import split

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = random.Random(a.seed)
    raw = [r for p in a.data for r in data.load(p)]
    if a.held_out_from:
        held = set(model.checkpoint(a.held_out_from)["meta"]["held_out"])
    else:
        _, held = split([r["name"] for r in raw], a.val, a.seed)
    cache: dict = {}
    t0 = time.time()
    recs = [Rec(r, cache) for r in raw]
    recs = [r for r in recs if len(r.keys)]
    train = [r for r in recs if r.name not in held]
    val = [r for r in recs if r.name in held]
    print(f"{len(train)} training records, {len(val)} held out ({time.time() - t0:.0f} s to read)",
          file=sys.stderr, flush=True)
    m = graph_model.BoardGraphNet(a.hidden, a.layers)
    m.set_scaling(torch.cat([r.x for r in train[::4]]), torch.stack([r.side for r in train]),
                  torch.cat([r.boards for r in train]))
    with torch.no_grad():
        m.out[-1].bias[0] = torch.cat([r.y[r.f == 0] for r in train]).mean()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(train) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    # Batches of diagrams of like size, so a large one does not wait on padding.
    train.sort(key=lambda r: len(r.x))
    history = []
    for ep in range(1, a.epochs + 1):
        m.train()
        idx = list(range(0, len(train), a.batch))
        rng.shuffle(idx)
        tot = 0.0
        for i in idx:
            opt.zero_grad()
            mse, bce, rk = losses(m, train[i:i + a.batch], a.fail_weight, a.rank_temp)
            (mse + a.fail_loss * bce + a.rank_loss * rk).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += mse.item()
        m.eval()
        with torch.no_grad():
            vm = vb = 0.0
            for i in range(0, len(val), 32):
                x, y, _ = losses(m, val[i:i + 32], a.fail_weight, a.rank_temp)
                vm += x.item() * len(val[i:i + 32])
                vb += y.item() * len(val[i:i + 32])
        row = {"epoch": ep, "train_mse": tot / len(idx), "held_out_mse": vm / max(1, len(val)),
               "held_out_fail_loss": vb / max(1, len(val)), "seconds": time.time() - t0}
        history.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
        graph_model.save(m, a.out, meta={"held_out": sorted(held), "history": history, "args": vars(a),
                                         "factory_tiles": FACTORY_TILES,
                                         "t_factories_seen": sorted({r.rec["t_factories"] for r in train})})
    vrecs = [r.rec for r in val]
    out = {"model": report(scorer_for(a.out), vrecs),
           "model_dense": report(scorer_for(a.out), [r for r in vrecs if dense(r)])}
    if a.compare:
        out["compare"] = report(scorer_for(a.compare), vrecs)
        out["compare_dense"] = report(scorer_for(a.compare), [r for r in vrecs if dense(r)])
    print(json.dumps(out, indent=2))
    ck = torch.load(a.out, weights_only=True)
    ck["meta"]["report"] = out
    torch.save(ck, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
