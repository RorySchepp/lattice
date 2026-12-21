"""``weave-order-train``: train the ordering policy on a data set from
``weave-order-data``.

Two stages, either can be skipped:

1. **Imitation** (``--imitation-epochs``): maximise the Plackett-Luce
   log-likelihood of the best sequences of each training diagram (the
   orders that gave its smallest volume among the portfolio and the
   shuffles).
2. **REINFORCE** (``--rl-iters``): draw ``--samples`` orders per diagram
   from the policy, pack each (in parallel threads; the packer releases
   the GIL), and push up the log-probability of orders that beat the
   diagram's other draws. The reward is ``-log(volume / best known)``; an
   order that does not fit gets ``-log(--fail-penalty)``.

Diagrams are split into training and held-out sets by name. Every
``--eval-every`` steps (and at the end) the held-out diagrams are packed
with the policy's most likely order, against the best order of the data
set and the greedy order. The checkpoint lists the held-out names for
``weave-order-eval``.

    weave-order-train data/orders.jsonl -o models/order/order.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def pack_volume(rec: Json, order: list[int]) -> int | None:
    from .. import core

    try:
        s = core.place(rec["diagram"], rec["board"], given=order, max_steps=rec["cap_steps"],
                       instructions=False)
        return s["volume"]
    except ValueError:
        return None


def evaluate(net: Any, recs: list[Json], graphs: dict[str, Any], pool: ThreadPoolExecutor,
             device: str) -> Json:
    """The policy's most likely order on each record, packed."""
    import torch

    from . import features, policy

    if not recs:
        return {"diagrams": 0}
    net.eval()
    orders = []
    with torch.no_grad():
        for r in recs:
            g = graphs[r["name"]]
            scores = net(policy.Batch([g], device))
            orders.append(features.full_order(policy.greedy(scores, policy.candidates(g, device)).tolist(), g.n))
    vols = list(pool.map(pack_volume, recs, orders))
    ratio_best, ratio_greedy, fails = [], [], 0
    for r, v in zip(recs, vols):
        if v is None:
            fails += 1
            continue
        ratio_best.append(v / r["best"])
        if r.get("greedy"):
            ratio_greedy.append(v / r["greedy"])
    net.train()
    return {
        "diagrams": len(recs),
        "fits": len(recs) - fails,
        "volume_vs_best_known": statistics.fmean(ratio_best) if ratio_best else None,
        "at_or_below_best_known": sum(x <= 1 for x in ratio_best),
        "volume_vs_greedy_order": statistics.fmean(ratio_greedy) if ratio_greedy else None,
        "below_greedy_order": sum(x < 1 for x in ratio_greedy),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-order-train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="JSONL files from weave-order-data")
    ap.add_argument("-o", "--out", required=True, help="checkpoint to write (.pt)")
    ap.add_argument("--init", help="start from this checkpoint (e.g. to run REINFORCE only)")
    ap.add_argument("--val", type=float, default=0.2, help="held-out fraction of diagrams")
    ap.add_argument("--imitation-epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16, help="diagrams per imitation step")
    ap.add_argument("--rl-iters", type=int, default=200)
    ap.add_argument("--rl-batch", type=int, default=8, help="diagrams per REINFORCE step")
    ap.add_argument("--samples", type=int, default=8, help="orders drawn per diagram")
    ap.add_argument("--fail-penalty", type=float, default=3.0,
                    help="an order that does not fit counts as this times the best volume")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rl-lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8, help="parallel packs")
    ap.add_argument("--eval-every", type=int, default=25, help="REINFORCE steps between evaluations")
    ap.add_argument("--max-eval", type=int, default=100, help="held-out diagrams per evaluation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu (default: the graphs are small and packing runs on the CPU), cuda or mps")
    a = ap.parse_args(argv)

    import torch

    from ..board_model.train import split
    from . import data, features, policy

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    gen = torch.Generator(device=a.device).manual_seed(a.seed)
    recs = [r for p in a.data for r in data.load(p)]
    if not recs:
        print("no records", file=sys.stderr)
        return 1
    train_names, val_names = split([r["name"] for r in recs], a.val, a.seed)
    train = [r for r in recs if r["name"] in train_names]
    val = [r for r in recs if r["name"] in val_names]
    graphs = {r["name"]: features.graph(r["diagram"], r["board"], r["t_factories"], r["period"])
              for r in recs}
    print(f"{len(train)} training diagrams, {len(val)} held out, on {a.device}", file=sys.stderr)

    if a.init:
        net = policy.load(a.init, device=a.device).train()
    else:
        net = policy.OrderNet(len(features.SPIDER_FEATURES) + len(features.GLOBAL_FEATURES),
                              a.hidden, a.layers)
        net.set_scaling(torch.tensor([row for r in train for row in graphs[r["name"]].x],
                                     dtype=torch.float32))
        net.to(a.device)
    pool = ThreadPoolExecutor(max_workers=a.workers)
    eval_set = val[: a.max_eval]
    history = []

    # 1. Imitation of the best known sequences.
    if a.imitation_epochs > 0:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        targets = {r["name"]: [torch.tensor(s, dtype=torch.long, device=a.device)
                               for s in data.best_sequences(r) if s] for r in recs}

        def nll(rs: list[Json]) -> torch.Tensor:
            b = policy.Batch([graphs[r["name"]] for r in rs], a.device)
            terms = []
            for r, scores in zip(rs, b.split(net(b))):
                for seq in targets[r["name"]]:
                    terms.append(-policy.log_prob(scores, seq) / len(seq))
            return torch.stack(terms).mean() if terms else torch.zeros((), device=a.device)

        for epoch in range(1, a.imitation_epochs + 1):
            rng.shuffle(train)
            total, steps = 0.0, 0
            for i in range(0, len(train), a.batch):
                opt.zero_grad()
                loss = nll(train[i:i + a.batch])
                loss.backward()
                opt.step()
                total += loss.item()
                steps += 1
            with torch.no_grad():
                vl = nll(val).item() if val else float("nan")
            print(f"imitation epoch {epoch:3d}  train nll/step {total / max(1, steps):.4f}  "
                  f"held-out {vl:.4f}", file=sys.stderr)
        rep = evaluate(net, eval_set, graphs, pool, a.device)
        history.append({"stage": "imitation", **rep})
        print("after imitation: " + json.dumps(rep), file=sys.stderr)

    # 2. REINFORCE on the packed volume.
    if a.rl_iters > 0:
        opt = torch.optim.AdamW(net.parameters(), lr=a.rl_lr, weight_decay=1e-4)
        for it in range(1, a.rl_iters + 1):
            t0 = time.time()
            rs = rng.sample(train, min(a.rl_batch, len(train)))
            b = policy.Batch([graphs[r["name"]] for r in rs], a.device)
            all_scores = b.split(net(b))
            jobs, draws = [], []
            for r, scores in zip(rs, all_scores):
                g = graphs[r["name"]]
                among = policy.candidates(g, a.device)
                for _ in range(a.samples):
                    perm = policy.sample(scores, among, gen)
                    draws.append((r, scores, perm))
                    jobs.append(features.full_order(perm.tolist(), g.n))
            vols = list(pool.map(pack_volume, [d[0] for d in draws], jobs))
            losses, ratios, fails = [], [], 0
            for k, r in enumerate(rs):
                mine = range(k * a.samples, (k + 1) * a.samples)
                rewards = []
                for j in mine:
                    v = vols[j]
                    if v is None:
                        fails += 1
                        rewards.append(-math.log(a.fail_penalty))
                    else:
                        ratios.append(v / r["best"])
                        rewards.append(-math.log(v / r["best"]))
                base = statistics.fmean(rewards)
                spread = statistics.pstdev(rewards) or 1.0
                for j, rew in zip(mine, rewards):
                    _, scores, perm = draws[j]
                    adv = (rew - base) / spread
                    losses.append(-adv * policy.log_prob(scores, perm) / len(perm))
            opt.zero_grad()
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            print(f"reinforce {it:4d}  drawn volume / best known {statistics.fmean(ratios) if ratios else float('nan'):.3f}"
                  f"  failed {fails}/{len(jobs)}  {time.time() - t0:.1f}s", file=sys.stderr)
            if it % a.eval_every == 0 or it == a.rl_iters:
                rep = evaluate(net, eval_set, graphs, pool, a.device)
                history.append({"stage": f"reinforce {it}", **rep})
                print(f"held out after {it}: " + json.dumps(rep), file=sys.stderr)

    report = evaluate(net, val, graphs, pool, a.device)
    print(json.dumps(report, indent=2))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    net.eval().cpu()
    policy.save(net, out, meta={"args": vars(a), "held_out": sorted(val_names), "report": report,
                                "history": history})
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
