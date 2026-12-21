"""``weave-step-train``: learn the step-by-step graph network from results.

Round 0 packs every training circuit with the six built-in orders and the
linear step order (``--init-weights``), keeps the best pack, records its
choices with ``core.trace`` and trains the network to make them (each choice
is a softmax over the spiders it was made among). Every later round adds
the network's own orders, its best guess and ``--samples`` drawn from it;
where one of them beats the circuit's best so far, its choices replace the
old ones, and the network trains on, from where it was.

Held-out circuits (``--held-out-from``: a checkpoint or step-weights file
whose ``held_out`` list to keep out; else ``--val`` of the names) are never
trained on; ``weave-step-eval`` measures on them.

    weave-step-train data/orders*.jsonl -o models/order/step-net.pt --rounds 5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

Json = dict[str, Any]
KEEP_STEPS = 256  # choices kept per circuit, drawn at random


def items(paths: list[str]) -> list[Json]:
    from ..order_model import data as order_data

    out = []
    for p in paths:
        for r in order_data.load(p):
            out.append({k: r[k] for k in ("name", "diagram", "board", "t_factories", "period",
                                          "cap_steps", "best", "greedy")})
    return out


def held_out_names(path: str) -> set[str]:
    p = Path(path)
    if p.suffix == ".json":
        return set(json.loads(p.read_text())["meta"]["held_out"])
    import torch

    return set(torch.load(p, map_location="cpu", weights_only=True)["meta"]["held_out"])


def best_pack(it: Json, orders: list) -> tuple[int | None, Any]:
    """The best volume and its order (None if nothing fits)."""
    from .. import core

    try:
        r = core.pack(it["diagram"], [it["board"]], orders, instructions=False,
                      max_steps=it["cap_steps"], threads=1)
    except ValueError:
        return None, None
    return r["schedule"]["volume"], orders[r["job"]]


def choices(it: Json, order: Any, rng: random.Random) -> Json | None:
    """The best pack's choices as tensors' worth of lists: local spider ids,
    their step features, padded to the most candidates; choices among one
    spider are left out."""
    from .. import core

    t = core.trace(it["diagram"], it["board"], order, it["cap_steps"])
    steps = [s for s in t["trace"] if len(s["c"]) > 1]
    if len(steps) > KEEP_STEPS:
        steps = rng.sample(steps, KEEP_STEPS)
    if not steps:
        return None
    return {"volume": t["volume"], "steps": steps}


class Data:
    """Per circuit its graph and its target choices, as tensors."""

    def __init__(self, it: Json, target: Json):
        import torch

        from . import net

        self.g = net.graph(it["diagram"], it["board"], it["t_factories"], it["period"])
        k = max(len(s["c"]) for s in target["steps"])
        S = len(target["steps"])
        cand = torch.zeros(S, k, dtype=torch.long)
        feat = torch.zeros(S, k, net.STRIDE)
        mask = torch.zeros(S, k, dtype=torch.bool)
        for i, s in enumerate(target["steps"]):
            n = len(s["c"])
            cand[i, :n] = torch.tensor(s["c"])
            feat[i, :n, :-1] = torch.tensor(s["f"], dtype=torch.float32)
            feat[i, :n, -1] = 1.0
            mask[i, :n] = True
        self.cand, self.feat, self.mask = cand, feat, mask


def loss(m: Any, batch: list[Data]) -> Any:
    """Mean cross entropy of the recorded choices (the first candidate)
    under softmax(-score)."""
    import torch

    from ..order_model.policy import Batch

    w = m(Batch([d.g for d in batch]))
    total, n, off = 0.0, 0, 0
    for d in batch:
        wd = w[off:off + d.g.n]
        off += d.g.n
        s = (wd[d.cand] * d.feat).sum(-1)               # (S, k) scores, lower first
        logits = (-s).masked_fill(~d.mask, float("-inf"))
        total = total + (torch.logsumexp(logits, 1) - logits[:, 0]).sum()
        n += len(s)
    return total / max(1, n)


def fit(m: Any, data: list[Data], epochs: int, lr: float, batch: int, rng: random.Random) -> float:
    import torch

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    last = float("nan")
    for _ in range(epochs):
        m.train()
        order = list(range(len(data)))
        rng.shuffle(order)
        tot, cnt = 0.0, 0
        for i in range(0, len(order), batch):
            opt.zero_grad()
            l = loss(m, [data[j] for j in order[i:i + batch]])
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            tot += l.item()
            cnt += 1
        last = tot / max(1, cnt)
    m.eval()
    return last


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-step-train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="weave-order-data files")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--held-out-from", help="keep out the held_out names of this file")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0, help="training circuits at most")
    ap.add_argument("--init-weights", default=str(Path(__file__).resolve().parents[3] / "models/step/step.json"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--samples", type=int, default=6, help="orders drawn from the network per circuit and round")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=8, help="training epochs per round")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import torch

    from .. import core
    from . import net

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.workers)
    rng = random.Random(a.seed)
    its = items(a.data)
    if a.held_out_from:
        held = held_out_names(a.held_out_from)
    else:
        names = sorted({i["name"] for i in its})
        rng.shuffle(names)
        held = set(names[:round(a.val * len(names))])
    train = [i for i in its if i["name"] not in held]
    rng.shuffle(train)
    if a.limit:
        train = train[:a.limit]
    base = json.loads(Path(a.init_weights).read_text())["theta"]
    print(f"{len(train)} training circuits, {len(held)} names held out", file=sys.stderr)

    m = net.StepNet(len(net.features.SPIDER_FEATURES) + len(net.features.GLOBAL_FEATURES),
                    a.hidden, a.layers, base)
    xs = [row for it in train[:300] for row in net.graph(it["diagram"], it["board"], it["t_factories"], it["period"]).x]
    m.set_scaling(torch.tensor(xs))
    m.eval()

    best: list[int | None] = [None] * len(train)
    targets: list[Data | None] = [None] * len(train)
    history = []
    pool = ThreadPoolExecutor(a.workers)
    for rnd in range(a.rounds + 1):
        t0 = time.time()
        if rnd == 0:
            ords = [core.portfolio() + [{"step_weights": base}] for _ in train]
        else:
            ords = [net.orders(m, it["diagram"], it["board"], it["t_factories"], it["period"],
                               a.samples, a.temp, seed=1000 * rnd) for it in train]
        res = list(pool.map(lambda x: best_pack(*x), zip(train, ords)))
        improved, net_vs_greedy = [], []
        jobs = []
        for i, (vol, order) in enumerate(res):
            if vol is None:
                continue
            if rnd > 0:
                net_vs_greedy.append(vol / train[i]["greedy"])
            if best[i] is None or vol < best[i]:
                improved.append(i)
                best[i] = vol
                jobs.append((i, order))
        chs = list(pool.map(lambda x: (x[0], choices(train[x[0]], x[1], random.Random(x[0]))), jobs))
        for i, c in chs:
            if c is not None:
                targets[i] = Data(train[i], c)
        data = [d for d in targets if d is not None]
        l = fit(m, data, a.epochs, a.lr, a.batch, rng)
        gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")
        ok = [i for i in range(len(train)) if best[i] is not None]
        row = {"round": rnd, "improved": len(improved), "circuits": len(ok),
               "best_vs_greedy": gm([best[i] / train[i]["greedy"] for i in ok]),
               "net_orders_vs_greedy": gm(net_vs_greedy), "loss": l, "seconds": time.time() - t0}
        history.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
        net.save(m, a.out, meta={"held_out": sorted(held), "history": history,
                                 "args": vars(a), "train": [i["name"] for i in train]})
    print(f"wrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
