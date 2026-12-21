"""``weave-step-eval``: the step network against the other orders on
held-out circuits.

Each circuit is packed on its recorded board, every order alone (no
cut-off), and the table gives geometric-mean volumes against the greedy
order, and how often each beats it: the six built-in orders and their best,
the linear step order, the order model (its best guess, and its best of 1 +
``--samples``), the step network (the same), and mixes of these.

    weave-step-eval models/order/step-net.pt --data data/orders-medium.jsonl data/orders-long.jsonl --set scale
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]


def gmean(xs: list[float]) -> float:
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def run(it: Json, orders: dict[str, list]) -> dict[str, list[int | None]]:
    """Volume of every order of every group, alone."""
    from .. import core

    flat = [(g, o) for g, os in orders.items() for o in os]
    r = core.pack(it["diagram"], [it["board"]], [o for _, o in flat], instructions=False,
                  max_steps=it.get("cap_steps", 0), threads=1, prune=False)
    out: dict[str, list[int | None]] = {g: [] for g in orders}
    for (g, _), j in zip(flat, r["jobs"]):
        out[g].append(j["volume"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-step-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="checkpoint from weave-step-train")
    ap.add_argument("--data", nargs="*", default=[], help="weave-order-data files: their held-out circuits")
    ap.add_argument("--set", choices=["fixtures", "scale"], action="append", default=[])
    ap.add_argument("--limit", type=int, default=0, help="held-out circuits at most, drawn at random")
    ap.add_argument("--order-model", default=str(ROOT / "models/order/order.pt"))
    ap.add_argument("--step-weights", default=str(ROOT / "models/step/step.json"))
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--t-factories", type=int, default=4, help="for --set circuits")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json", help="write every circuit's volumes here")
    a = ap.parse_args(argv)

    import torch

    from .. import core
    from ..order_model.order import ModelOrder
    from ..route_model import costs
    from . import net, train

    torch.set_num_threads(1)
    m = net.load(a.model)
    held = set(net.checkpoint(a.model)["meta"]["held_out"])
    its = [i for i in train.items(a.data) if i["name"] in held]
    random.Random(0).shuffle(its)
    if a.limit:
        its = its[:a.limit]
    for s in a.set:
        for x in costs.items([], [s], a.t_factories, 10):
            its.append({**x, "t_factories": a.t_factories, "period": 10})
    step = json.loads(Path(a.step_weights).read_text())["theta"]
    om = ModelOrder(a.order_model, samples=a.samples)
    groups = []
    for it in its:
        t, p = it.get("t_factories", 2), it.get("period", 10)
        groups.append({
            "builtin": core.portfolio(),
            "step": [{"step_weights": step}],
            "order_model": om.orders(it["diagram"], it["board"], t, p),
            "net": net.orders(m, it["diagram"], it["board"], t, p, a.samples, a.temp),
        })
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda x: run(*x), zip(its, groups)))

    def best(vs):
        vs = [v for v in vs if v is not None]
        return min(vs) if vs else None

    pick = {
        "greedy": lambda r: r["builtin"][0],
        "best of the six built-in orders": lambda r: best(r["builtin"]),
        "linear step order": lambda r: r["step"][0],
        "order model, best guess": lambda r: r["order_model"][0],
        f"order model, best of {1 + a.samples}": lambda r: best(r["order_model"]),
        "step network, best guess": lambda r: r["net"][0],
        f"step network, best of {1 + a.samples}": lambda r: best(r["net"]),
        "six built-in + order model": lambda r: best(r["builtin"] + r["order_model"]),
        "six built-in + step network": lambda r: best(r["builtin"] + r["net"]),
        "six + order model + step network": lambda r: best(r["builtin"] + r["order_model"] + r["net"]),
    }
    out = {"circuits": len(rows), "rows": {}}
    print(f"{len(rows)} held-out circuits; volume against the greedy order (below 1 is smaller)")
    print(f"{'':36} {'vs greedy':>9} {'smaller':>7} {'larger':>6} {'no fit':>6}")
    for name, f in pick.items():
        rat, sm, lg, nf = [], 0, 0, 0
        for r in rows:
            g, v = r["builtin"][0], f(r)
            if v is None:
                nf += 1
                continue
            if g is None:
                continue
            rat.append(v / g)
            sm += v < g
            lg += v > g
        out["rows"][name] = {"vs_greedy": gmean(rat), "smaller": sm, "larger": lg, "no_fit": nf}
        print(f"{name:36} {gmean(rat):9.4f} {sm:7d} {lg:6d} {nf:6d}")
    # Head to head: the network's best guess and best of k against the order model's.
    for k, (x, y) in {"best guess": (0, 0), "best of k": (None, None)}.items():
        w = l = 0
        rat = []
        for r in rows:
            a_ = r["net"][0] if x == 0 else best(r["net"])
            b_ = r["order_model"][0] if y == 0 else best(r["order_model"])
            if a_ and b_:
                rat.append(a_ / b_)
                w += a_ < b_
                l += a_ > b_
        out[f"net_vs_order_model_{k}"] = {"ratio": gmean(rat), "net_smaller": w, "net_larger": l}
        print(f"step network vs order model, {k}: {gmean(rat):.4f} (smaller on {w}, larger on {l})")
    if a.json:
        Path(a.json).write_text(json.dumps({"names": [i["name"] for i in its], "rows": rows}))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
