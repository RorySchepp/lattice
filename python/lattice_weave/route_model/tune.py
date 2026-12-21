"""``weave-route-tune``: tune the router's learned costs, or the learned
step-by-step placement order (``--what step``), with CMA-ES.

Each generation draws ``--batch`` training circuits and packs each on its
board with every candidate weight vector (and the current mean). A
candidate's loss is the mean over the circuits of ``log(volume /
reference)``, the reference being the default router weights with the same
orders (``--penalty`` when a candidate does not fit or does worse than
that; its packs are cut short there). Every candidate of a generation sees
the same circuits, so they are compared fairly.

The first ``--max-eval`` held-out circuits (``--val``, a fixed split by
name) are packed with the mean weights every ``--eval-every`` generations,
and the mean that did best there is the one saved (the last mean if
nothing is held out). The other held-out circuits are never looked at:
``weave-route-eval`` measures on those. ``--hours`` stops the tuning in time.

    weave-route-tune -o models/route/route.json --data data/orders.jsonl --generations 60
    weave-route-tune -o models/route/route.json --set fixtures --set scale --generations 30

``--data`` takes ``weave-order-data`` files (their recorded boards);
``--set`` the repository's diagrams (the board search picks each board).
Write the weights' use as ``core.place(..., route_costs=costs.load(path))``,
or for ``--what step`` as ``core.place(..., order="learned",
step_weights=costs.load(path, "step"))``: the candidate then packs with
that order alone (the default router weights), against the reference orders.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

Json = dict[str, Any]

_ITEMS: list[Json] = []


def _init(items: list[Json]) -> None:
    global _ITEMS
    _ITEMS = items


def pack(job: tuple) -> tuple[int | None, int | None, float]:
    """One circuit, one candidate: ``(volume, steps, seconds)``; ``None`` when
    it does not fit. ``costs``: None (the default router weights, the reference
    orders), "uniform", or weights: router costs, or with ``what == "step"``
    the learned order's weights, packed with that order alone."""
    from .. import core

    i, costs, orders, cap, *rest = job
    what = rest[0] if rest else "route"
    it = _ITEMS[i]
    opts: Json = {}
    if costs == "uniform":
        opts["route_costs"] = [0.0] * len(core.route_features())
    elif costs is not None and what == "step":
        opts["step_weights"] = list(costs)
        orders = ["learned"]
    elif costs is not None:
        opts["route_costs"] = list(costs)
    best = None
    t0 = time.time()
    for o in orders:
        if best is not None:
            # Same board: an order well past the best one's steps cannot win
            # (the margin: a finished pack may still drop its top layers).
            late = best[1] + best[1] // 20 + 8
            cap = min(cap, late) if cap else late
        try:
            s = core.place(it["diagram"], it["board"], order=o, max_steps=cap, instructions=False, **opts)
        except ValueError:
            continue
        if best is None or (s["volume"], s["steps"]) < best:
            best = (s["volume"], s["steps"])
    sec = time.time() - t0
    return (best[0], best[1], sec) if best else (None, None, sec)


def parse_orders(text: str) -> list[str]:
    from .. import core

    return core.portfolio() if text == "portfolio" else text.split(",")


def references(ex, idx: list[int], orders: list[str]) -> dict[int, tuple[int, int]]:
    """Breadth-first volume and steps per circuit (circuits that fit only)."""
    res = ex.map(pack, [(i, None, orders, _ITEMS[i]["cap_steps"]) for i in idx])
    return {i: (v, s) for i, (v, s, _) in zip(idx, res) if v is not None}


def losses(ex, cands: list, idx: list[int], ref: dict[int, tuple[int, int]], orders: list[str],
           penalty: float, what: str = "route") -> list[float]:
    worst = math.exp(penalty)
    jobs = [(i, c if c is None or isinstance(c, str) else [float(x) for x in c], orders,
             int(ref[i][1] * worst) + 8, what) for c in cands for i in idx]
    # The longest schedules first, so that no worker is left with one at the end.
    todo = sorted(range(len(jobs)), key=lambda j: -ref[jobs[j][0]][1])
    res: list = [None] * len(jobs)
    for j, r in zip(todo, ex.map(pack, [jobs[j] for j in todo])):
        res[j] = r
    out = []
    for k in range(len(cands)):
        part = res[k * len(idx):(k + 1) * len(idx)]
        out.append(sum(penalty if v is None else min(penalty, math.log(v / ref[i][0]))
                       for i, (v, _, _) in zip(idx, part)) / len(idx))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-route-tune", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True, help="weights file to write (JSON)")
    ap.add_argument("--what", choices=["route", "step"], default="route",
                    help="tune router costs (default) or the step-by-step order")
    ap.add_argument("--data", action="append", default=[], help="weave-order-data file; repeatable")
    ap.add_argument("--set", action="append", default=[], choices=["fixtures", "scale"],
                    help="the repository's diagrams; repeatable")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N circuits")
    ap.add_argument("--val", type=float, default=0.2, help="held-out fraction (default 0.2)")
    ap.add_argument("--orders", default="greedy",
                    help="orders per pack, comma-separated, or 'portfolio' (default greedy)")
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--hours", type=float, default=0.0,
                    help="stop before this many hours have passed (0: only --generations counts)")
    ap.add_argument("--batch", type=int, default=64, help="training circuits per generation")
    ap.add_argument("--popsize", type=int, default=0, help="candidates per generation (0: CMA-ES default)")
    ap.add_argument("--sigma", type=float, default=0.5, help="initial step size (default 0.5)")
    ap.add_argument("--init", help="start from this weights file (default: all zeros)")
    ap.add_argument("--penalty", type=float, default=0.5,
                    help="loss for a pack that does not fit (default 0.5, i.e. 65%% larger)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--max-eval", type=int, default=200, help="held-out circuits that choose the weights to save (default 200)")
    ap.add_argument("--t-factories", type=int, default=2, help="for --set boards")
    ap.add_argument("--period", type=int, default=10, help="for --set boards")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)

    from .. import core
    from . import costs
    from .cmaes import CMAES

    if not a.data and not a.set:
        ap.error("give --data and/or --set")
    items = costs.items(a.data, a.set, a.t_factories, a.period, a.limit)
    orders = parse_orders(a.orders)
    val_names = {it["name"] for it in items if costs.held_out(it["name"], a.val)}
    train_idx = [i for i, it in enumerate(items) if it["name"] not in val_names]
    val_idx = [i for i, it in enumerate(items) if it["name"] in val_names][: a.max_eval]
    names = costs.features(a.what)
    if a.init:
        x0 = costs.load(a.init, a.what)
    elif a.what == "step":
        # Start near the greedy order: fewest new columns, then most placed neighbours.
        x0 = [1.0 if f == "col_delta" else -0.2 if f == "placed" else 0.0 for f in names]
    else:
        x0 = [0.0] * len(names)
    es = CMAES(x0, sigma=a.sigma, popsize=a.popsize, seed=a.seed)
    rng = random.Random(a.seed)
    print(f"{len(train_idx)} training circuits, {len(val_names)} held out; features "
          f"{names}; {es.lam} candidates per generation; orders {orders}", file=sys.stderr)
    history: list[Json] = []
    t_start = time.time()
    _init(items)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, initializer=_init,
                             initargs=(items,)) as ex:
        ref = references(ex, train_idx + val_idx, orders)
        train_idx = [i for i in train_idx if i in ref]
        val_idx = [i for i in val_idx if i in ref]
        print(f"references: {len(ref)} circuits fit with the default router weights "
              f"({time.time() - t_start:.0f}s)", file=sys.stderr)

        kept: Json = {"loss": math.inf, "generation": 0, "theta": list(es.mean)}
        step = a.what == "step"
        lu = losses(ex, ["uniform"], val_idx, ref, orders, a.penalty)[0] if val_idx and not step else 0.0

        def evaluate(gen: int) -> Json:
            if not val_idx:
                kept.update(generation=gen, theta=list(es.mean))
                return {}
            lm = losses(ex, [es.mean], val_idx, ref, orders, a.penalty, a.what)[0]
            if lm < kept["loss"]:
                kept.update(loss=lm, generation=gen, theta=list(es.mean))
            if step:
                rep = {"generation": gen, "held_out": len(val_idx), "tuned_ratio": round(math.exp(lm), 4)}
                print(f"held out after generation {gen}: learned order's volume against "
                      f"{','.join(orders)}: {rep['tuned_ratio']} (best: generation {kept['generation']})",
                      file=sys.stderr, flush=True)
                return rep
            rep = {"generation": gen, "held_out": len(val_idx),
                   "uniform_ratio": round(math.exp(lu), 4), "tuned_ratio": round(math.exp(lm), 4)}
            print(f"held out after generation {gen}: volume against the default weights: "
                  f"uniform costs {rep['uniform_ratio']}, tuned {rep['tuned_ratio']} "
                  f"(best: generation {kept['generation']})", file=sys.stderr, flush=True)
            return rep

        reports = [evaluate(0)]
        longest = 0.0
        for g in range(1, a.generations + 1):
            t_gen = time.time()
            batch = rng.sample(train_idx, min(a.batch, len(train_idx)))
            xs = es.ask()
            ls = losses(ex, xs + [es.mean], batch, ref, orders, a.penalty, a.what)
            es.tell(xs, ls[:-1])
            row = {"generation": g, "best": round(min(ls[:-1]), 5), "median": round(sorted(ls[:-1])[len(xs) // 2], 5),
                   "mean_weights_loss": round(ls[-1], 5), "sigma": round(es.sigma, 4),
                   "theta": [round(float(x), 4) for x in es.mean], "seconds": round(time.time() - t_start)}
            history.append(row)
            print(f"gen {g}: best {row['best']:+.4f} median {row['median']:+.4f} "
                  f"mean-weights {row['mean_weights_loss']:+.4f} sigma {row['sigma']:.3f} "
                  f"theta {row['theta']}", file=sys.stderr, flush=True)
            longest = max(longest, time.time() - t_gen)
            # Leave room for one more generation and its evaluation.
            last = g == a.generations or bool(
                a.hours and time.time() - t_start + 2.5 * longest > 3600 * a.hours)
            if g % a.eval_every == 0 or last or not val_idx:
                reports.append(evaluate(g))
            costs.save(a.out, kept["theta"], meta={
                "args": vars(a), "held_out": sorted(val_names), "chosen_on": [items[i]["name"] for i in val_idx],
                "generation": kept["generation"], "history": history, "reports": reports}, what=a.what)
            if last:
                break
    print(f"wrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
