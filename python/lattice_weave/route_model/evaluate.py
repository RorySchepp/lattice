"""``weave-route-eval``: tuned router costs against breadth-first routing
and uniform costs (every built cell 1), or a learned step-by-step order
(a ``--what step`` weights file) against the reference orders.

The held-out circuits that chose the weights to save are left out. For each
circuit, on its board: the volume with breadth-first routing, with
uniform costs, and with the tuned weights.
Prints the geometric-mean volume of each against breadth-first, how many
did not fit, and the time.

    weave-route-eval models/route/route.json --data data/orders.jsonl   # its held-out circuits
    weave-route-eval models/route/route.json --set scale --orders portfolio
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .tune import _init, pack, parse_orders

Json = dict[str, Any]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-route-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="weights file from weave-route-tune")
    ap.add_argument("--data", action="append", default=[],
                    help="weave-order-data file: its circuits the tuning held out; repeatable")
    ap.add_argument("--compare", metavar="FILE", action="append", default=[],
                    help="also measure this weights file; repeatable")
    ap.add_argument("--set", action="append", default=[], choices=["fixtures", "scale"],
                    help="the repository's diagrams (all of them); repeatable")
    ap.add_argument("--orders", default="greedy", help="comma-separated, or 'portfolio' (default greedy)")
    ap.add_argument("--t-factories", type=int, default=2)
    ap.add_argument("--period", type=int, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--json", action="store_true", help="print every row as JSON")
    a = ap.parse_args(argv)

    from . import costs

    what = json.loads(Path(a.weights).read_text()).get("kind", "route")
    theta = costs.load(a.weights, what)
    meta = costs.meta(a.weights)
    held = set(meta.get("held_out", [])) - set(meta.get("chosen_on", []))
    items = [it for it in costs.items(a.data, [], a.t_factories, a.period) if it["name"] in held]
    items += costs.items([], a.set, a.t_factories, a.period)
    if not items:
        ap.error("no circuits: give --data (with the tuning's held-out circuits) or --set")
    orders = parse_orders(a.orders)
    if what == "step":
        modes: list[tuple[str, Any]] = [(",".join(orders), None), ("learned order", theta)]
        modes += [(Path(p).stem, costs.load(p, "step")) for p in a.compare]
    else:
        modes = [("breadth-first", None), ("uniform", "uniform"), ("tuned", theta)]
        modes += [(Path(p).stem, costs.load(p)) for p in a.compare]

    rows: dict[str, list] = {}
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx, initializer=_init,
                             initargs=(items,)) as ex:
        for label, m in modes:
            jobs = [(i, m, orders, it["cap_steps"], what) for i, it in enumerate(items)]
            rows[label] = list(ex.map(pack, jobs, chunksize=2))
    base = rows[modes[0][0]]
    if a.json:
        for i, it in enumerate(items):
            print(json.dumps({"name": it["name"], **{k: v[i][0] for k, v in rows.items()}}))
    print(f"{len(items)} circuits, orders {orders}")
    print(f"{'packing':16} {'vs ' + modes[0][0]:>17} {'did not fit':>12} {'time':>9}")
    for label, r in rows.items():
        both = [(x[0], b[0]) for x, b in zip(r, base) if x[0] is not None and b[0] is not None]
        g = math.exp(sum(math.log(x / b) for x, b in both) / len(both)) if both else float("nan")
        fails = sum(x[0] is None for x in r)
        print(f"{label:16} {g:17.4f} {fails:12d} {sum(x[2] for x in r):8.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
