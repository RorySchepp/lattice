"""``weave-order-eval``: the trained ordering policy against the packer's
portfolio, on held-out or other diagrams.

For each diagram: the board from the board search, then on that board the
portfolio's best volume (every built-in order), the greedy order alone,
the policy's most likely order, and the policy's best of ``--samples``
more draws. The policy also counts as a seventh order beside the
portfolio ("portfolio + policy").

    weave-order-eval models/order/order.pt --data data/orders.jsonl      # its held-out diagrams
    weave-order-eval models/order/order.pt --set scale --samples 8
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-order-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="checkpoint from weave-order-train")
    ap.add_argument("diagrams", nargs="*", help="diagram files")
    ap.add_argument("--data", help="a weave-order-data file: its records the model held out")
    ap.add_argument("--set", choices=["fixtures", "scale"], help="the repository's diagrams")
    ap.add_argument("--samples", type=int, default=0, help="extra orders drawn from the policy")
    ap.add_argument("--t-factories", type=int, default=2)
    ap.add_argument("--period", type=int, default=10)
    ap.add_argument("--json", action="store_true", help="print every row as JSON")
    a = ap.parse_args(argv)

    from .. import core
    from ..board_model.data import SETS
    from ..board_model.features import needs_t
    from . import data, policy
    from .order import ModelOrder, place_with

    items: list[tuple[str, Json, Json | None]] = []
    if a.data:
        held = set(policy.checkpoint(a.model)["meta"].get("held_out", []))
        items += [(r["name"], r["diagram"], r["board"]) for r in data.load(a.data) if r["name"] in held]
    if a.set:
        items += [(p.stem, json.loads(p.read_text()), None) for p in sorted(SETS[a.set].glob("*.json"))]
    items += [(Path(p).stem, json.loads(Path(p).read_text()), None) for p in a.diagrams]
    if not items:
        print("no diagrams: give files, --data or --set", file=sys.stderr)
        return 1

    top = ModelOrder(a.model)
    many = ModelOrder(a.model, samples=a.samples) if a.samples else None
    rows = []
    print(f"{'diagram':30} {'portfolio':>9} {'greedy':>8} {'policy':>8} {'best-of':>8} {'ratio':>6} {'secs':>6} {'policy':>6}")
    for name, d, board in items:
        t = a.t_factories if needs_t(d) else 0
        if board is None:
            board = core.search(d, instructions=False, t_factories=a.t_factories, period=a.period)["board"]
        t0 = time.time()
        port = core.place(d, board, instructions=False)["volume"]
        t1 = time.time()
        try:
            greedy = core.place(d, board, order="greedy", instructions=False)["volume"]
        except ValueError:
            greedy = None
        t2 = time.time()
        try:
            pol = place_with(d, board, top, t, a.period, instructions=False)["volume"]
        except ValueError:
            pol = None
        t3 = time.time()
        best = pol
        if many:
            try:
                best = place_with(d, board, many, t, a.period, instructions=False)["volume"]
            except ValueError:
                best = None
        mine = min(x for x in (pol, best) if x is not None) if (pol or best) else None
        r = {"diagram": name, "portfolio": port, "greedy": greedy, "policy": pol, "best_of": best,
             "ratio": (mine / port) if mine else None, "portfolio_seconds": t1 - t0,
             "policy_seconds": t3 - t2}
        rows.append(r)
        fmt = lambda x: f"{x:>8}" if x is not None else f"{'-':>8}"  # noqa: E731
        print(f"{name[:30]:30} {port:>9} {fmt(greedy)} {fmt(pol)} {fmt(best)} "
              f"{(r['ratio'] or 0):6.3f} {r['portfolio_seconds']:6.2f} {r['policy_seconds']:6.2f}")
    ok = [r for r in rows if r["ratio"] is not None]
    summary = {
        "diagrams": len(rows),
        "policy_fits": len(ok),
        "policy_vs_portfolio_mean": statistics.fmean(r["ratio"] for r in ok) if ok else None,
        "policy_smaller": sum(r["ratio"] < 1 for r in ok),
        "same": sum(r["ratio"] == 1 for r in ok),
        "policy_larger": sum(r["ratio"] > 1 for r in ok),
        "portfolio_plus_policy_vs_portfolio": statistics.fmean(min(r["ratio"], 1.0) for r in ok) if ok else None,
        "portfolio_seconds": sum(r["portfolio_seconds"] for r in rows),
        "policy_seconds": sum(r["policy_seconds"] for r in rows),
    }
    print(json.dumps({"summary": summary, **({"rows": rows} if a.json else {})}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
