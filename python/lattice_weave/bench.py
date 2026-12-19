"""``weave bench``: place a fixed set of diagrams with the board search,
check every schedule, and report volume, board and time per diagram.

Sets: ``fixtures`` (the test fixtures, 2--6 qubits, and the 20-qubit
bench20 pair), ``scale`` (bench/diagrams: random Clifford+T circuits of
8--32 qubits) or ``all``. The orders that won are counted too, which is
how the portfolio's orders earn their place.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from pathlib import Path

from . import core

ROOT = Path(__file__).resolve().parents[2]
SETS = {"fixtures": ROOT / "crates/lattice-weave/tests/fixtures/diagrams", "scale": ROOT / "bench/diagrams"}


def diagrams(which: str, only: str | None = None) -> list[Path]:
    dirs = list(SETS.values()) if which == "all" else [SETS[which]]
    out = [p for d in dirs for p in sorted(d.glob("*.json"))]
    return [p for p in out if not only or only in p.stem]


def run_one(path: Path, check: bool = True, height_weight: float | None = None,
            route_costs: list[float] | None = None) -> dict:
    text = path.read_text()
    t0 = time.time()
    opts = {} if height_weight is None else {"height_weight": height_weight}
    if route_costs is not None:
        opts["route_costs"] = route_costs
    r = core.search(text, instructions=check, **opts)
    secs = time.time() - t0
    sch, sm = r["schedule"], r["summary"]
    best = sm["candidates"][sm["best"]]
    out = {"diagram": path.stem, "spiders": len(json.loads(text)["spiders"]), "steps": sch["steps"],
           "volume": sch["volume"], "width": best["width"], "height": best["height"],
           "t_factories": best["t_factories"], "order": sch["order"],
           "boards": len(sm["candidates"]), "seconds": round(secs, 2)}
    if check:
        from .schedule_replay import check as replay
        from .volume_check import check_volume
        out["findings"] = len(check_volume(sch))
        out["replay"] = replay(sch)[0]
    return out


def _route_costs(a) -> list[float] | None:
    path = getattr(a, "route_costs", None)
    if not path:
        return None
    from .route_model.costs import load
    return load(path)


def main(a) -> int:
    rows, bad = [], 0
    print(f"{'diagram':28} {'spiders':>7} {'board':>7} {'T':>2} {'steps':>5} {'volume':>9} {'order':>11} {'s':>7}  check")
    for p in diagrams(a.set, a.only):
        x = run_one(p, not a.no_check, getattr(a, "height_weight", None), _route_costs(a))
        rows.append(x)
        ok = "" if a.no_check else ("ok" if x["findings"] == 0 and x["replay"] != "differs" else "FAIL")
        if ok == "FAIL":
            bad += 1
        rep = "" if a.no_check else f" (replay: {x['replay']})"
        print(f"{x['diagram']:28} {x['spiders']:>7} {x['width']:>3}x{x['height']:<3} {x['t_factories']:>2} "
              f"{x['steps']:>5} {x['volume']:>9} {x['order']:>11} {x['seconds']:>7.1f}  {ok}{rep}", flush=True)
    if rows:
        wins = Counter(x["order"] for x in rows)
        print(f"\n{len(rows)} diagrams, {bad} failed; total {sum(x['seconds'] for x in rows):.0f} s, "
              f"median {statistics.median(x['seconds'] for x in rows):.1f} s")
        print("orders that won: " + ", ".join(f"{o} {n}" for o, n in wins.most_common()))
    if a.output:
        Path(a.output).write_text(json.dumps({"set": a.set, "results": rows}, indent=1) + "\n")
    return 1 if bad else 0
