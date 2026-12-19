"""``weave-board-eval``: the board search started from a trained model's
boards against the full search, on held-out diagrams.

For each diagram both searches run in full (walk and finalists); the
table gives each one's volume, the boards it packed and its time.

    weave-board-eval models/board.pt --data data/boards.jsonl   # its held-out diagrams
    weave-board-eval models/board.pt --set scale
    weave-board-eval models/board.pt diagram.json ...

``--no-walk 1,2,3,5`` also runs ``picker.pack_top`` for each k: only the
model's k best boards, each packed with every order, no walk (the built-in
search only when none of them packs). Its table gives each k's volume
against the built-in search and against the model plus the walk, how
often it fell back, and the time.

    weave-board-eval models/board-fail.pt --set scale --no-walk 1,2,3,5
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def compare(d: Json, picker: Any, opts: Json, no_walk: list[int] = ()) -> Json:
    from .. import core
    from .picker import pack_top, search_with

    t0 = time.time()
    base = core.search(d, instructions=False, **opts)
    t1 = time.time()
    seeded = search_with(d, picker, instructions=False, **opts)
    t2 = time.time()
    out = {
        "volume": base["summary"]["volume"], "model_volume": seeded["summary"]["volume"],
        "boards": len(base["summary"]["candidates"]),
        "model_boards": len(seeded["summary"]["candidates"]),
        "seconds": t1 - t0, "model_seconds": t2 - t1,
    }
    for k in no_walk:
        t3 = time.time()
        r = pack_top(d, picker, k, instructions=False, **opts)
        out[f"top{k}"] = {"volume": r["summary"]["volume"], "fell_back": r["picker"]["fell_back"],
                          "seconds": time.time() - t3}
    return out


def no_walk_table(rows: list[Json], ks: list[int]) -> Json:
    """Per k: geometric-mean volume against the built-in search and
    against the model plus the walk, how often each was matched, and time."""
    def gmean(xs):
        return math.exp(statistics.fmean(math.log(x) for x in xs))

    out = {"built-in search": {"seconds": sum(r["seconds"] for r in rows)},
           "model + walk": {"vs_built_in": gmean([r["model_volume"] / r["volume"] for r in rows]),
                            "seconds": sum(r["model_seconds"] for r in rows)}}
    print(f"\n{'no walk':14} {'vs built-in':>11} {'vs model+walk':>13} {'within 1%':>9} "
          f"{'fell back':>9} {'secs':>8}")
    for k in ks:
        t = [r[f"top{k}"] for r in rows]
        vb = [x["volume"] / r["volume"] for x, r in zip(t, rows)]
        vm = [x["volume"] / r["model_volume"] for x, r in zip(t, rows)]
        row = {"vs_built_in": gmean(vb), "vs_model_walk": gmean(vm),
               "within_1pct_of_model_walk": sum(x <= 1.01 for x in vm),
               "fell_back": sum(x["fell_back"] for x in t), "seconds": sum(x["seconds"] for x in t)}
        out[f"top {k}"] = row
        print(f"{'top ' + str(k):14} {row['vs_built_in']:11.4f} {row['vs_model_walk']:13.4f} "
              f"{row['within_1pct_of_model_walk']:6d}/{len(rows):<2} {row['fell_back']:9d} {row['seconds']:8.1f}")
    mw = out["model + walk"]
    print(f"{'model + walk':14} {mw['vs_built_in']:11.4f} {1.0:13.4f} {'':9} {'':9} {mw['seconds']:8.1f}")
    print(f"{'built-in':14} {1.0:11.4f} {'':13} {'':9} {'':9} {out['built-in search']['seconds']:8.1f}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-board-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="checkpoint from weave-board-train")
    ap.add_argument("diagrams", nargs="*", help="diagram files")
    ap.add_argument("--data", help="a weave-board-data file: its records the model held out")
    ap.add_argument("--set", choices=["fixtures", "scale"], help="the repository's diagrams")
    ap.add_argument("--top-k", type=int, default=3, help="boards the model proposes (default 3)")
    ap.add_argument("--t-factories", type=int, default=2)
    ap.add_argument("--period", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-walk", type=lambda s: [int(x) for x in s.split(",")], default=[],
                    metavar="K,K,...", help="also pack only the model's top k boards, for each k")
    ap.add_argument("--json", action="store_true", help="print every row as JSON")
    a = ap.parse_args(argv)

    from . import data, model
    from .picker import ModelPicker

    items: list[tuple[str, Json]] = []
    if a.data:
        held = set(model.checkpoint(a.model)["meta"].get("held_out", []))
        items += [(r["name"], r["diagram"]) for r in data.load(a.data) if r["name"] in held]
    if a.set:
        items += [(p.stem, json.loads(p.read_text())) for p in sorted(data.SETS[a.set].glob("*.json"))]
    items += [(Path(p).stem, json.loads(Path(p).read_text())) for p in a.diagrams]
    if not items:
        print("no diagrams: give files, --data or --set", file=sys.stderr)
        return 1

    picker = ModelPicker(a.model, top_k=a.top_k)
    opts = {"t_factories": a.t_factories, "period": a.period, "threads": a.threads}
    rows = []
    print(f"{'diagram':32} {'volume':>8} {'model':>8} {'ratio':>6} {'boards':>7} {'model':>6} "
          f"{'secs':>7} {'model':>7}")
    for name, d in items:
        r = {"diagram": name, **compare(d, picker, opts, a.no_walk)}
        r["ratio"] = r["model_volume"] / r["volume"]
        rows.append(r)
        print(f"{name[:32]:32} {r['volume']:8d} {r['model_volume']:8d} {r['ratio']:6.3f} "
              f"{r['boards']:7d} {r['model_boards']:6d} {r['seconds']:7.2f} {r['model_seconds']:7.2f}")
    ratios = [r["ratio"] for r in rows]
    summary = {
        "diagrams": len(rows),
        "volume_ratio_mean": statistics.fmean(ratios),
        "model_smaller": sum(x < 1 for x in ratios),
        "same": sum(x == 1 for x in ratios),
        "model_larger": sum(x > 1 for x in ratios),
        "boards_packed": sum(r["boards"] for r in rows),
        "model_boards_packed": sum(r["model_boards"] for r in rows),
        "seconds": sum(r["seconds"] for r in rows),
        "model_seconds": sum(r["model_seconds"] for r in rows),
    }
    if a.no_walk:
        summary["no_walk"] = no_walk_table(rows, a.no_walk)
    print(json.dumps({"summary": summary, **({"rows": rows} if a.json else {})}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
