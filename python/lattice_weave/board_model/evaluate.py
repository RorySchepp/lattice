"""``weave-board-eval``: the board search started from a trained model's
boards against the full search, on held-out diagrams.

For each diagram both searches run in full (walk and finalists); the
table gives each one's volume, the boards it packed and its time.

    weave-board-eval models/board.pt --data data/boards.jsonl   # its held-out diagrams
    weave-board-eval models/board.pt --set scale
    weave-board-eval models/board.pt diagram.json ...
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


def compare(d: Json, picker: Any, opts: Json) -> Json:
    from .. import core
    from .picker import search_with

    t0 = time.time()
    base = core.search(d, instructions=False, **opts)
    t1 = time.time()
    seeded = search_with(d, picker, instructions=False, **opts)
    t2 = time.time()
    return {
        "volume": base["summary"]["volume"], "model_volume": seeded["summary"]["volume"],
        "boards": len(base["summary"]["candidates"]),
        "model_boards": len(seeded["summary"]["candidates"]),
        "seconds": t1 - t0, "model_seconds": t2 - t1,
    }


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
        r = {"diagram": name, **compare(d, picker, opts)}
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
    print(json.dumps({"summary": summary, **({"rows": rows} if a.json else {})}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
