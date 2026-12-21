"""``weave-board-eval``: the board search started from a trained model's
boards against the full search, on held-out diagrams.

For each diagram both searches run in full (walk and finalists); the
table gives each one's volume, the boards it packed and its time.

    weave-board-eval models/board/board.pt --data data/boards.jsonl   # its held-out diagrams
    weave-board-eval models/board/board.pt --set scale
    weave-board-eval models/board/board.pt diagram.json ...

``--no-walk 1,2,3,5`` also runs ``picker.pack_top`` for each k: only the
model's k best boards, each packed with every order, no walk (the built-in
search only when none of them packs). Its table gives each k's volume
against the built-in search and against the model plus the walk, how
often it fell back, and the time.

    weave-board-eval models/board/board-cost.pt --set scale --no-walk 1,2,3,5

``--t-choices 1,2,4,8`` lets the model choose the T factory count too (its
best board over all of them); the built-in search keeps ``--t-factories``.
``--oracle`` also runs the built-in search with every count in
``--t-choices``: the best of those is the count to beat, and the table says
how often the model chose it and how far its volume is from that best.

    weave-board-eval models/board/board-cost.pt --set scale --t-choices 1,2,4,8 --oracle --no-walk 3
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


def compare(d: Json, picker: Any, opts: Json, no_walk: list[int] = (),
            t_choices: list[int] | None = None, oracle: bool = False) -> Json:
    from .. import core
    from .features import needs_t
    from .picker import pack_top, search_with

    t0 = time.time()
    base = core.search(d, instructions=False, **opts)
    t1 = time.time()
    seeded = search_with(d, picker, instructions=False, t_choices=t_choices, **opts)
    t2 = time.time()
    out = {
        "volume": base["summary"]["volume"], "model_volume": seeded["summary"]["volume"],
        "boards": len(base["summary"]["candidates"]),
        "model_boards": len(seeded["summary"]["candidates"]),
        "seconds": t1 - t0, "model_seconds": t2 - t1,
    }
    if t_choices:
        out["needs_t"] = needs_t(d)
        out["model_t"] = seeded["picker"].get("t_factories", opts["t_factories"] if needs_t(d) else 0)
    for k in no_walk:
        t3 = time.time()
        r = pack_top(d, picker, k, instructions=False, t_choices=t_choices, **opts)
        out[f"top{k}"] = {"volume": r["summary"]["volume"], "fell_back": r["picker"]["fell_back"],
                          "t_factories": r["summary"].get("t_factories"), "seconds": time.time() - t3}
    if oracle and t_choices and needs_t(d):
        per_t = {}
        for t in sorted(set(t_choices)):
            try:
                per_t[t] = core.search(d, instructions=False, **{**opts, "t_factories": t})["summary"]["volume"]
            except ValueError:
                per_t[t] = None
        ok = {t: v for t, v in per_t.items() if v is not None}
        out["oracle"] = {"volumes": per_t, "best_t": min(ok, key=lambda t: (ok[t], t)) if ok else None,
                         "volume": min(ok.values()) if ok else None}
    return out


def t_table(rows: list[Json], ks: list[int]) -> Json:
    """How the model's T factory choice compares with the best count the
    built-in search finds (``--oracle``)."""
    rs = [r for r in rows if r.get("oracle") and r["oracle"]["volume"]]
    if not rs:
        return {}

    def gmean(xs):
        return math.exp(statistics.fmean(math.log(x) for x in xs)) if xs else float("nan")

    out = {"diagrams": len(rs),
           "model_chose_best_t": sum(r["model_t"] == r["oracle"]["best_t"] for r in rs),
           "model_walk_vs_oracle": gmean([r["model_volume"] / r["oracle"]["volume"] for r in rs]),
           "built_in_vs_oracle": gmean([r["volume"] / r["oracle"]["volume"] for r in rs])}
    for k in ks:
        out[f"top{k}_vs_oracle"] = gmean([r[f"top{k}"]["volume"] / r["oracle"]["volume"] for r in rs])
    counts: dict[str, int] = {}
    for r in rs:
        key = f"{r['oracle']['best_t']} (model {r['model_t']})"
        counts[key] = counts.get(key, 0) + 1
    out["best_t_and_model_choice"] = counts
    print(f"\nT factory count, {len(rs)} diagrams with T: the model chose the best count "
          f"{out['model_chose_best_t']} times; volume against the best count's built-in search: "
          f"built-in at the fixed count {out['built_in_vs_oracle']:.4f}, "
          f"model + walk {out['model_walk_vs_oracle']:.4f}"
          + "".join(f", top {k} {out[f'top{k}_vs_oracle']:.4f}" for k in ks))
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
    ap.add_argument("--t-choices", type=lambda s: [int(x) for x in s.split(",")], default=None,
                    metavar="T,T,...", help="let the model choose the T factory count among these")
    ap.add_argument("--oracle", action="store_true",
                    help="with --t-choices: also the built-in search at every count")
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
        r = {"diagram": name, **compare(d, picker, opts, a.no_walk, a.t_choices, a.oracle)}
        r["ratio"] = r["model_volume"] / r["volume"]
        rows.append(r)
        tcol = f"  T {r['model_t']}" if "model_t" in r else ""
        if r.get("oracle"):
            tcol += f" (best {r['oracle']['best_t']})"
        print(f"{name[:32]:32} {r['volume']:8d} {r['model_volume']:8d} {r['ratio']:6.3f} "
              f"{r['boards']:7d} {r['model_boards']:6d} {r['seconds']:7.2f} {r['model_seconds']:7.2f}{tcol}")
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
    if a.oracle:
        summary["t_choice"] = t_table(rows, a.no_walk)
    print(json.dumps({"summary": summary, **({"rows": rows} if a.json else {})}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
