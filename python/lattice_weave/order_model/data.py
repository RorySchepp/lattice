"""``weave-order-data``: the training set for the ordering policy.

For each diagram (random Clifford+T circuits through the front end, and
optionally the repository's diagrams) it picks the board with the board
search, then packs it with every order of the portfolio and ``--shuffles``
extra shuffled greedy orders, and records each pack's volume and the
sequence it actually placed spiders in (``features.placed_sequence``).
Passing that sequence back as ``given`` reproduces the pack's volume in
almost every case (179 of 191 on the fixtures; most of the rest come out
smaller), so the best sequences are targets the policy can reach.

One JSON object per line; the run resumes, skipping names already done.

    weave-order-data -o data/orders.jsonl --circuits 2000 --shuffles 24
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..board_model.data import SETS, _range, make_diagram, plan

Json = dict[str, Any]


def run(job: Json, opts: Json) -> Json:
    from .. import core
    from ..board_model.features import needs_t
    from .features import placed_sequence

    try:
        d = make_diagram(job)
        t = opts["t_factories"] if needs_t(d) else 0
        if opts.get("board_model"):
            from ..board_model.data import _picker
            from ..board_model.picker import search_with
            r = search_with(d, _picker(opts["board_model"]), instructions=False, t_factories="auto",
                            period=opts["period"], threads=1)
            t = len(r["board"]["t_ports"])
        else:
            r = core.search(d, instructions=False, t_factories=opts["t_factories"],
                            period=opts["period"], threads=1)
    except Exception as e:  # noqa: BLE001 - a bad diagram is recorded, not fatal
        return {"name": job["name"], "error": f"{type(e).__name__}: {e}"}
    board = r["board"]
    cap = 4 * r["summary"]["steps"] + 16
    orders = core.portfolio() + [f"shuffled-{1000 + i}" for i in range(opts["shuffles"])]
    packs = []
    for o in orders:
        t0 = time.time()
        try:
            s = core.place(d, board, order=o, max_steps=cap, instructions=False)
            packs.append({"order": o, "volume": s["volume"], "steps": s["steps"],
                          "sequence": placed_sequence(s), "seconds": round(time.time() - t0, 4)})
        except ValueError as e:
            packs.append({"order": o, "volume": None, "error": str(e)[:200]})
    ok = [p["volume"] for p in packs if p["volume"] is not None]
    return {
        "name": job["name"], "job": job, "diagram": d, "board": board, "t_factories": t,
        "period": opts["period"], "cap_steps": cap, "packs": packs,
        "best": min(ok) if ok else None,
        "greedy": next((p["volume"] for p in packs if p["order"] == "greedy"), None),
    }


def recost(rec: Json) -> Json:
    """The record with its volumes worked out again from the steps (data made
    before the volume counted the T factories' tiles)."""
    from ..readers import volume

    b = rec["board"]
    for p in rec["packs"]:
        if p["volume"] is not None:
            p["volume"] = volume(b["width"], b["height"], len(b["t_ports"]), p["steps"])
    rec["best"] = min((p["volume"] for p in rec["packs"] if p["volume"] is not None), default=None)
    rec["greedy"] = next((p["volume"] for p in rec["packs"] if p["order"] == "greedy"), None)
    return rec


def load(path: str | Path) -> list[Json]:
    """Records with at least one pack that fitted, in today's volume."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if "error" not in rec and rec.get("best"):
                    out.append(recost(rec))
    return out


def best_sequences(rec: Json) -> list[list[int]]:
    """The sequences of the packs with the smallest volume (ties: all,
    each distinct sequence once)."""
    seen, out = set(), []
    for p in rec["packs"]:
        if p["volume"] == rec["best"]:
            t = tuple(p["sequence"])
            if t not in seen:
                seen.add(t)
                out.append(p["sequence"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-order-data", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True, help="JSONL file (appended to)")
    ap.add_argument("--circuits", type=int, default=200, help="random circuits (default 200)")
    ap.add_argument("--qubits", type=_range, default=(2, 16), help="qubit range, e.g. 2-16")
    ap.add_argument("--depth", type=_range, default=(10, 200), help="gate count range, e.g. 10-200")
    ap.add_argument("--levels", type=lambda s: s.split(","), default=["fusion", "clifford"])
    ap.add_argument("--include", action="append", default=[], choices=list(SETS),
                    help="also the repository's diagrams (fixtures, scale); repeatable")
    ap.add_argument("--shuffles", type=int, default=16,
                    help="shuffled greedy orders on top of the portfolio (default 16)")
    ap.add_argument("--t-factories", type=int, default=2)
    ap.add_argument("--board-model", metavar="FILE",
                    help="a trained board model picks the board and the T factory count (not --t-factories)")
    ap.add_argument("--period", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["name"] for line in f if line.strip()}
    jobs = [j for j in plan(a) if j["name"] not in done]
    opts = {"t_factories": a.t_factories, "period": a.period, "shuffles": a.shuffles,
            "board_model": a.board_model}
    print(f"{len(jobs)} diagrams to do ({len(done)} already in {out})", file=sys.stderr)
    ok = bad = 0
    with open(out, "a") as f, ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = [ex.submit(run, j, opts) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
            if "error" in rec:
                bad += 1
                print(f"[{i}/{len(jobs)}] {rec['name']}: {rec['error']}", file=sys.stderr)
            else:
                ok += 1
                if i % 25 == 0 or i == len(jobs):
                    print(f"[{i}/{len(jobs)}] {ok} ok, {bad} failed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
