"""``weave-board-data``: the training set for the board model.

For each diagram (random Clifford+T circuits through the front end, and
optionally the repository's fixture and scale diagrams) it runs the board
search and records:

* the search's choice and every board it packed (``search``);
* a grid of boards around that choice, every pattern pair, and a few
  boards drawn at random from the whole space a picker scores
  (``space.candidates``), each packed once with the greedy order and no
  cut-off (``grid``, ``random`` true for the drawn ones): the volume
  surface the model learns, including boards the walk never visited and
  boards no order fits (``volume`` null, ``error`` set).

With ``--propose MODEL`` the grid also holds the boards that model ranks
first (``proposed`` true): packing them shows the next model where this one
is wrong, above all the boards it likes that fail.

One JSON object per line; the diagram is kept, so features can be
recomputed. The run resumes: names already in the output are skipped.

    weave-board-data -o data/boards.jsonl --circuits 2000 --workers 8
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
SETS = {"fixtures": ROOT / "crates/lattice-weave/tests/fixtures/diagrams", "scale": ROOT / "bench/diagrams"}


def _range(text: str) -> tuple[int, int]:
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def plan(a: argparse.Namespace) -> list[Json]:
    """The jobs: one per diagram, each a name and how to make it."""
    rng = random.Random(a.seed)
    jobs = []
    for i in range(a.circuits):
        q = rng.randint(*a.qubits)
        depth = rng.randint(*a.depth)
        level = rng.choice(a.levels)
        seed = rng.randrange(2**31)
        jobs.append({"name": f"rand-q{q}-g{depth}-{level}-s{seed}", "qubits": q, "depth": depth,
                     "level": level, "seed": seed})
    for which in a.include:
        for p in sorted(SETS[which].glob("*.json")):
            jobs.append({"name": f"{which}/{p.stem}", "path": str(p)})
    return jobs


def make_diagram(job: Json) -> Json:
    if "path" in job:
        return json.loads(Path(job["path"]).read_text())
    from .. import frontend

    c = frontend.random_clifford_t(job["qubits"], job["depth"], job["seed"])
    return frontend.circuit_to_diagram(c, job["level"], name=job["name"])


@functools.lru_cache(maxsize=1)
def _picker(path: str) -> Any:
    import torch

    from .picker import ModelPicker

    torch.set_num_threads(1)  # one worker process per core already
    return ModelPicker(path)


def run(job: Json, opts: Json) -> Json:
    """One record (or ``{"name", "error"}`` if the diagram cannot be made
    or packed)."""
    from .. import core
    from . import features, space

    try:
        d = make_diagram(job)
        t = opts["t_factories"] if features.needs_t(d) else 0
        t0 = time.time()
        r = core.search(d, instructions=False, t_factories=opts["t_factories"],
                        period=opts["period"], threads=1, finalists=opts["finalists"])
        secs = time.time() - t0
    except Exception as e:  # noqa: BLE001 - a bad diagram is recorded, not fatal
        return {"name": job["name"], "error": f"{type(e).__name__}: {e}"}
    sm = r["summary"]
    best = sm["candidates"][sm["best"]]
    grid = []
    cap = 4 * sm["steps"] + 16
    near = space.around(d, best, opts["grid"], t, opts["period"])
    seen = {(k["cols"], k["rows"], k["c"], k["r"]) for k in near}
    far = [k for k in space.candidates(d, t, opts["period"])
           if (k["cols"], k["rows"], k["c"], k["r"]) not in seen]
    far = random.Random(job["name"]).sample(far, min(opts["random_boards"], len(far)))
    for key in far:
        key["board"] = space.board(d, key, t, opts["period"])
        key["random"] = True
    near_far = {(k["cols"], k["rows"], k["c"], k["r"]) for k in near + far}
    top = []
    if opts["propose"]:
        for _, k in _picker(opts["propose"]).scores(d, t, opts["period"])[: opts["propose_k"]]:
            if (k["cols"], k["rows"], k["c"], k["r"]) not in near_far:
                top.append({**k, "board": space.board(d, k, t, opts["period"]), "proposed": True})
    for key in near + far + top:
        b = key.pop("board")
        key.setdefault("random", False)
        try:
            p = core.place(d, b, order="greedy", max_steps=cap, instructions=False)
            key.update(steps=p["steps"], volume=p["volume"], error=None)
        except ValueError as e:
            key.update(steps=None, volume=None, error=str(e))
        grid.append(key)
    keys = ("cols", "rows", "c", "r", "width", "height", "screen_steps", "screen_volume",
            "finalist", "steps", "volume", "order")
    return {
        "name": job["name"],
        "job": job,
        "diagram": d,
        "features": features.diagram_features(d),
        "t_factories": t,
        "period": opts["period"],
        "search": {
            "best": sm["best"], "steps": sm["steps"], "volume": sm["volume"], "order": sm["order"],
            "seconds": round(secs, 4),
            "candidates": [{k: c[k] for k in keys} for c in sm["candidates"]],
        },
        "grid": grid,
        "grid_cap_steps": cap,
    }


def recost(rec: Json) -> Json:
    """The record with its volumes worked out again from the steps, so data
    made before the volume counted the T factories' tiles can be used."""
    from ..readers import volume

    t = rec["t_factories"]
    for g in rec["grid"]:
        if g["steps"] is not None:
            g["volume"] = volume(g["width"], g["height"], t, g["steps"])
    cs = rec["search"]["candidates"]
    for c in cs:
        c["screen_volume"] = volume(c["width"], c["height"], t, c["screen_steps"])
        c["volume"] = volume(c["width"], c["height"], t, c["steps"])
    if not cs:
        return rec
    best = min(range(len(cs)), key=lambda i: (cs[i]["volume"], cs[i]["steps"], i != rec["search"]["best"]))
    rec["search"].update(best=best, steps=cs[best]["steps"], volume=cs[best]["volume"], order=cs[best]["order"])
    return rec


def load(path: str | Path) -> list[Json]:
    """The records of a data file (failed diagrams left out), in today's
    volume (``recost``)."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if "error" not in rec:
                    out.append(recost(rec))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-board-data", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True, help="JSONL file (appended to)")
    ap.add_argument("--circuits", type=int, default=200, help="random circuits (default 200)")
    ap.add_argument("--qubits", type=_range, default=(2, 16), help="qubit range, e.g. 2-16")
    ap.add_argument("--depth", type=_range, default=(10, 200), help="gate count range, e.g. 10-200")
    ap.add_argument("--levels", type=lambda s: s.split(","), default=["fusion", "clifford"])
    ap.add_argument("--include", action="append", default=[], choices=list(SETS),
                    help="also the repository's diagrams (fixtures, scale); repeatable")
    ap.add_argument("--grid", type=int, default=2, help="grid radius in slot-line steps (default 2)")
    ap.add_argument("--random-boards", type=int, default=6,
                    help="boards drawn from the whole space per diagram (default 6)")
    ap.add_argument("--propose", metavar="MODEL", help="also pack the boards this model ranks first")
    ap.add_argument("--propose-k", type=int, default=8, help="how many of them (default 8)")
    ap.add_argument("--finalists", type=int, default=3,
                    help="boards the search packs with every order (default 3; 1 is faster on large "
                         "circuits, and training uses the greedy packs only)")
    ap.add_argument("--t-factories", type=int, default=2)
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
    opts = {"t_factories": a.t_factories, "period": a.period, "grid": a.grid,
            "random_boards": a.random_boards, "propose": a.propose, "propose_k": a.propose_k,
            "finalists": a.finalists}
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
