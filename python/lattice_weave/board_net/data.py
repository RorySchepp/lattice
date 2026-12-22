"""The packs the network learns from: every circuit, in one or two spider
orders, on a few dozen safe boards each, with the one-pass packer.

Round 0 packs boards a first guess likes (today's picker, or the smallest
boards), some it likes less, and some at random. Later rounds pack the
boards the network trained so far likes best, which is where its mistakes
matter. A board whose pack grows past ``CUT`` times the first one's volume
is stopped there: the network only needs to know that it is bad."""

from __future__ import annotations

import functools
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterable

from .. import core, single
from ..board_model import inputs, space
from ..readers import FACTORY_TILES
from . import circuits

Json = dict[str, Any]
CUT = 3.0
KEY = ("cols", "rows", "c", "r", "t_factories")


@functools.lru_cache(maxsize=4)
def scorer(path: str) -> Any:
    return single.load_scorer(path)


@functools.lru_cache(maxsize=2)
def order_model(path: str) -> Any:
    return single.load_order_model(path)


def pack(d: Json, text: str, key: Json, order: list[int], period: int, max_steps: int = 0) -> Json:
    """The one-pass packer's schedule, inputs spread (the GUI's defaults)."""
    b = space.board(d, key, key["t_factories"], period, free_outputs=True)
    return core.pack(text, [inputs.place(d, b, "spread")], [order], instructions=False, threads=1,
                     max_steps=max_steps, one_pass=True)["schedule"]


def pack_all(d: Json, order: list[int], keys: list[Json], period: int, first: int | None) -> list[Json]:
    """Pack each board; ``first``: the volume the cut is measured from
    (default: the first board's). A stopped board has ``cut`` true and the
    volume it was stopped at."""
    text, out = json.dumps(d), []
    for k in keys:
        tiles = k["width"] * k["height"] + FACTORY_TILES * k["t_factories"]
        cap = max(1, math.ceil(CUT * first / tiles)) if first else 0
        try:
            v, cut = pack(d, text, k, order, period, cap)["volume"], False
        except ValueError as e:
            if "over the limit" not in str(e):
                raise
            v, cut = cap * tiles, True
        first = first or v
        out.append({**k, "volume": v, "cut": cut})
    return out


def safe(d: Json, order: list[int], period: int) -> list[Json]:
    t = list(core.T_CHOICES) if core.needs_t(d) else [0]
    return single.safe_keys(d, single.need_slots(d, order)[1], t, period)


def predict(s: Any, d: Json, keys: list[Json], period: int, order: list[int]) -> list[float]:
    return s.predict(d, keys, period, order) if getattr(s, "reads_order", False) else s.predict(d, keys, period)


def start(job: Json, o: Json) -> Json:
    """Round 0 of one circuit."""
    d = circuits.diagram(job)
    rng = random.Random(job["name"])
    kinds = ["greedy", rng.choice(["greedy-random", "frontier"] + (["learned"] * 2 if o["order_model"] else []))]
    groups = []
    for kind in kinds:
        om = order_model(o["order_model"]) if kind == "learned" else None
        order = single.order_for(d, kind, rng.randrange(1000), model=om)
        keys = safe(d, order, o["period"])
        if o["first"]:
            y = predict(scorer(o["first"]), d, keys, o["period"], order)
        else:
            y = [k["width"] * k["height"] + FACTORY_TILES * k["t_factories"] for k in keys]
        rank = sorted(range(len(keys)), key=lambda i: y[i])
        n = o["boards"]
        near = rank[n // 3:4 * n]
        pick = rank[:n // 3] + rng.sample(near, min(len(near), n // 2))
        rest = sorted(set(rank) - set(pick))
        pick += rng.sample(rest, min(len(rest), n - n // 3 - n // 2))
        groups.append({"kind": kind, "order": order,
                       "boards": pack_all(d, order, [keys[i] for i in pick], o["period"], None)})
    return {"name": job["name"], "round": 0, "diagram": d, "groups": groups}


def more(job: Json, o: Json) -> Json:
    """A later round of one circuit: the network's favourites."""
    d, groups = job["diagram"], []
    for g in job["groups"]:
        keys = safe(d, g["order"], o["period"])
        y = predict(scorer(o["model"]), d, keys, o["period"], g["order"])
        done = {tuple(b[k] for k in KEY) for b in g["boards"]}
        top = [keys[i] for i in sorted(range(len(keys)), key=lambda i: y[i])[:o["top"]]]
        new = [k for k in top if tuple(k[x] for x in KEY) not in done]
        best = min(b["volume"] for b in g["boards"])
        groups.append({"kind": g["kind"], "boards": pack_all(d, g["order"], new, o["period"], best)})
    return {"name": job["name"], "round": o["round"], "groups": groups}


def _try(f: Callable[[Json, Json], Json], job: Json, o: Json) -> Json:
    try:
        return f(job, o)
    except Exception as e:  # noqa: BLE001 - one bad circuit is recorded, not fatal
        return {"name": job["name"], "round": o.get("round", 0), "error": f"{type(e).__name__}: {e}"}


def parallel(f: Callable[[Json, Json], Json], jobs: list[Json], o: Json, workers: int, what: str) -> Iterable[Json]:
    """``f(job, o)`` in worker processes, as they finish, with progress."""
    if not jobs:
        return
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"  # the workers': one process per core already
    t0 = last = time.time()
    ex = ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context("spawn"))
    try:
        futs = [ex.submit(_try, f, j, o) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            yield fut.result()
            if time.time() - last > 15 or i == len(jobs):
                last = time.time()
                left = (last - t0) / i * (len(jobs) - i)
                print(f"  {what}: {i}/{len(jobs)}, about {left / 60:.0f} min left", file=sys.stderr, flush=True)
    finally:
        ex.shutdown(cancel_futures=True)


def read(path: Path) -> list[Json]:
    """The records; a line cut short by a stopped run is dropped."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def extend(path: Path, f: Callable[[Json, Json], Json], jobs: list[Json], o: Json, workers: int, what: str) -> None:
    """Append ``f``'s record of every job not in the file yet."""
    old = read(path)
    if old:  # drops a cut-off last line
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in old))
        tmp.replace(path)
    done = {r["name"] for r in old if r["round"] == o.get("round", 0)}
    bad = 0
    with open(path, "a") as out:
        for r in parallel(f, [j for j in jobs if j["name"] not in done], o, workers, what):
            out.write(json.dumps(r, separators=(",", ":")) + "\n")
            out.flush()
            if "error" in r:
                bad += 1
                print(f"  {r['name']}: {r['error']}", file=sys.stderr, flush=True)
    if bad:
        print(f"  {bad} circuits failed and are left out", file=sys.stderr, flush=True)


def merged(records: list[Json]) -> list[Json]:
    """One record per circuit, with every round's boards."""
    out = {r["name"]: r for r in records if r["round"] == 0 and "error" not in r}
    for r in records:
        if r["round"] and "error" not in r and r["name"] in out:
            for g, new in zip(out[r["name"]]["groups"], r["groups"]):
                g["boards"] = g["boards"] + new["boards"]
    return list(out.values())
