"""``weave-price-net``: train and test the router's price network.

    weave-price-net run -o runs/price-net              # everything
    weave-price-net run -o runs/try-price --quick      # about a minute, to see that it works
    weave-price-net test runs/price-net/price-net.json # the test alone

The network scales the price of every cell the router may use
(``crates/lattice-weave/src/onepass/price.rs``). A pack cannot be
differentiated, so it learns by trying (evolution strategies): each step
packs many circuits twice, with the weights nudged one way and the opposite
way, and moves towards the nudges that gave the smaller volume. It starts
from today's prices, and the order and board of every pack stay fixed.

``run`` can be stopped at any time and started again with the same command.
The output folder holds ``cases.jsonl`` (circuits with order and boards),
``state.npz`` (the training so far), ``price-net.json`` (the best network by
the validation circuits) and ``test.md`` (the result). Needs numpy alone."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from . import core, models, route_costs, single
from .board_model import inputs, space
from .board_net import circuits, data
from .board_net.evaluate import change, interval
from .volume_check import check_volume

Json = dict[str, Any]
QUICK = {"circuits": 40, "test_circuits": 16, "steps": 6, "pairs": 48, "gates": (10, 100), "qubits": (2, 8)}
CHECK_EVERY = 10


def size() -> int:
    features, hidden = core.price_net_shape()
    return hidden * (len(features) + 2) + 1


def first(seed: int) -> np.ndarray:
    """A network that changes no price: random hidden weights, outputs 0."""
    features, hidden = core.price_net_shape()
    w = np.zeros(size())
    w[:hidden * len(features)] = np.random.default_rng(seed).normal(0, 0.5, hidden * len(features))
    return w


# ------------------------------------------------------------- the workers

def case(job: Json, o: Json) -> Json:
    """A circuit with its greedy order, the picker's board for it and two
    more it rates well."""
    d = circuits.diagram(job)
    order = core.greedy_order(d)
    keys = data.safe(d, order, o["period"])
    y = data.predict(data.scorer(o["picker"]), d, keys, o["period"], order)
    rank = sorted(range(len(keys)), key=lambda i: y[i])
    pick = rank[:1] + random.Random(job["name"]).sample(rank[1:40], min(2, len(rank) - 1))
    boards = [inputs.place(d, space.board(d, keys[i], keys[i]["t_factories"], o["period"]), "spread") for i in pick]
    return {"name": job["name"], "round": 0, "spiders": len(d["spiders"]), "diagram": json.dumps(d), "order": order,
            "boards": boards}


@lru_cache(maxsize=1)
def cases(path: str) -> list[Json]:
    return [r for r in data.read(Path(path)) if "error" not in r]


def volume(c: Json, board: int, costs: list[float]) -> int:
    return core.pack(c["diagram"], [c["boards"][board % len(c["boards"])]], [c["order"]], instructions=False,
                     threads=1, route_costs=costs)["schedule"]["volume"]


def nudge(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=size())


def pair(path: str, i: int, board: int, seed: int, w: np.ndarray, base: list[float], sigma: float) -> float:
    """log volume with the weights nudged one way, less the other way."""
    e, c = sigma * nudge(seed), cases(path)[i]
    a, b = (volume(c, board, base + (w + s * e).tolist()) for s in (1, -1))
    return math.log(a / b)


def alone(path: str, i: int, costs: list[float]) -> int:
    return volume(cases(path)[i], 0, costs)


def one(job: Json, o: Json) -> Json:
    """One test circuit: today's prices and the network's, same order and board."""
    c = case(job, o)
    out, secs = {}, {}
    for way, costs in (("today", o["base"]), ("net", route_costs.load(o["model"]))):
        t0 = time.perf_counter()
        sch = core.pack(c["diagram"], c["boards"][:1], [c["order"]], instructions=False, threads=1,
                        route_costs=costs)["schedule"]
        secs[way], out[way] = time.perf_counter() - t0, sch["volume"]
    n = c["spiders"]
    kind = ("structured" if job["kind"] != "random" else
            "small, under 60 spiders" if n < 60 else "medium, 60-249 spiders" if n < 250 else "large, 250+ spiders")
    return {"name": job["name"], "size": kind, "volumes": out, "seconds": secs,
            "findings": [f"{x['rule']}: {x['message']}" for x in check_volume(sch)]}


# ---------------------------------------------------------------- the test

def report(rs: list[Json]) -> tuple[str, bool]:
    ok = [r for r in rs if "error" not in r]
    if not ok:
        return "No circuit packed.\n", False
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    out = ["# Price network test", "",
           f"{len(ok)} circuits it never trained on, each packed once with today's prices and once with the network's, "
           "same order and board. Below zero is smaller.", "", "| | circuits | volume |", "|---|---:|---:|"]
    worse = []
    for s in sorted({r["size"] for r in ok}):
        q = [r for r in ok if r["size"] == s]
        x = change(q, "net", "today")
        worse += [s] * (x > 0)
        out.append(f"| {s} | {len(q)} | {pct(x)} |")
    lo, hi = interval(ok, "net", "today")
    out.append(f"| **all** | {len(ok)} | **{pct(change(ok, 'net', 'today'))}** ({pct(lo)} to {pct(hi)}) |")
    slow = sum(r["seconds"]["net"] for r in ok) / sum(r["seconds"]["today"] for r in ok)
    findings, failed = sum(bool(r["findings"]) for r in ok), len(rs) - len(ok)
    why = [f"{failed} circuits failed"] * bool(failed) + [f"the checker found problems in {findings}"] * bool(findings)
    why += [f"the gain is not certain ({pct(lo)} to {pct(hi)})"] * (hi >= 0) + [f"worse on {s}" for s in worse]
    out += ["", f"Packing takes {slow:.1f} times as long. Volume checker: problems in {findings} circuits. "
            f"Circuits that failed: {failed}.", "",
            "**PASS**: use this network." if not why else "**NOT YET**: " + "; ".join(why) + "."]
    return "\n".join(out) + "\n", not why


def test(out: Path, model: Path, a: argparse.Namespace, base: list[float], picker: str) -> bool:
    o = {"period": a.period, "picker": picker, "base": base, "model": str(model.resolve())}
    jobs = circuits.plan(a.test_circuits, a.seed, True, qubits=a.qubits, gates=a.gates)
    text, ok = report(sorted(data.parallel(one, jobs, o, a.workers, "testing"), key=lambda r: r["name"]))
    (out / "test.md").write_text(text)
    print(text)
    return ok


# ------------------------------------------------------------ the training

def train(out: Path, a: argparse.Namespace, base: list[float]) -> None:
    path = str((out / "cases.jsonl").resolve())
    cs = cases(path)
    val = [i for i, c in enumerate(cs) if circuits.split(c["name"]) == "val"][:150]
    fit = [i for i in range(len(cs)) if i not in set(val)]
    if not fit or not val:
        raise SystemExit("too few circuits to train on")
    f, w = out / "state.npz", first(a.seed)
    s = {"w": w, "mean": w.copy(), "m": np.zeros_like(w), "v": np.zeros_like(w), "step": 0, "best": 0.0}
    if f.exists():
        with np.load(f) as z:
            s = {k: z[k] for k in z.files}
        s["step"], s["best"] = int(s["step"]), float(s["best"])
    if s["step"] >= a.steps:
        return
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"  # the workers': one process per core already
    say = lambda x: print(x, file=sys.stderr, flush=True)  # noqa: E731
    ex = ProcessPoolExecutor(a.workers, mp_context=get_context("spawn"))
    try:
        # Big circuits first, so that no core waits long at the end.
        val.sort(key=lambda i: -cs[i]["spiders"])
        today = [x.result() for x in [ex.submit(alone, path, i, base) for i in val]]
        t0, start, wins = time.time(), s["step"], []
        while s["step"] < a.steps:
            k = s["step"] = s["step"] + 1
            rng = random.Random(f"{a.seed}-{k}")
            jobs = sorted(((rng.choice(fit), rng.randrange(3), rng.getrandbits(60)) for _ in range(a.pairs)),
                          key=lambda j: -cs[j[0]]["spiders"])
            futs = [ex.submit(pair, path, i, b, seed, s["w"], base, a.sigma) for i, b, seed in jobs]
            d = np.clip([x.result() for x in futs], -0.3, 0.3)
            g = sum(x * nudge(j[2]) for x, j in zip(d, jobs)) / (2 * a.sigma * len(jobs))
            s["m"], s["v"] = 0.9 * s["m"] + 0.1 * g, 0.99 * s["v"] + 0.01 * g * g
            # Adam; the step shrinks to a tenth by the end.
            lr = a.lr * (1 - 0.9 * k / a.steps)
            s["w"] = s["w"] - lr * (s["m"] / (1 - 0.9 ** k)) / (np.sqrt(s["v"] / (1 - 0.99 ** k)) + 1e-8)
            s["mean"] = 0.9 * s["mean"] + 0.1 * s["w"]
            if k % CHECK_EVERY and k != a.steps:
                continue
            got = [x.result() for x in [ex.submit(alone, path, i, base + s["mean"].tolist()) for i in val]]
            x = sum(math.log(p / q) for p, q in zip(got, today)) / len(val)
            if x < s["best"] or not (out / "price-net.json").exists():
                s["best"] = min(x, s["best"])
                route_costs.save_net(out / "price-net.json", base, s["mean"].tolist(),
                                     {"step": k, "validation": x, "circuits": len(fit)})
            tmp = out / "state.tmp.npz"
            np.savez(tmp, **s)
            tmp.replace(f)
            left = (time.time() - t0) / (k - start) * (a.steps - k)
            say(f"  step {k}/{a.steps}: volume {100 * (math.exp(x) - 1):+.2f}% on {len(val)} validation circuits "
                f"(best {100 * (math.exp(s['best']) - 1):+.2f}%), about {left / 60:.0f} min left")
    finally:
        ex.shutdown(cancel_futures=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-price-net", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    run, tst = sub.add_parser("run", help="circuits, training and test"), sub.add_parser("test", help="the test alone")
    tst.add_argument("model", type=Path, help="the network (.json)")
    for p in (run, tst):
        p.add_argument("-o", "--out", type=Path, required=p is run, help="output folder")
        p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="packing processes (default: cores)")
        p.add_argument("--test-circuits", type=int, default=300)
        p.add_argument("--qubits", type=circuits_range, default=(2, 24), help="default 2-24")
        p.add_argument("--gates", type=circuits_range, default=(10, 500), help="random circuits' gates (default 10-500)")
        p.add_argument("--period", type=int, default=10, help="T factory period (default 10)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--picker", help="the board picker (default: the repository's)")
    run.add_argument("--quick", action="store_true", help="a tiny run, to see that everything works")
    run.add_argument("--circuits", type=int, default=1000, help="training and validation circuits (default 1000)")
    run.add_argument("--steps", type=int, default=300, help="training steps (default 300)")
    run.add_argument("--pairs", type=int, default=256, help="pairs of packs per step (default 256)")
    run.add_argument("--sigma", type=float, default=0.1, help="how far weights are nudged (default 0.1)")
    run.add_argument("--lr", type=float, default=0.02)
    a = ap.parse_args(argv)
    picker = models.default(models.BOARD, a.picker)
    if not picker:
        raise SystemExit("no board picker file: give one with --picker")
    base = route_costs.load(models.default(models.ROUTE))[:len(core.route_features())]
    if a.what == "test":
        out = a.out or a.model.resolve().parent
        out.mkdir(parents=True, exist_ok=True)
        return 0 if test(out, a.model, a, base, picker) else 1
    if a.quick:
        for k, v in QUICK.items():
            setattr(a, k, v)
    a.out.mkdir(parents=True, exist_ok=True)
    # Carrying on with other settings would mix two runs.
    config = json.loads(json.dumps({**{k: v for k, v in vars(a).items()
                                       if k not in ("what", "out", "workers", "test_circuits")}, "picker": picker, "base": base}))
    f = a.out / "config.json"
    if f.exists():
        old = json.loads(f.read_text())
        if diff := [k for k in config if old.get(k) != config[k]]:
            raise SystemExit(f"{a.out} holds a run with other settings ({', '.join(diff)}): use another folder")
    f.write_text(json.dumps(config, indent=1))
    print(f"Choosing orders and boards for {a.circuits} circuits", file=sys.stderr, flush=True)
    data.extend(a.out / "cases.jsonl", case, circuits.plan(a.circuits, a.seed, False, qubits=a.qubits, gates=a.gates),
                {"period": a.period, "picker": picker}, a.workers, "choosing")
    cases.cache_clear()
    train(a.out, a, base)
    model = a.out / "price-net.json"
    print(f"Testing on {a.test_circuits} new circuits", file=sys.stderr, flush=True)
    if test(a.out, model, a, base, picker):
        print(f"To use it: cp {model} {models.FOLDER / 'route'}/", file=sys.stderr)
    return 0


def circuits_range(text: str) -> tuple[int, int]:
    from .board_net.run import _range
    return _range(text)


if __name__ == "__main__":
    sys.exit(main())
