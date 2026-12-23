"""The test: circuits never trained on, in the greedy order, one pack each way.

    picker  today's picker's board
    net     the network's board

The network passes when its boards beat today's picker's overall (the whole
95% interval below zero) and on average in no size of circuit do worse.
Every pack of its boards is also checked by the separate volume checker."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from .. import core
from ..volume_check import check_volume
from . import circuits, data

Json = dict[str, Any]


def one(job: Json, o: Json) -> Json:
    d, period = circuits.diagram(job), o["period"]
    text, out = json.dumps(d), {}
    order = core.greedy_order(d)
    keys = data.safe(d, order, period, o["free_t"])
    for way, model in (("picker", o["first"]), ("net", o["model"])):
        if model:
            y = data.predict(data.scorer(model), d, keys, order, o)
            key = keys[min(range(len(keys)), key=lambda i: (y[i], keys[i]["width"] * keys[i]["height"], i))]
            sch = data.pack(d, text, key, order, period)
            out[way] = data.tiles(key, o["free_t"]) * sch["steps"]
    findings = [f"{x['rule']}: {x['message']}" for x in check_volume(sch)]
    n = len(d["spiders"])
    size = ("structured" if job["kind"] != "random" else
            "small, under 60 spiders" if n < 60 else "medium, 60-249 spiders" if n < 250 else "large, 250+ spiders")
    return {"name": job["name"], "round": 0, "size": size, "spiders": n, "volumes": out,
            "findings": findings}


def change(rs: list[Json], a: str, b: str) -> float:
    """The mean change in volume from way ``b`` to way ``a``."""
    return math.exp(sum(math.log(r["volumes"][a] / r["volumes"][b]) for r in rs) / len(rs)) - 1


def interval(rs: list[Json], a: str, b: str) -> tuple[float, float]:
    """A 95% bootstrap interval of ``change``."""
    rng = random.Random(0)
    xs = sorted(change(rng.choices(rs, k=len(rs)), a, b) for _ in range(1000))
    return xs[25], xs[974]


def report(rs: list[Json], o: Json) -> tuple[str, bool]:
    ok = [r for r in rs if "error" not in r]
    ways = list(ok[0]["volumes"]) if ok else []
    if "picker" not in ways:
        return "Nothing to compare the network with (no other picker given).\n", False
    a, b = "net", "picker"
    sizes = sorted({r["size"] for r in ok})
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    out = ["# Board network test", "", f"{len(ok)} circuits it never trained on, one pack each way. "
           f"Below zero is smaller. Today's picker: {Path(o['first']).name}.", "",
           "| | circuits | network against today's picker |", "|---|---:|---:|"]
    for s in sizes:
        q = [r for r in ok if r["size"] == s]
        out.append(f"| {s} | {len(q)} | {pct(change(q, a, b))} |")
    lo, hi = interval(ok, a, b)
    out.append(f"| **all** | {len(ok)} | **{pct(change(ok, a, b))}** ({pct(lo)} to {pct(hi)}) |")
    worse = [s for s in sizes if change([r for r in ok if r["size"] == s], a, b) > 0]
    findings, failed = sum(bool(r["findings"]) for r in ok), len(rs) - len(ok)
    why = [f"{failed} circuits failed"] * bool(failed) + [f"the checker found problems in {findings}"] * bool(findings)
    why += [f"the gain is not certain ({pct(lo)} to {pct(hi)})"] * (hi >= 0)
    why += [f"worse on {s}" for s in worse]
    out += ["", f"Volume checker: problems in {findings} circuits. Circuits that failed: {failed}.", "",
            "**PASS**: use this network." if not why else "**NOT YET**: " + "; ".join(why) + "."]
    return "\n".join(out) + "\n", not why


def evaluate(out: Path, o: Json, count: int, seed: int, workers: int, plan: Json) -> bool:
    jobs = circuits.plan(count, seed, True, **plan)
    rs = sorted(data.parallel(one, jobs, o, workers, "testing"), key=lambda r: r["name"])
    text, ok = report(rs, o)
    (out / "test.json").write_text(json.dumps(rs, indent=1))
    (out / "test.md").write_text(text)
    print(text)
    return ok
