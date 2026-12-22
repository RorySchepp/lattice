"""The test: circuits never trained on, one pack each way.

    today             the learned order, today's picker
    greedy + picker   the greedy order, today's picker
    greedy + net      the greedy order, the network's board
    net               the network's order and board

The network passes when its pairs beat greedy with today's picker overall
(the whole 95% interval below zero) and on average in no size of circuit do
worse. Every pack of its pairs is also checked by the separate volume
checker."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from .. import single
from ..volume_check import check_volume
from . import circuits, data

Json = dict[str, Any]


def one(job: Json, o: Json) -> Json:
    d, period = circuits.diagram(job), o["period"]
    text, out = json.dumps(d), {}
    net = data.scorer(o["model"])
    orders = single.greedy_orders(d)

    def pack(way: str, order: list[int], k: Json) -> Json:
        sch = data.pack(d, text, k, order, period)
        out[way] = sch["volume"]
        return sch

    if o["first"]:
        for kind in ["learned"] * bool(o["order_model"]) + ["greedy"]:
            order = orders[0] if kind == "greedy" else data.order_model(o["order_model"]).order(d)
            need = single.need_slots(d, order)[1]
            pack("today" if kind == "learned" else "greedy + picker", order,
                 single._pick(d, data.scorer(o["first"]), need, period, order)[0])
    pack("greedy + net", orders[0], single.score_pairs(d, net, orders[:1], period)[0][2])
    _, i, k = single.choose_pair(d, net, orders, period)
    findings = [f"{x['rule']}: {x['message']}" for x in check_volume(pack("net", orders[i], k))]
    n = len(d["spiders"])
    size = ("structured" if job["kind"] != "random" else
            "small, under 60 spiders" if n < 60 else "medium, 60-249 spiders" if n < 250 else "large, 250+ spiders")
    return {"name": job["name"], "round": 0, "size": size, "spiders": n, "volumes": out, "other_order": i > 0,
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
    pairs = [("net", b) for b in ("greedy + picker", "greedy + net", "today") if b in ways]
    if "greedy + picker" not in ways:
        return "Nothing to compare the network with (no other picker given).\n", False
    sizes = sorted({r["size"] for r in ok})
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    out = ["# Board network test", "", f"{len(ok)} circuits it never trained on, one pack each way. "
           "Below zero is smaller. (Today: the learned order and today's picker.) The network took another order "
           f"than greedy on {sum(r['other_order'] for r in ok)}.", "",
           "| | circuits | " + " | ".join(f"{a} against {b}" for a, b in pairs) + " |",
           "|---|---:|" + "---:|" * len(pairs)]
    for s in sizes:
        q = [r for r in ok if r["size"] == s]
        out.append(f"| {s} | {len(q)} | " + " | ".join(pct(change(q, a, b)) for a, b in pairs) + " |")
    ci = [interval(ok, a, b) for a, b in pairs]
    out.append(f"| **all** | {len(ok)} | " + " | ".join(
        f"**{pct(change(ok, a, b))}** ({pct(lo)} to {pct(hi)})" for (a, b), (lo, hi) in zip(pairs, ci)) + " |")
    a, b = pairs[0]
    worse = [s for s in sizes if change([r for r in ok if r["size"] == s], a, b) > 0]
    findings, failed = sum(bool(r["findings"]) for r in ok), len(rs) - len(ok)
    why = [f"{failed} circuits failed"] * bool(failed) + [f"the checker found problems in {findings}"] * bool(findings)
    why += [f"the gain is not certain ({pct(ci[0][0])} to {pct(ci[0][1])})"] * (ci[0][1] >= 0)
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
