"""M5: broken schedules for testing the checker.

Each mutation takes a correct schedule and breaks one thing in it; it returns
None if the schedule has nothing it can break that way. ``expect`` lists the
rules a checker may report for it (at least one must appear).
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Callable

Schedule = dict[str, Any]


@dataclass
class Mutation:
    name: str
    expect: set[str]
    what: str
    apply: Callable[[Schedule, random.Random], Schedule | None]


def _w(s: Schedule) -> int:
    return s["board"]["width"]


def _tiles(s: Schedule) -> str:
    return "".join(s["board"]["tiles"])


def _idx(s: Schedule, p) -> int:
    return p[1] * _w(s) + p[0]


def _pick(rng: random.Random, xs: list):
    return rng.choice(xs) if xs else None


def _close_step(s: Schedule) -> dict[int, int]:
    return {c["spider"]: c["step"] for c in s["closes"]}


def _consumed(s: Schedule) -> set[int]:
    return {c["patch"] for m in s["merges"] for c in m["contacts"] if c["effect"] == "consume"}


def region_not_lane(s, rng):
    slots = [i for i, c in enumerate(_tiles(s)) if c == "S"]
    m = _pick(rng, [m for m in s["merges"] if m["region"]])
    if m is None:
        return None
    m["region"][0] = rng.choice(slots)
    return s


def region_disconnected(s, rng):
    m = _pick(rng, [m for m in s["merges"] if m["region"]])
    if m is None:
        return None
    w = _w(s)
    near = set()
    for t in m["region"]:
        near |= {t, t - 1, t + 1, t - w, t + w}
    used = {t for x in s["merges"] if x["step"] == m["step"] for t in x["region"]}
    far = [i for i, c in enumerate(_tiles(s)) if c == "." and i not in near and i not in used]
    if not far:
        return None
    m["region"].append(rng.choice(far))
    return s


def region_empty(s, rng):
    m = _pick(rng, s["merges"])
    if m is None:
        return None
    m["region"] = []
    return s


def wrong_edge(s, rng):
    m = _pick(rng, [m for m in s["merges"] if m["kind"] == "split"])
    if m is None:
        return None
    for c in m["contacts"]:
        if c["effect"] == "touch":
            c["edge"] = "rough" if c["edge"] == "smooth" else "smooth"
    return s


def t_without_stock(s, rng):
    if not any(m.get("t_port") is not None for m in s["merges"]):
        return None
    for t in s["board"]["t_ports"]:
        t["initial_stock"] = 0
        t["rate"] = 10_000
    return s


def t_port_outside(s, rng):
    m = _pick(rng, [m for m in s["merges"] if m.get("t_port") is not None])
    if m is None:
        return None
    port = _idx(s, s["board"]["t_ports"][m["t_port"]]["pos"])
    m["region"] = [t for t in m["region"] if t != port]
    return s


def create_on_occupied(s, rng):
    # Put a copy where another patch rests during the copy's life.
    P = s["patches"]
    copies = [p for p in P if p["kind"] == "copy"]
    rng.shuffle(copies)
    for c in copies:
        end = c.get("removed") or s["steps"]
        for p in P:
            if p["id"] != c["id"] and p["created"] < c["created"] and (p.get("removed") or s["steps"] + 1) > end and p["kind"] != "output":
                c["tile"] = list(p["tile"])
                return s
    return None


def shared_tile(s, rng):
    by_step: dict[int, list] = {}
    for m in s["merges"]:
        by_step.setdefault(m["step"], []).append(m)
    pairs = [ms for ms in by_step.values() if len(ms) >= 2 and ms[0]["region"] and ms[1]["region"]]
    ms = _pick(rng, pairs)
    if ms is None:
        return None
    ms[1]["region"].append(ms[0]["region"][0])
    return s


def duplicate_merge(s, rng):
    i = _pick(rng, [i for i, m in enumerate(s["merges"]) if m["kind"] == "piece" and m["realises"]])
    if i is None:
        return None
    s["merges"].insert(i + 1, copy.deepcopy(s["merges"][i]))
    return s


def s_twice(s, rng):
    # Two S states from one source in one step.
    by_step: dict[int, list] = {}
    for m in s["merges"]:
        by_step.setdefault(m["step"], []).append(m)
    for ms in by_step.values():
        with_s = [m for m in ms if m.get("s_source") is not None]
        others = [m for m in ms if m.get("s_source") is None and m["kind"] == "piece"]
        if with_s and others:
            o = rng.choice(others)
            o["s_source"] = with_s[0]["s_source"]
            o["region"].append(_idx(s, s["board"]["s_sources"][o["s_source"]]["pos"]))
            return s
    return None


def on_output_tile(s, rng):
    outs = [p for p in s["board"]["outputs"]]
    c = _pick(rng, [p for p in s["patches"] if p["kind"] in ("copy", "holder")])
    if c is None or not outs:
        return None
    c["tile"] = list(rng.choice(outs))
    return s


def drop_fix(s, rng):
    fixes = [i for i, m in enumerate(s["merges"]) if m["kind"] == "fix"]
    i = _pick(rng, fixes)
    if i is None:
        return None
    del s["merges"][i]
    return s


def touch_locked(s, rng):
    # Move a fix merge's spider's holder touch into another merge of the fix step:
    # simplest, make the fix step's next merge also touch the locked holder.
    for i, m in enumerate(s["merges"]):
        if m["kind"] != "fix":
            continue
        h = m["contacts"][0]
        later = [x for x in s["merges"][i + 1:] if x["step"] == m["step"] and x["kind"] != "fix"]
        if later:
            later[0]["contacts"].append(copy.deepcopy(h))
            return s
    return None


def r10_corr(s, rng):
    d = s["diagram"]
    cs = _close_step(s)
    ts = [(m["owner"], m["step"]) for m in s["merges"] if m.get("t_port") is not None]
    rng.shuffle(ts)
    for t, step in ts:
        late = [v for v, c in cs.items() if c >= step and v != t]
        if late:
            v = rng.choice(late)
            if t not in d["corr"][v]:
                d["corr"][v].append(t)
                return s
    return None


def r13_order(s, rng):
    d = s["diagram"]
    outs = {e["spider"] for e in d["outputs"]}
    cs = _close_step(s)
    vs = [v for v in cs if v not in outs]
    rng.shuffle(vs)
    for v in vs:
        late = [u for u, c in cs.items() if c >= cs[v] and u != v]
        if late:
            u = rng.choice(late)
            if v not in d["odd_corr"][u]:
                d["odd_corr"][u].append(v)
                return s
    return None


def missing_s(s, rng):
    m = _pick(rng, [m for m in s["merges"] if m["kind"] == "piece" and m.get("s_source") is not None])
    if m is None:
        return None
    m["s_source"] = None
    return s


def extra_t(s, rng):
    k = {sp["id"]: sp["k"] for sp in s["diagram"]["spiders"]}
    m = _pick(rng, [m for m in s["merges"] if m["kind"] == "piece" and k[m["owner"]] % 2 == 0 and m.get("t_port") is None])
    if m is None or not s["board"]["t_ports"]:
        return None
    m["t_port"] = 0
    m["region"].append(_idx(s, s["board"]["t_ports"][0]["pos"]))
    return s


def close_early(s, rng):
    # Close a holder before a merge that still touches it.
    consumed = _consumed(s)
    P = s["patches"]
    last_touch: dict[int, int] = {}
    for m in s["merges"]:
        for c in m["contacts"]:
            last_touch[c["patch"]] = m["step"]
    cands = [
        c for c in s["closes"]
        if c.get("patch") is not None and c["patch"] not in consumed
        and last_touch.get(c["patch"], 0) > P[c["patch"]]["created"]
    ]
    c = _pick(rng, cands)
    if c is None:
        return None
    new = rng.randint(P[c["patch"]]["created"], last_touch[c["patch"]] - 1)
    c["step"] = new
    P[c["patch"]]["removed"] = new
    return s


def wrong_hadamard(s, rng):
    used = {r["wire"] for m in s["merges"] for r in m["realises"] if "wire" in r}
    w = _pick(rng, sorted(used))
    if w is None:
        return None
    wire = s["diagram"]["wires"][w]
    wire["hadamard"] = not wire["hadamard"]
    return s


def realise_lie(s, rng):
    nw = len(s["diagram"]["wires"])
    m = _pick(rng, [m for m in s["merges"] if any("wire" in r for r in m["realises"])])
    if m is None or nw < 2:
        return None
    for r in m["realises"]:
        if "wire" in r:
            r["wire"] = (r["wire"] + 1) % nw
            break
    return s


def drop_last_merge(s, rng):
    if not s["merges"]:
        return None
    s["merges"].pop()
    return s


def wrong_volume(s, rng):
    s["volume"] += 1
    return s


def wrong_correction_set(s, rng):
    # A gflow that still satisfies R10 and R13 but corrects the wrong spider:
    # drop an output spider from corr(v). Only the sampling can see it.
    d = s["diagram"]
    outs = {e["spider"] for e in d["outputs"]}
    k = {sp["id"]: sp["k"] for sp in d["spiders"]}
    cands = [(v, w) for v, cs in enumerate(d["corr"]) for w in cs if w in outs and k[w] % 2 == 0]
    vw = _pick(rng, cands)
    if vw is None:
        return None
    v, w = vw
    d["corr"][v].remove(w)
    return s


MUTATIONS: list[Mutation] = [
    Mutation("region-not-lane", {"R1"}, "a region tile that is a slot", region_not_lane),
    Mutation("region-disconnected", {"R1"}, "a region in two parts", region_disconnected),
    Mutation("region-empty", {"R1"}, "a merge with no region", region_empty),
    Mutation("wrong-edge", {"R2", "R7"}, "a split touching its holder on the rough edge", wrong_edge),
    Mutation("t-without-stock", {"R3"}, "T states from a factory with none in stock", t_without_stock),
    Mutation("t-port-outside", {"R3"}, "a T piece whose region misses its port", t_port_outside),
    Mutation("create-on-occupied", {"R4"}, "a copy created on a slot in use", create_on_occupied),
    Mutation("shared-tile", {"R5"}, "two merges of a step sharing a lane tile", shared_tile),
    Mutation("duplicate-merge", {"R5", "R7"}, "a piece done twice in one step", duplicate_merge),
    Mutation("s-twice", {"R6"}, "one S source giving two states in a step", s_twice),
    Mutation("on-output-tile", {"R8"}, "a holder or copy on a reserved output tile", on_output_tile),
    Mutation("drop-fix", {"R9"}, "a T piece without its fix merge", drop_fix),
    Mutation("touch-locked", {"R9", "R5"}, "a merge touching a holder locked for its fix", touch_locked),
    Mutation("r10-corr", {"R10"}, "a T piece before a spider correcting it has closed", r10_corr),
    Mutation("r13-order", {"R13"}, "a spider closing before one whose corrections reach it", r13_order),
    Mutation("missing-s", {"R11"}, "an S spider without its S state", missing_s),
    Mutation("extra-t", {"R11"}, "a T state for a spider with even phase", extra_t),
    Mutation("close-early", {"R4", "R7", "R11", "R13", "R9"}, "a holder closed before a merge still touches it", close_early),
    Mutation("wrong-hadamard", {"R2", "Rebuild"}, "a wire touched on the edge its Hadamard does not allow", wrong_hadamard),
    Mutation("realise-lie", {"R7"}, "a piece claiming the wrong wire", realise_lie),
    Mutation("drop-last-merge", {"Complete", "R9", "Format", "Rebuild"}, "the last merge missing", drop_last_merge),
    Mutation("wrong-volume", {"Format"}, "a volume that is not W*H*N", wrong_volume),
    Mutation("wrong-correction-set", {"Sampling"}, "a correction set that misses an output spider", wrong_correction_set),
]


def mutate(s: Schedule, m: Mutation, seed: int = 0) -> Schedule | None:
    return m.apply(copy.deepcopy(s), random.Random(seed))


def main(argv: list[str] | None = None) -> int:
    """Write one viewer page per mutation of a schedule, with the checker's
    findings, so each can be opened at its fault."""
    import argparse
    import json
    from pathlib import Path

    from .checker import check, viz_page

    ap = argparse.ArgumentParser(prog="python -m lattice.mutate", description=main.__doc__)
    ap.add_argument("schedule")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    s = json.loads(Path(a.schedule).read_text())
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    missed = 0
    for m in MUTATIONS:
        bad = mutate(s, m, a.seed)
        if bad is None:
            print(f"{m.name}: not applicable")
            continue
        f = check(bad, samples=8)
        hit = {x["rule"] for x in f} & m.expect
        missed += not hit
        (out / f"mutation-{m.name}.html").write_text(viz_page([(f"mutation: {m.what}", bad, f)]))
        print(f"{m.name}: {'caught' if hit else 'MISSED'} ({', '.join(sorted({x['rule'] for x in f}))})")
    return 1 if missed else 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
