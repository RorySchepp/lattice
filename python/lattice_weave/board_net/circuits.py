"""The circuits: random Clifford+T ones of every size, and some with the
structure of real programs. A circuit's name fixes it, and a hash of the
name says whether it trains, validates or tests, so no test circuit is
ever trained on."""

from __future__ import annotations

import math
import random
import zlib
from typing import Any

Json = dict[str, Any]
STRUCTURED = ("adder", "toffoli", "hidden-shift", "qaoa", "ghz", "hub")
LEVELS = ("partial-clifford", "partial-clifford", "fusion", "clifford")
"""The ZX simplifications drawn from: half the circuits get the default."""


def split(name: str) -> str:
    h = zlib.crc32(name.encode()) % 100
    return "test" if h < 10 else "val" if h < 20 else "train"


def plan(count: int, seed: int, test: bool, qubits: tuple[int, int] = (2, 32), gates: tuple[int, int] = (10, 1200),
         structured: float = 0.2) -> list[Json]:
    """``count`` jobs, all test circuits or none. A longer plan starts with
    the shorter one."""
    rng = random.Random(f"{seed}/{test}")
    between = lambda lo, hi: round(math.exp(rng.uniform(math.log(lo), math.log(hi))))  # noqa: E731
    out: list[Json] = []
    seen = set()
    tries = 0
    while len(out) < count:
        tries += 1
        if tries > 1000 * count:
            raise ValueError("too few different circuits in these ranges")
        q, level = between(*qubits), rng.choice(LEVELS)
        if rng.random() < structured:
            kind = rng.choice(STRUCTURED)
            q = max(4, q)
            s = rng.randrange(1000) if kind in ("hidden-shift", "qaoa", "hub") else 0
            job = {"name": f"{kind}-q{q}-{level}-s{s}", "kind": kind, "qubits": q, "level": level, "seed": s}
        else:
            g, s = between(*gates), rng.randrange(2**31)
            job = {"name": f"rand-q{q}-g{g}-{level}-s{s}", "kind": "random", "qubits": q, "gates": g,
                   "level": level, "seed": s}
        if job["name"] in seen or (split(job["name"]) == "test") != test:
            continue
        seen.add(job["name"])
        out.append(job)
    return out


def structured(kind: str, q: int, seed: int) -> Any:
    import pyzx as zx

    c, rng = zx.Circuit(q), random.Random(seed)
    if kind == "adder":  # ripple carry: carry 0, then a and b in turn, carry out last
        n = (q - 2) // 2
        a, b = [2 * i + 2 for i in range(n)], [2 * i + 1 for i in range(n)]
        cs = [0] + a[:-1]
        for x, y, z in zip(cs, b, a):
            c.add_gate("CNOT", z, y)
            c.add_gate("CNOT", z, x)
            c.add_gate("TOF", x, y, z)
        c.add_gate("CNOT", a[-1], 2 * n + 1)
        for x, y, z in reversed(list(zip(cs, b, a))):
            c.add_gate("TOF", x, y, z)
            c.add_gate("CNOT", z, x)
            c.add_gate("CNOT", x, y)
    elif kind == "toffoli":  # a many-controlled NOT as a ladder there and back
        ladder = [(i, i + 1, i + 2) for i in range(0, q - 2, 2)]
        for t in ladder + ladder[-2::-1]:
            c.add_gate("TOF", *t)
    elif kind == "hidden-shift":
        half = q // 2
        shift = [rng.random() < 0.5 for _ in range(q)]
        flip = lambda: [c.add_gate("NOT", i) for i in range(q) if shift[i]]  # noqa: E731
        mix = [rng.sample(range(half), 3) for _ in range(max(1, half // 3))] if half >= 3 else []
        for part in range(3):
            for i in range(q):
                c.add_gate("HAD", i)
            if part == 2:
                break
            if part == 0:
                flip()
            for i in range(half):
                c.add_gate("CZ", i, half + i)
            for t in mix:
                c.add_gate("CCZ", *(x + half * part for x in t))
            if part == 0:
                flip()
    elif kind == "qaoa":  # layers of phases on random pairs, then mixers
        for i in range(q):
            c.add_gate("HAD", i)
        for _ in range(rng.randint(1, 3)):
            for i in range(q):
                j = rng.choice([x for x in range(q) if x != i])
                c.add_gate("CNOT", i, j)
                c.add_gate("T", j)
                c.add_gate("CNOT", i, j)
            for i in range(q):
                c.add_gate("HAD", i)
                c.add_gate("T", i)
                c.add_gate("HAD", i)
    elif kind == "ghz":
        c.add_gate("HAD", 0)
        for i in range(q - 1):
            c.add_gate("CNOT", i, i + 1)
    elif kind == "hub":  # Bernstein-Vazirani: one qubit reads a secret of the others
        ones = rng.sample(range(q - 1), rng.randint(max(2, q // 2), q - 1))
        if rng.random() < 0.5:
            c.add_gate("NOT", q - 1)
        for i in range(q):
            c.add_gate("HAD", i)
        for i in sorted(ones):
            c.add_gate("CNOT", i, q - 1)
        for i in range(q - 1):
            c.add_gate("HAD", i)
    else:
        raise ValueError(kind)
    return c.to_basic_gates()


def diagram(job: Json) -> Json:
    from .. import frontend

    if job["kind"] == "random":
        c = frontend.random_clifford_t(job["qubits"], job["gates"], job["seed"])
    else:
        c = structured(job["kind"], job["qubits"], job["seed"])
    return frontend.circuit_to_diagram(c, job["level"], name=job["name"])
