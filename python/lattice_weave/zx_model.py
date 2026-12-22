"""``weave-zx-model``: train and test the judge that picks a circuit's ZX
diagram (``zx_versions``).

    weave-zx-model run -o runs/zx              # everything
    weave-zx-model run -o runs/try-zx --quick  # a quick look

It packs every version of each circuit with today's board picker, then fits
the judge to which one came out smallest. The test uses circuits it never
saw. Stop it at any time and give the same command to carry on. Needs numpy
alone."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import frontend, models, single, zx_versions
from .board_net import circuits, data
from .board_net.evaluate import change, interval
from .volume_check import check_volume

Json = dict[str, Any]


def circuit(job: Json) -> Any:
    if job["kind"] == "random":
        return frontend.random_clifford_t(job["qubits"], job["gates"], job["seed"])
    return circuits.structured(job["kind"], job["qubits"], job["seed"])


def one(job: Json, o: Json) -> Json:
    """Every version of a circuit, packed."""
    c, scorer = circuit(job), data.scorer(o["picker"])
    vs = zx_versions.versions(c)
    if c.qubits <= 6 and not all(frontend.matches_circuit(d, c) for _, d in vs):
        raise AssertionError("a version is not the circuit")
    packs = [single.compile_safe(d, scorer, o["period"], instructions=False)["schedule"] for _, d in vs]
    old = frontend.circuit_to_diagram(c, "clifford")
    return {"name": job["name"], "round": 0, "names": [n for n, _ in vs], "spiders": len(vs[0][1]["spiders"]),
            "size": [len(d["spiders"]) + len(d["wires"]) for _, d in vs],
            "x": zx_versions.table([d for _, d in vs]).tolist(), "volume": [s["volume"] for s in packs],
            "clifford": single.compile_safe(old, scorer, o["period"], instructions=False)["schedule"]["volume"],
            "findings": sum(bool(check_volume(s)) for s in packs)}


def fit(rs: list[Json], ridge: float) -> np.ndarray:
    """Least squares on the versions' log volumes against their circuit's
    mean; every circuit weighs the same."""
    xs, ys = [], []
    for r in rs:
        x, y = np.array(r["x"]), np.log(r["volume"])
        s = 1 / math.sqrt(len(y))
        xs.append((x - x.mean(0)) * s)
        ys.append((y - y.mean()) * s)
    x, y = np.vstack(xs), np.concatenate(ys)
    scale = x.std(0) + 1e-9
    x = x / scale
    return np.linalg.solve(x.T @ x + ridge * len(rs) * np.eye(x.shape[1]), x.T @ y) / scale


def loss(rs: list[Json], w: np.ndarray) -> float:
    """How far above the best version the judge's pick is (mean log)."""
    return float(np.mean([math.log(r["volume"][int(np.argmin(np.array(r["x"]) @ w))] / min(r["volume"])) for r in rs]))


def report(rs: list[Json], w: np.ndarray) -> tuple[str, bool]:
    for r in rs:
        v = r["volume"]
        r["volumes"] = {"judge": v[int(np.argmin(np.array(r["x"]) @ w))], "fewest": v[int(np.argmin(r["size"]))],
                        "fusion": v[0], "clifford": r["clifford"], "best": min(v)}
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    ways = (("clifford", "all Clifford removed (PyZX)"), ("fewest", "fewest spiders and wires"), ("judge", "the judge"),
            ("best", "the best version (perfect judge)"))
    sizes = (("under 60 spiders", 0, 60), ("60-249", 60, 250), ("250+", 250, 10**9))
    groups = [(n, q) for n, lo, hi in sizes if (q := [r for r in rs if lo <= r["spiders"] < hi])] + [("**all**", rs)]
    out = ["# ZX judge test", "", f"{len(rs)} circuits it never trained on, volume against plain fusion. "
           "Below zero is smaller.", "", "| | " + " | ".join(f"{n} ({len(q)})" for n, q in groups) + " |",
           "|---|" + "---:|" * len(groups)]
    for k, text in ways:
        out.append(f"| {text} | " + " | ".join(pct(change(q, k, "fusion")) for _, q in groups) + " |")
    lo, hi = interval(rs, "judge", "fewest")
    findings = sum(r["findings"] for r in rs)
    ok = not findings and hi < 0
    out += ["", f"The judge against fewest spiders and wires: {pct(change(rs, 'judge', 'fewest'))} ({pct(lo)} to {pct(hi)}). "
            f"Packs with problems: {findings}.", "", "**PASS**: use this judge." if ok else "**NOT YET**."]
    return "\n".join(out) + "\n", ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-zx-model", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    run = ap.add_subparsers(dest="what", required=True).add_parser("run", help="circuits, fit and test")
    run.add_argument("-o", "--out", type=Path, required=True, help="output folder")
    run.add_argument("--quick", action="store_true", help="a small run")
    run.add_argument("--circuits", type=int, default=1500)
    run.add_argument("--test-circuits", type=int, default=300)
    run.add_argument("--qubits", type=data_range, default=(2, 24))
    run.add_argument("--gates", type=data_range, default=(10, 600))
    run.add_argument("--period", type=int, default=10)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--picker", help="the board picker (default: the repository's)")
    run.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    if a.quick:
        a.circuits, a.test_circuits, a.gates, a.qubits = 24, 12, (10, 100), (2, 8)
    picker = models.default(models.BOARD, a.picker)
    if not picker:
        raise SystemExit("no board picker file: give one with --picker")
    a.out.mkdir(parents=True, exist_ok=True)
    config = {"qubits": list(a.qubits), "gates": list(a.gates), "period": a.period, "seed": a.seed, "picker": picker}
    f = a.out / "config.json"
    if f.exists() and json.loads(f.read_text()) != config:
        raise SystemExit(f"{a.out} holds a run with other settings: use another folder")
    f.write_text(json.dumps(config))
    rs = {}
    for test, count in ((False, a.circuits), (True, a.test_circuits)):
        path = a.out / ("test.jsonl" if test else "train.jsonl")
        jobs = circuits.plan(count, a.seed, test, qubits=a.qubits, gates=a.gates)
        data.extend(path, one, jobs, {"picker": picker, "period": a.period}, a.workers, "testing" if test else "packing")
        rs[test] = [r for r in data.read(path) if "error" not in r and len(r["volume"]) > 1]
    val = [r for r in rs[False] if circuits.split(r["name"]) == "val"]
    train = [r for r in rs[False] if circuits.split(r["name"]) != "val"]
    if not val or not train or not rs[True]:
        raise SystemExit("too few circuits")
    ridge = min((10.0 ** e for e in range(-5, 1)), key=lambda x: loss(val, fit(train, x)))
    w = fit(rs[False], ridge)
    model = a.out / "judge.json"
    model.write_text(json.dumps({"kind": "zx-judge", "features": zx_versions.FEATURES, "weights": w.tolist(),
                                 "meta": {"circuits": len(rs[False]), "ridge": ridge}}) + "\n")
    text, ok = report(rs[True], w)
    (a.out / "test.md").write_text(text)
    print(text)
    if ok:
        print(f"To use it: mkdir -p {models.FOLDER / 'zx'} && cp {model} {models.FOLDER / 'zx'}/", file=sys.stderr)
    return 0


def data_range(text: str) -> tuple[int, int]:
    from .board_net.run import _range
    return _range(text)


if __name__ == "__main__":
    sys.exit(main())
