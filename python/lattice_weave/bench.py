"""``weave bench``: compile a fixed set of diagrams, check every schedule,
and report volume, board and time per diagram.

Sets: ``fixtures`` (the test fixtures, 2--6 qubits, and the 20-qubit
bench20 pair), ``scale`` (bench/diagrams: random Clifford+T circuits of
8--32 qubits) or ``all``.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .cli import check_schedule, compile_file

ROOT = Path(__file__).resolve().parents[2]
SETS = {"fixtures": ROOT / "crates/lattice-weave/tests/fixtures/diagrams", "scale": ROOT / "bench/diagrams"}


def diagrams(which: str, only: str | None = None) -> list[Path]:
    dirs = list(SETS.values()) if which == "all" else [SETS[which]]
    out = [p for d in dirs for p in sorted(d.glob("*.json"))]
    return [p for p in out if not only or only in p.stem]


def run_one(path: Path, a) -> dict:
    text = path.read_text()
    t0 = time.time()
    r = compile_file(text, a)
    secs = time.time() - t0
    sch, b = r["schedule"], r["board"]
    out = {"diagram": path.stem, "spiders": len(json.loads(text)["spiders"]), "steps": sch["steps"],
           "volume": sch["volume"], "width": b["width"], "height": b["height"],
           "t_factories": len(b["t_ports"]), "seconds": round(secs, 2)}
    if not a.no_check:
        findings, replay = check_schedule(sch)
        out |= {"findings": len(findings), "replay": replay[0]}
    return out


def main(a) -> int:
    rows, bad = [], 0
    print(f"{'diagram':28} {'spiders':>7} {'board':>7} {'T':>2} {'steps':>5} {'volume':>9} {'s':>7}  check")
    for p in diagrams(a.set, a.only):
        x = run_one(p, a)
        rows.append(x)
        note = ""
        if not a.no_check:
            ok = x["findings"] == 0 and x["replay"] != "differs"
            bad += not ok
            note = f"{'ok' if ok else 'FAIL'} (replay: {x['replay']})"
        print(f"{x['diagram']:28} {x['spiders']:>7} {x['width']:>3}x{x['height']:<3} {x['t_factories']:>2} "
              f"{x['steps']:>5} {x['volume']:>9} {x['seconds']:>7.1f}  {note}", flush=True)
    if rows:
        print(f"\n{len(rows)} diagrams, {bad} failed; total volume {sum(x['volume'] for x in rows)}, "
              f"{sum(x['seconds'] for x in rows):.0f} s, median {statistics.median(x['seconds'] for x in rows):.1f} s")
    if a.output:
        Path(a.output).write_text(json.dumps({"set": a.set, "results": rows}, indent=1) + "\n")
    return 1 if bad else 0
