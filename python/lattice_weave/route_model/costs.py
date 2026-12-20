"""Weight files for learned router costs, and the circuits to tune on."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

Json = dict[str, Any]


def features(what: str = "route") -> list[str]:
    """The features weighed: the router's cells (``route``) or the learned
    step-by-step order's waiting spiders (``step``)."""
    from .. import core

    return core.step_features() if what == "step" else core.route_features()


def save(path: str | Path, theta: list[float], meta: Json | None = None, what: str = "route") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"kind": what, "features": features(what), "theta": [float(x) for x in theta],
                             "meta": meta or {}}, indent=1) + "\n")


def load(path: str | Path, what: str = "route") -> list[float]:
    """The weights, checked against the packer's features (same names, same order)."""
    f = json.loads(Path(path).read_text())
    if f["features"] != features(what):
        raise ValueError(f"{path} weighs features {f['features']}, "
                         f"but this packer's {what} features are {features(what)}")
    return [float(x) for x in f["theta"]]


def meta(path: str | Path) -> Json:
    return json.loads(Path(path).read_text()).get("meta", {})


def held_out(name: str, frac: float) -> bool:
    """A fixed split by name: the same circuits are held out on every run."""
    return zlib.crc32(name.encode()) % 10_000 < frac * 10_000


def items(data: list[str], sets: list[str], t_factories: int, period: int,
          limit: int = 0) -> list[Json]:
    """Circuits with their boards: ``{"name", "diagram", "board"}``. From
    ``weave-order-data`` files (their recorded boards) and from the
    repository's diagram sets (the board search picks each board). ``cap_steps`` is four times the
    steps of a known pack: an order still going there is stuck."""
    from .. import core
    from ..board_model.data import SETS
    from ..order_model import data as order_data

    out: list[Json] = []
    for path in data:
        for r in order_data.load(path):
            out.append({"name": r["name"], "diagram": r["diagram"], "board": r["board"],
                        "cap_steps": r["cap_steps"]})
    for which in sets:
        for p in sorted(SETS[which].glob("*.json")):
            d = json.loads(p.read_text())
            r = core.search(d, instructions=False, t_factories=t_factories, period=period, threads=1)
            out.append({"name": f"{which}/{p.stem}", "diagram": d, "board": r["board"],
                        "cap_steps": 4 * r["summary"]["steps"] + 16})
    if limit:
        out = out[:limit]
    return out
