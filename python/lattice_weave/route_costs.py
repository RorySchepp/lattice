"""Files of learned router costs: one weight per ``core.route_features()``."""

from __future__ import annotations

import json
from pathlib import Path

from . import core


def load(path: str | Path) -> list[float]:
    """The weights, checked against the packer's features (same names, same order)."""
    f = json.loads(Path(path).read_text())
    if f["features"] != core.route_features():
        raise ValueError(f"{path} weighs features {f['features']}, "
                         f"but this packer's are {core.route_features()}")
    return [float(x) for x in f["theta"]]
