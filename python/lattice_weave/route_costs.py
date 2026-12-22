"""Files of learned router costs: one weight per ``core.route_features()``,
and in a price network's file (``price_net``) the network's weights too."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import core


def load(path: str | Path) -> list[float]:
    """The ``route_costs`` for ``core.pack``: the weights, then the network's
    if the file has one, checked against the packer's features (same names,
    same order)."""
    f = json.loads(Path(path).read_text())
    if f["features"] != core.route_features():
        raise ValueError(f"{path} weighs features {f['features']}, "
                         f"but this packer's are {core.route_features()}")
    if "net" in f and (f["net_features"], f["hidden"]) != core.price_net_shape():
        raise ValueError(f"{path}: trained on other features than this packer's price network reads; retrain")
    return [float(x) for x in f["theta"] + f.get("net", [])]


def save_net(path: str | Path, theta: list[float], net: list[float], meta: dict[str, Any]) -> None:
    features, hidden = core.price_net_shape()
    Path(path).write_text(json.dumps({"kind": "price-net", "features": core.route_features(), "theta": theta,
                                      "net_features": features, "hidden": hidden, "net": net, "meta": meta}) + "\n")
