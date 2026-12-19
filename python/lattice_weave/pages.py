"""The viewer pages (package data in ``viz/``), filled with schedules: each
is self-contained, opened in a browser without a server."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

SLOT = '<script id="lattice-data" type="application/json">null</script>'


def page(name: str) -> str:
    return (files(__package__) / "viz" / name).read_text(encoding="utf-8")


def _fill(template: str, data: Any) -> str:
    if SLOT not in template:
        raise ValueError("viewer template has no data slot")
    # Inside <script>, "<" must not open a tag.
    text = json.dumps(data).replace("<", "\\u003c")
    return template.replace(SLOT, f'<script id="lattice-data" type="application/json">{text}</script>', 1)


def volume_page(schedule: dict | None) -> str:
    """The 3D viewer, showing one schedule."""
    return _fill(page("volume.html"), schedule)


def layers_page(runs: list[tuple[str, dict]]) -> str:
    """The layer viewer, showing one schedule or two side by side."""
    data = {"format": "lattice-viz", "version": 3, "runs": [{"name": n, "schedule": s} for n, s in runs]}
    return _fill(page("viz.html"), data)
