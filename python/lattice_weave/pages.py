"""The viewer pages (package data in ``viz/``), filled with schedules: each
is self-contained, opened in a browser without a server."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

SLOT = '<script id="lattice-data" type="application/json">null</script>'


SCRIPT_SLOT = '<script id="blender-script" type="text/plain"></script>'
PACKAGE_SLOT = '<script id="board-package" type="text/plain"></script>'


def _file(name: str) -> str:
    return (files(__package__) / "viz" / name).read_text(encoding="utf-8")


def blender_script() -> str:
    """The script that draws a volume in Blender, without its data."""
    return _file("blender_volume.py")


def board_package() -> str:
    """The LaTeX package that draws boards, ``latticeboard.sty``."""
    return _file("latticeboard.sty")


def page(name: str) -> str:
    """A page; the viewer with the files that it saves: the Blender script of
    its 3D view and the LaTeX package of its boards."""
    text = _file(name)
    for slot, what in ((SCRIPT_SLOT, blender_script), (PACKAGE_SLOT, board_package)):
        text = text.replace(slot, slot.replace("><", f">{what()}<"), 1)
    return text


def _fill(template: str, data: Any) -> str:
    if SLOT not in template:
        raise ValueError("viewer template has no data slot")
    # Inside <script>, "<" must not open a tag.
    text = json.dumps(data).replace("<", "\\u003c")
    return template.replace(SLOT, f'<script id="lattice-data" type="application/json">{text}</script>', 1)


def layers_page(runs: list[tuple[str, dict]]) -> str:
    """The viewer (board by step, 3D volume, diagram, circuit), showing one
    schedule or two side by side."""
    data = {"format": "lattice-viz", "version": 3, "runs": [{"name": n, "schedule": s} for n, s in runs]}
    return _fill(page("viz.html"), data)
