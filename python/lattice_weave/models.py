"""The board network files in a models folder (the repository's
``models/``): the ``.npz`` files in its ``board`` folder."""

from __future__ import annotations

import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "models"
PREFERRED = "board-net.npz"
FREE_T = "free-t.npz"
"""The GUI's: it compiles with free T states."""


def files(folder: Path = FOLDER) -> list[str]:
    return [str(p) for p in sorted((folder / "board").glob("*.npz")) if p.is_file()]


def default(given: str | None = None, folder: Path = FOLDER, free: bool = False) -> str | None:
    """The file to use: the one given (a path, or a file name in the
    ``board`` folder), else ``PREFERRED``, else the first; ``free``: of those
    for free T states, ``FREE_T`` first."""
    if given:
        p = Path(given).expanduser()
        if not p.is_file() and (folder / "board" / given).is_file():
            p = folder / "board" / given
        return str(p.resolve())
    found = [p for p in files(folder) if not free or free_t(p)]
    best = str(folder / "board" / (FREE_T if free else PREFERRED))
    return best if best in found else next(iter(found), None)


def free_t(path: str) -> bool:
    """Is the network for free T states (``weave-board-net run --free-t``)?"""
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as z:
            return bool(json.loads(str(z["__meta__"]))["meta"].get("free_t"))
    except Exception:  # noqa: BLE001 - not a network: said when it is used
        return False
