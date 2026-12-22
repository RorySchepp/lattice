"""The model files in a models folder (the repository's ``models/``)."""

from __future__ import annotations

from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "models"

# Each kind's folder, suffix and preferred files. The board picker
# (``board_net``, or the first one, ``board_model.npgraph``), the learned
# spider order (``order_model.nporder``) and the router's weights
# (``route_costs``) and the network that picks the
# ZX simplification (``zx_net``).
BOARD = ("board", ".npz", ("board-net.npz", "board-graph.npz"))
ORDER = ("order", ".npz", ("order.npz",))
ROUTE = ("route", ".json", ("price-net.json", "route-big.json"))

ZX = ("zx", ".npz", ("zx-net.npz",))


def files(kind: tuple, folder: Path = FOLDER) -> list[str]:
    use, ext, _ = kind
    return [str(p) for p in sorted((folder / use).glob(f"*{ext}")) if p.is_file()]


def default(kind: tuple, given: str | None = None, folder: Path = FOLDER) -> str | None:
    """The file to use: the one given (a path, or a file name in the kind's
    folder), else the preferred file, else the first."""
    use, _, preferred = kind
    if given:
        p = Path(given).expanduser()
        if not p.is_file() and (folder / use / given).is_file():
            p = folder / use / given
        return str(p.resolve())
    found = files(kind, folder)
    for name in preferred:
        if str(folder / use / name) in found:
            return str(folder / use / name)
    return next(iter(found), None)
