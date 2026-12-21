"""Where a board's inputs go. A board's input tiles may be any slots, one
per qubit, so their layout is a choice made with the board: ``place`` puts a
diagram's inputs on a board by a named layout (``LAYOUTS``)."""

from __future__ import annotations

from typing import Any

Json = dict[str, Any]
Tile = tuple[int, int]

LAYOUTS = {
    "spread": "Spread apart",
    "left": "Left side",
    "centre": "Centre",
    "edge": "Board edge",
    "ports": "Near T factories",
}
"""The layouts. In every one but ``left`` (the family's own: slot columns
from the left, in qubit order) qubits whose spiders are few wires apart get
tiles near each other."""


def _apart(a: Tile, b: Tile) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def slots(board: Json) -> list[Tile]:
    """The board's slots, column by column."""
    return sorted((x, y) for y, row in enumerate(board["tiles"]) for x, c in enumerate(row) if c == "S")


def tiles(board: Json, n: int, layout: str) -> list[Tile]:
    """The ``n`` slots a layout uses for inputs."""
    free = slots(board)
    if len(free) < n:
        raise ValueError(f"the board has {len(free)} slots, the circuit has {n} inputs")
    w, h = board["width"], board["height"]
    if layout == "left":
        return free[:n]
    if layout == "spread":
        # Again and again the slot farthest from those taken.
        out = free[:1] if n else []
        gap = {s: _apart(s, free[0]) for s in free}
        while len(out) < n:
            s = max(free, key=lambda s: (gap[s], -s[1], -s[0]))
            out.append(s)
            for q in free:
                gap[q] = min(gap[q], _apart(q, s))
        return sorted(out)
    ports = [tuple(t["pos"]) for t in board["t_ports"]]
    key = {
        "centre": lambda s: abs(2 * s[0] - w + 1) + abs(2 * s[1] - h + 1),
        "edge": lambda s: min(s[0], s[1], w - 1 - s[0], h - 1 - s[1]),
        "ports": lambda s: min((_apart(s, p) for p in ports), default=0),
    }.get(layout)
    if key is None:
        raise ValueError(f"unknown input layout {layout!r}")
    return sorted(sorted(free, key=lambda s: (key(s), s))[:n])


def _pull(d: Json) -> list[list[float]]:
    """How strongly each pair of inputs belongs together: halved with every
    wire between their spiders."""
    nb: list[list[int]] = [[] for _ in d["spiders"]]
    for e in d["wires"]:
        nb[e["a"]].append(e["b"])
        nb[e["b"]].append(e["a"])
    ins = [e["spider"] for e in d["inputs"]]
    out = []
    for i, s in enumerate(ins):
        far, queue = {s: 0}, [s]
        for u in queue:
            for v in nb[u]:
                if v not in far:
                    far[v] = far[u] + 1
                    queue.append(v)
        out.append([0.0 if i == j or t not in far else 2.0 ** -far[t] for j, t in enumerate(ins)])
    return out


def _assign(d: Json, where: list[Tile]) -> list[Tile]:
    """Which qubit gets which tile: swap pairs while that brings inputs that
    belong together closer."""
    pull, at, n = _pull(d), list(where), len(where)

    def cost(i: int, j: int) -> float:
        return sum(pull[i][k] * _apart(at[i], at[k]) + pull[j][k] * _apart(at[j], at[k])
                   for k in range(n) if k not in (i, j))

    for _ in range(20):
        changed = False
        for i in range(n):
            for j in range(i):
                before = cost(i, j)
                at[i], at[j] = at[j], at[i]
                if cost(i, j) < before - 1e-9:
                    changed = True
                else:
                    at[i], at[j] = at[j], at[i]
        if not changed:
            break
    return at


def place(d: Json, board: Json, layout: str) -> Json:
    """``board`` with the diagram's inputs laid out as ``layout`` says."""
    at = tiles(board, len(d["inputs"]), layout)
    if layout != "left":
        at = _assign(d, at)
    return {**board, "inputs": [list(p) for p in at]}
